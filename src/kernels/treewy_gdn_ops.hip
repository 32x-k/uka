#include "uka/treewy_gdn.hpp"
namespace uka::kernels {
namespace {
constexpr int D = 128, HK = 16, HV = 48, C = (2 * HK + HV) * D;
__device__ float sum32(float x) {
#pragma unroll
  for (int i = 16; i; i /= 2)
    x += __shfl_xor(x, i, 32);
  return x;
}
__device__ float dot(const float *a, const float *b) {
  float x = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int i = j * 32 + (threadIdx.x % 32);
    x = fmaf(a[i], b[i], x);
  }
  return sum32(x);
}
__device__ float source(int s, int c, const float *hist, const float *raw) {
  return s < 0 ? hist[c * 3 + 3 + s] : raw[s * C + c];
}
__global__ void conv(TreeSpec t, const float *hist, const float *raw,
                     const float *w, float *out, float eps) {
  int node = blockIdx.y, row = blockIdx.x;
  float v[4], acc = 0;
  for (int j = 0; j < 4; ++j) {
    int c = row * D + 32 * j + threadIdx.x;
    const int *s = t.conv_src[node];
    const float *wc = w + 4 * c;
    float x = source(s[0], c, hist, raw) * wc[0] +
              source(s[1], c, hist, raw) * wc[1] +
              source(s[2], c, hist, raw) * wc[2] +
              source(s[3], c, hist, raw) * wc[3];
    v[j] = x / (1 + expf(-x));
    acc = fmaf(v[j], v[j], acc);
  }
  float scale = row < 2 * HK ? rsqrtf(sum32(acc) + eps) : 1;
  for (int j = 0; j < 4; ++j)
    out[node * C + row * D + 32 * j + threadIdx.x] = v[j] * scale;
}
__global__ void commit_conv(TreeSpec t, int node, const float *hist_in,
                            float *hist_out, const float *raw) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  for (int j = 0; j < 3; ++j)
    hist_out[c * 3 + j] = source(t.conv_src[node][j + 1], c, hist_in, raw);
}
__global__ void prefix(TreeSpec t, const float *loga, float *ell) {
  int h = threadIdx.x;
  for (int n = 0; n < t.n_nodes; ++n)
    ell[n * HV + h] = loga[n * HV + h] + (n ? ell[t.parent[n] * HV + h] : 0);
}
__global__ void coefficients(TreeSpec t, const float *p, const float *ell,
                             const float *beta, float *g, float *att) {
  int n = blockIdx.y, h = blockIdx.x, i = blockIdx.z * 4 + threadIdx.x / 32;
  if (i >= t.n_nodes)
    return;
  int row = n * HV + h, idx = row * t.n_nodes + i;
  if (!(t.ancestor_mask[n] & (1u << i))) {
    if (threadIdx.x % 32 == 0)
      g[idx] = att[idx] = 0;
    return;
  }
  const float *q = p + n * C + (h / (HV / HK)) * D;
  const float *ki = p + i * C + (HK + h / (HV / HK)) * D;
  float decay = expf(ell[row] - ell[i * HV + h]);
  float a = decay * dot(q, ki), b = beta[row] * decay * dot(q + HK * D, ki);
  if (threadIdx.x % 32 == 0) {
    att[idx] = a;
    g[idx] = i == n ? 0 : b;
  }
}
__global__ void project(const float *p, const float *s, const float *ell,
                        const float *beta, float *u, float *y) {
  int h = blockIdx.x, n = blockIdx.z, col = blockIdx.y * 4 + threadIdx.x / 32;
  int row = n * HV + h, idx = row * D + col;
  const float *q = p + n * C + (h / (HV / HK)) * D;
  const float *state = s + (h * D + col) * D;
  float decay = expf(ell[row]);
  float r = beta[row] * (p[n * C + (2 * HK + h) * D + col] -
                         decay * dot(state, q + HK * D));
  float base = decay * dot(state, q);
  if (threadIdx.x % 32 == 0) {
    u[idx] = r;
    y[idx] = base;
  }
}
// One lane owns one value dimension throughout the triangular solve.
__global__ void solve(TreeSpec t, const float *g, const float *att, float *u,
                      float *y) {
  // Each lane reads only its own column of previously solved rows.
  __shared__ float solved[kMaxTreeNodes][D];
  int h = blockIdx.x, col = threadIdx.x;
  for (int n = 0; n < t.n_nodes; ++n) {
    int row = n * HV + h, idx = row * D + col;
    float delta = u[idx], out = y[idx];
    unsigned mask = t.ancestor_mask[n] ^ (1u << n);
    while (mask) {
      int i = __ffs(mask) - 1;
      mask &= mask - 1;
      float prior = solved[i][col];
      delta = fmaf(-g[row * t.n_nodes + i], prior, delta);
      out = fmaf(att[row * t.n_nodes + i], prior, out);
    }
    solved[n][col] = delta;
    u[idx] = delta;
    y[idx] = fmaf(att[row * t.n_nodes + n], delta, out) * rsqrtf(float(D));
  }
}
__global__ void norm(float *y, const float *z, const float *gamma, float eps) {
  int base = blockIdx.x * D;
  float inv = rsqrtf(dot(y + base, y + base) / D + eps);
  for (int j = threadIdx.x; j < D; j += 32)
    y[base + j] =
        (y[base + j] * inv * gamma[j]) * (1 / (1 + expf(-z[base + j])));
}
__global__ void commit(TreeSpec t, int n, const float *p, const float *ell,
                       const float *u, const float *state_in,
                       float *state_out) {
  int h = blockIdx.x, col = blockIdx.y, k = threadIdx.x,
      idx = (h * D + col) * D + k;
  float e = ell[n * HV + h], x = expf(e) * state_in[idx];
  unsigned mask = t.ancestor_mask[n];
  while (mask) {
    int i = __ffs(mask) - 1;
    mask &= mask - 1;
    x = fmaf(p[i * C + (HK + h / (HV / HK)) * D + k],
             expf(e - ell[i * HV + h]) * u[(i * HV + h) * D + col], x);
  }
  state_out[idx] = x;
}
} // namespace
void launch_treewy_conv(const TreeSpec &t, const float *history,
                        const float *raw, const float *weights, float *packed,
                        float eps, hipStream_t st) {
  conv<<<dim3(C / D, t.n_nodes), 32, 0, st>>>(t, history, raw, weights, packed,
                                              eps);
}
void launch_treewy_commit_conv(const TreeSpec &t, int n, float *hist,
                               const float *raw, hipStream_t st) {
  if (n >= 0)
    commit_conv<<<C / 128, 128, 0, st>>>(t, n, hist, hist, raw);
}
void launch_treewy_commit_conv_ooc(const TreeSpec &t, int n,
                                   const float *hist_in, float *hist_out,
                                   const float *raw, hipStream_t st) {
  if (n >= 0)
    commit_conv<<<C / 128, 128, 0, st>>>(t, n, hist_in, hist_out, raw);
}
void launch_treewy_gdn_verify(const TreeSpec &t, const float *p,
                              const float *loga, const float *beta,
                              const float *state, const float *z,
                              const float *gamma, float *scratch, float *u,
                              float *y, float eps, hipStream_t st) {
  int rows = t.n_nodes * HV;
  float *g = scratch + rows;
  float *att = g + rows * t.n_nodes;
  prefix<<<1, HV, 0, st>>>(t, loga, scratch);
  coefficients<<<dim3(HV, t.n_nodes, (t.n_nodes + 3) / 4), 128, 0, st>>>(
      t, p, scratch, beta, g, att);
  project<<<dim3(HV, D / 4, t.n_nodes), 128, 0, st>>>(p, state, scratch, beta,
                                                      u, y);
  solve<<<HV, D, 0, st>>>(t, g, att, u, y);
  norm<<<rows, 32, 0, st>>>(y, z, gamma, eps);
}
void launch_treewy_gdn_commit_state(const TreeSpec &t, int n, const float *p,
                                    const float *scratch, const float *u,
                                    float *state, hipStream_t st) {
  if (n >= 0)
    commit<<<dim3(HV, D), D, 0, st>>>(t, n, p, scratch, u, state, state);
}
void launch_treewy_gdn_commit_state_ooc(const TreeSpec &t, int n,
                                        const float *p, const float *scratch,
                                        const float *u, const float *state_in,
                                        float *state_out, hipStream_t st) {
  if (n >= 0)
    commit<<<dim3(HV, D), D, 0, st>>>(t, n, p, scratch, u, state_in, state_out);
}
} // namespace uka::kernels
