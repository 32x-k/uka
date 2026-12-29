#include "exl3_gdp.hpp"
#include "exl3_head.hpp"
#include "exl3_grouped.hpp"
#include "exl3_dsa.hpp"
#include "dsa_bound.hpp"
#include "gdp_prefill.hpp"
#include "hcp_kernels.hpp"
#include "kv_store.hpp"
#include "long_mqa.hpp"
#include "prefill.hpp"
#include "weight_upload.hpp"
#include <cstring>
#include <sstream>
// Exercise a batch straddling top-k. Ties must prefer earlier positions and
// the last key must never affect an earlier query.
template <int M> void check_sparse() {
  constexpr int n = dsa::top + M - 1;
  std::vector<Row8> rows(n);
  std::array<Query8, M> queries{};
  Vec x(128);
  for (int i = 0; i < n; i++) {
    x[0] = float(i % 19 - 9);
    rows[i].key.pack(x.data());
    for (int j = 0; j < 4; j++) {
      x[1] = float((i + j) % 127 - 63);
      rows[i].kv[j].pack(x.data());
      // Exercise all value channels across the unrolled key loop.
      if (j >= 2)
        for (int k = 2; k < 128; ++k)
          rows[i].kv[j].codes[k] = byte((i * 31 + k * 7 + j) % 127);
    }
    x[1] = 0;
  }
  for (int m = 0; m < M; m++) {
    for (int h = 0; h < 4; h++) {
      x[0] = float(h + 1);
      queries[m].heads[h].pack(x.data());
      queries[m].mix[h] = (m == 2 ? -1.f : 1.f) * (h + 1);
    }
  }
  Buffer<Row8> cache(n);
  Buffer<Query8> q(M);
  Buffer<float> scores(n * M), kv(M * dsa::top * 512);
  Buffer<int> ids(M * dsa::top);
  cache.put(rows.data());
  q.put(queries.data());
  rank_keys<<<dim3((n + 3) / 4, M), 128>>>(q.p, cache.p, scores.p, n, dsa::top);
  HIP(hipGetLastError());
  dsa::choose<<<M, 256>>>(scores.p, dsa::top, ids.p, n);
  HIP(hipGetLastError());
  gather_kv<<<dim3(dsa::top, M), 512>>>(cache.p, ids.p, kv.p, dsa::top);
  HIP(hipGetLastError());
  auto values = scores.get(), blocks = kv.get();
  auto chosen = ids.get();
  Buffer<float> input(4096 * M), result(4096 * M), scalar(4096 * M);
  // Adjacent heads must have different logits when a block shares V.
  Vec qvalues(M * 4096);
  for (size_t i = 0; i < qvalues.size(); ++i)
    qvalues[i] = float(int(i % 31) - 15) / 32;
  input.put(qvalues.data());
  short_mqa<<<dim3(16, M), 256>>>(input.p, kv.p, dsa::top, result.p,
                                  dsa::top * 512);
  HIP(hipGetLastError());
  for (int m = 0; m < M; m++) {
    short_mqa<<<16, 256>>>(input.p + m * 4096, kv.p + m * dsa::top * 512,
                           dsa::top, scalar.p + m * 4096);
    HIP(hipGetLastError());
  }
  auto actual = result.get(), reference = scalar.get();
  for (int i = 0; i < 4096 * M; i++)
    require(std::bit_cast<unsigned>(actual[i]) ==
            std::bit_cast<unsigned>(reference[i]));
  HIP(hipMemset(result.p, 0xff, result.n * sizeof(float)));
  selected_prefill(input.p, cache.p, ids.p, dsa::top, result.p, M, kv.p);
  actual = result.get();
  require(!std::memcmp(actual.data(), reference.data(),
                       actual.size() * sizeof(float)));
  if constexpr (M == 3) {
    // The first row controls specialization even when the other rows
    // cross the cutoff. Identity ids cover every causally visible value.
    std::vector<int> prefix(M * dsa::top);
    for (int i = 0; i < int(prefix.size()); ++i)
      prefix[i] = i % dsa::top;
    ids.put(prefix.data());
    for (int count : {dsa::top / 2 - 1, dsa::top / 2, dsa::top - 1}) {
      gather_kv<<<dim3(dsa::top, M), 512>>>(cache.p, ids.p, kv.p, count);
      HIP(hipGetLastError());
      short_mqa<<<dim3(16, M), 256>>>(input.p, kv.p, count, scalar.p,
                                       dsa::top * 512);
      HIP(hipGetLastError());
      HIP(hipMemset(result.p, 0xff, result.n * sizeof(float)));
      selected_prefill(input.p, cache.p, ids.p, count, result.p, M, kv.p);
      actual = result.get();
      reference = scalar.get();
      require(!std::memcmp(actual.data(), reference.data(),
                           actual.size() * sizeof(float)));
    }
  }
  for (int m = 0; m < M; m++) {
    Vec expected(dsa::top + m);
    for (int i = 0; i < dsa::top + m; i++) {
      expected[i] = float(std::max(0, i % 19 - 9) * (m == 2 ? -30 : 30));
      require(values[m * n + i] == expected[i]);
    }
    auto ref = dsa::select(expected);
    for (int i = 0; i < dsa::top; i++) {
      int at = m * dsa::top + i;
      require(chosen[at] == ref[i]);
      for (int j = 0; j < 512; j++) {
        auto &b = rows[ref[i]].kv[j / 128];
        float v = fp8(b.codes[j % 128]) * b.scale;
        require(std::bit_cast<unsigned>(v) ==
                std::bit_cast<unsigned>(blocks[at * 512 + j]));
      }
    }
  }
}

// Exercise shared K/V, including reuse of one score tile at the end of
// the cache. Distinct queries and nonconstant values expose stale rows.
void check_contiguous_mqa() {
  constexpr int rows = Device::chunk * 2 + 1;
  Buffer<float> kv(dsa::top * 512), q(rows * 4096);
  Buffer<float> ref(q.n), out(q.n), scores(Device::chunk * dsa::heads * dsa::top);
  std::mt19937 rng(259);
  for (auto *buf : {&kv, &q}) {
    Vec data(buf->n);
    for (float &x : data)
      x = float(int(rng() % 2001) - 1000) * .001f;
    buf->put(data.data());
  }
  for (int n : {1, 4, Device::chunk, rows}) {
    int count = n == 1 ? 256 : dsa::top - n + 1;
    short_mqa<<<dim3(dsa::heads, n), 256>>>(q.p, kv.p, count, ref.p);
    HIP(hipGetLastError());
    HIP(hipMemset(out.p, 0xff, out.n * sizeof(float)));
    contiguous_mqa(q.p, kv.p, count, out.p, n, scores.p);
    auto a = ref.get(), b = out.get();
    require(!std::memcmp(a.data(), b.data(), n * 4096 * sizeof(float)));
  }
}

// The score cutoff may split a long run of equal keys. The selected
// positions, including the ties retained, must be in chronological order.
void check_local_selection() {
  constexpr int M = 4;
  // The sieve depends only on the high twelve bits. Check every
  // boundary of its key transform, including sign and both clips.
  for (unsigned j = 1; j < 4096; j++)
    require(dsa::bin_for((j << 20) - 1) <= dsa::bin_for(j << 20));
  Buffer<dsa::Sieve> work(M);
  for (int n : {dsa::top - 1, 8189, 8190, 16384, 20477, 20478, 32768, 65539}) {
    int stride = n + M - 1;
    Vec v(M * stride);
    for (int j = 0; j < stride; j++) {
      v[j] = float((j * 17) % 31 - 15);
      v[stride + j] = j % 2 ? -0.f : 0.f;
      // Exactly top elements survive in this row. The all-zero row
      // overflows the window and must fall back to full selection.
      v[2 * stride + j] = n == 32768 && j < 2 * dsa::top && j % 2
                              ? 10.f
                              : -float(j % 7);
      v[3 * stride + j] = float((j * 97) % 32749) / 64;
    }
    Buffer<float> scores(v.size());
    Buffer<int> ids(M * dsa::top);
    scores.put(v.data());
    HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
    dsa::choose_causal(scores.p, n, ids.p, stride, M, nullptr, work.p);
    HIP(hipGetLastError());
    if (n == 32768) {
      unsigned count;
      HIP(hipMemcpy(&count, &work.p[1].count, sizeof(count),
                    hipMemcpyDeviceToHost));
      require(count == unsigned(n + 1));
      HIP(hipMemcpy(&count, &work.p[2].count, sizeof(count),
                    hipMemcpyDeviceToHost));
      require(count == dsa::top);
    }
    auto got = ids.get();
    for (int m = 0; m < M; m++) {
      auto ref = dsa::select({v.data() + m * stride, size_t(n + m)});
      require(std::equal(ref.begin(), ref.end(), got.begin() + m * dsa::top));
    }
  }
}

// E4M3 integer bounds may remove candidates but never choose an
// approximate ordering. Include a fully tied zero row, tied scores from
// repeated keys, and a row with a scale outside the certified range.
template <class K> void check_bounded_selection() {
  constexpr int M = 16, n = 32771, stride = n + M;
  constexpr unsigned last = dsa::Sieve::capacity;
  std::mt19937 rng(947);
  std::vector<K> rows(stride);
  std::array<Query8, M> queries{};
  auto fill = [&](Block8 &b) {
    for (auto &code : b.codes)
      code = byte(rng());
    b.scale = std::ldexp(0.75f, int(rng() % 23) - 11);
  };
  for (int j = 0; j < stride; ++j) {
    fill(rows[j].key);
    if (j >= n / 2 && j < n)
      rows[j].key = rows[j % 37].key;
  }
  for (int m = 0; m < M; ++m)
    for (int h = 0; h < dsa::ih; ++h) {
      auto &q = queries[m];
      fill(q.heads[h]);
      q.mix[h] = m ? float(int(rng() % 2049) - 1024) / 1024 : -0.f;
    }
  // An uncertified query scores every position. A single uncertified
  // key forces a full interval at just that position.
  queries[1].heads[0].scale = 0x1p-23f;
  rows[n - 2].key.scale = 0x1p-23f;
  Buffer<K> cache(stride);
  Buffer<Query8> q(M);
  Buffer<dsa::dosa::Expanded> scratch(M);
  Buffer<float> ref(M * stride), scores(ref.n);
  Buffer<int> expected(M * dsa::top), got(expected.n);
  Buffer<dsa::Sieve> work(M);
  cache.put(rows.data());
  q.put(queries.data());
  HIP(hipMemset(ref.p, 0xff, ref.n * sizeof(float)));
  HIP(hipMemset(scores.p, 0xff, scores.n * sizeof(float)));
  HIP(hipMemset(expected.p, 0xff, expected.n * sizeof(int)));
  HIP(hipMemset(got.p, 0xee, got.n * sizeof(int)));
  rank_keys<<<dim3((stride + 3) / 4, M), 128>>>(q.p, cache.p, ref.p, stride, n);
  HIP(hipGetLastError());
  dsa::choose_causal(ref.p, n, expected.p, stride, M, nullptr, work.p);
  HIP(hipGetLastError());
  HIP(hipMemset(work.p, 0x77, work.n * sizeof(dsa::Sieve)));
  dsa::dosa::select16(q.p, cache.p, scores.p, n, stride, scratch.p, got.p,
                      work.p, nullptr);
  HIP(hipGetLastError());
  auto a = expected.get(), b = got.get();
  require(a == b);
  auto r = ref.get(), s = scores.get();
  auto state = work.get();
  require(state[0].count >= dsa::top && state[0].count <= last);
  require(state[1].count == unsigned(n + 1));
  for (int m = 0; m < M; ++m) {
    const auto &w = state[m];
    int start = m * stride;
    if (w.count > last)
      require(!std::memcmp(r.data() + start, s.data() + start,
                           (n + m) * sizeof(float)));
    else {
      int prev = -1;
      for (unsigned j = 0; j < w.count; ++j) {
        int p = w.pos[j];
        require(prev < p && p < n + m);
        prev = p;
        if (w.keys[j] != ~0u) {
          float x = r[start + p];
          unsigned word = std::bit_cast<unsigned>(x == 0.f ? 0.f : x);
          unsigned key = word >> 31 ? ~word : word ^ 0x80000000u;
          require(w.keys[j] == key);
        }
      }
    }
    for (int j = n + m; j < stride; ++j)
      require(std::bit_cast<unsigned>(s[start+j]) == ~0u);
  }
}

// Long rows use the same indexer math for an isolated query and for
// adjacent causal queries. Compare all scores, including untouched tails.
void check_long_rank() {
  constexpr int n = dsa::local_keys + 2, M = 16, stride = n + M - 1;
  std::vector<Index8> rows(stride);
  std::array<Query8, M> queries{};
  std::mt19937 rng(31);
  auto fill = [&](Block8 &b) {
    b.scale = (rng() & 1) ? 1.f / 128 : .000129f;
    for (auto &code : b.codes)
      code = byte(rng());
  };
  for (auto &row : rows)
    fill(row.key);
  for (auto &q : queries)
    for (int h = 0; h < dsa::ih; h++) {
      fill(q.heads[h]);
      q.mix[h] = float(int(rng() % 2001) - 1000) / 512;
    }
  Buffer<Index8> cache(stride);
  Buffer<Query8> q(M);
  Buffer<dsa::dosa::Expanded> work(M);
  Buffer<float> ref(M * stride), scores(ref.n);
  cache.put(rows.data());
  q.put(queries.data());
  for (int count : {1, 2, 4, M}) {
    HIP(hipMemset(ref.p, 0xff, ref.n * sizeof(float)));
    HIP(hipMemset(scores.p, 0xff, scores.n * sizeof(float)));
    rank_keys<<<dim3((stride + 3) / 4, count), 128>>>(q.p, cache.p, ref.p,
                                                       stride, n);
    HIP(hipGetLastError());
    dsa::dosa::rank_long(q.p, cache.p, scores.p, stride, n, count, work.p);
    HIP(hipGetLastError());
    auto a = ref.get(), b = scores.get();
    require(!std::memcmp(a.data(), b.data(), ref.n * sizeof(float)));
  }
  // The draft cache has a different row stride and an unpacked KV tail.
  constexpr int draft_n = 8193;
  std::vector<DraftRow> draft(draft_n);
  for (int i = 0; i < draft_n; ++i)
    draft[i].key = rows[i].key;
  Buffer<DraftRow> draft_cache(draft_n);
  draft_cache.put(draft.data());
  rank_keys_draft<<<(draft_n + 3) / 4, 128>>>(q.p, draft_cache.p, ref.p,
                                            stride, draft_n);
  HIP(hipGetLastError());
  dsa::dosa::rank_long(q.p, draft_cache.p, scores.p, stride, draft_n, 1,
                       work.p);
  HIP(hipGetLastError());
  auto a = ref.get(), b = scores.get();
  require(!std::memcmp(a.data(), b.data(), draft_n * sizeof(float)));
}

template <int M> void check_expert(ExpertBatch::Entry e) {
  e.slot = 0;
  Buffer<ExpertBatch::Entry> entries(1);
  entries.put(&e);
  Buffer<BF> x(M * L), mid(M * F), y(M * L);
  Buffer<float> tmp(M * F);
  std::vector<BF> data(M * L);
  for (int i = 0; i < M * L; i++)
    data[i] = bf(float(i % 31 - 15) / 32);
  x.put(data.data());
  for (int m = 0; m < M; m++) {
    routed<L, true><<<F / 16, 256>>>(e.w1, e.s1, x.p + m * L, tmp.p + m * F);
    activate<<<F / 256, 256>>>(tmp.p + m * F, mid.p + m * F);
    routed<F, false><<<L / 8, 256>>>(e.w2, e.s2, mid.p + m * F, y.p + m * L);
    HIP(hipGetLastError());
  }
  auto ref = tmp.get();
  auto expected = y.get();
  HIP(hipMemset(tmp.p, 0, M * F * sizeof(float)));
  HIP(hipMemset(y.p, 0, M * L * sizeof(BF)));
  expert_tiles<true, M><<<F / 16, 256>>>(entries.p, x.p, tmp.p);
  activate<<<M * F / 256, 256>>>(tmp.p, mid.p);
  expert_tiles<false, M><<<L / 8, 256>>>(entries.p, mid.p, y.p);
  HIP(hipGetLastError());
  auto actual = tmp.get();
  require(!std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)));
  require(y.get() == expected);
}

void check_gdp_chunk() {
  constexpr int M = 16, width = Conv4::width, stride = H * V * K;
  Buffer<float> projected(M * (width + H * (R + 1 + V))), history(3 * width);
  Buffer<Token> tokens(M);
  Buffer<GdpParams> params(1);
  GdpParams weights{};
  for (int i = 0; i < 4 * width; i++)
    weights.taps[i] = float(i % 11 - 5) / 16;
  for (int i = 0; i < H * V; i++)
    weights.gain[i] = float(1 + i % 5) / 8;
  params.put(&weights);
  Vec p(projected.n);
  for (size_t i = 0; i < p.size(); i++)
    p[i] = float(int(i % 103) - 51) / 64;
  projected.put(p.data());
  Conv4 conv;
  std::fill(conv.history.begin(), conv.history.end(), .25f);
  history.put(conv.history.data());
  prepare_gdp<M><<<dim3(H * (1 + 2 * R), M), K>>>(projected.p, history.p,
                                                  params.p, tokens.p);
  save_gdp_history<M><<<dim3(width / 256, 3), 256>>>(projected.p, history.p);
  HIP(hipGetLastError());
  auto ts = tokens.get();
  constexpr int cut = M / 2;
  Vec cut_history;
  for (int m = 0; m < M; m++) {
    Vec row;
    for (int n : {D, R * D, R * H * V}) {
      auto src = p.data() + M * row.size() + m * n;
      row.insert(row.end(), src, src + n);
    }
    auto mixed = conv.step(row, weights.taps);
    if (m + 1 == cut)
      cut_history = conv.history;
    Token t{};
    std::copy_n(mixed.data(), D, t.q);
    for (int h = 0; h < H; h++)
      for (int r = 0; r < R; r++) {
        int src = h * R + r, dst = r * H + h;
        std::copy_n(mixed.data() + D + src * K, K, t.k + dst * K);
        std::copy_n(mixed.data() + D * (1 + R) + src * V, V, t.v + dst * V);
        t.beta[dst] = p[M * width + m * H * R + src];
      }
    std::copy_n(p.data() + M * (width + H * R) + m * H, H, t.decay);
    std::copy_n(p.data() + M * (width + H * R + H) + m * H * V, H * V, t.gate);
    t.prepare(weights.log_a, weights.bias);
    auto close = [](auto &x, auto &y) {
      for (size_t i = 0; i < std::size(x); i++)
        require(std::abs(x[i] - y[i]) < 2e-6f);
    };
    auto &got = ts[m];
    close(t.q, got.q);
    close(t.k, got.k);
    close(t.v, got.v);
    close(t.beta, got.beta);
    close(t.decay, got.decay);
    close(t.gate, got.gate);
    std::copy_n(weights.gain, H * V, got.gain);
  }
  require(history.get() == conv.history);
  tokens.put(ts.data());
  Buffer<float> state(stride), out(M * H * V);
  Vec initial(stride, .125f);
  state.put(initial.data());
  for (int i = 0; i < M; i++)
    recurrent<<<H, 1024>>>(tokens.p + i, state.p, state.p, out.p + i * H * V);
  HIP(hipGetLastError());
  auto expected = state.get(), reference = out.get();
  state.put(initial.data());
  HIP(hipMemset(out.p, 0, M * H * V * sizeof(float)));
  gdp_chunk<M><<<H * V / 8, 128>>>(tokens.p, state.p, out.p);
  HIP(hipGetLastError());
  HIP(hipMemset(history.p, 0, history.n * sizeof(float)));
  gdp_norm<M><<<M * H, V>>>(out.p, params.p, projected.p, history.p);
  HIP(hipGetLastError());
  require(history.get() == conv.history);
  require(!std::memcmp(expected.data(), state.get().data(),
                       stride * sizeof(float)));
  require(!std::memcmp(reference.data(), out.get().data(),
                       M * H * V * sizeof(float)));

  // The partial tile must neither advance the recurrence nor write output
  // past the requested prefix.
  constexpr int live = M - 3;
  state.put(initial.data());
  Vec cut_state;
  for (int i = 0; i < live; ++i) {
    recurrent<<<H, 1024>>>(tokens.p + i, state.p, state.p, out.p + i * H * V);
    if (i + 1 == cut)
      cut_state = state.get();
  }
  HIP(hipGetLastError());
  expected = state.get();
  state.put(initial.data());
  HIP(hipMemset(out.p, 0, out.n * sizeof(float)));
  gdp_tail<<<H * V / 8, 128>>>(tokens.p, state.p, out.p, live);
  HIP(hipGetLastError());
  gdp_norm<<<live * H, V>>>(out.p, params.p);
  HIP(hipGetLastError());
  std::fill(reference.begin() + live * H * V, reference.end(), 0.f);
  require(!std::memcmp(expected.data(), state.get().data(),
                       stride * sizeof(float)));
  require(!std::memcmp(reference.data(), out.get().data(),
                       M * H * V * sizeof(float)));

  // Mapped checkpoint writes must capture the interior state, leaving
  // both the final scan and the inactive rows unchanged.
  constexpr int n = stride + 3 * width;
  float *saved = nullptr;
  void *mapped = nullptr;
  HIP(hipHostMalloc(&saved, (n + 2) * sizeof(float), hipHostMallocMapped));
  HIP(hipHostGetDevicePointer(&mapped, saved, 0));
  std::fill_n(saved, n + 2, -99.f);
  auto *dst = static_cast<float *>(mapped) + 1;
  state.put(initial.data());
  HIP(hipMemset(out.p, 0, out.n * sizeof(float)));
  HIP(hipDeviceSynchronize());
  hipStream_t stream{};
  hipGraph_t graph{};
  hipGraphExec_t exec{};
  HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
  gdp_checkpoint<<<H * V / 8, 128, 0, stream>>>(
      tokens.p, state.p, out.p, live, cut, dst, projected.p, M, dst + stride);
  HIP(hipGetLastError());
  gdp_norm<<<live * H, V, 0, stream>>>(out.p, params.p);
  HIP(hipGetLastError());
  HIP(hipStreamEndCapture(stream, &graph));
  HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  HIP(hipGraphLaunch(exec, stream));
  HIP(hipStreamSynchronize(stream));
  HIP(hipGraphExecDestroy(exec));
  HIP(hipGraphDestroy(graph));
  HIP(hipStreamDestroy(stream));
  require(saved[0] == -99.f && saved[n + 1] == -99.f);
  require(!std::memcmp(saved + 1, cut_state.data(), stride * sizeof(float)));
  require(!std::memcmp(saved + 1 + stride, cut_history.data(),
                       3 * width * sizeof(float)));
  require(!std::memcmp(expected.data(), state.get().data(),
                       stride * sizeof(float)));
  require(!std::memcmp(reference.data(), out.get().data(),
                       reference.size() * sizeof(float)));
  HIP(hipHostFree(saved));
}

// Small dyadic inputs keep every partial sum exact, so lane or stride
// mistakes cannot hide behind the model-level approximation tolerance.
void check_wmma() {
  constexpr int n = 32, k = 384;
  Buffer<BF> w(n * k);
  Buffer<byte> mx(n * k);
  Buffer<float> scale(n * k / 32), x(16 * k), y(16 * n);
  Vec a(x.n), s(scale.n);
  std::vector<BF> b(w.n);
  for (size_t i = 0; i < a.size(); i++)
    a[i] = float(int(i % 17) - 8) / 8;
  for (size_t i = 0; i < b.size(); i++)
    b[i] = bf(float(int(i % 13) - 6) / 8);
  for (size_t i = 0; i < s.size(); i++)
    s[i] = i % 3 ? .25f : .5f;
  w.put(b.data());
  x.put(a.data());
  scale.put(s.data());
  pack8<<<n * k / 256, 256>>>(w.p, scale.p, mx.p);
  HIP(hipGetLastError());
  for (bool quantized : {true, false}) {
    HIP(hipMemset(y.p, 0, y.n * sizeof(float)));
    if (quantized)
      prefill_wmma<true><<<n / 16, 256>>>(mx.p, scale.p, x.p, y.p, k);
    else
      prefill_wmma<false><<<n / 16, 256>>>((byte *)w.p, nullptr, x.p, y.p, k);
    HIP(hipGetLastError());
    auto result = y.get();
    for (int m = 0; m < 16; ++m)
      for (int j = 0; j < n; ++j) {
        float sum = 0;
        for (int i = 0; i < k; ++i)
          sum += a[m * k + i] * expand(b[j * k + i]);
        require(result[m * n + j] == sum);
      }
  }
}

void check_bulk() {
  constexpr int m = Device::large, k = 384, n = 64;
  Buffer<BF> w(n * k);
  Buffer<byte> mx(n * k);
  Buffer<float> scales(n * k / 32), x(m * k), y(m * n), ref(m * n);
  std::mt19937 rng(97);
  std::vector<BF> weights(w.n);
  Vec a(x.n), s(scales.n);
  for (auto &v : weights)
    v = bf(float(int(rng() % 201) - 100) / 64);
  for (auto &v : s)
    v = std::ldexp(1.f, -int(rng() % 9));
  for (auto &v : a)
    v = float(int(rng() % 65536) - 32768) / 2048;
  w.put(weights.data());
  scales.put(s.data());
  x.put(a.data());
  pack8<<<n * k / 256, 256>>>(w.p, scales.p, mx.p);
  HIP(hipGetLastError());
  for (int mode = 0; mode < 3; ++mode) {
    if (mode == 0)
      bulk_projection<false>
          <<<dim3(n / 32, m / 8), 256>>>((byte *)w.p, nullptr, x.p, y.p, k);
    else if (mode == 1)
      bulk_projection<true>
          <<<dim3(n / 32, m / 8), 256>>>(mx.p, scales.p, x.p, y.p, k);
    else
      bulk_mx<<<dim3(n / 32, m / 32), 256>>>(mx.p, scales.p, x.p, y.p, k);
    HIP(hipGetLastError());
    for (int j = 0; j < m; j += mode == 2 ? 16 : 8) {
      if (mode == 0)
        matvec<false, 8><<<n / 8, 256>>>((byte *)w.p, nullptr, x.p + j * k,
                                         ref.p + j * n, k);
      else if (mode == 1)
        matvec<true, 8>
            <<<n / 8, 256>>>(mx.p, scales.p, x.p + j * k, ref.p + j * n, k);
      else
        prefill_wmma<true>
            <<<n / 16, 256>>>(mx.p, scales.p, x.p + j * k, ref.p + j * n, k);
      HIP(hipGetLastError());
    }
    require(
        !std::memcmp(y.get().data(), ref.get().data(), y.n * sizeof(float)));
  }
  auto cuts = ActivationCuts::make();
  Buffer<ActivationCuts> table(1);
  table.put(&cuts);
  Buffer<float> hidden(a.size());
  quantize_hidden<<<a.size() / 256, 256>>>(x.p, hidden.p, table.p);
  HIP(hipGetLastError());
  for (auto &v : a)
    v = activation(v);
  quantize(a);
  require(
      !std::memcmp(hidden.get().data(), a.data(), a.size() * sizeof(float)));
}

// The screen is only allowed to be an acceleration: stage 2 has to reproduce
// the full head bit for bit, and the reported index has to match the plain
// GEMV's, including the first-maximum tie rule.
constexpr int headRows = 2048, headCols = 512, headCap = 64;
template <int M>
void check_head_m(const std::vector<BF> &weights, const Vec &xs, HeadNorm norm) {
  Buffer<BF> w(weights.size());
  Buffer<byte> packed(weights.size());
  Buffer<BF> scale(size_t(headRows) * (headCols / 32));
  Buffer<HeadRow> rowInfo(headRows);
  Buffer<float> xb(xs.size()), full(size_t(M) * headRows);
  Buffer<float> scores(size_t(M) * headRows + size_t(M) * headCap);
  Buffer<int> lower(M), list(headCap), count(1), best(M);
  w.put(weights.data());
  xb.put(xs.data());
  head_quantize<<<headRows / 8, 256>>>(w.p, packed.p, scale.p, rowInfo.p,
                                       headCols);
  HIP(hipGetLastError());
  head_screen<M><<<headRows / 8, 256>>>(packed.p, scale.p, xb.p, scores.p,
                                        headCols);
  HIP(hipGetLastError());
  head_reset<M><<<1, 32>>>(lower.p);
  head_lower<M><<<64, 256>>>(scores.p, rowInfo.p, headRows, norm, lower.p);
  HIP(hipMemset(count.p, 0, sizeof(int)));
  head_select<M><<<64, 256>>>(scores.p, rowInfo.p, headRows, norm, lower.p,
                              list.p, count.p, headCap);
  float *exact = scores.p + size_t(M) * headRows;
  head_exact<M><<<headCap / 8, 256>>>(w.p, list.p, count.p, xb.p, exact,
                                      headCols, headCap);
  head_best<M><<<M, 256>>>(exact, list.p, count.p, best.p, headCap);
  HIP(hipGetLastError());
  // Eight rows per block, as project_device launches it for this shape.
  matvec<false, M><<<headRows / 8, 256>>>((const byte *)w.p, nullptr, xb.p,
                                          full.p, headCols);
  HIP(hipGetLastError());
  auto picked = list.get();
  auto chosen = best.get();
  auto reference = full.get();
  auto stage2 = scores.get();
  int selected = std::min(count.get()[0], headCap);
  require(selected > 0 && count.get()[0] <= headCap);
  for (int m = 0; m < M; m++) {
    auto first = reference.begin() + size_t(m) * headRows;
    require(chosen[m] == int(std::max_element(first, first + headRows) - first));
    for (int k = 0; k < selected; k++)
      require(std::bit_cast<unsigned>(
                  stage2[size_t(M) * headRows + size_t(m) * headCap + k]) ==
              std::bit_cast<unsigned>(
                  reference[size_t(m) * headRows + picked[k]]));
  }
}
// The primary launch writes to a full-vocabulary stride and the peer
// writes packed rows. Check the join, including both sides of each seam.
template <int M> void check_head_partition() {
  constexpr int rows = 512, tail = rows * 3 / 16, first = rows - tail;
  Buffer<int8_t> q(rows * D);
  Buffer<__half> s(q.n / 32);
  Buffer<float> x(M * D), full(M * rows), prefix(full.n), suffix(M * tail);
  std::mt19937 rng(17 + M);
  std::vector<int8_t> weight(q.n);
  std::vector<__half> scale(s.n);
  Vec input(x.n);
  for (auto &w : weight)
    w = int8_t(rng());
  for (auto &v : scale)
    v = __half(float(1 + rng() % 127) / 8192);
  for (auto &v : input)
    v = float(int(rng() % 2049) - 1024) / 1024;
  q.put(weight.data());
  s.put(scale.data());
  x.put(input.data());
  int8w32_gemv<M><<<rows, 32>>>(q.p, s.p, x.p, full.p, rows, D);
  HIP(hipGetLastError());
  int8w32_gemv<M><<<first, 32>>>(q.p, s.p, x.p, prefix.p, rows, D);
  HIP(hipGetLastError());
  int8w32_gemv<M><<<tail, 32>>>(q.p + first * D, s.p + first * (D / 32),
                                x.p, suffix.p, tail, D);
  HIP(hipGetLastError());
  auto a = full.get(), b = prefix.get(), c = suffix.get();
  for (int m = 0; m < M; ++m)
    std::copy_n(c.data() + m * tail, tail, b.data() + m * rows + first);
  require(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}

// The index writes only the local prefix of each vocabulary row. Check
// retained scores bit for bit, strict losers, ties across seed groups,
// negative winners and fallback to a complete table.
template <int M> void check_index() {
  constexpr int local = M == 4 ? 2048 : 1024, rows = local + 512;
  Buffer<int8_t> q(rows * D);
  Buffer<__half> s(q.n / 32);
  Buffer<uint32_t> hi(local * D / 8), fifth(local * D / 32);
  Buffer<float> x(M * D), full(M * rows), test(full.n), rad(local), rad5(local);
  Buffer<head_index::State> ws(1);
  std::vector<int8_t> w(q.n);
  std::vector<__half> scale(s.n, __half(0.015625f));
  Vec v(x.n);
  std::mt19937 rng(170);
  for (auto &c : w)
    c = int8_t(rng());
  for (int m = 0; m < M; m++) {
    for (int i = 0; i < D; i++) {
      int sign = (m == 0 ? i / 2 : i) & 1 ? 1 : -1;
      v[m * D + i] = sign * float((i % 7) + 1);
      // The seed cannot tell these three apart on the high bits.
      for (int r : {126, 127, 128})
        w[(m * 512 + r) * D + i] = int8_t(sign * 127);
    }
    w[(m * 512 + 126) * D] += 1;
  }
  auto index = [&](bool valid) {
    q.put(w.data());
    s.put(scale.data());
    HIP(hipMemset(ws.p, 0, sizeof(head_index::State)));
    head_index::pack<<<rows / 4, 128>>>(q.p, s.p, hi.p, rad.p, ws.p, local,
                                        fifth.p, rad5.p);
    HIP(hipGetLastError());
    require(bool(ws.get()[0].invalid) != valid);
  };
  auto check = [&](bool fallback) {
    x.put(v.data());
    HIP(hipMemset(test.p, 0xad, test.n * sizeof(float)));
    int8w32_gemv<M><<<rows, 32>>>(q.p, s.p, x.p, full.p, rows, D);
    HIP(hipGetLastError());
    head_index::launch<M>(q.p, s.p, hi.p, rad.p, x.p, test.p, local, rows, ws.p,
                          0);
    HIP(hipGetLastError());
    auto a = full.get(), b = test.get();
    for (int m = 0; m < M; m++) {
      size_t offset = m * rows;
      auto first = a.begin() + offset;
      auto best = std::max_element(first, first + local);
      int filtered = 0;
      for (int i = 0; i < local; i++) {
        auto j = offset + i;
        if (b[j] == -INFINITY) {
          require(!fallback && a[j] < *best);
          filtered++;
        } else
          require(!memcmp(a.data() + j, b.data() + j, sizeof(float)));
      }
      require(fallback || filtered > 0);
      for (int i = local; i < rows; i++)
        require(__builtin_bit_cast(unsigned, b[offset + i]) == 0xadadadadu);
    }
    if constexpr (M == 1) {
      // The helper supplies the tail in full. Compare every retained bit
      // and require a strict loss at every excluded ID, including ties.
      // Include low scores on both devices and a duplicate local ID.
      int32_t history[] = {63, 127, rows - 1, 0, 63, -1, rows};
      HIP(hipMemcpy(ws.p->history, history, sizeof(history), hipMemcpyHostToDevice));
      for (auto [k, count] : {std::pair{1, 0}, {2, 0}, {8, 0}, {40, 0},
                              {1, 7}, {2, 7}, {1, 1}}) {
        HIP(hipMemcpy(test.p + local, full.p + local, (rows - local) * sizeof(float),
                      hipMemcpyDeviceToDevice));
        head_index::launch<1>(q.p, s.p, hi.p, rad5.p, x.p, test.p, local, rows,
                              ws.p, 0, k, fifth.p, count);
        head_index::collect<<<rows / 256, 256>>>(test.p, rows, ws.p, count != 0);
        HIP(hipGetLastError());
        auto filtered = test.get();
        auto state = ws.get()[0];
        auto sorted = a;
        std::vector<bool> marked(rows);
        for (int i = 0; i < count; ++i)
          if (unsigned(history[i]) < rows) {
            marked[history[i]] = true;
            sorted[history[i]] = -INFINITY;
          }
        if (!fallback)
          std::sort(sorted.begin(), sorted.end(), std::greater<float>());
        const auto &list = state.list;
        if (fallback && v[0] != 0.f)
          require(list.count == 0);
        if (k > local / 128)
          require(list.count == 0); // not enough independent witnesses
        if (v[0] == 0.f && k <= local / 128)
          require(list.count == rows); // all tied, dense fallback
        const bool compact = list.count && list.count <= head_index::capacity;
        if (!fallback && !count && k == 1)
          require(compact);
        std::vector<int> seen(rows);
        if (compact) {
          require(int(list.count) >= k);
          for (unsigned i = 0; i < list.count; ++i) {
            const auto &entry = list.entries[i];
            require(entry.id >= 0 && entry.id < rows && !seen[entry.id]++);
            require(!std::memcmp(&entry.score, &a[entry.id], sizeof(float)));
          }
        }
        for (int i = 0; i < rows; ++i) {
          if (count)
            require(marked[i] == bool((state.marked[i / 32] >> (i % 32)) & 1u));
          if (i < local && filtered[i] == -INFINITY)
            require(!fallback && !marked[i] && a[i] < sorted[k - 1]);
          else
            require(!std::memcmp(&a[i], &filtered[i], sizeof(float)));
          if (compact && (marked[i] || a[i] >= sorted[k - 1]))
            require(seen[i]);
        }
      }
    }
  };
  index(true);
  auto planes = hi.get(), extra = fifth.get();
  for (int j = 0; j < local * D; j++) {
    int k = j % 16, i = j / 32 * 4 + k / 4;
    unsigned code = planes[i] >> (8 * (k % 4) + 4 * ((j % 32) / 16));
    require((code & 15u) == ((uint8_t(w[j]) ^ 128u) >> 4));
    require(((extra[j / 32] >> (j % 32)) & 1u) == ((uint8_t(w[j]) >> 3) & 1u));
  }
  check(false);
  scale.back() = __half(INFINITY);
  index(false);
  check(true);
  scale.back() = __half(.015625f);
  std::fill(w.begin(), w.end(), -127);
  std::fill_n(w.begin() + D, 2 * D, -1);
  index(true);
  std::fill(v.begin(), v.end(), .5f);
  check(false);
  std::fill(v.begin(), v.end(), 0.f);
  check(true);
  std::fill(v.begin(), v.end(), 1.e18f);
  check(true);
}

void check_rms_from() {
  std::mt19937 rng(197);
  Vec gain(D);
  for (auto &g : gain)
    g = float(int(rng() % 3073) - 1024) / 1024;
  Buffer<float> scale(D);
  scale.put(gain.data());
  for (int m : {1, 9, 256}) {
    Buffer<float> x(m * D), copy(x.n), dst(x.n);
    Vec input(x.n);
    for (auto &v : input)
      v = std::ldexp(float(int(rng() % 2049) - 1024), int(rng() % 41) - 30);
    if (m > 1) {
      std::fill_n(input.begin(), D, -0.f);
      std::fill_n(input.begin() + D, D, 0x1p-126f);
    }
    x.put(input.data());
    copy.put(input.data());
    rms_norm<<<m, 256>>>(copy.p, scale.p, D);
    HIP(hipGetLastError());
    rms_from<<<m, 256>>>(x.p, scale.p, dst.p);
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    auto ref = copy.get(), got = dst.get(), original = x.get();
    require(!std::memcmp(got.data(), ref.data(), x.n * sizeof(float)));
    require(!std::memcmp(input.data(), original.data(), x.n * sizeof(float)));
  }
}

void check_split_argmax() {
  constexpr int M = 4, n = 65536, first = n / 2, pitch = n - first + 3072;
  constexpr int count = M * 64;
  Buffer<float> scores(M * n), peer(M * pitch), val(3 * count);
  Buffer<int> idx(count), full(M), split(M);
  Vec x(scores.n, -INFINITY), y(peer.n, INFINITY);
  // Tied zeros on opposite GPUs, a tie within the tail, a peer infinity
  // invalidating a local winner in its partition, and an invalid row.
  x[511] = -0.f;
  x[first] = 0.f;
  x[n + 1] = -9.f;
  x[n + first + 42] = x[n + first + 16384] = -4.f;
  x[2 * n] = 8.f;
  x[2 * n + 256] = 5.f;
  x[2 * n + first] = INFINITY;
  x[3 * n + first] = NAN;
  for (int m = 0; m < M; ++m)
    std::copy_n(x.data() + m * n + first, n - first, y.data() + m * pitch);
  scores.put(x.data());
  peer.put(y.data());
  argmax_part<<<dim3(64, M), 256>>>(scores.p, n, n, val.p, idx.p);
  argmax_final<<<dim3(1, M), 64>>>(val.p, idx.p, 0, full.p);
  HIP(hipGetLastError());
  argmax_part<<<dim3(64, M), 256>>>(peer.p, n - first, pitch, val.p + count,
                                   reinterpret_cast<int *>(val.p + 2 * count));
  argmax_part<<<dim3(64, M), 256>>>(scores.p, first, n, val.p, idx.p);
  argmax_final<<<dim3(1, M), 64>>>(val.p, idx.p, first, split.p);
  HIP(hipGetLastError());
  HIP(hipDeviceSynchronize());
  auto expected = full.get();
  require(expected == std::vector<int>({511, first + 42, 256, -1}));
  require(split.get() == expected);
}

void check_head() {
  std::vector<BF> weights(size_t(headRows) * headCols);
  unsigned seed = 12345;
  auto next = [&] {
    seed = seed * 1664525u + 1013904223u;
    return float(int(seed >> 9) % 2001 - 1000) / 250.f;
  };
  for (auto &v : weights)
    v = bf(next());
  // Duplicate rows so ties exercise the first-maximum rule.
  for (int i = 0; i < 8; i++)
    std::copy_n(weights.begin() + size_t(i) * headCols, headCols,
                weights.begin() + size_t(headRows - 1 - i) * headCols);
  Vec xs(size_t(4) * headCols);
  for (int m = 0; m < 4; m++)
    for (int j = 0; j < headCols; j++)
      xs[size_t(m) * headCols + j] = next() * float(m + 1);
  HeadNorm norm{};
  for (int m = 0; m < 4; m++) {
    double sum = 0;
    float peak = 0;
    for (int j = 0; j < headCols; j++) {
      float v = xs[size_t(m) * headCols + j];
      sum += double(v) * v;
      peak = fmaxf(peak, fabsf(v));
    }
    norm.l2[m] = float(std::sqrt(sum));
    norm.inf[m] = peak;
  }
  check_head_m<1>(weights, xs, norm);
  check_head_m<4>(weights, xs, norm);
  std::cout << "head screen rows=" << headRows << " cols=" << headCols << "\n";
}
// A KV position whose group peak is zero has to be written as zeros. The cache
// is append-only, so skipping the write would leave the previous request's key
// in place and the next request would attend over it.
static void check_kv_store() {
  // rows is the grid width: the kernel takes one block per row, and the k/v
  // projections of all rows are contiguous, k first and v after.
  constexpr int rows = 2, query = 4096, pos = 3, n = pos + 4;
  const size_t qkv_n = size_t(rows) * (query + 512);
  Vec qkv(qkv_n, 0.f);
  Vec kv(size_t(n) * 512, 7.5f);
  Buffer<float> q(qkv_n), k(size_t(n) * 512);
  q.put(qkv.data());
  k.put(kv.data());
  kv_store<<<rows, 128>>>(q.p, k.p, rows, pos, query, false);
  HIP(hipGetLastError());
  auto out = k.get();
  int bad = 0;
  for (int r = 0; r < n; r++)
    for (int i = 0; i < 512; i++) {
      const float v = out[size_t(r) * 512 + size_t(i)];
      const bool written = r == pos || r == pos + 1;
      const bool ok = v == (written ? 0.f : 7.5f);
      if (!ok && bad < 3)
        std::cout << "  kv mismatch r=" << r << " i=" << i << " v=" << v
                  << std::endl;
      bad += ok ? 0 : 1;
    }
  require(bad == 0);
  // The FP8 path has to write too, and has to quantise a non-zero row. Both
  // values land exactly on the codebook at the scale the peak picks, so the
  // round trip is bit exact: 1 / 2^-8 = 256 and -0.5 / 2^-9 = -256.
  qkv.assign(qkv_n, 0.f);
  for (int r = 0; r < rows; r++) {
    for (int i = 0; i < 256; i++)
      qkv[size_t(rows) * query + size_t(r) * 256 + size_t(i)] = 1.f;
    for (int i = 0; i < 256; i++)
      qkv[size_t(rows) * (query + 256) + size_t(r) * 256 + size_t(i)] = -0.5f;
  }
  kv.assign(size_t(n) * 512, 7.5f);
  q.put(qkv.data());
  k.put(kv.data());
  kv_store<<<rows, 128>>>(q.p, k.p, rows, pos, query, true);
  HIP(hipGetLastError());
  out = k.get();
  for (int i = 0; i < 512; i++) {
    const float want = i < 256 ? 1.f : -0.5f;
    const float got = out[size_t(pos) * 512 + size_t(i)];
    const float same = out[size_t(pos + 1) * 512 + size_t(i)];
    if (got != want || got != same)
      std::cout << "  fp8 i=" << i << " want=" << want << " got=" << got
                << " next=" << same << std::endl;
    require(got == want);
    require(got == same);
  }
  std::cout << "kv zero peak writes zeros, fp8 roundtrip exact\n";
}

// Test every binary32 input against the original device function. Keep
// each dispatch bounded and generate all operands in registers. Each
// thread counts its matching batches so missing blocks also fail the test.
__global__ void compare_gdp_exp(unsigned *matches, unsigned start) {
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned mismatch = 0;
  for (unsigned i = 0; i < 64; ++i) {
    float x = __uint_as_float(start + tid + i * gridDim.x * blockDim.x);
    mismatch |=
        __float_as_uint(gdp_prefill_exp(x)) ^ __float_as_uint(host_expf(x));
  }
  matches[tid] += unsigned(mismatch == 0);
}

static void check_gdp_exp() {
  constexpr unsigned blocks = 2048, threads = 256, batch = blocks * threads;
  constexpr uint64_t bits = uint64_t(1) << 32, count = batch * 64;
  static_assert(bits % count == 0);
  Buffer<unsigned> matches(batch);
  HIP(hipMemset(matches.p, 0, matches.n * sizeof(unsigned)));
  for (uint64_t start = 0; start < bits; start += count) {
    compare_gdp_exp<<<blocks, threads>>>(matches.p, unsigned(start));
    HIP(hipGetLastError());
  }
  for (auto n : matches.get())
    require(n == bits / count);
}

// Plain decode shifts the history in place. Speculative rows advance
// separate history banks; compare all intermediate banks as well as tokens.
template <int M> static void check_decode_gdp() {
  constexpr int width = Conv4::width, bank = 3 * width;
  Buffer<float> proj(M * (width + R * H + H + H * V));
  Buffer<float> meta(4 * width + 2 * H + H * V);
  Buffer<float> history((M == 1 ? 1 : M + 1) * bank), expected(history.n);
  Buffer<Token> tokens(M), ref(M);
  std::mt19937 rng(72);
  auto init = [&](Buffer<float> &b) {
    Vec data(b.n);
    for (float &v : data)
      v = float(int(rng() % 2001) - 1000) * .001f;
    b.put(data.data());
  };
  init(proj);
  init(meta);
  init(history);
  expected.put(history.get().data());
  for (int m = 0; m < M; m++) {
    int src = m * bank, dst = M == 1 ? 0 : src + bank;
    gdp_prepare<false><<<1, 512>>>(proj.p, meta.p, expected.p + src,
                                   expected.p + dst, ref.p, m, M);
    HIP(hipGetLastError());
    gdp_prepare_decode<<<H, 256>>>(proj.p, meta.p, history.p + src,
                                   history.p + dst, tokens.p, m, M);
    HIP(hipGetLastError());
  }
  auto want = ref.get(), got = tokens.get();
  require(!std::memcmp(want.data(), got.data(), M * sizeof(Token)));
  auto a = expected.get(), b = history.get();
  require(!std::memcmp(a.data(), b.data(), history.n * sizeof(float)));
  if constexpr (M > 1) {
    // Row zero still contains the original history. Prefill must match
    // every scalar token, including the convolution and gate sigmoids.
    HIP(hipMemset(tokens.p, 0xff, tokens.n * sizeof(Token)));
    gdp_prepare<true><<<M, 512>>>(proj.p, meta.p, history.p, history.p,
                                 tokens.p, 0, M);
    HIP(hipGetLastError());
    got = tokens.get();
    require(!std::memcmp(want.data(), got.data(), M * sizeof(Token)));
  }
}

// Compare every speculative bank with the original separate kernels.
// The one-row case must also work when the live banks alias their sources.
template <int M> static void check_gdp_step() {
  constexpr int W = Conv4::width, S = H * V * K, banks = M == 1 ? 1 : 5;
  constexpr int live = banks - 1, conv = M == 1 ? 0 : 3;
  Buffer<float> x(M * D), proj(M * (W + H * R + H + H * V));
  Buffer<float> meta(4 * W + 2 * H + H * V);
  Buffer<float> history(banks * 3 * W), expected(history.n);
  Buffer<float> state(banks * S), reference(state.n);
  Buffer<float> output(M * H * V), want(output.n);
  Buffer<Token> tokens(M);
  Buffer<BF> weights((H * R + H) * D);
  Buffer<DenseJob> jobs(2);
  std::mt19937 rng(73);
  auto random = [&] { return float(int(rng() % 2001) - 1000) * .0003f; };
  auto init = [&](Buffer<float> &b) {
    Vec data(b.n);
    for (float &v : data)
      v = random();
    b.put(data.data());
  };
  init(x);
  init(proj);
  init(meta);
  init(state);
  init(history);
  expected.put(history.get().data());
  reference.put(state.get().data());
  std::vector<BF> w(weights.n);
  for (BF &v : w)
    v = bf(random());
  weights.put(w.data());
  auto wd = weights.p + H * R * D;
  DenseJob desc[] = {{weights.p, x.p, proj.p + M * W, H * R, D},
                     {wd, x.p, proj.p + M * (W + H * R), H, D}};
  jobs.put(desc);
  exl3_dense_batch<M><<<dim3((H * R + 3) / 4, 1, 2), 128>>>(jobs.p, 0);
  HIP(hipGetLastError());
  for (int m = 0; m < M; m++) {
    int c = (conv + m) % banks, n = (live + m) % banks;
    gdp_prepare<false><<<1, 512>>>(proj.p, meta.p, expected.p + c * 3 * W,
                                   expected.p + (c + 1) % banks * 3 * W,
                                   tokens.p, m, M);
    HIP(hipGetLastError());
    recurrent<<<H, 1024>>>(tokens.p + m, reference.p + n * S,
                           reference.p + (n + 1) % banks * S,
                           want.p + m * H * V);
    HIP(hipGetLastError());
  }
  // The fused pass must not rely on prior contents of these two slots.
  HIP(hipMemset(proj.p + M * W, 0xff, M * (H * R + H) * sizeof(float)));
  gdp_step<M, banks, 1><<<H, 1024>>>(proj.p, meta.p, history.p, state.p,
                                     output.p, conv, live, x.p, weights.p, wd);
  HIP(hipGetLastError());
  auto equal = [](Buffer<float> &a, Buffer<float> &b) {
    require(a.n == b.n);
    require(!std::memcmp(a.get().data(), b.get().data(), a.n * sizeof(float)));
  };
  equal(history, expected);
  equal(state, reference);
  equal(output, want);
}

template <int M, int Cols> static void check_dense() {
  constexpr int rows = M >= 32 ? 76 : 74;
  Buffer<float> x(M * Cols), want(M * rows), output(M * rows);
  Buffer<BF> weights(rows * Cols);
  Buffer<DenseJob> jobs(2);
  std::mt19937 rng(74);
  auto random = [&] { return float(int(rng() % 2001) - 1000) * .001f; };
  Vec input(x.n);
  for (float &v : input)
    v = random();
  x.put(input.data());
  std::vector<BF> w(weights.n);
  for (BF &v : w)
    v = bf(random());
  weights.put(w.data());
  DenseJob desc[] = {{weights.p, x.p, want.p, rows, Cols},
                     {weights.p, x.p, output.p, rows, Cols}};
  jobs.put(desc);
  if constexpr (M >= 32) {
    const dim3 grid((rows + 15) / 16, M / 8);
    exl3_dense_tile<4, 8><<<grid, 128>>>(jobs.p);
    HIP(hipGetLastError());
    exl3_dense_prefill<Cols><<<grid, 128>>>(jobs.p + 1);
  } else {
    exl3_dense_batch<M><<<(rows + 3) / 4, 128>>>(jobs.p, 0);
    HIP(hipGetLastError());
    exl3_dense_decode<M, Cols><<<(rows + 3) / 4, 128>>>(jobs.p + 1);
  }
  HIP(hipGetLastError());
  require(!std::memcmp(want.get().data(), output.get().data(),
                       want.n * sizeof(float)));
}

// Check the raw splits as well as the final result. An activation can
// hide differences in negative values and at saturation.
template <int M, int Rate> static void check_grouped_exl3() {
  constexpr int rows = Rate == 6 ? F : L, cols = Rate == 6 ? L : F;
  int splits = exl3_splits(rows);
  std::mt19937 rng(41);
  Buffer<uint32_t> tiles(size_t(rows) * cols * Rate / 64);
  std::vector<uint32_t> words(tiles.n);
  for (auto &w : words)
    w = rng();
  tiles.put(words.data());
  Buffer<__half> scales(rows);
  scales.put(std::vector<__half>(rows, __half(.5f)).data());
  Buffer<float> x(M * cols), raw(M * rows * splits), y(M * rows);
  Vec inputs(x.n);
  for (float &v : inputs)
    v = float(int(rng() % 2001) - 1000) * .001f;
  x.put(inputs.data());

  dim3 grid(rows / 128, splits), outputs(rows / 128, M);
  exl3_matvec<M, Rate><<<grid, 128>>>(tiles.p, rows, cols, x.p, raw.p, splits);
  exl3_output<<<outputs, 32>>>(raw.p, scales.p, y.p, rows, splits);
  if constexpr (Rate == 6)
    exl3_activate<<<y.n / 256, 256>>>(y.p, int(y.n));
  HIP(hipGetLastError());
  auto partial = raw.get(), expected = y.get();
  HIP(hipMemset(raw.p, 0xff, raw.n * sizeof(float)));
  HIP(hipMemset(y.p, 0xff, y.n * sizeof(float)));
  Exl3Job j{};
  j.trellis = tiles.p;
  j.xh = x.p;
  j.svh = scales.p;
  j.rows = rows;
  j.cols = cols;
  j.nblocks = rows / 128;
  j.splits = splits;
  j.per = (cols / 16 + splits - 1) / splits;
  j.raw = raw.p;
  j.y = y.p;
  Buffer<Exl3Job> jobs(1);
  jobs.put(&j);
  if constexpr (M == 1) {
    // Check every load, including trailing lanes whose fetched word
    // might never contribute to a decoded state.
    for (int start : {0, 2 * Rate})
      for (int lane = 0; lane < 16; lane++) {
        int word = exl3_wave_word<Rate>(lane, start);
        require(word >= 0 && word < 4 * Rate);
      }
    hcp_single<Rate, Rate == 6><<<grid, 128>>>(jobs.p);
  } else {
    exl3_matvec_batch<M, Rate><<<grid, 128>>>(jobs.p);
  }
  HIP(hipGetLastError());
  exl3_output_batch<M, Rate == 6><<<outputs, 32>>>(jobs.p);
  HIP(hipGetLastError());
  require(!std::memcmp(partial.data(), raw.get().data(), raw.n * sizeof(float)));
  require(!std::memcmp(expected.data(), y.get().data(), y.n * sizeof(float)));
  if constexpr (M >= 8) {
    // Isolate rows on both sides of a scheduling boundary. The one-row
    // reference always extracts each trellis window independently.
    Buffer<float> one(size_t(splits) * rows);
    for (int m : {0, 3, 4, M - 1}) {
      HIP(hipMemset(one.p, 0xff, one.n * sizeof(float)));
      exl3_matvec<1, Rate><<<grid, 128>>>(tiles.p, rows, cols, x.p + m * cols,
                                          one.p, splits);
      HIP(hipGetLastError());
      auto ref = one.get();
      for (int s = 0; s < splits; s++)
        require(!std::memcmp(ref.data() + s * rows,
                             partial.data() + (s * M + m) * rows,
                             rows * sizeof(float)));
    }
  }
  if constexpr (M == 32) {
    // The grouped down projection omits empty splits. Compare each
    // live split before the output transform can hide a discrepancy.
    int count = Rate == 6 ? splits : grouped_live;
    HIP(hipMemset(raw.p, 0xff, raw.n * sizeof(float)));
    grouped_tile<Rate><<<dim3(rows / 128, count), 64>>>(jobs.p);
    HIP(hipGetLastError());
    require(!std::memcmp(partial.data(), raw.get().data(),
                         size_t(count) * M * rows * sizeof(float)));
  }
}

// A compact expert run can share the workspace of both passes. Check
// both the compact peer transfer and local scatter, including padding.
template <int M, bool Exchange = false> static void check_grouped_pair() {
  constexpr int a = exl3_splits(F), b = exl3_splits(L);
  constexpr size_t words = F * L / 64;
  Buffer<uint32_t> tiles(words * 13);
  Buffer<__half> scales(2 * (F + L));
  Buffer<float> src(M * L), x(M * L), h(M * F), down(M * F), raw(M * a * F),
      result(M * L), scattered(M * L);
  Buffer<int> idx(M), pos(M);
  int index[M], slots[M];
  for (int i = 0; i < M; ++i) {
    index[i] = (i * i + 3) % M;
    slots[i] = i == M - 1 ? -1 : (i * 3 + 7) % M;
  }
  idx.put(index);
  pos.put(slots);
  std::mt19937 rng(724);
  std::vector<uint32_t> codes(tiles.n);
  for (auto &val : codes)
    val = rng();
  tiles.put(codes.data());
  Vec v(src.n);
  for (auto &val : v)
    val = float(int(rng() % 2001) - 1000) * .001f;
  src.put(v.data());
  std::vector<__half> sc(scales.n);
  for (auto &val : sc)
    val = __half(float(rng() % 129) * .001f);
  scales.put(sc.data());
  Buffer<Exl3Job> jobs(2);
  Exl3Job pair[2] = {{tiles.p, scales.p, scales.p + L, x.p, result.p, nullptr,
                      raw.p, h.p, F, L, F / 128, a, (L / 16 + a - 1) / a},
                     {tiles.p + 6 * words, scales.p + L + F,
                      scales.p + L + 2 * F, h.p, down.p, nullptr, raw.p,
                      result.p, L, F, L / 128, b, (F / 16 + b - 1) / b}};
  jobs.put(pair);
  gather_rows<<<M, 256>>>(x.p, src.p, idx.p, L);
  exl3_batch_launch_plain<M, 6, true>(jobs.p, 1, F / 128, a, L / 128, nullptr);
  exl3_batch_launch_plain<M, 7>(jobs.p + 1, 1, L / 128, b, F / 128, nullptr);
  HIP(hipGetLastError());
  auto expected = result.get(), bridge = down.get();
  HIP(hipMemset(scattered.p, 0xad, scattered.n * sizeof(float)));
  scatter_rows<<<M, 256>>>(scattered.p, result.p, pos.p, L);
  HIP(hipGetLastError());
  auto sparse = scattered.get();
  // Reuse the gather storage for the output and the activated hidden
  // buffer for the down input, like the shared-scratch prefill.
  pair[0].xh = x.p;
  pair[1].xh = h.p;
  pair[1].y = x.p;
  if constexpr (Exchange)
    pair[0].raw = pair[1].raw = nullptr;
  jobs.put(pair);
  for (bool local : {false, true}) {
    HIP(hipMemset(scattered.p, 0xad, scattered.n * sizeof(float)));
    HIP(hipMemset(h.p, 0xff, h.n * sizeof(float)));
    HIP(hipMemset(x.p, 0xff, x.n * sizeof(float)));
    if constexpr (Exchange)
      grouped_split_pair<M>(jobs.p, jobs.p + 1, 1, src.p, idx.p, h.p,
                            scattered.p, local ? pos.p : nullptr, nullptr);
    else
      grouped_pair<M>(jobs.p, jobs.p + 1, 1, src.p, idx.p, h.p, scattered.p,
                      local ? pos.p : nullptr, nullptr);
    HIP(hipGetLastError());
    require(!std::memcmp(bridge.data(), h.get().data(), h.n * sizeof(float)));
    auto actual = local ? scattered.get() : x.get();
    require(!std::memcmp((local ? sparse : expected).data(), actual.data(),
                         x.n * sizeof(float)));
  }
}

// Two matrices with different row counts and split lengths share a grid.
// The short input also leaves trailing splits empty. Poison the partials
// before the tiled pass so a missing store cannot match the reference.
static void check_projection_pair() {
  constexpr int M = 64, cols = 128, rate = 12;
  constexpr int rows[] = {256, D};
  constexpr int n = 4;
  Buffer<uint32_t> tiles(size_t(D + 256) * cols * rate / 64);
  Buffer<float> x(n * M * cols);
  std::mt19937 rng(43);
  std::vector<uint32_t> words(tiles.n);
  for (auto &w : words)
    w = rng();
  tiles.put(words.data());
  Vec inputs(x.n);
  for (float &v : inputs)
    v = float(int(rng() % 2001) - 1000) * .001f;
  x.put(inputs.data());
  std::array<Exl3Job, n> js{};
  size_t size = 0;
  for (int i = 0; i < n; ++i) {
    auto &j = js[i];
    j.rows = rows[i / 2];
    j.cols = cols;
    j.nblocks = j.rows / 128;
    j.splits = exl3_splits(j.rows);
    j.per = (cols / 16 + j.splits - 1) / j.splits;
    j.trellis = tiles.p + (i / 2) * rows[0] * cols * rate / 64;
    j.xh = x.p + i * M * cols;
    size += size_t(j.splits) * j.rows * M;
  }
  Buffer<float> raw(size);
  size_t offset = 0;
  for (auto &j : js) {
    j.raw = raw.p + offset;
    offset += size_t(j.splits) * j.rows * M;
  }
  Buffer<Exl3Job> jobs(n);
  jobs.put(js.data());
  int max_splits = exl3_splits(rows[0]);
  exl3_matvec_batch<M, rate><<<dim3(D / 128, max_splits, n), 128>>>(jobs.p);
  HIP(hipGetLastError());
  auto expected = raw.get();
  HIP(hipMemset(raw.p, 0xff, raw.n * sizeof(float)));
  exl3_projection_pair<<<dim3(D / 128, max_splits, n / 2),
                         projection_threads>>>(jobs.p);
  HIP(hipGetLastError());
  auto actual = raw.get();
  require(!std::memcmp(expected.data(), actual.data(), raw.n * sizeof(float)));
}

// The last prompt block has no successor for its last hidden row.
// Check the duplicated projection input and both cache layouts, including
// the sentinel before the block and all slots after the real pairs.
static void check_draft_block() {
  constexpr int block = 128, base = 3, capacity = base + block + 1;
  Buffer<float> src(block * 2 * D), joined(src.n), kv(block * 512);
  Buffer<DraftRow> rows(capacity);
  Buffer<float> cache(capacity * 512);
  Vec input(src.n), projected(kv.n);
  std::iota(input.begin(), input.end(), 1.f);
  std::iota(projected.begin(), projected.end(), -10000.f);
  src.put(input.data());
  kv.put(projected.data());
  for (int pairs : {block - 1, block}) {
    HIP(hipMemset(rows.p, 0x5a, rows.n * sizeof(DraftRow)));
    HIP(hipMemset(cache.p, 0x5a, cache.n * sizeof(float)));
    draft_join<<<block, 256>>>(src.p, pairs, joined.p);
    HIP(hipGetLastError());
    store_draft_kv<<<pairs, 256>>>(rows.p, base, kv.p, 0, block * 256);
    HIP(hipGetLastError());
    kv_store<<<pairs, 128>>>(kv.p, cache.p, block, base, 0, false);
    HIP(hipGetLastError());
    auto actual = joined.get();
    for (int i = 0; i < block; ++i)
      for (int part = 0; part < 2; ++part) {
        int from = part * pairs + std::min(i, pairs - 1);
        require(!std::memcmp(actual.data() + (2 * i + part) * D,
                             input.data() + from * D, D * sizeof(float)));
      }
    auto a = rows.get();
    auto b = cache.get();
    for (int i = 0; i < capacity; ++i)
      for (int j = 0; j < 512; ++j) {
        int m = i - base;
        float expected = m < 0 || m >= pairs
                             ? std::bit_cast<float>(0x5a5a5a5au)
                             : projected[(j / 256 * block + m) * 256 + j % 256];
        require(a[i].kv[j] == expected && b[i * 512 + j] == expected);
      }
  }
}

// A padded row duplicates a valid input. The scatter must skip it and
// leave slots owned by the other device completely untouched.
static void check_padded_scatter() {
  constexpr int n = 8;
  int src[n] = {0, 1, 2, 0, 3, 4, 5, 3};
  int dst[n] = {4, 1, 5, -1, 0, 7, 6, -1};
  Buffer<int> rows(n), slots(n);
  Buffer<float> x(n * L), gathered(n * L), out(n * L);
  Vec values(x.n), reference(x.n, -1.f);
  std::iota(values.begin(), values.end(), 0.f);
  rows.put(src);
  slots.put(dst);
  x.put(values.data());
  out.put(reference.data());
  for (int i = 0; i < n; ++i)
    if (dst[i] >= 0)
      std::copy_n(values.data() + src[i] * L, L, reference.data() + dst[i] * L);
  gather_rows<<<n, 256>>>(gathered.p, x.p, rows.p, L);
  HIP(hipGetLastError());
  scatter_rows<<<n, 256>>>(out.p, gathered.p, slots.p, L);
  HIP(hipGetLastError());
  auto got = out.get();
  require(!std::memcmp(got.data(), reference.data(), x.n * sizeof(float)));
}

static void check_prefill_choices() {
  constexpr int rows = 7;
  Buffer<float> logits(rows * (E + L)), bias(E);
  Buffer<Choice> choices(rows * A);
  Vec x(logits.n), b(E);
  std::mt19937 gen(42);
  for (int i = 0; i < E; i++) {
    x[i] = float(int(gen() % 10001) - 5000) * .001f;
    x[E + i] = float(i % 5);
    x[2 * E + i] = -1000.f;
  }
  x[3 * E] = INFINITY;
  x[4 * E] = NAN;
  x.back() = -INFINITY;
  logits.put(x.data());
  bias.put(b.data());
  prefill_choices<<<rows, E>>>(logits.p, bias.p, choices.p, rows);
  HIP(hipGetLastError());
  auto got = choices.get();
  for (int m : {0, 1, 5}) {
    auto ref = route(Input(x).subspan(m * E, E), b);
    for (int i = 0; i < A; i++) {
      auto c = got[m * A + i];
      require(c.id == ref[i].id);
      require(std::bit_cast<unsigned>(c.weight) ==
              std::bit_cast<unsigned>(ref[i].weight));
    }
  }
  for (int m : {2, 3, 4, 6})
    for (int i = m * A; i < (m + 1) * A; i++)
      require(got[i].id == -1 && got[i].weight == 0);

  // The last live latent follows every projected gate row, including
  // padding. A stride derived from gridDim would miss this bad element.
  constexpr int live = rows - 1;
  x[rows * E + live * L - 1] = NAN;
  logits.put(x.data());
  HIP(hipMemset(choices.p, 0x5a, choices.n * sizeof(Choice)));
  prefill_choices<<<live, E>>>(logits.p, bias.p, choices.p, rows);
  HIP(hipGetLastError());
  auto partial = choices.get();
  for (int i = 0; i < (live - 1) * A; ++i)
    require(partial[i].id == got[i].id && partial[i].weight == got[i].weight);
  for (int i = (live - 1) * A; i < live * A; ++i)
    require(partial[i].id == -1 && partial[i].weight == 0);
  for (int i = live * A; i < rows * A; ++i)
    require(partial[i].id == 0x5a5a5a5a);
}

// A row whose router input is not finite, and a plan the second card receives
// with a stale epoch, must both raise that row's fault and leave no weight
// behind. The host fails the request on these bits instead of emitting a token.
static void check_hcp_faults() {
  constexpr int E = 64, A = 2, rows = 4;
  Vec proj((E + L) * rows), bias(E);
  for (int i = 0; i < rows * L; i++)
    proj[rows * E + i] = float(i - 137) / 16;
  for (int i = 0; i < E; i++)
    bias[size_t(i)] = float(i) / 1000.f;
  proj[size_t(E) + 3] = std::numeric_limits<float>::quiet_NaN();
  proj[size_t(2 * E) + 5] = std::numeric_limits<float>::infinity();
  std::vector<uint8_t> hot(static_cast<size_t>(E), 1);
  std::vector<int> ids(static_cast<size_t>(rows) * A);
  std::vector<float> weight(static_cast<size_t>(rows) * A, -1.f);
  std::vector<int8_t> dev(static_cast<size_t>(rows) * A, 9);
  std::vector<unsigned> fault(static_cast<size_t>(rows), 0);
  std::vector<Exl3Job> jobs(static_cast<size_t>(2) * rows * A);
  std::vector<HcpExpert> tab(static_cast<size_t>(E) * 2);
  Buffer<float> p(proj.size()), b(bias.size());
  Buffer<uint8_t> h(hot.size());
  Buffer<int> i(ids.size());
  Buffer<float> w(weight.size());
  Buffer<int8_t> d(dev.size());
  Buffer<unsigned> f(fault.size());
  Buffer<Exl3Job> j(jobs.size());
  Buffer<HcpExpert> t(tab.size());
  p.put(proj.data());
  b.put(bias.data());
  h.put(hot.data());
  w.put(weight.data());
  d.put(dev.data());
  f.put(fault.data());
  t.put(tab.data());
  HcpGroup g{t.p, b.p, h.p};
  // A reference parameter is passed as an address, not copied, so the group
  // has to live on the device.
  Buffer<HcpGroup> gd(1);
  gd.put(&g);
  HcpPlan plan{};
  plan.tab = t.p;
  plan.dev = d.p;
  plan.jobs = j.p;
  plan.per_row = A;
  plan.m = 1;
  plan.dsel = -1;  // nothing is owned, so no descriptor is read
  plan.epoch = 7;
  plan.layer = 11;
  float *latents = nullptr;
  HIP(hipHostMalloc(&latents, rows * L * sizeof(float), hipHostMallocMapped));
  void *mapped = nullptr;
  HIP(hipHostGetDevicePointer(&mapped, latents, 0));
  hcp_route<E, A><<<rows, E>>>(*gd.p, p.p, plan, i.p, w.p, d.p, 0, rows, A,
                               nullptr, 0, plan.epoch, plan.layer, f.p, nullptr,
                               0, nullptr, static_cast<float *>(mapped));
  HIP(hipGetLastError());
  HIP(hipStreamSynchronize(0));
  require(!std::memcmp(latents, proj.data() + rows * E, rows * L * sizeof(float)));
  HIP(hipHostFree(latents));
  const auto got = f.get();
  const auto wt = w.get();
  require(got[0] == 0 && got[3] == 0);
  // The NaN row also fails the weight-sum check, so the bit to require is the
  // one that says the input was rejected, not the exact word.
  require((got[1] & unsigned(hcp::fault_non_finite)) != 0);
  require((got[2] & unsigned(hcp::fault_non_finite)) != 0);

  for (int m = 0; m < rows; m++)
    for (int a = 0; a < A; a++) {
      const float v = wt[size_t(m) * A + a];
      require((m == 1 || m == 2) ? v == 0.f : v > 0.f);
    }
  // A mailbox record the consumer accepts, then the same record one epoch
  // later: the second card must run nothing and fault every row, because a
  // record from the previous layer is not this layer's plan.
  HcpMailbox rec{};
  rec.epoch = plan.epoch;
  rec.tag = hcp::tag_magic ^ plan.epoch;
  rec.layer = plan.layer;
  rec.rows = rows;
  rec.per_row = hcp::max_top;
  for (int i = 0; i < rows * hcp::max_top; i++) {
    rec.ids[i] = i % E;
    rec.mask[i] = int8_t(i & 1);
  }
  rec.valid = 1;
  require(hcp::mailbox_ok(rec, plan.epoch, plan.layer, rows, hcp::max_top, E));
  std::vector<unsigned> again(static_cast<size_t>(rows), 0);
  f.put(again.data());
  std::vector<Exl3Job> jobs2(static_cast<size_t>(2) * rows * hcp::max_top);
  Buffer<Exl3Job> j2(jobs2.size());
  HcpPlan same = plan;
  same.jobs = j2.p;
  same.per_row = hcp::max_top;
  Buffer<HcpMailbox> mbd(1);
  mbd.put(&rec);
  hcp_plan_from<hcp::max_top><<<1, 64>>>(*mbd.p, same, rows, -1, f.p, E,
                                          nullptr);
  HIP(hipGetLastError());
  for (unsigned v : f.get())
    require(v == 0);
  f.put(again.data());
  HcpPlan stale = same;
  stale.epoch = plan.epoch + 1;
  hcp_plan_from<hcp::max_top><<<1, 64>>>(*mbd.p, stale, rows, -1, f.p, E,
                                          nullptr);
  HIP(hipGetLastError());
  for (unsigned v : f.get())
    require(v == unsigned(hcp::fault_peer_plan));
  // In the shared exchange each row has just one secondary writer.
  // A later good plan must not clear the previous command's fault.
  unsigned *sticky = nullptr;
  HIP(hipHostMalloc(&sticky, rows * sizeof(unsigned), hipHostMallocMapped));
  HIP(hipHostGetDevicePointer(&mapped, sticky, 0));
  std::fill_n(sticky, rows, 0u);
  unsigned expected = 0;
  for (auto &p : {same, stale, same}) {
    if (p.epoch != same.epoch)
      expected = unsigned(hcp::fault_peer_plan);
    hcp_plan_from<hcp::max_top, true><<<1, 64>>>(
        *mbd.p, p, rows, -1, static_cast<unsigned *>(mapped), E, nullptr);
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(0));
    for (int r = 0; r < rows; r++)
      require(sticky[r] == expected);
  }
  HIP(hipHostFree(sticky));
  std::cout << "hcp row faults isolate a bad row, stale mailbox rejected\n";
}

// The HCP router's sigmoid is the host reference's sigmoid, evaluated on the
// device. The dispatched plan publishes this weight, so the two have to agree
// bit for bit or a top-A order can differ near a tie.
__global__ void hcp_sigmoid_probe(const float *x, float *y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = nano::hcp_sigmoid(x[i]);
}

// Compare the two-descriptor path with the three separate launches and
// the ordinary down output. Keep an unowned slot between two active jobs.
static void check_hcp_transform() {
  constexpr int n = 3;
  Buffer<float> raw(n * F * exl3_splits(F)), pre(n * F), xh(n * F), y(n * L);
  Buffer<__half> sv(n * F), su(n * F);
  Buffer<Exl3Job> desc(2 * n);
  std::mt19937 gen(94);
  auto rnd = [&] { return float(int(gen() % 2023) - 1011) / 1024.f; };
  Vec v(raw.n);
  std::generate(v.begin(), v.end(), rnd);
  raw.put(v.data());
  std::vector<__half> scales(n * F);
  for (auto *p : {&sv, &su}) {
    for (auto &a : scales)
      a = __half(rnd());
    p->put(scales.data());
  }
  std::array<Exl3Job, 2 * n> js{};
  static_assert(F * exl3_splits(F) >= L * exl3_splits(L));
  for (int i : {0, 2}) {
    auto &u = js[i], &d = js[i + n];
    u.rows = d.cols = F;
    d.rows = u.cols = L;
    u.splits = exl3_splits(F);
    d.splits = exl3_splits(L);
    u.svh = sv.p + i * F;
    d.svh = sv.p + i * L;
    d.suh = su.p + i * F;
    u.raw = raw.p + i * u.splits * F;
    d.raw = raw.p + i * d.splits * L;
    u.y = pre.p + i * F;
    d.x = u.y;
    d.xh = xh.p + i * F;
    d.y = y.p + i * L;
  }
  desc.put(js.data());
  auto clear = [&] {
    HIP(hipMemset(pre.p, 0, pre.n * sizeof(float)));
    HIP(hipMemset(xh.p, 0, xh.n * sizeof(float)));
    HIP(hipMemset(y.p, 0, y.n * sizeof(float)));
  };
  clear();
  dim3 up(F / 128, 1, n), down(L / 128, 1, n);
  exl3_output_batch<1><<<up, 32>>>(desc.p);
  HIP(hipGetLastError());
  exl3_activate<<<n * F / 256, 256>>>(pre.p, n * F);
  HIP(hipGetLastError());
  exl3_input_batch<1><<<up, 32>>>(desc.p + n);
  HIP(hipGetLastError());
  exl3_output_batch<1><<<down, 32>>>(desc.p + n);
  HIP(hipGetLastError());
  const auto want_x = xh.get(), want_y = y.get();
  clear();
  hcp_transform<true><<<up, 32>>>(desc.p);
  HIP(hipGetLastError());
  hcp_transform<false><<<down, 32>>>(desc.p + n);
  HIP(hipGetLastError());
  require(!std::memcmp(want_x.data(), xh.get().data(), xh.n * sizeof(float)));
  require(!std::memcmp(want_y.data(), y.get().data(), y.n * sizeof(float)));
}

// The single-row producer also publishes the mailbox. Verify ties across
// waves, both placements, and the original adjacent-pair FP64 norm tree.
static void check_hcp_row() {
  Buffer<float> p(E + L), b(E), w(A), local(A * L), peer(A * L), gain(L), y(L);
  Buffer<unsigned char> h(E);
  Buffer<int> id(A);
  Buffer<int8_t> mask(A);
  Buffer<unsigned> fault(1);
  Buffer<HcpRecord> ring(1);
  Buffer<HcpMailbox> mail(1);
  Buffer<Exl3Job> jobs(2 * A);
  Buffer<HcpGroup> group(1);
  HcpGroup g{nullptr, b.p, h.p};
  group.put(&g);
  HcpPlan plan{};
  plan.jobs = jobs.p;
  plan.dsel = -1;
  plan.m = 1;
  plan.per_row = A;
  std::mt19937 gen(19);
  auto rnd = [&] { return float(int(gen() % 1997) - 998) / 1024.f; };
  Vec x(E + L), bias(E), v0(A * L), v1(A * L), scale(L);
  for (Vec *v : {&v0, &v1, &scale})
    std::generate(v->begin(), v->end(), rnd);
  local.put(v0.data());
  peer.put(v1.data());
  gain.put(scale.data());
  std::vector<unsigned char> hot(E);
  for (int i = 0; i < E; i++)
    hot[i] = i % 2;
  h.put(hot.data());
  HIP(hipMemset(ring.p, 0, sizeof(HcpRecord)));
  HIP(hipMemset(fault.p, 0, sizeof(unsigned)));
  for (unsigned epoch = 1; epoch <= 4; epoch++) {
    // Reuse the last inputs with a cap on primary slots.
    const int local_limit = epoch == 4 ? 3 : A;
    if (epoch != 4) {
      for (int i = 0; i < E; i++) {
        x[i] = epoch == 1 ? 0.f : epoch == 2 ? float(i % 15) : rnd();
        bias[i] = epoch == 3 ? rnd() : 0.f;
      }
    }
    p.put(x.data());
    b.put(bias.data());
    HIP(hipMemset(mail.p, 0, sizeof(HcpMailbox)));
    hcp_route<E, A><<<1, E>>>(*group.p, p.p, plan, id.p, w.p, mask.p, 0, 1, A,
                              ring.p, 1, epoch, 9, fault.p, mail.p, 0, nullptr,
                              nullptr, local_limit);
    HIP(hipGetLastError());
    const auto route0 = route(Input(x).first(E), bias);
    const auto m = mail.get()[0];
    const auto r = ring.get()[0];
    require(r.published && r.epoch == epoch && !r.fault && !fault.get()[0]);
    require(hcp::mailbox_ok(m, epoch, 9, 1, A, E));
    auto ids = id.get();
    auto dev = mask.get();
    auto weights = w.get();
    int kept = 0;
    for (int j = 0; j < A; j++) {
      require(ids[j] == route0[j].id && ids[j] == m.ids[j]);
      bool remote = !hot[ids[j]] || ++kept > local_limit;
      require(dev[j] == remote && dev[j] == m.mask[j]);
      require(std::bit_cast<unsigned>(weights[j]) ==
              std::bit_cast<unsigned>(route0[j].weight));
    }
    hcp_combine<<<1, 256>>>(local.p, peer.p, mask.p, w.p, gain.p, y.p);
    HIP(hipGetLastError());
    Vec want(L);
    double mass[256]{};
    for (int i = 0; i < L; i++) {
      for (int j = 0; j < A; j++)
        want[i] += (dev[j] ? v1 : v0)[j * L + i] * weights[j];
      mass[i % 256] += double(want[i] * want[i]);
    }
    for (int step = 1; step < 256; step *= 2)
      for (int i = 0; i < 256; i += 2 * step)
        mass[i] += mass[i + step];
    const float inv = float(1.0 / std::sqrt(mass[0] / L + 1e-5f));
    for (int i = 0; i < L; i++)
      want[i] = want[i] * inv * scale[i];
    require(!std::memcmp(want.data(), y.get().data(), L * sizeof(float)));
  }
}

// Exercise different block and split counts in the same grid. Poison
// both buffers between launches to catch incomplete writes or late resets.
template <int M> static void check_compact_exl3() {
  constexpr int n = 3, cols = 512, rate = 12;
  constexpr int sizes[n] = {cols, 256, 9216};
  constexpr int rows = cols + 256 + 9216;
  std::mt19937 rng(73);
  auto rnd = [&] { return float(int(rng() % 1997) - 998) / 1024.f; };
  Buffer<uint32_t> tiles(size_t(rows) * cols * rate / 64);
  Buffer<__half> su(n * cols), sv(rows);
  Buffer<float> x(n * M * cols), xh(x.n), y(M * rows);
  Buffer<unsigned> tickets(256 * n);
  Buffer<Exl3Job> jobs(n);
  std::vector<uint32_t> t(tiles.n);
  for (auto &w : t)
    w = rng();
  tiles.put(t.data());
  Vec v(x.n);
  std::generate(v.begin(), v.end(), rnd);
  x.put(v.data());
  std::vector<__half> scales(sv.n);
  for (auto &a : scales)
    a = __half(rnd());
  su.put(scales.data());
  sv.put(scales.data());
  std::array<Exl3Job, n> js{};
  size_t raw_size = 0;
  int offset = 0;
  for (int i = 0; i < n; i++) {
    auto &j = js[i];
    j.rows = sizes[i];
    j.cols = cols;
    j.nblocks = j.rows / 128;
    j.splits = exl3_splits(j.rows);
    j.per = (cols / 16 + j.splits - 1) / j.splits;
    j.trellis = tiles.p + size_t(offset) * cols * rate / 64;
    j.suh = su.p + i * cols;
    j.svh = sv.p + offset;
    j.x = x.p + i * cols * M;
    j.xh = xh.p + i * cols * M;
    j.y = y.p + offset * M;
    raw_size += size_t(M) * j.splits * j.rows;
    offset += j.rows;
  }
  Buffer<float> raw(raw_size);
  size_t base = 0;
  for (auto &j : js) {
    j.raw = raw.p + base;
    base += size_t(M) * j.splits * j.rows;
  }
  jobs.put(js.data());
  HIP(hipMemset(tickets.p, 0, tickets.n * sizeof(unsigned)));
  exl3_batch_launch_plain<M, rate>(jobs.p, n, 9216 / 128, exl3_splits(256),
                                   cols / 128, nullptr);
  HIP(hipGetLastError());
  auto want_raw = raw.get(), want_y = y.get();
  for (int run = 0; run < 2; run++) {
    HIP(hipMemset(raw.p, 0xff, raw.n * sizeof(float)));
    HIP(hipMemset(y.p, 0xff, y.n * sizeof(float)));
    exl3_compact_launch<M>(jobs.p, tickets.p, n, cols / 128, nullptr);
    HIP(hipGetLastError());
    require(!std::memcmp(want_raw.data(), raw.get().data(), raw.n * sizeof(float)));
    require(!std::memcmp(want_y.data(), y.get().data(), y.n * sizeof(float)));
    for (unsigned nleft : tickets.get())
      require(nleft == 0);
  }
  // Reuse both scratch buffers for a linked pair, as in shared FFN.
  // The prepared down input must survive in up.y while xh is in use.
  auto &up = js[0], &down = js[1];
  require(up.rows == down.cols);
  down.x = up.y;
  down.xh = up.xh;
  down.raw = up.raw;
  jobs.put(js.data());
  exl3_batch_launch_plain<M, rate>(jobs.p, 1, up.nblocks, up.splits,
                                   cols / 128, nullptr);
  HIP(hipGetLastError());
  exl3_activate<<<M * cols / 256, 256>>>(up.y, M * cols);
  HIP(hipGetLastError());
  exl3_batch_launch_plain<M, rate>(jobs.p + 1, 1, down.nblocks, down.splits,
                                   cols / 128, nullptr);
  HIP(hipGetLastError());
  auto prepared = xh.get(), result = y.get();
  HIP(hipMemset(xh.p, 0xff, xh.n * sizeof(float)));
  HIP(hipMemset(y.p, 0xff, y.n * sizeof(float)));
  exl3_compact_launch<M>(jobs.p, tickets.p, 1, cols / 128, nullptr,
                         {Exl3Step::Up, down.suh}, M == 1);
  HIP(hipGetLastError());
  exl3_compact_launch<M>(jobs.p + 1, tickets.p, 1, cols / 128, nullptr,
                         {Exl3Step::Down});
  HIP(hipGetLastError());
  const auto got = y.get();
  const size_t out_base = size_t(M) * cols;
  require(!std::memcmp(got.data(), prepared.data(), out_base * sizeof(float)));
  require(!std::memcmp(got.data() + out_base, result.data() + out_base,
                       size_t(M) * down.rows * sizeof(float)));
  for (unsigned nleft : tickets.get())
    require(nleft == 0);
}

static void check_hcp_sigmoid() {
  constexpr int n = 1 << 18;
  std::vector<float> xs(static_cast<size_t>(n));
  for (int i = 0; i < n; i++)
    xs[size_t(i)] = -20.f + 40.f * float(i) / float(n - 1);
  // The audit's counterexample, where the float exp and the double exp rounded
  // apart, and the values where a last bit decides a top-A tie.
  xs[0] = -0x1.697532p+1;
  xs[1] = 0.f;
  xs[2] = -0.f;
  xs[3] = 1.f;
  Buffer<float> x(static_cast<size_t>(n)), y(static_cast<size_t>(n));
  x.put(xs.data());
  hcp_sigmoid_probe<<<(n + 255) / 256, 256>>>(x.p, y.p, n);
  HIP(hipGetLastError());
  const auto ys = y.get();
  int bad = 0;
  for (int i = 0; i < n; i++)
    bad += std::bit_cast<unsigned>(nano::sigmoid(xs[size_t(i)])) ==
                   std::bit_cast<unsigned>(ys[size_t(i)])
               ? 0
               : 1;
  std::cout << "hcp sigmoid device vs host: " << bad << "/" << n << " differ\n";
  require(bad == 0);
}

void check_weight_upload(int device) {
  constexpr size_t slot = size_t(16) << 20;
  constexpr size_t n = 2 * slot + 514;
  std::string payload(n, '\0');
  for (size_t i = 0; i < n; ++i)
    payload[i] = char(i * 31 + (i >> 12) + 23 * (i >> 24));
  Buffer<byte> dst(n + 512), other(512);
  HIP(hipMemset(dst.p, 0xa5, dst.n));
  HIP(hipMemset(other.p, 0xa5, other.n));
  hipStream_t stream;
  HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  auto target = [&](byte *owner, size_t offset = 0) {
    return WeightUpload::Targets{
        WeightTarget{device, owner, owner + offset, stream}, {}};
  };
  {
    std::istringstream input(payload);
    WeightUpload upload;
    upload.read(input, target(dst.p), 256);
    upload.read(input, target(dst.p, 256), 2 * slot);
    // Leave arena padding untouched and flush across allocations.
    upload.read(input, target(dst.p, 2 * slot + 512), 258);
    bool bounded = true;
    std::istringstream half(std::string("\0\x3c\0\x7c\xff\x7f", 6));
    upload.read(half, target(other.p), 2, &bounded);
    require(bounded);
    upload.read(half, target(other.p, 2), 4, &bounded);
    require(!bounded);
    upload.finish();
  }
  auto got = dst.get();
  require(!std::memcmp(got.data(), payload.data(), 2 * slot + 256));
  require(!std::memcmp(got.data() + 2 * slot + 512,
                       payload.data() + 2 * slot + 256, 258));
  for (size_t i = 0; i < 256; ++i) {
    require(got[2 * slot + 256 + i] == 0xa5);
    require(got[n + 256 + i] == 0xa5);
  }
  auto ref = other.get();
  require(!std::memcmp(ref.data(), "\0\x3c\0\x7c\xff\x7f", 6));
  bool rejected = false;
  try {
    std::istringstream truncated("short");
    WeightUpload upload;
    upload.read(truncated, target(other.p), 16);
    upload.finish();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && other.get() == ref);
  HIP(hipStreamDestroy(stream));
}

// Exercise both portable-buffer consumers, then drop one. On a
// truncated read the destructor drains only the in-flight full batches.
void check_mirrored_upload() {
  constexpr size_t slot = size_t(16) << 20;
  std::string payload(slot + 256, '\0');
  for (size_t i = 0; i < payload.size(); ++i)
    payload[i] = char(17 * i + 3 * (i >> 17));
  HIP(hipSetDevice(0));
  Buffer<byte> a(payload.size());
  HIP(hipMemset(a.p, 0xa1, a.n));
  {
    HIP(hipSetDevice(1));
    Buffer<byte> b(payload.size());
    HIP(hipMemset(b.p, 0xb2, b.n));
    bool rejected = false;
    try {
      std::istringstream input(payload);
      WeightUpload upload;
      WeightUpload::Targets dst{WeightTarget{0, a.p, a.p},
                                WeightTarget{1, b.p, b.p}};
      upload.read(input, dst, slot + 128);
      dst[0] = {};
      dst[1].ptr += slot + 128;
      upload.read(input, dst, 256);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    HIP(hipSetDevice(1));
    auto vb = b.get();
    require(rejected && !std::memcmp(vb.data(), payload.data(), slot + 128));
    for (size_t i = slot + 128; i < vb.size(); ++i)
      require(vb[i] == 0xb2);
    // Pack disjoint and mirrored ranges across the end of a staging half.
    HIP(hipSetDevice(0));
    auto before = a.get();
    require(!std::memcmp(before.data(), payload.data(), slot + 128));
    for (size_t i = slot + 128; i < before.size(); ++i)
      require(before[i] == 0xa1);
    HIP(hipMemset(a.p, 0xa1, a.n));
    HIP(hipSetDevice(1));
    HIP(hipMemset(b.p, 0xb2, b.n));
    std::istringstream source(payload);
    WeightUpload batch;
    auto send = [&](size_t first, size_t n, bool left, bool right) {
      WeightUpload::Targets targets{};
      if (left)
        targets[0] = {0, a.p, a.p + first};
      if (right)
        targets[1] = {1, b.p, b.p + first};
      batch.enqueue(source, first, targets, n);
    };
    send(slot, 128, true, false);
    send(slot + 128, 128, false, true);
    send(0, slot, true, true);
    batch.finish();
    HIP(hipSetDevice(1));
    vb = b.get();
    require(!std::memcmp(vb.data(), payload.data(), slot));
    for (size_t i = slot; i < slot + 128; ++i)
      require(vb[i] == 0xb2);
    require(!std::memcmp(vb.data() + slot + 128, payload.data() + slot + 128,
                         128));
  }
  HIP(hipSetDevice(0));
  auto va = a.get();
  require(!std::memcmp(va.data(), payload.data(), slot + 128));
  for (size_t i = slot + 128; i < va.size(); ++i)
    require(va[i] == 0xa1);
}

int main() {
  int count;
  HIP(hipGetDeviceCount(&count));
  require(count > 0);
  if (count >= 2)
    check_mirrored_upload();
  for (int d = 0; d < count; d++) {
    HIP(hipSetDevice(d));
    check_weight_upload(d);
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, d));
    if (std::string(prop.gcnArchName).starts_with("gfx1201")) {
      check_bounded_selection<Row8>();
      check_bounded_selection<Index8>();
      check_projection_pair();
      check_compact_exl3<1>();
      check_compact_exl3<2>();
      check_compact_exl3<4>();
      check_bulk();
      check_wmma();
      std::cout << "wmma exact=1024\n";
    }
    check_sparse<3>();
    check_sparse<16>();
    check_contiguous_mqa();
    check_local_selection();
    check_long_rank();
    check_kv_store();
    check_draft_block();
    check_padded_scatter();
    check_prefill_choices();
    check_gdp_exp();
    check_decode_gdp<1>();
    check_decode_gdp<4>();
    check_gdp_step<1>();
    check_gdp_step<2>();
    check_gdp_step<4>();
    check_dense<1, D>();
    check_dense<2, D>();
    check_dense<2, L>();
    check_dense<4, L>();
    check_dense<32, D>();
    check_dense<32, L>();
    check_grouped_pair<8>();
    check_grouped_pair<32>();
    check_grouped_pair<16, true>();
    check_grouped_pair<32, true>();
    check_grouped_exl3<1, 6>();
    check_grouped_exl3<1, 7>();
    check_grouped_exl3<2, 6>();
    check_grouped_exl3<4, 7>();
    check_grouped_exl3<8, 6>();
    check_grouped_exl3<8, 7>();
    check_grouped_exl3<8, 8>();
    check_grouped_exl3<8, 12>();
    check_grouped_exl3<16, 8>();
    check_grouped_exl3<64, 12>();
    check_grouped_exl3<32, 6>();
    check_grouped_exl3<32, 7>();
    check_hcp_transform();
    check_hcp_row();
    check_hcp_faults();
    check_hcp_sigmoid();
    check_index<1>();
    check_index<2>();
    check_index<4>();
    check_head_partition<1>();
    check_head_partition<2>();
    check_head_partition<4>();
    check_head();
    check_split_argmax();
    check_rms_from();
    Buffer<BF> w(256);
    Buffer<byte> packed(256);
    Buffer<float> scales(8), x(4096), y(4096), kv(1024);
    std::vector<BF> a(256);
    Vec z(8), b(4096, 1.f), c(1024);
    for (int i = 0; i < 8; i++) {
      z[i] = .5f;
      for (int j = 0; j < 32; j++)
        a[32 * i + j] = bf((i - 4) * .5f);
    }
    w.put(a.data());
    scales.put(z.data());
    x.put(b.data());
    pack8<<<1, 256>>>(w.p, scales.p, packed.p);
    HIP(hipGetLastError());
    auto codes = packed.get();
    for (int i = 0; i < 256; i++)
      require(bf(fp8(codes[i]) * .5f) == a[i]);
    for (int mx : {0, 1}) {
      if (mx)
        matvec<true><<<1, 256>>>(packed.p, scales.p, x.p, y.p, 32);
      else
        matvec<false><<<1, 256>>>((byte *)w.p, nullptr, x.p, y.p, 32);
      HIP(hipGetLastError());
      auto values = y.get();
      for (int i = 0; i < 8; i++)
        require(std::bit_cast<unsigned>(values[i]) ==
                std::bit_cast<unsigned>((i - 4) * 16.f));
    }
    for (int i = 0; i < 128; i++)
      b[i] = float(i / 32 + 1);
    x.put(b.data());
    for (int mx : {0, 1}) {
      if (mx)
        matvec<true, 4><<<1, 256>>>(packed.p, scales.p, x.p, y.p, 32);
      else
        matvec<false, 4><<<1, 256>>>((byte *)w.p, nullptr, x.p, y.p, 32);
      HIP(hipGetLastError());
      auto values = y.get();
      for (int i = 0; i < 32; i++)
        require(std::bit_cast<unsigned>(values[i]) ==
                std::bit_cast<unsigned>((i % 8 - 4) * 16.f * (i / 8 + 1)));
    }
    std::fill(b.begin(), b.end(), 1.f);
    x.put(b.data());
    for (int j = 0; j < 256; j++) {
      c[256 + j] = j;
      c[768 + j] = j + 1;
    }
    kv.put(c.data());
    short_mqa<<<16, 256>>>(x.p, kv.p, 2, y.p);
    HIP(hipGetLastError());
    auto values = y.get();
    for (int i = 0; i < 4096; i++)
      require(std::bit_cast<unsigned>(values[i]) ==
              std::bit_cast<unsigned>((i % 256) + .5f));
    unsigned table[256];
    for (unsigned i = 0; i < 256; i++)
      table[i] = bf(fp4(i)) | (unsigned(bf(fp4(i >> 4))) << 16);
    HIP(hipMemcpyToSymbol(HIP_SYMBOL(pairs), table, sizeof table));
    Buffer<byte> weights(F * L), scaleBytes(F * L / 16);
    std::vector<byte> bytes(F * L);
    for (size_t i = 0; i < bytes.size(); i++)
      bytes[i] = byte(i * 17 + i / 91);
    weights.put(bytes.data());
    scaleBytes.put(std::vector<byte>(F * L / 16, 124).data());
    Buffer<BF> in(L), middle(2 * F), res(2 * L);
    Buffer<float> tmp(2 * F);
    in.put(std::vector<BF>(L, bf(.125f)).data());
    ExpertBatch batch{};
    for (int i = 0; i < 2; i++) {
      auto &e = batch.entries[i];
      e = {weights.p + i * F * L / 2, scaleBytes.p,
           weights.p + (1 - i) * F * L / 2, scaleBytes.p, 1 - i, 0, 0};
      routed<L, true><<<F / 16, 256>>>(e.w1, e.s1, in.p, tmp.p + i * F);
      activate<<<F / 256, 256>>>(tmp.p + i * F, middle.p + i * F);
      routed<F, false>
          <<<L / 8, 256>>>(e.w2, e.s2, middle.p + i * F, res.p + e.slot * L);
      HIP(hipGetLastError());
    }
    auto ref = tmp.get();
    auto expected = res.get();
    HIP(hipMemset(tmp.p, 0, 2 * F * sizeof(float)));
    HIP(hipMemset(res.p, 0, 2 * L * sizeof(BF)));
    grouped<true><<<dim3(F / 16, 2), 256>>>(batch, in.p, tmp.p);
    activate<<<2 * F / 256, 256>>>(tmp.p, middle.p);
    grouped<false><<<dim3(L / 8, 2), 256>>>(batch, middle.p, res.p);
    HIP(hipGetLastError());
    auto actual = tmp.get();
    for (int i = 0; i < 2 * F; i++)
      require(std::bit_cast<unsigned>(ref[i]) ==
              std::bit_cast<unsigned>(actual[i]));
    require(expected == res.get());
    check_expert<2>(batch.entries[0]);
    check_expert<4>(batch.entries[0]);
    check_expert<8>(batch.entries[0]);
    check_expert<16>(batch.entries[0]);
    check_gdp_chunk();
    for (int i = 0; i < 256; i++)
      b[i] = float(i % 13 - 6) / 8;
    x.put(b.data());
    for (int mx : {0, 1}) {
      for (int m = 0; m < 8; m++) {
        if (mx)
          matvec<true>
              <<<1, 256>>>(packed.p, scales.p, x.p + 32 * m, y.p + 8 * m, 32);
        else
          matvec<false>
              <<<1, 256>>>((byte *)w.p, nullptr, x.p + 32 * m, y.p + 8 * m, 32);
      }
      ref = y.get();
      HIP(hipMemset(y.p, 0, 64 * sizeof(float)));
      if (mx)
        matvec<true, 8><<<1, 256>>>(packed.p, scales.p, x.p, y.p, 32);
      else
        matvec<false, 8><<<1, 256>>>((byte *)w.p, nullptr, x.p, y.p, 32);
      HIP(hipGetLastError());
      actual = y.get();
      for (int i = 0; i < 64; i++)
        require(std::bit_cast<unsigned>(ref[i]) ==
                std::bit_cast<unsigned>(actual[i]));
    }
    Buffer<float> queries(8192), answers(8192);
    queries.put(Vec(8192, 1.f).data());
    short_mqa<<<dim3(16, 2), 256>>>(queries.p, kv.p, 1, answers.p);
    HIP(hipGetLastError());
    actual = answers.get();
    for (int i = 0; i < 8192; i++)
      require(std::bit_cast<unsigned>(actual[i]) ==
              std::bit_cast<unsigned>(float(i % 256) + (i / 4096) * .5f));
    std::cout << "device " << d
              << " exact pack=256 gemv=16 verify=64 grouped=9728 mqa=4096 "
                 "expert_tiles=145920 gdp_state=196608 tile=128 causal=8192\n";
  }
}
