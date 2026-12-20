#include "long_mqa.hpp"
#include "prefill.hpp"
// Exercise a batch straddling top-k. Ties must prefer earlier positions and
// the last key must never affect an earlier query.
void check_sparse() {
  constexpr int n = dsa::top + 2, M = 3;
  std::vector<Row8> rows(n);
  std::array<Query8, M> queries{};
  Vec x(128);
  for (int i = 0; i < n; i++) {
    x[0] = float(i % 19 - 9);
    rows[i].key.pack(x.data());
    for (int j = 0; j < 4; j++) {
      x[1] = float((i + j) % 127 - 63);
      rows[i].kv[j].pack(x.data());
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
  input.put(Vec(M * 4096, .125f).data());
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

int main() {
  int count;
  HIP(hipGetDeviceCount(&count));
  require(count > 0);
  for (int d = 0; d < count; d++) {
    HIP(hipSetDevice(d));
    check_sparse();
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
           weights.p + (1 - i) * F * L / 2, scaleBytes.p, 1 - i};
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
    Buffer<ExpertBatch::Entry> tile(1);
    auto entry = batch.entries[0];
    entry.slot = 0;
    tile.put(&entry);
    Buffer<BF> inputs(2 * L);
    std::vector<BF> data(2 * L);
    for (int i = 0; i < 2 * L; i++)
      data[i] = bf(float(i % 31 - 15) / 32);
    inputs.put(data.data());
    for (int m = 0; m < 2; m++) {
      routed<L, true><<<F / 16, 256>>>(entry.w1, entry.s1, inputs.p + m * L,
                                       tmp.p + m * F);
      activate<<<F / 256, 256>>>(tmp.p + m * F, middle.p + m * F);
      routed<F, false>
          <<<L / 8, 256>>>(entry.w2, entry.s2, middle.p + m * F, res.p + m * L);
      HIP(hipGetLastError());
    }
    ref = tmp.get();
    expected = res.get();
    HIP(hipMemset(tmp.p, 0, 2 * F * sizeof(float)));
    HIP(hipMemset(res.p, 0, 2 * L * sizeof(BF)));
    expert_tiles<true, 2><<<F / 16, 256>>>(tile.p, inputs.p, tmp.p);
    activate<<<2 * F / 256, 256>>>(tmp.p, middle.p);
    expert_tiles<false, 2><<<L / 8, 256>>>(tile.p, middle.p, res.p);
    HIP(hipGetLastError());
    actual = tmp.get();
    for (int i = 0; i < 2 * F; i++)
      require(std::bit_cast<unsigned>(ref[i]) ==
              std::bit_cast<unsigned>(actual[i]));
    require(expected == res.get());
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
                 "paired=9728 tile=128 causal=8192\n";
  }
}
