#include "descriptor_slots.hpp"
#include "dsa_block.hpp"
#include "dsa_exec.hpp"
#include "exl3_checkpoint.hpp"
#include "hcp.hpp"
#include "prefill_layout.hpp"
#include <cstdio>
// Optional, CPU-only replay for the published EXL3-INT8 checkpoint. Use the
// original tensor order, ID placement, default DSA, no split descriptor banks,
// no profiling/diagnostics, and account for a fully allocated HCP dispatch.
// Driver allocations and concurrent users cannot be observed from headers.
namespace {
using namespace nano;
namespace pl = nano::prefill_layout;
constexpr size_t MiB = 1 << 20;
struct Arena {
  size_t remaining = 0, total = 0, requested = 0;
  void alloc(size_t n) {
    requested += n;
    n = dsa::aligned_bytes(n);
    if (n > remaining) {
      remaining = std::max(n, 128 * MiB);
      total += remaining;
    }
    remaining -= n;
  }
};
// DsaLong::bytes for the default non-sharded, non-fused layout.
size_t cache(size_t limit, bool mtp, size_t rows) {
  if (limit <= 2048)
    return 9 * 2048 * 512 * 4;
  size_t n = 0;
  auto add = [&](size_t b) { n += dsa::aligned_bytes(b); };
  add(limit * 8 * sizeof(Row8));
  if (mtp)
    add(limit * (sizeof(Block8) + 512 * 4));
  add(rows * sizeof(Query8));
  add(16 * limit * 4);
  add(dsa::attention_bytes(16, 2048, {}));
  add(16 * 2048 * 4);
  for (int w : {D, 512, 128, 128, 4})
    add(rows * w * 4);
  add((mtp ? 9 : 8) * (2 * D + 256) * 4);
  add(16 * 4 * 128 * 4); // DOSA++ Expanded
  return n;
}
Arena activations(size_t limit, bool mtp, pl::Layout l) {
  // Match the primary arena allocation sequence, including the unused
  // remainder dropped every time a request exceeds the current block.
  Arena a;
  size_t rows = l.rows, banks = mtp ? 5 : 1;
  auto add = [&](pl::View v) {
    if (l.owner(v) == v)
      a.alloc(l.bytes(v));
  };
  add(pl::Out);
  a.alloc(rows * 4 * D * 4);
  add(pl::Mqa);
  add(pl::Gdp);
  a.alloc(rows * sizeof(Token));
  a.alloc(rows * 4);
  a.alloc(banks * 32 * H * V * K * 4);
  a.alloc(banks * 32 * 3 * Conv4::width * 4);
  a.alloc(cache(limit, mtp, rows));
  add(pl::Wide);
  for (int w : {D, D, E + L, L, D, D, D})
    a.alloc(rows * w * 4);
  a.alloc(D * 4);
  add(pl::Draft);
  for (int w : {64, 64, 1, 4 * D})
    a.alloc(rows * w * 4);
  add(pl::Pre);
  add(pl::Eout);
  add(pl::Gather);
  add(pl::Down);
  a.alloc(rows * A * 4);
  a.alloc(rows * A * 4);
  add(pl::Peer);
  a.alloc(rows * A);
  a.alloc(rows * A * 4);
  return a;
}

void run(const Exl3Checkpoint &ck, const Exl3Stats &stats, size_t limit,
         bool mtp, pl::Layout l) {
  Arena a = activations(limit, mtp, l);
  auto activation = a.requested;
  size_t rows = l.rows;
  auto extra = std::max(128 * MiB, cache(limit, mtp, 256)) - 128 * MiB;
  auto plan =
      plan_exl3(exl3_sizes(stats, 1536 * MiB + extra), 31 * GiB - 512 * MiB);
  std::map<std::string, int> hot;
  int i = 0;
  int spare = mtp ? 0 : plan.hot.back();
  for (int layer = 1; layer < 72; layer++)
    if (ck.cfg.pattern[layer] == 'E') {
      hot["layers." + std::to_string(layer - 1) + "."] =
          plan.hot[i] + spare / 28 + (i < spare % 28);
      i++;
    }
  if (mtp)
    hot["mtp_layers.0."] = plan.hot.back();
  // load_module uses three allocations. mul1 stays on the host, as do
  // vector and convolution tensors until the packed metadata upload.
  for (auto &[name, t] : ck.tensors) {
    if (!mtp && name.starts_with("mtp_layers."))
      continue;
    auto at = name.find(".experts.");
    if (at != std::string::npos &&
        std::stoi(name.substr(at + 9)) >= hot.at(name.substr(0, at + 1)))
      continue;
    if (name.ends_with(".trellis")) {
      a.alloc(t.bytes);
      for (auto suffix : {".suh", ".svh"})
        a.alloc(ck.entry(name.substr(0, name.size() - 8) + suffix).bytes);
    } else if (name.ends_with(".int8_w32")) {
      a.alloc(t.bytes);
      a.alloc(ck.entry(name + "_scales").bytes);
    } else if (t.shape.size() == 2 && t.shape.back() != 4 &&
               !name.ends_with(".int8_w32_scales"))
      a.alloc(t.bytes);
  }
  a.alloc(72 * (12 + 2 * D) * 4);
  a.alloc(12);
  a.alloc(D * 4);
  for (size_t j = 0; j < hot.size(); ++j)
    a.alloc(L * 4);
  if (mtp)
    for (int j = 0; j < 6; ++j)
      a.alloc(D * 4);
  size_t gdp = 32 * (4 * Conv4::width + 2 * H + H * V) * 4;
  // Fixed ABI sizes are checked in Exl3Model. HCP has its own batch buffers.
  constexpr size_t expert = 32, group = 24, job = 88, dense = 32, tiles = 256;
  constexpr size_t raw = 32768, hcp_jobs = 2 * 4 * A;
  size_t control = hot.size() * (E * (2 * expert + 5) + group) +
                   rows * A * (9 + L * 4) + 4 * 4 + 64 * sizeof(hcp::Mailbox) +
                   8 * 4 + 64 * sizeof(hcp::Record) +
                   hcp_jobs * (F * 4 + raw * 4 + job + 2 * tiles * 4);
  descriptor::Request r{32,
                        8,
                        28,
                        4,
                        mtp ? uint32_t(ck.cfg.depth) : 0,
                        descriptor::Quant::Exl3Int8,
                        mtp ? descriptor::Phase::Verify
                            : descriptor::Phase::Plain};
  auto slots = descriptor::plan_slots(r, pl::jobs_cap * job, 16 * MiB);
  size_t desc =
      slots.fits ? std::bit_ceil(slots.total_slots * pl::jobs_cap * job) +
                       std::bit_ceil(slots.total_slots * pl::jobs_cap * dense)
                 : 0;
  // jobs_dev, tickets, dense_dev, batch_raw and batch_xh retain high-water
  // sizes. Up and down can each reach this bound in separate submits.
  size_t direct =
      gdp + control + desc + pl::jobs_cap * (job + tiles * 4) + 2 * dense;
  size_t maxrows = 0;
  for (int w : {1, 2, 4, 8, 16, 32})
    maxrows = std::max(maxrows,
                       std::min(rows * A, pl::submit_limit(int(rows), w) * w));
  size_t demand = a.total + direct + maxrows * (raw + F) * 4;
  std::printf(
      "ctx=%zu mtp=%d share=%d chunk=%zu hot=%d activation=%zu arena=%zu "
      "direct=%zu submit=%zu total=%zu margin=%.6f MiB\n",
      limit, mtp, l.share, rows, plan.hot_experts(), activation, a.total,
      direct, maxrows, demand, (double(31 * GiB) - demand) / MiB);
  require(demand <= 31 * GiB);
}
} // namespace

void check_capacity(const char *path) {
  for (size_t rows : {256, 512}) {
    for (bool share : {false, true}) {
      pl::Layout l{rows, share};
      auto base = rows == 512 ? 551175168u : 373602816u;
      nano::require(activations(2048, true, l).requested == base - l.saved());
      nano::require(activations(2048, false, l).requested ==
                    base - l.saved() - 126615552u);
      auto long_bytes = rows == 512 ? 835627008u : 653979136u;
      nano::require(activations(32768, true, l).requested ==
                    long_bytes - l.saved());
    }
  }
  if (!path)
    return;
  nano::Exl3Checkpoint ck(path, true);
  auto s = ck.stats();
  nano::require(s.groups == 29 && s.experts == 512 && ck.cfg.depth == 3);
  std::printf("resident=%zu expert=%zu groups=%d depth=%zu\n", s.resident(),
              s.expert, s.groups, ck.cfg.depth);
  for (int limit : {2048, 8192, 32768, 131072})
    for (bool mtp : {false, true})
      for (bool share : {false, true})
        for (size_t rows : {256, 512})
          run(ck, s, limit, mtp, {rows, share});
}
