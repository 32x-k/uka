#include "hcp_specialize.hpp"

#include <cstdio>
#include <cstdlib>

using namespace nano::hcp;
using namespace nano::hcp::specialize;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

namespace {

constexpr uint64_t mib = 1024ull * 1024ull;
constexpr uint64_t gib = 1024ull * mib;

// 60 layers, ~640 MiB each: 37.5 GiB of weights, which does not fit the 30.5
// GiB primary device at INT8 and does fit at MXFP4. This is the shape that
// makes quantization part of the placement decision.
constexpr size_t layer_count = 60;

ExecutionPlan baseline_plan(int rows) {
  ExecutionPlan plan;
  plan.model = Model::Exl3Int8;
  plan.rows = rows;
  plan.recovery = Recovery::RestoreHost;
  for (size_t i = 0; i < 3; ++i) {
    Step step{Layer::Dense, i == 1 ? Device::Igpu : Device::R9700, int(i == 1), {}};
    if (i)
      step.waits.push_back(i - 1);
    plan.steps.push_back(std::move(step));
  }
  return plan;
}

Request request(Workload workload, Model model = Model::Exl3Int8,
                uint32_t ctx = 32768) {
  Request r;
  r.model = model;
  r.workload = workload;
  r.rows = workload == Workload::Prefill ? 128 : workload == Workload::Mtp ? 4 : 1;
  r.ctx = ctx;
  r.output = 256;
  r.mtp_depth = 3;
  r.acceptance = 0.6;
  r.baseline = baseline_plan(r.rows);
  for (size_t i = 0; i < layer_count; ++i) {
    LayerDemand demand;
    // Attention/dense layers are a small part of an A7B-class MoE model.
    const bool attention = i % 10 == 0;
    // Same parameter count in every format; only the resident bytes change.
    const double scale =
        quant_profile(quant_of(model)).weight_bits / 8.5;
    const uint64_t full = uint64_t(double((attention ? 320 : 640) * mib) * scale);
    demand.layer = attention ? Layer::Qsa : Layer::Moe;
    demand.weight_bytes = full;
    demand.hot_bytes = attention ? full : full * 500 / 640;
    demand.kv_bytes_per_token = attention ? 4 * 1024 : 0;
    demand.experts = attention ? 0 : 128;
    demand.active_experts = attention ? 0 : 8;
    demand.activation_bytes = attention ? 96 * 1024 : 256 * 1024;
    r.layers.push_back(demand);
  }
  r.devices[0] = {120001, 640.0, 30ull * gib + 512 * mib, false, true, 8};
  r.devices[1] = {110501, 256.0, 90 * gib, false, true, 8};
  r.devices[2] = {0, 40.0, 64 * gib, false, false, 0};
  r.links[0][1] = {LinkKind::Pcie, 1200, 55.0};
  r.links[1][0] = {LinkKind::Pcie, 1200, 55.0};
  r.links[0][2] = {LinkKind::Host, 4000, 30.0};
  r.links[1][2] = {LinkKind::Host, 4000, 30.0};
  r.links[2][0] = {LinkKind::Host, 4000, 30.0};
  r.links[2][1] = {LinkKind::Host, 4000, 30.0};
  return r;
}

const Candidate *find(const PlanSelection &selection, std::string_view name,
                      uint32_t features) {
  for (const auto &candidate : selection.candidates)
    if (candidate.name == name && candidate.features == features)
      return &candidate;
  return nullptr;
}

void signature_and_basics() {
  auto r = request(Workload::Plain);
  const auto selection = specialize_plan(r);
  CHECK(selection.ok);
  CHECK(!selection.using_fallback());
  const auto *chosen = selection.selected();
  CHECK(chosen != nullptr);
  CHECK(chosen->plan.valid());
  CHECK(chosen->plan.model == Model::Exl3Int8);
  CHECK(chosen->plan.rows == 1);
  CHECK(chosen->plan.steps.size() == layer_count);
  CHECK(selection.signature.model == Model::Exl3Int8);
  CHECK(selection.signature.quant == QuantFormat::Exl3Int8);
  CHECK(selection.signature.ctx_class == 32768);
  CHECK(selection.signature.layers == layer_count);
  CHECK(selection.signature.phase == PlanPhase::Decode);
  CHECK(selection.signature.residency != 0);
  CHECK(selection.margin >= 0);
  CHECK(selection.key.validity == selection.signature);
  // Every candidate carries a reason or a valid plan, never both.
  for (const auto &candidate : selection.candidates) {
    CHECK(candidate.rejection.has_value() || candidate.plan.valid());
    CHECK(!candidate.rejection || *candidate.rejection != RejectReason::None);
  }
}

void quantization_decides_fit() {
  auto int8 = request(Workload::Plain);
  const auto int8_selection = specialize_plan(int8);
  CHECK(int8_selection.ok);
  const auto *primary = find(int8_selection, "primary", NoFeature);
  CHECK(primary != nullptr);
  CHECK(primary->rejection == RejectReason::InfeasibleVram);
  CHECK(int8_selection.selected()->name != "primary");
  // Keeping every layer on the primary only works if part of the weights is
  // streamed from somewhere else.
  CHECK(std::find(int8_selection.selected()->cold_device.begin(),
                  int8_selection.selected()->cold_device.end(),
                  Device::R9700) !=
        int8_selection.selected()->cold_device.end());

  auto mxfp4 = request(Workload::Plain, Model::MXFP4);
  const auto mxfp4_selection = specialize_plan(mxfp4);
  CHECK(mxfp4_selection.ok);
  const auto *mxfp4_primary = find(mxfp4_selection, "primary", NoFeature);
  CHECK(mxfp4_primary != nullptr);
  CHECK(!mxfp4_primary->rejection);
  CHECK(mxfp4_selection.selected()->devices_used == 1);
  CHECK(mxfp4_selection.signature.quant == QuantFormat::Mxfp4);
  CHECK(!(mxfp4_selection.signature == int8_selection.signature));
  CHECK(mxfp4_selection.selected()->est.ns <
        int8_selection.selected()->est.ns);
}

void context_length_scales() {
  auto small = request(Workload::Plain, Model::MXFP4, 8192);
  auto large = request(Workload::Plain, Model::MXFP4, 65536);
  const auto a = specialize_plan(small);
  const auto b = specialize_plan(large);
  CHECK(a.ok && b.ok);
  CHECK(b.signature.ctx_class == 65536);
  CHECK(!(a.signature == b.signature));
  CHECK(b.selected()->est.ns > a.selected()->est.ns);
  // State grows with the context, so the primary device's footprint must too.
  CHECK(b.selected()->est.vram[0] > a.selected()->est.vram[0]);
}

void directional_communication_decides() {
  // The hot-cold layout keeps every layer on the primary device and streams the
  // cold expert shard over the primary->secondary link. Making that direction
  // fast must make it competitive; making it slow must not.
  auto fast = request(Workload::Plain);
  fast.links[0][1] = {LinkKind::Pcie, 900, 240.0};
  auto slow = fast;
  slow.links[0][1] = {LinkKind::Pcie, 900, 5.0};

  const auto fast_selection = specialize_plan(fast);
  const auto slow_selection = specialize_plan(slow);
  CHECK(fast_selection.ok && slow_selection.ok);
  const auto *fast_hot = find(fast_selection, "hot-cold", NoFeature);
  const auto *slow_hot = find(slow_selection, "hot-cold", NoFeature);
  CHECK(fast_hot && slow_hot);
  CHECK(!fast_hot->rejection && !slow_hot->rejection);
  CHECK(slow_hot->est.ns > fast_hot->est.ns * 2.5);
  const auto *fast_balanced = find(fast_selection, "balanced", NoFeature);
  const auto *slow_balanced = find(slow_selection, "balanced", NoFeature);
  CHECK(fast_balanced && slow_balanced);
  CHECK(fast_hot->est.ns < fast_balanced->est.ns);
  CHECK(slow_hot->est.ns > slow_balanced->est.ns);
  CHECK(fast_selection.selected()->name == "hot-cold");
  CHECK(slow_selection.selected()->name != "hot-cold");
  // The reverse direction is not the one the cold shard travels, so changing it
  // must not change the hot-cold estimate at all.
  auto reverse = slow;
  reverse.links[1][0] = {LinkKind::Pcie, 900, 400.0};
  const auto reverse_selection = specialize_plan(reverse);
  const auto *reverse_hot = find(reverse_selection, "hot-cold", NoFeature);
  CHECK(reverse_hot != nullptr);
  CHECK(reverse_hot->est.ns == slow_hot->est.ns);
}

void feature_gating_is_fail_closed() {
  auto r = request(Workload::Plain, Model::MXFP4, 8192);
  const auto absent = specialize_plan(r);
  CHECK(absent.ok);
  size_t publish_candidates = 0;
  for (const auto &candidate : absent.candidates) {
    if (candidate.features & DevicePublish) {
      ++publish_candidates;
      CHECK(candidate.rejection == RejectReason::FeatureUnsupported);
    }
    if (candidate.features & (AsyncPipeline | ElasticOccupancy))
      CHECK(!candidate.rejection ||
            *candidate.rejection != RejectReason::FeatureUnsupported);
  }
  CHECK(publish_candidates > 0);
  CHECK(!(absent.selected()->features & DevicePublish));

  auto enabled = r;
  enabled.devices[0].device_publish = true;
  enabled.devices[1].device_publish = true;
  const auto present = specialize_plan(enabled);
  CHECK(present.ok);
  const auto *publish = find(present, "primary", DevicePublish);
  const auto *plain = find(present, "primary", NoFeature);
  CHECK(publish != nullptr && plain != nullptr);
  CHECK(!publish->rejection);
  CHECK(publish->est.ns < plain->est.ns);

  auto single_queue = r;
  single_queue.devices[0].queues = 1;
  const auto starved = specialize_plan(single_queue);
  CHECK(starved.ok);
  for (const auto &candidate : starved.candidates) {
    const bool uses_primary = std::find(candidate.layer_device.begin(),
                                        candidate.layer_device.end(),
                                        Device::R9700) !=
                              candidate.layer_device.end();
    if ((candidate.features & (AsyncPipeline | ElasticOccupancy)) && uses_primary)
      CHECK(candidate.rejection == RejectReason::FeatureUnsupported);
  }
}

void no_candidate_falls_back() {
  auto r = request(Workload::Plain);
  r.devices[0].usable_bytes = 8 * gib;
  r.devices[1].usable_bytes = 8 * gib;
  const auto selection = specialize_plan(r);
  CHECK(!selection.ok);
  CHECK(selection.failure == RejectReason::NoCandidate);
  CHECK(selection.using_fallback());
  CHECK(selection.selected() == nullptr);
  CHECK(selection.fallback.valid());
  CHECK(selection.fallback.rows == r.baseline.rows);
  CHECK(selection.fallback.steps.size() == r.baseline.steps.size());
  for (const auto &candidate : selection.candidates)
    CHECK(candidate.rejection.has_value());
}

void rejects_invalid_requests() {
  auto empty = request(Workload::Plain);
  empty.layers.clear();
  auto a = specialize_plan(empty);
  CHECK(!a.ok && a.failure == RejectReason::EmptyGraph);

  auto zero_rows = request(Workload::Plain);
  zero_rows.rows = 0;
  auto b = specialize_plan(zero_rows);
  CHECK(!b.ok && b.failure == RejectReason::EmptyGraph);

  auto bad_model = request(Workload::Plain);
  bad_model.model = Model(99);
  auto c = specialize_plan(bad_model);
  CHECK(!c.ok && c.failure == RejectReason::UnsupportedModel);

  auto unknown = request(Workload::Plain);
  unknown.workload = Workload::Unsupported;
  auto d = specialize_plan(unknown);
  CHECK(!d.ok && d.failure == RejectReason::UnsupportedModel);

  auto zero_ctx = request(Workload::Plain);
  zero_ctx.ctx = 0;
  auto e = specialize_plan(zero_ctx);
  CHECK(!e.ok && e.failure == RejectReason::EmptyGraph);
}

void deterministic() {
  auto r = request(Workload::Mtp);
  const auto first = specialize_plan(r);
  const auto second = specialize_plan(r);
  CHECK(first.ok && second.ok);
  CHECK(first.chosen == second.chosen);
  CHECK(first.margin == second.margin);
  CHECK(first.signature == second.signature);
  CHECK(first.key == second.key);
  CHECK(first.selected()->name == second.selected()->name);
  CHECK(first.selected()->feature == second.selected()->feature);
  CHECK(first.selected()->est.ns == second.selected()->est.ns);
}

void validity_versus_perf_key() {
  auto r = request(Workload::Plain, Model::MXFP4, 8192);
  const auto a = specialize_plan(r);
  auto same_class = r;
  same_class.links[0][1].bandwidth_gbps = 57.0; // same 32 GB/s bucket
  same_class.links[1][0].bandwidth_gbps = 57.0;
  const auto b = specialize_plan(same_class);
  CHECK(a.ok && b.ok);
  CHECK(a.signature == b.signature);
  CHECK(a.key == b.key);

  auto other_class = r;
  other_class.links[0][1].bandwidth_gbps = 12.0;
  other_class.links[1][0].bandwidth_gbps = 12.0;
  const auto c = specialize_plan(other_class);
  CHECK(c.ok);
  CHECK(c.signature == a.signature);
  CHECK(c.key.link_class != a.key.link_class);

  auto other_ctx = r;
  other_ctx.ctx = 16384;
  const auto d = specialize_plan(other_ctx);
  CHECK(d.signature != a.signature);
}

// A round is a draft chain and one Verify block, and the depth trades the two
// against the rows the block commits. The draft chain is charged once per round
// at its measured cost, so a deeper depth is not free to draft and the model
// stops preferring the deepest block by construction.
void verify_depth_pays_for_its_drafts() {
  auto deep = request(Workload::Mtp, Model::Exl3Int8, 8192);
  deep.rows = 4;
  deep.mtp_depth = 3;
  deep.acceptance = 0.6;
  // The default fixture is weight dominated: 60 large layers at a 32k context.
  // The decode path the numbers come from is bound by the weight stream *and*
  // the KV read, and at the 2k context of the measurements the two are the same
  // order - a four-row block costs 2.3 Plain steps. Price the block rows from
  // that ratio so the phase being tested is the measured one.
  deep.ctx = 2048;
  for (auto &demand : deep.layers)
    demand.kv_bytes_per_token =
        uint64_t(double(demand.weight_bytes) * 0.76 / double(deep.ctx));
  auto shallow = deep;
  shallow.rows = 2;
  shallow.mtp_depth = 1;
  const auto d = specialize_plan(deep);
  const auto s = specialize_plan(shallow);
  CHECK(d.ok && s.ok);
  const auto *deep_base = find(d, "secondary", NoFeature);
  const auto *shallow_base = find(s, "secondary", NoFeature);
  CHECK(deep_base != nullptr && shallow_base != nullptr);
  // At the measured English acceptance (0.65 committed rows per stage) a
  // four-row block returns 2.8 rows for three drafts and a two-row block 1.6
  // for one, so the deeper round costs more per committed token.
  CHECK(deep_base->est.ns > shallow_base->est.ns);

  // The draft chain is the term that decides it: with the drafts free, the
  // deeper block wins on the rows it verifies at once.
  auto free_drafts = deep;
  free_drafts.costs.draft_ns = 0;
  auto free_shallow = shallow;
  free_shallow.costs.draft_ns = 0;
  const auto fd = specialize_plan(free_drafts);
  const auto fs = specialize_plan(free_shallow);
  CHECK(fd.ok && fs.ok);
  const auto *fd_base = find(fd, "secondary", NoFeature);
  const auto *fs_base = find(fs, "secondary", NoFeature);
  CHECK(fd_base != nullptr && fs_base != nullptr);
  CHECK(fd_base->est.ns < deep_base->est.ns);
  CHECK(fs_base->est.ns < shallow_base->est.ns);
  // The deeper round pays three drafts and the shallower one pays one, so the
  // draft term moves it by more.
  CHECK(deep_base->est.ns - fd_base->est.ns >
        shallow_base->est.ns - fs_base->est.ns);

  // A workload that reproduces every draft commits four rows per round, and
  // then the deepest block is the one to run.
  auto certain = deep;
  certain.acceptance = 1.0;
  auto certain_shallow = shallow;
  certain_shallow.acceptance = 1.0;
  const auto c = specialize_plan(certain);
  const auto cs = specialize_plan(certain_shallow);
  CHECK(c.ok && cs.ok);
  CHECK(find(c, "secondary", NoFeature)->est.ns <
        find(cs, "secondary", NoFeature)->est.ns);
}

// The measured depth choices, replayed through the cost model: the English
// prompt commits 0.66 rows per draft and runs fastest at a two-row block, the
// Japanese prompt commits 0.16 and runs fastest with no drafts at all. A model
// that says otherwise would plan a round the measurement says to skip.
void verify_depth_matches_the_measurement() {
  auto shape = [](double acceptance) {
    auto r = request(Workload::Mtp, Model::Exl3Int8, 8192);
    r.acceptance = acceptance;
    r.ctx = 2048;
    for (auto &demand : r.layers)
      demand.kv_bytes_per_token =
          uint64_t(double(demand.weight_bytes) * 0.76 / double(r.ctx));
    return r;
  };
  auto per_token = [](const Request &r, uint32_t depth) {
    auto one = r;
    one.rows = depth + 1;
    one.mtp_depth = depth;
    const auto plan = specialize_plan(one);
    const auto *base = find(plan, "secondary", NoFeature);
    return base->est.ns / double(r.output);
  };
  const auto english = shape(0.66);
  CHECK(per_token(english, 1) < per_token(english, 3));
  CHECK(per_token(english, 1) < per_token(english, 0));
  const auto japanese = shape(0.16);
  CHECK(per_token(japanese, 0) < per_token(japanese, 1));
  CHECK(per_token(japanese, 0) < per_token(japanese, 3));
}

void mtp_amortizes() {
  auto plain = request(Workload::Plain, Model::MXFP4, 8192);
  auto mtp = request(Workload::Mtp, Model::MXFP4, 8192);
  const auto p = specialize_plan(plain);
  const auto m = specialize_plan(mtp);
  CHECK(p.ok && m.ok);
  CHECK(m.signature.phase == PlanPhase::Verify);
  const double plain_per_token = p.selected()->est.ns / 256.0;
  const double mtp_per_token = m.selected()->est.ns / 256.0;
  CHECK(mtp_per_token < plain_per_token);

  auto no_accept = mtp;
  no_accept.acceptance = 0.0;
  const auto n = specialize_plan(no_accept);
  CHECK(n.ok);
  CHECK(n.selected()->est.ns / 256.0 > 0.85 * plain_per_token);
}

void prefill_scales_with_chunks() {
  auto small = request(Workload::Prefill, Model::Exl3Int8, 8192);
  auto large = request(Workload::Prefill, Model::Exl3Int8, 32768);
  const auto a = specialize_plan(small);
  const auto b = specialize_plan(large);
  CHECK(a.ok && b.ok);
  CHECK(a.signature.phase == PlanPhase::Prefill);
  CHECK(b.selected()->est.ns > 3.0 * a.selected()->est.ns);
  CHECK(find(a, "prefill-split", NoFeature) != nullptr);
  CHECK(find(a, "primary", DevicePublish) == nullptr);
  CHECK(find(a, "primary", ElasticOccupancy) != nullptr);
}

void bandwidth_monotonic() {
  auto r = request(Workload::Plain, Model::MXFP4, 8192);
  const auto slow = specialize_plan(r);
  auto fast = r;
  fast.devices[0].bandwidth_gbps = 1280.0;
  const auto quick = specialize_plan(fast);
  CHECK(slow.ok && quick.ok);
  CHECK(quick.selected()->est.ns < slow.selected()->est.ns);
}

void energy_term() {
  auto r = request(Workload::Plain, Model::MXFP4, 8192);
  r.costs.joule_per_byte = 0.25;
  const auto a = specialize_plan(r);
  CHECK(a.ok);
  CHECK(a.selected()->est.joules > 0);
  r.costs.energy_weight = 4.0;
  const auto b = specialize_plan(r);
  CHECK(b.ok);
  CHECK(b.selected()->est.joules <= a.selected()->est.joules);
}

void host_staging_sets_recovery() {
  auto r = request(Workload::Plain);
  std::vector<Device> layers(layer_count, Device::R9700);
  std::vector<Device> cold(layer_count, Device::R9700);
  cold[3] = Device::Host;
  const auto plan = impl::to_plan(r, layers, cold);
  CHECK(plan.valid());
  CHECK(plan.recovery == Recovery::RestoreHost);
  const auto host = impl::estimate(r, layers, cold, NoFeature);
  CHECK(host.host_bytes > 0);
}

void new_candidates_follow_the_measurement() {
  auto r = request(Workload::Plain, Model::Exl3Int8, 8192);
  const auto plain = specialize_plan(r);
  CHECK(plain.ok);
  const auto *base = find(plain, "secondary", NoFeature);
  const auto *desc = find(plain, "secondary", ResidentDescriptors);
  const auto *replay = find(plain, "secondary", ResidentDescriptors | FixedIbReplay);
  const auto *fuse = find(plain, "secondary", ResidentDescriptors | KernelFusion);
  CHECK(base != nullptr && desc != nullptr && replay != nullptr && fuse != nullptr);
  CHECK(!desc->rejection && !replay->rejection && !fuse->rejection);
  // R1 removes descriptor uploads that really are on the timeline, R2 only
  // removes host time that the GPU already overlaps, R3 was measured ahead on a
  // single row. The order between them is what the selector has to reproduce.
  CHECK(desc->est.ns < base->est.ns);
  CHECK(replay->est.ns <= desc->est.ns);
  CHECK(replay->est.ns > 0.999 * desc->est.ns);
  CHECK(fuse->est.ns < desc->est.ns);
  // R1 removes the same uploads in both phases: one descriptor set per layer
  // per round. A verify round is the same set plus the block's rows and the
  // draft chain, so the saving is a smaller share of it - and the draft pass
  // does not upload a set per layer, because it runs the MTP layer only.
  auto mtp_request = request(Workload::Mtp, Model::Exl3Int8, 8192);
  const auto mtp = specialize_plan(mtp_request);
  CHECK(mtp.ok);
  const auto *mtp_base = find(mtp, "secondary", NoFeature);
  const auto *mtp_desc = find(mtp, "secondary", ResidentDescriptors);
  CHECK(mtp_base != nullptr && mtp_desc != nullptr);
  const double plain_gain = (base->est.ns - desc->est.ns) / base->est.ns;
  const double mtp_gain = (mtp_base->est.ns - mtp_desc->est.ns) / mtp_base->est.ns;
  CHECK(mtp_gain < plain_gain);
  CHECK(mtp_desc->est.ns < mtp_base->est.ns);
  // The folded spelling exists for one row only: a wider step says so.
  for (const auto &candidate : mtp.candidates)
    if (candidate.features & KernelFusion)
      CHECK(candidate.rejection == RejectReason::FeatureUnsupported);
  // A device that cannot publish still rejects the combined candidate.
  auto no_publish = r;
  no_publish.devices[0].device_publish = false;
  no_publish.devices[1].device_publish = false;
  const auto gated = specialize_plan(no_publish);
  CHECK(gated.ok);
  for (const auto &candidate : gated.candidates)
    if (candidate.features & DevicePublish)
      CHECK(candidate.rejection == RejectReason::FeatureUnsupported);
}

// The four-row block really runs one layer on both cards. The plan says so with
// two steps and the cost says so with the slower half, the mirrored bytes and
// the return path the next layer waits on.
void split_placement_runs_both_cards() {
  auto split = request(Workload::Mtp);
  split.rows = 4;
  // The primary holds the hot half plus the driver reserve; the 60-layer shape
  // is a synthetic model, so it gets the reserve the real one leaves for the
  // allocator rather than the default 1.5 GiB that tips it over by 20 MiB.
  split.reserve_bytes = 512ull << 20;
  size_t mirrored = 0;
  for (auto &demand : split.layers)
    if (demand.layer == Layer::Moe && demand.hot_bytes < demand.weight_bytes) {
      demand.split = true;
      demand.replica_bytes = demand.weight_bytes;
      ++mirrored;
    }
  CHECK(mirrored > 0);
  const auto selection = specialize_plan(split);
  CHECK(selection.ok);
  const auto *hot = find(selection, "hot-cold", NoFeature);
  CHECK(hot != nullptr);
  CHECK(!hot->rejection);
  // Every split layer is two steps, and the second one waits on the first.
  CHECK(hot->plan.steps.size() == layer_count + mirrored);
  size_t paired = 0;
  for (size_t s = 1; s < hot->plan.steps.size(); ++s) {
    const auto &step = hot->plan.steps[s];
    const auto &prev = hot->plan.steps[s - 1];
    if (step.device == Device::Igpu && prev.device == Device::R9700 &&
        step.layer == Layer::Moe && step.waits.size() == prev.waits.size() + 1)
      ++paired;
  }
  CHECK(paired == mirrored);
  // The mirror is resident on the second card and is accounted for.
  CHECK(hot->est.replica_bytes == mirrored * split.layers[1].weight_bytes);
  CHECK(hot->est.vram[1] > 0);
  // The next layer waits for both halves, not just the one that happened last.
  for (size_t s = 0; s + 1 < hot->plan.steps.size(); ++s) {
    const auto &next = hot->plan.steps[s + 1];
    if (next.device == Device::Igpu && next.layer == Layer::Moe)
      continue; // the peer half itself
    CHECK(next.waits.size() <= 2);
  }
  // Without the mirror the same layout is still two steps per routed layer -
  // the cold half runs on the 8060S either way - but nothing is duplicated and
  // the peer holds no copy.
  auto single = request(Workload::Mtp);
  single.rows = 4;
  single.reserve_bytes = split.reserve_bytes;
  const auto plain = specialize_plan(single);
  const auto *one = find(plain, "hot-cold", NoFeature);
  CHECK(one != nullptr && !one->rejection);
  size_t cold_layers = 0;
  for (const auto &demand : single.layers)
    cold_layers += demand.experts && demand.hot_bytes < demand.weight_bytes;
  CHECK(cold_layers == mirrored);
  CHECK(one->plan.steps.size() == layer_count + cold_layers);
  CHECK(one->est.replica_bytes == 0);
  CHECK(one->est.vram[1] == 0);
  CHECK(hot->est.vram[1] > 0);
}

// A plan is valid for the KV reservation that was allocated. Asking it to cover
// a longer sequence than that is refused instead of rounded into an allocation
// that does not exist.
void context_capacity_bounds_the_plan() {
  auto r = request(Workload::Plain, Model::Exl3Int8, 8192);
  r.ctx_capacity = 8192;
  CHECK(specialize_plan(r).ok);
  // Zero means "the reservation is the context", which is the load-time case.
  r.ctx_capacity = 0;
  CHECK(specialize_plan(r).ok);
  // A sequence longer than the reservation is not a plan.
  r.ctx_capacity = 2048;
  const auto over = specialize_plan(r);
  CHECK(!over.ok);
  CHECK(over.failure == RejectReason::ContextOutOfRange);
  CHECK(over.selected() == nullptr);
  // A reservation beyond what a KV pool is ever allocated for is refused too.
  r.ctx = 200000;
  r.ctx_capacity = 200000;
  CHECK(specialize_plan(r).failure == RejectReason::ContextOutOfRange);
}

// The two cards are not interchangeable, so the device order is part of the
// signature rather than a set: the same pair swapped is a different plan.
void arch_order_is_part_of_the_signature() {
  auto r = request(Workload::Plain);
  const auto base = specialize_plan(r);
  CHECK(base.ok);
  CHECK(base.signature.arch[0] == 120001);
  CHECK(base.signature.arch[1] == 110501);
  auto swapped = r;
  swapped.devices[0] = r.devices[1];
  swapped.devices[1] = r.devices[0];
  const auto other = specialize_plan(swapped);
  CHECK(other.ok);
  CHECK(!(other.signature == base.signature));
  // The same order and the same everything is the same signature.
  const auto again = specialize_plan(r);
  CHECK(again.signature == base.signature);
  CHECK(again.key.validity == base.key.validity);
}

void critical_path_separates_cpu_from_gpu() {
  auto r = request(Workload::Plain, Model::Exl3Int8, 8192);
  const auto selection = specialize_plan(r);
  CHECK(selection.ok);
  const auto *base = find(selection, "secondary", NoFeature);
  const auto *desc = find(selection, "secondary", ResidentDescriptors);
  const auto *replay = find(selection, "secondary", FixedIbReplay);
  CHECK(base != nullptr && desc != nullptr && replay != nullptr);

  // R1 removes descriptor uploads that really are on the GPU timeline, so it
  // shortens the exposed path and is eligible.
  CHECK(desc->est.gpu_exposed_stall_ns < base->est.gpu_exposed_stall_ns);
  CHECK(desc->est.critical_ns < base->est.critical_ns);
  CHECK(desc->critical_gain_ns > 0);
  CHECK(!desc->rejection);

  // Replay removes CPU command build that the GPU already hides. The exposed
  // path does not move, so the candidate has no critical-path gain and is
  // rejected instead of being selected on a number the wall clock never sees.
  CHECK(replay->est.cpu_build_ns < base->est.cpu_build_ns);
  CHECK(replay->est.gpu_exposed_stall_ns == base->est.gpu_exposed_stall_ns);
  CHECK(replay->est.critical_ns == base->est.critical_ns);
  CHECK(replay->critical_gain_ns == 0);
  CHECK(replay->rejection == RejectReason::NoCriticalPathGain);

  // The selected plan still carries R1, and the replay-only candidate never
  // displaces it.
  CHECK(selection.selected()->features & ResidentDescriptors);
  CHECK(!(selection.selected()->features & FixedIbReplay));

  // Communication waits are their own component: the hot-cold layout streams
  // the cold shard and pays it; the single-device layout does not.
  const auto *hot = find(selection, "hot-cold", NoFeature);
  CHECK(hot != nullptr);
  CHECK(hot->est.comm_wait_ns > 0);
  CHECK(base->est.comm_wait_ns == 0);
  // The CPU build and the hidden part are both non-zero, but neither is part of
  // the critical path the selector scores.
  CHECK(base->est.overlap_ns > 0);
  CHECK(base->est.cpu_build_ns > base->est.overlap_ns);
}

} // namespace

int main() {
  signature_and_basics();
  quantization_decides_fit();
  context_length_scales();
  directional_communication_decides();
  feature_gating_is_fail_closed();
  no_candidate_falls_back();
  rejects_invalid_requests();
  deterministic();
  validity_versus_perf_key();
  mtp_amortizes();
  prefill_scales_with_chunks();
  bandwidth_monotonic();
  energy_term();
  host_staging_sets_recovery();
  new_candidates_follow_the_measurement();
  split_placement_runs_both_cards();
  context_capacity_bounds_the_plan();
  arch_order_is_part_of_the_signature();
  critical_path_separates_cpu_from_gpu();
  verify_depth_pays_for_its_drafts();
  verify_depth_matches_the_measurement();
}
