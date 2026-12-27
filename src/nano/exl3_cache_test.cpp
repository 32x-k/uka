// Optional two-device test with a real EXL3 checkpoint. Compare live GPU bytes
// after chunked prefill and mixed decode to teacher-forced one-row prefill.
#include "exl3_checkpoint.hpp"
#include "exl3_model.hpp"

using namespace nano;

static std::vector<byte> snapshot(Exl3Model &m) {
  std::vector<byte> bytes;
  m.sync(0);
  auto append = [&](auto *src, size_t count) {
    const size_t offset = bytes.size(), n = count * sizeof(*src);
    bytes.resize(offset + n);
    HIP(hipMemcpy(bytes.data() + offset, src, n, hipMemcpyDeviceToHost));
  };
  require(m.long_ctx && m.long_buf.cache.rows && m.long_buf.draft_rows);
  for (int i = 0; i < 8; ++i)
    append(m.long_buf.cache.rows + size_t(i) * m.limit, m.position);
  append(m.long_buf.draft_rows, m.position - 1);
  append(m.dcarry, D);
  append(m.state + m.live_slot * m.state_size, m.state_size);
  constexpr size_t bank = 32 * 3 * Conv4::width;
  append(m.conv_banks + m.conv_live * bank, bank);
  return bytes;
}

int main(int argc, char **argv) {
  require(argc == 2);
  Exl3Checkpoint ck(argv[1]);
  Exl3Model m(ck, true, 16896, nullptr, hcp::Mode::Dispatch);
  std::vector<int> prompt(Exl3Model::chunk + 7);
  std::iota(prompt.begin(), prompt.end(), 100);
  auto reset = [&](int poison) {
    m.reset();
    HIP(hipMemset(m.long_buf.draft_rows, poison, m.limit * sizeof(DraftRow)));
  };
  reset(0x55);
  std::vector<int> ids{m.prefill(prompt)};
  auto before = snapshot(m);
  m.plain_step(ids, 8, true);
  m.depth = 3;
  m.verify(ids, true, 7);
  auto after = snapshot(m);

  // Distinct poison exposes missing writes even if the allocation is reused.
  m.serial = true;
  reset(0xaa);
  require(m.prefill(prompt) == ids.front());
  require(snapshot(m) == before);
  prompt.insert(prompt.end(), ids.begin(), ids.end() - 1);
  reset(0xcc);
  require(m.prefill(prompt) == ids.back());
  require(snapshot(m) == after);

  // Build the reference once, extending with known tokens instead of guesses.
  // No chunk slicing or draft_inputs call participates in this reference.
  constexpr int lengths[]{255, 256, 257, 511, 512, 513, 1023, 1024, 1025};
  prompt.resize(1025);
  std::iota(prompt.begin(), prompt.end(), 1000);
  reset(0x33);
  int next = m.prefill(std::span(prompt).first(1));
  std::vector<std::pair<int, std::vector<byte>>> refs;
  for (int n : lengths) {
    while (m.position < n)
      next = m.forward<1>({prompt[m.position]})[0];
    refs.emplace_back(next, snapshot(m));
  }
  m.serial = false;
  for (size_t i = 0; i < std::size(lengths); ++i) {
    reset(0x99);
    require(m.prefill(std::span(prompt).first(lengths[i])) == refs[i].first);
    require(snapshot(m) == refs[i].second);
    std::printf("matched %d rows\n", lengths[i]);
  }

  // Decode into the suffix before extending the prompt by just one token.
  // The endpoint restores both recurrent banks and rebuilds one draft KV.
  m.enable_prefix_reuse();
  m.reset();
  auto prefix = std::span(prompt).first(1024);
  require(m.prefill_prompt(prefix, false) == refs[7].first);
  require(m.reused_tokens == 0 && snapshot(m) == refs[7].second);
  ids = {refs[7].first};
  m.plain_step(ids, 8, true);
  m.depth = 3;
  m.verify(ids, true, 7);
  m.reset();
  require(m.prefill_prompt(prompt, false) == refs[8].first);
  require(m.reused_tokens == 1024);
  require(snapshot(m) == refs[8].second);
  m.reset();
  require(m.prefill_prompt(prompt, false) == refs[8].first);
  require(m.reused_tokens == 1025 && snapshot(m) == refs[8].second);
  // Only the lookahead changes. The last cached draft KV must be rebuilt
  // from the earlier interior snapshot, not the 1024-row checkpoint.
  ++prompt[1024];
  m.reset();
  int branch = m.prefill_prompt(prompt, false);
  require(m.reused_tokens == 960);
  auto changed = snapshot(m);
  m.serial = true;
  reset(0x5a);
  require(m.prefill(prompt) == branch && snapshot(m) == changed);

  // Continue after a mixed turn, including a Verify that rotated the live
  // banks. Change the as-yet unconsumed prediction and save an unaligned
  // checkpoint. Both the live and restored paths must rebuild its draft KV.
  m.serial = false;
  m.reset();
  ids = {m.prefill_prompt(prompt, false)};
  m.plain_step(ids, 8, true);
  m.depth = 3;
  m.verify(ids, true, 7);
  const int committed = m.position;
  require(m.live_slot != 0 && m.conv_live != 0);
  m.remember_answer(prompt, ids);
  prompt.insert(prompt.end(), ids.begin(), ids.end() - 1);
  prompt.push_back(ids.back() ^ 1);
  prompt.insert(prompt.end(), Exl3Model::chunk + 6, 1501);
  m.reset(prompt);
  int continuation = m.prefill_prompt(prompt, false);
  require(m.reused_tokens == committed);
  auto live = snapshot(m);
  m.reset();
  require(m.prefill_prompt(prompt, false) == continuation);
  require(m.reused_tokens == int(prompt.size()) && snapshot(m) == live);
  // A changed final token must still find the unaligned rollback point,
  // even after a complete endpoint hit.
  ++prompt.back();
  m.reset();
  m.prefill_prompt(prompt, false);
  require(m.reused_tokens == committed + Exl3Model::chunk);
  --prompt.back();
  m.reset();
  require(m.prefill_prompt(prompt, false) == continuation);
  require(m.reused_tokens == committed + Exl3Model::chunk);
  require(snapshot(m) == live);
  m.serial = true;
  reset(0xa5);
  require(m.prefill(prompt) == continuation && snapshot(m) == live);
}
