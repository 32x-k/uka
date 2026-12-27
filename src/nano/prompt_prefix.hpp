#pragma once
#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace nano {

// One request at a time, on one model instance. KV rows below the saved
// position are immutable as long as the next forward starts there or later.
// Keep restart points under one token key. In addition to the last block
// and the final hidden row, a cut inside a tile can cover a changed turn.
class PromptPrefix {
  std::vector<int> key;
  int block = 0, cut = 0;
  bool with_drafts = false;

public:
  struct Match {
    int block = 0;
    int end = 0;
    int cut = 0;
  };

  static int boundary(int count, int chunk) {
    return count > chunk ? ((count - 1) / chunk) * chunk : 0;
  }

  // Tekken user sections start with [INST] (3). Leave that delimiter
  // available as the draft lookahead even if the first word changes.
  // For a single long message favor edits near the end. Align relative
  // to the restored position so an interior scan has >=16 history rows.
  static int edit_point(std::span<const int> ids, int base, int boundary) {
    auto last = std::find(ids.rbegin(), ids.rend(), 3);
    int target = last == ids.rend() ? 0 : int(last.base() - ids.begin()) - 1;
    if (target < 128) {
      target = int(ids.size()) - 64;
      if (target < std::max(base, boundary) + 64)
        return 0;
    }
    if (target < base + 16)
      return 0;
    int aligned = base + (target - base) / 16 * 16;
    return aligned == boundary ? 0 : aligned;
  }

  // Consume the key before any forward can overwrite the underlying rows.
  // Only a successful prefill can publish a replacement.
  Match take(std::span<const int> ids, bool drafts) {
    Match hit;
    if (!key.empty() && drafts == with_drafts) {
      auto shared = std::mismatch(key.begin(), key.end(), ids.begin(), ids.end());
      const int n = int(shared.first - key.begin());
      // A draft row embeds the next token. At the earlier boundary that
      // lookahead must match. The endpoint has no last draft row yet.
      if (ids.size() > size_t(block) && n >= block + int(drafts))
        hit.block = block;
      if (ids.size() > size_t(cut) && n >= cut + int(drafts))
        hit.cut = cut;
      if (shared.first == key.end())
        hit.end = n;
    }
    key.clear();
    return hit;
  }

  void remember(std::span<const int> ids, int chunk, bool drafts) {
    remember_at(ids, boundary(int(ids.size()), chunk), drafts);
  }

  void remember_at(std::span<const int> ids, int end, bool drafts, int edit = 0) {
    block = end > 0 && size_t(end) < ids.size() ? end : 0;
    cut = edit > 0 && size_t(edit) < ids.size() ? edit : 0;
    key.assign(ids.begin(), ids.end());
    with_drafts = drafts;
  }
};

// The decoder consumes every emitted ID except the latest prediction.
// Only a strict extension can reuse all live rows and still compute the
// new request's own first token. Use complete token IDs, not decoded text.
class CommittedPrompt {
  std::vector<int> key;

public:
  void clear() { key.clear(); }
  bool matches(std::span<const int> ids, int position) const {
    return position > 0 && key.size() == size_t(position) &&
           ids.size() > key.size() &&
           std::equal(key.begin(), key.end(), ids.begin());
  }
  void remember(std::span<const int> prompt, std::span<const int> reply,
                int position) {
    clear();
    if (prompt.empty() || reply.empty() || position <= 0 ||
        prompt.size() + reply.size() - 1 != size_t(position))
      return;
    key.reserve(size_t(position));
    key.assign(prompt.begin(), prompt.end());
    key.insert(key.end(), reply.begin(), reply.end() - 1);
  }
};

} // namespace nano
