#pragma once
// The commit rule of one MTP round, shared by the device model and the CPU
// test so the end-of-sequence stop is pinned without a GPU.
//
// One round feeds the last committed token plus three drafts to a four row
// Verify block. The matching prefix is committed: row 0 always, then one row
// per draft that the target reproduced. The loop stops at the first mismatch,
// at four rows, or at an end-of-sequence token the target itself produced. The
// last one is the rule that keeps a round from running past the end of the
// answer: the token after EOS is never generated, so a round that commits EOS
// as its first row commits exactly one row and the decode loop's own EOS test
// sees it.
#include <span>

namespace nano {

// target: the four target rows, drafts: the four fed/drafted ids (drafts[0] is
// the token that was fed, so the first comparison is target[0] == drafts[1]).
// eos < 0 disables the stop, which is what --repeat-check and --fixed-count
// want. Returns 1..rows.
inline int commit_count(const int *target, const int *drafts, int rows, int eos,
                        bool repeat) {
  if (rows <= 0)
    return 0;
  int n = 1;
  while (n < rows) {
    // The row that was just committed ends the answer: nothing after EOS is
    // generated, so a round whose first row is EOS commits exactly one row and
    // the decode loop's own EOS test sees it.
    if (!repeat && eos >= 0 && target[n - 1] == eos)
      break;
    if (target[n - 1] != drafts[n])
      break;
    ++n;
  }
  return n;
}

} // namespace nano
