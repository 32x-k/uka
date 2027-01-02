#pragma once
#include <cstddef>
#include <memory>
#include <string>

namespace uka::glimmer::gpu {
struct Pclq;
std::shared_ptr<Pclq> load_pclq(const std::string &path, bool dense, size_t &bytes,
                                std::string &error);
// All launches use hipStreamPerThread, including inside graph capture.
void project(Pclq &, int index, const float *x, float *y, int count);
// True if the O/down projection consumed the gate in its first rotation.
bool project_gated(Pclq &, int index, const float *x, const float *other, float *y, int rows);
void project_qkvg(Pclq &, int index, const float *x, float *q, float *k, float *v,
                  float *gate, int count, bool kv_only);
void project_gate_up(Pclq &, int index, const float *x, float *gate, float *up, int count);
} // namespace uka::glimmer::gpu
