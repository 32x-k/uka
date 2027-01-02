#pragma once

template <int Rows, bool Audit = false>
void gated_rank(Batch &batch, Projection &p, const float *x, const float *other, float *y,
                signed char *recovered = nullptr) {
    const auto &v = p.weights.view;
    auto &s = *p.scratch;
    if (p.policy.down) {
        const dim3 grid(39, Rows);
        rotate_down<<<grid, 128>>>(v.h, x, other, batch.h.p);
        rotate_batch<128, true><<<grid, 128>>>(v.h, x, batch.h.p, batch.q.p, batch.sc.p, s.k);
    } else {
        rotate_pair<128, Rows, true><<<Rows, 1024>>>(v.h, nullptr, nullptr, nullptr, x, other,
                                                     batch.q.p, batch.sc.p);
    }
    if constexpr (Rows == 4) {
        launch_verify_fused<128, Audit>(batch, p, y, recovered);
    } else {
        if (p.wave)
            return wave_z2::launch<128, Audit>(p, reinterpret_cast<const U *>(batch.q.p),
                                               batch.sc.p, batch.partial.p, y);
        auto run = [&]<int P, bool Nt>() {
            row_fused<128, 7, 8, P, false, Nt, Audit, false>
                <<<s.n / 32, 64 * P, s.nb * 64 * sizeof(int)>>>(
                    v.row(), v.h, reinterpret_cast<const U *>(batch.q.p), batch.sc.p,
                    batch.partial.p, y, s.nb, nullptr);
        };
        if (p.policy.down)
            run.template operator()<16, false>();
        else
            run.template operator()<8, true>();
    }
}

bool project_gated(Pclq &model, int index, const float *x, const float *other, float *y, int rows) {
    auto &p = *model.layers.at(index);
    if (p.wave && rows != 1 && rows != 4 && !use_wide_wmma(p, rows) &&
        !(rows <= Batch::limit && paired_prefill(p, rows)))
        return false;
    if ((!p.wave && p.weights.view.codec != Rank) ||
        (index % 8 != 4 && index % 8 != 7))
        return false;
    if (rows == 1)
        gated_rank<1>(*model.batch, p, x, other, y);
    else if (rows == 4)
        gated_rank<4>(*model.batch, p, x, other, y);
    else if (rows == 8 || rows == 16) {
        if (rows == 8)
            verify_wide<8>(*model.batch, p, x, y, nullptr, nullptr, other);
        else
            verify_wide<16>(*model.batch, p, x, y, nullptr, nullptr, other);
    } else if (rows <= Batch::limit && paired_prefill(p, rows)) {
        auto &batch = *model.batch;
        const U *a = p.weights.view.h;
        if (p.policy.down) {
            const dim3 grid(39, rows);
            rotate_down<<<grid, 128>>>(a, x, other, batch.h.p);
            rotate_batch<128, true><<<grid, 128>>>(a, x, batch.h.p, batch.q.p, batch.sc.p, 19968);
        } else {
            rotate_pair<128, 0, true><<<rows, 256>>>(a, nullptr, nullptr, nullptr, x, other,
                                                      batch.q.p, batch.sc.p);
        }
        finish_prefill<128>(batch, p, y, rows);
    } else {
        return false;
    }
    return true;
}
