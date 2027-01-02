// KRT's Frame verifies the archive reference and scalar INT32 dot products.
#include "frame.hpp"
#include "plans.hpp"
#include "check.hpp"
#include "pclq_z2.hpp"

template <int B> void convert(Frame &frame, const fs::path &root, bool rdna4) {
    auto &c = *frame.ptr;
    Factory f(c);
    Schedule plan(rdna4, c.n, c.k, true, 0);
    auto op = plan.hybrid<B>(f, "hybrid");
    require(f.fits(op.index), "hybrid exceeds budget");
    Input input(c.x, c.n, c.k, c.b);
    Dev<U> debug(c.dense.size());
    auto write = [&](const Action &action, string suffix) {
        auto &blob = f.blobs.at(action.index);
        if (suffix == ".z2") {
            z2::encode(blob);
            z2::validate(blob);
            if (frame.idx == 0) {
                // A corrupted exception count must fail before upload.
                blob.v[30] ^= 1;
                bool rejected = false;
                try {
                    z2::validate(blob);
                } catch (const runtime_error &) {
                    rejected = true;
                }
                require(rejected, "Z2 malformed directory accepted");
                blob.v[30] ^= 1;
            }
        }
        Uploaded device(blob, true);
        auto run = suffix == ".z2" ? z2::action<B>(action.index) : action;
        trace_action(c, plan.policy, run, device.view, input, debug);
        ofstream out(root / (to_string(frame.idx) + suffix), ios::binary);
        out.exceptions(ios::badbit | ios::failbit);
        out.write(reinterpret_cast<const char *>(blob.v.data()), blob.bytes());
        out.close();
    };
    write(op, ".hy7");
    if (frame.overlay)
        write(op, ".z2");
    auto pick = plan.policy.core<B>(true);
    write(dense_action("dense", f.dense(pick.shape), pick.run), ".i8");
}

int main(int argc, char **argv) try {
    require(argc == 2, "expected output directory");
    hipDeviceProp_t props{};
    H(hipGetDeviceProperties(&props, 0));
    string arch(props.gcnArchName);
    require(arch.starts_with("gfx1201") || arch.starts_with("gfx1151"), "architecture");
    int i = 0;
    for (;;) {
        Frame frame;
        if (!frame.read(i))
            break;
        require(i < 416 && frame.layer == i / 8 && frame.id == i % 8, "projection order");
        if (frame.ptr->b == 64)
            convert<64>(frame, argv[1], arch.starts_with("gfx1201"));
        else {
            require(frame.ptr->b == 128, "block");
            convert<128>(frame, argv[1], arch.starts_with("gfx1201"));
        }
        ack(i++);
    }
    require(i == 416, "incomplete model");
    done(i);
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
