#include "pclq.hpp"
#include <iostream>
#include <string_view>
namespace uka::glimmer::gpu {
void audit_prefill(Pclq &, const std::string &, bool);
}
int main(int argc, char **argv) try {
    const bool z2_reference = argc == 3 && std::string_view(argv[2]) == "--z2-reference";
    if (argc != 2 && !z2_reference)
        return 2;
    std::string error;
    size_t bytes = 0;
    auto model = uka::glimmer::gpu::load_pclq(argv[1], false, bytes, error);
    if (!model) {
        std::cerr << error << std::endl;
        return 1;
    }
    audit_prefill(*model, argv[1], z2_reference);
    std::cout << "verified 416 projections, 17 and 65 prefill rows + 2/4/8 verify "
                 "rows and eligible 16-row WMMA, bytes="
              << bytes << std::endl;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
