#include <linux/kfd_ioctl.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::vector<fs::path> entries(const fs::path& directory) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.is_directory()) paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

std::string read(const fs::path& file) {
    std::ifstream stream(file);
    if (!stream) throw std::runtime_error("cannot open " + file.string());
    std::string contents;
    for (std::string line; std::getline(stream, line);) contents += line + "\n";
    if (stream.bad()) throw std::runtime_error("cannot read " + file.string());
    return contents;
}

void dump(const fs::path& root, const fs::path& file) {
    std::cout << "[" << file.lexically_relative(root).string() << "]\n" << read(file);
}

void topology(const fs::path& root) {
    const auto nodes = entries(root);
    if (nodes.empty()) throw std::runtime_error("KFD topology has no nodes");
    for (const auto& node : nodes) {
        dump(root, node / "gpu_id");
        dump(root, node / "name");
        dump(root, node / "properties");
        // The kernel exposes raw heap types, byte sizes, link types and flags.
        // Preserve these values and any new properties added by the driver.
        for (const auto* group : {"mem_banks", "io_links", "p2p_links"}) {
            const auto directory = node / group;
            if (!fs::exists(directory)) continue;
            for (const auto& entry : entries(directory)) dump(root, entry / "properties");
        }
    }
}

bool version() {
    const int fd = open("/dev/kfd", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        std::cerr << "open /dev/kfd: " << std::strerror(errno) << "\n";
        return false;
    }
    kfd_ioctl_get_version_args args{};
    const int result = ioctl(fd, AMDKFD_IOC_GET_VERSION, &args);
    const int error = errno;
    close(fd);
    if (result < 0) {
        std::cerr << "AMDKFD_IOC_GET_VERSION: " << std::strerror(error) << "\n";
        return false;
    }
    std::cout << "KFD ioctl version " << args.major_version << "." << args.minor_version << "\n";
    return true;
}

} // namespace

int main() {
    try {
        topology("/sys/class/kfd/kfd/topology/nodes");
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    std::cout.flush();
    return version() ? 0 : 1;
}
