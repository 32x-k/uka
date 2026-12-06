#include "hsaco_audit.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace {

std::vector<std::byte> read_binary(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path);
  std::vector<char> bytes(std::istreambuf_iterator<char>(input), {});
  std::vector<std::byte> out(bytes.size());
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

void usage(const char *program) {
  std::cerr << "usage: " << program << " [--json OUT] MANIFEST\n"
            << "manifest rows: target<TAB>source<TAB>hsaco-path\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string json_path;
  std::string manifest_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    } else if (arg == "--help") {
      usage(argv[0]);
      return 0;
    } else if (manifest_path.empty()) {
      manifest_path = arg;
    } else {
      usage(argv[0]);
      return 2;
    }
  }
  if (manifest_path.empty()) {
    usage(argv[0]);
    return 2;
  }

  std::ifstream manifest(manifest_path);
  if (!manifest) {
    std::cerr << "cannot open manifest " << manifest_path << '\n';
    return 2;
  }

  std::vector<uka::amd::HsacoAudit> audits;
  std::vector<std::vector<std::byte>> storage;
  std::string line;
  size_t line_number = 0;
  while (std::getline(manifest, line)) {
    ++line_number;
    if (line.empty() || line[0] == '#')
      continue;
    const auto first = line.find('\t');
    const auto second = first == std::string::npos ? std::string::npos
                                                   : line.find('\t', first + 1);
    if (first == std::string::npos || second == std::string::npos) {
      std::cerr << manifest_path << ':' << line_number << ": malformed row\n";
      return 2;
    }
    const std::string target = line.substr(0, first);
    const std::string source = line.substr(first + 1, second - first - 1);
    const std::string path = line.substr(second + 1);
    try {
      storage.push_back(read_binary(path));
      auto audit = uka::amd::audit_hsaco(storage.back(), target, true);
      audit.path = path;
      audit.source = source;
      audits.push_back(std::move(audit));
    } catch (const std::exception &error) {
      std::cerr << path << ": " << error.what() << '\n';
      return 2;
    }
  }

  const std::string json = uka::amd::hsaco_audit_json(audits);
  if (!json_path.empty()) {
    std::ofstream output(json_path);
    if (!output) {
      std::cerr << "cannot write " << json_path << '\n';
      return 2;
    }
    output << json;
  } else {
    std::cout << json;
  }
  return 0;
}
