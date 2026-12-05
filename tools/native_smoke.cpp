#include "native.hpp"
#include <fstream>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>
int main(int argc, char **argv) {
  std::string_view filter = argc == 2 ? argv[1] : "";
  if (argc > 2 ||
      (!filter.empty() && filter != "gfx1151" && filter != "gfx1201"))
    return 2;
  int result = 0;
  for (unsigned target : {120001u, 110501u}) {
    if (!filter.empty() && filter != (target == 120001 ? "gfx1201" : "gfx1151"))
      continue;
    bool found = false;
    for (auto &node : std::filesystem::directory_iterator(
             "/sys/class/kfd/kfd/topology/nodes")) {
      std::ifstream in(node.path() / "properties");
      std::string key;
      uint64_t value;
      while (in >> key >> value)
        if (key == "gfx_target_version" && value == target) {
          found = true;
          auto child = fork();
          if (child < 0)
            return 1;
          if (child == 0) {
            alarm(20);
            uka::amd::Recorder history;
            int rc = 0;
            try {
              uka::amd::smoke(node.path(), history);
            } catch (const std::exception &error) {
              std::cerr << error.what() << '\n';
              rc = 1;
            }
            for (auto &e : history.snapshot())
              std::cerr << e.sequence << " gpu=" << e.gpu << " gfx=" << e.arch
                        << " queue=" << e.queue << " action=" << int(e.action)
                        << " address=" << e.address << " value=" << e.value
                        << " completed=" << e.completed << " ns=" << e.nanos
                        << '\n';
            _exit(rc);
          }
          int status;
          if (waitpid(child, &status, 0) != child || !WIFEXITED(status) ||
              WEXITSTATUS(status))
            result = 1;
        }
    }
    if (!found)
      return 1;
  }
  return result;
}
