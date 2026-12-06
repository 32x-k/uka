#pragma once

#include <array>
#include <cstdint>
#include <iomanip>
#include <openssl/sha.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>

namespace p2work {

inline std::string sha256_hex(std::span<const uint32_t> words) {
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  if (!SHA256(reinterpret_cast<const unsigned char *>(words.data()),
              words.size_bytes(), digest.data()))
    throw std::runtime_error("SHA-256 failed");
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (const unsigned char byte : digest)
    out << std::setw(2) << unsigned(byte);
  return out.str();
}

} // namespace p2work
