#include "uka/image.hpp"
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#ifdef UKA_PNG
#include <png.h>
#endif
#ifdef UKA_TURBOJPEG
#include <turbojpeg.h>
#endif

namespace uka::mm {
std::vector<uint8_t> decode_base64(const std::string &in) {
    static constexpr int8_t kLut[256] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63,
        52, 53, 54, 55, 56, 57, 58, 59, 60, 61, -1, -1, -1, -1, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,
        7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, -1,
        -1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=')
            break;
        int8_t d = kLut[c];
        if (d < 0)
            continue;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

size_t inline_image_base64_payload_pos(const std::string &url) {
    static constexpr char kPrefix[] = "data:image/";
    constexpr size_t prefix_len = sizeof(kPrefix) - 1;
    if (url.rfind(kPrefix, 0) != 0)
        return std::string::npos;
    const size_t marker = url.find(";base64,", prefix_len);
    if (marker == std::string::npos)
        return std::string::npos;
    return marker + 8;
}

bool parse_ppm_p6(const uint8_t *data, size_t len, std::vector<uint8_t> &rgb, int &w, int &h) {
    if (len < 2 || data[0] != 'P' || data[1] != '6')
        return false;
    try {
        auto image = mm::decode({data, len});
        rgb = std::move(image.rgb);
        w = image.width;
        h = image.height;
        return true;
    } catch (const std::invalid_argument &) {
        return false;
    }
}

bool decode_image_via_ffmpeg(const std::string &path, std::vector<uint8_t> &rgb, int &w, int &h,
                             std::string &err) {
    // Quote path safely for shell
    std::string safe;
    safe.reserve(path.size() + 8);
    safe.push_back('\'');
    for (char c : path) {
        if (c == '\'')
            safe += "'\\''";
        else
            safe.push_back(c);
    }
    safe.push_back('\'');
    std::string cmd = "ffmpeg -v error -i " + safe + " -frames:v 1 -f image2pipe -vcodec ppm -";
    FILE *fp = ::popen(cmd.c_str(), "r");
    if (!fp) {
        err = "Failed to invoke ffmpeg for image decoding";
        return false;
    }
    std::vector<uint8_t> ppm;
    uint8_t buf[16384];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        ppm.insert(ppm.end(), buf, buf + n);
    }
    int rc = ::pclose(fp);
    if (rc != 0 || ppm.empty()) {
        err = "ffmpeg failed to decode image: " + path;
        return false;
    }
    if (!parse_ppm_p6(ppm.data(), ppm.size(), rgb, w, h)) {
        err = "Failed to parse decoded PPM stream from ffmpeg";
        return false;
    }
    return true;
}

Media still_image(std::span<const uint8_t> data) {
    if (data.empty())
        throw std::invalid_argument("empty image");
    std::string_view bytes(reinterpret_cast<const char *>(data.data()), data.size());
    if (bytes.starts_with("P6"))
        return decode(data);
    const bool png = bytes.starts_with("\x89PNG\r\n\x1a\n");
    const bool jpeg = bytes.starts_with("\xff\xd8\xff");
    const bool webp = bytes.starts_with("RIFF") && bytes.size() >= 12 && bytes.substr(8, 4) == "WEBP";
    if (!png && !jpeg && !webp)
        throw std::invalid_argument("expected a still PNG, JPEG, WebP or P6 PPM image");
    Media image{Kind::Image, 0, 0, 0, {}};
    [[maybe_unused]] auto allocate = [&](int w, int h) {
        if (w <= 0 || h <= 0 || size_t(w) * h > 32u * 1024 * 1024)
            throw std::invalid_argument("invalid or oversized image");
        image.width = w;
        image.height = h;
        image.rgb.resize(size_t(w) * h * 3);
    };
#ifdef UKA_PNG
    if (png) {
        png_image input{};
        input.version = PNG_IMAGE_VERSION;
        std::unique_ptr<png_image, decltype(&png_image_free)> guard(&input, png_image_free);
        if (!png_image_begin_read_from_memory(&input, data.data(), data.size()))
            throw std::invalid_argument("invalid PNG");
        allocate(input.width, input.height);
        input.format = PNG_FORMAT_RGB;
        if (!png_image_finish_read(&input, nullptr, image.rgb.data(), 0, nullptr))
            throw std::invalid_argument("invalid PNG pixels");
        return image;
    }
#endif
#ifdef UKA_TURBOJPEG
    if (jpeg) {
        std::unique_ptr<void, decltype(&tjDestroy)> decoder(tjInitDecompress(), tjDestroy);
        int w, h, subsampling, space;
        if (!decoder ||
            tjDecompressHeader3(decoder.get(), data.data(), data.size(), &w, &h, &subsampling, &space))
            throw std::invalid_argument("invalid JPEG");
        allocate(w, h);
        if (tjDecompress2(decoder.get(), data.data(), data.size(), image.rgb.data(), w, 0, h, TJPF_RGB, 0))
            throw std::invalid_argument("invalid JPEG pixels");
        return image;
    }
#endif
    // Only pass a local, anonymous file containing recognized image bytes.
    struct File {
        int fd = memfd_create("uka-image", MFD_CLOEXEC);
        ~File() {
            if (fd >= 0)
                close(fd);
        }
    } file;
    if (file.fd < 0 || write(file.fd, data.data(), data.size()) != ssize_t(data.size()))
        throw std::runtime_error("cannot stage image");
    std::string error;
    if (!decode_image_via_ffmpeg("/proc/" + std::to_string(getpid()) + "/fd/" + std::to_string(file.fd),
                                 image.rgb, image.width, image.height, error))
        throw std::invalid_argument("cannot decode image with ffmpeg");
    return image;
}
} // namespace uka::mm
