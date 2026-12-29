#include "serve.hpp"
#include "uka/image.hpp"
#include <iostream>

using namespace nano;

template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted invalid Nano image input");
}

constexpr auto red = "data:image/ppm;base64,UDYKMSAxCjI1NQr/AAA=";
constexpr auto blue = "data:image/ppm;base64,UDYKMSAxCjI1NQoAAP8=";

int main(int argc, char **argv) try {
  require(argc == 1 || argc == 3);
  auto image = vision::inline_image(2, red);
  require(image.media.rgb == std::vector<uint8_t>({255, 0, 0}));
  for (auto url : {"https://example.org/file.png", "data:video/mp4;base64,AAAA",
                   "data:image/png;base64,AAAA", "data:image/ppm;base64,!!!!",
                   "data:image/png;base64,WVVWNE1QRUcyCg=="})
    rejects([&] { vision::inline_image(0, url); });

  vision::Config missing{{}, "missing-vision-weights"};
  std::vector<int> ids{1, 3, 42, 4};
  auto original = ids;
  require(vision::prepare(missing, ids, {}, 4).empty() && ids == original);
  rejects([&] { vision::prepare(missing, ids, {image}, 6); });
  require(ids == original);
  if (argc == 1)
    return 0;

  Tekken t(std::string(argv[1]) + "/tekken.json");
  const std::string prefix =
      R"({"stream":true,"max_tokens":1,"messages":[{"role":"user","content":)";
  const std::string suffix = "}]}";
  http::Request plain(t, prefix + R"("Hello")" + suffix, 64, {}, &missing);
  require(plain.ids == t.chat("Hello") && plain.injections.empty());
  auto text = R"({"type":"text","text":"Hello"})";
  http::Request parts(t, prefix + "[" + text + "]" + suffix, 64, {}, &missing);
  require(parts.ids == plain.ids && parts.injections.empty());
  for (auto bad :
       {R"({"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}})",
        R"({"type":"image_url","image_url":"data:video/mp4;base64,AAAA"})",
        R"({"type":"image_url","image_url":{}})"})
    rejects(
        [&] { http::Request r(t, prefix + "[" + bad + "]" + suffix, 64, {}, &missing); });

  vision::Config config{argv[1], {}};
  auto body = prefix + R"([{"type":"image_url","image_url":{"url":")" + red + R"("}},)" +
              text + R"(,{"type":"image_url","image_url":")" + blue + R"("}])" + suffix;
  http::Request r(t, body, 64, {}, &config);
  auto expected = plain.ids;
  expected.insert(expected.end() - 2, {10, 13});
  expected.insert(expected.end() - 1, {10, 13});
  require(r.stream && r.ids == expected && r.injections.size() == 2 &&
          uka::valid_injections(r.injections, int(expected.size()), D));
  auto &a = r.injections[0], &b = r.injections[1];
  require(a.start_pos == int(expected.size()) - 6 && b.start_pos == a.start_pos + 3 &&
          a.n_tokens == 1 && b.n_tokens == 1 && a.embeds != b.embeds);
  for (const auto &row : r.injections) {
    require(std::ranges::all_of(row.embeds, [](float x) { return std::isfinite(x); }));
    std::cout << "offset=" << row.start_pos << " width=" << row.embeds.size() << " norm="
              << std::sqrt(std::inner_product(row.embeds.begin(), row.embeds.end(),
                                              row.embeds.begin(), 0.0))
              << std::endl;
  }
  auto cli = t.cli_chat("Hello", {});
  auto rows = vision::prepare({{}, argv[2]}, cli, {image}, 6);
  require(cli == std::vector<int>({1, 3, 10, 13, 21424, 4}) && rows.size() == 1 &&
          rows[0].start_pos == 2 && rows[0].embeds == a.embeds);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
