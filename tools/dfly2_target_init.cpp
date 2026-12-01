// CPU-only target QSA exporter. Uses the same dequantizer as shared_head export.
#include "uka/dfly2_export.hpp"
#include "uka/gguf.hpp"
#include <json-c/json.h>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

struct Item {
    std::string name, source, file, quant, hash;
    int layer;
    uint64_t rows, cols, offset;
    bool vector;
    std::vector<uint16_t> data;
};

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s MODEL_GGUF_OR_DIR OUTPUT.safetensors\n", argv[0]); return 2; }
    uka::GgufModel model;
    std::string err;
    if (!model.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<Item> items;
    uint64_t offset = 0;
    const char* names[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"};
    const int layers[] = {15, 31, 47};
    for (int layer : layers) for (int kind = 0; kind < 6; ++kind) {
        const char* name = names[kind];
        Item x{};
        x.layer = layer;
        x.name = x.source = "blk." + std::to_string(layer) + "." + name;
        const auto* t = model.find(x.source);
        if (!t || (t->ndims != 1 && t->ndims != 2) || t->shard_idx >= model.shards().size()) {
            std::fprintf(stderr, "missing or invalid tensor %s\n", x.source.c_str()); return 1;
        }
        x.vector = t->ndims == 1;
        x.cols = t->dims[0]; x.rows = x.vector ? 1 : t->dims[1]; x.offset = offset;
        const uint64_t rows[] = {12288, 512, 512, 2560, 1, 1};
        const uint64_t cols[] = {2560, 2560, 2560, 6144, 256, 256};
        if (x.rows != rows[kind] || x.cols != cols[kind] || x.vector != (kind >= 4)) {
            std::fprintf(stderr, "invalid shape for %s\n", x.source.c_str()); return 1;
        }
        x.file = model.shards()[t->shard_idx].path;
        x.quant = uka::quant_spec(t->type).name;
        x.data.resize(x.rows * x.cols);
        if (!uka::dfly2_dequantize_to_u16(t->type, t->ptr, x.rows, x.cols, false, x.data.data(), err)) {
            std::fprintf(stderr, "%s: %s\n", x.source.c_str(), err.c_str()); return 1;
        }
        char hash[65];
        if (!uka::dfly2_sha256_hex(x.data.data(), x.data.size() * 2, hash)) return 1;
        x.hash = hash; offset += x.data.size() * 2;
        items.push_back(std::move(x));
    }
    json_object* root = json_object_new_object();
    json_object* meta = json_object_new_object();
    json_object_object_add(meta, "format", json_object_new_string("dfly2_target_init_v1"));
    for (const auto& x : items) {
        json_object* prov = json_object_new_object();
        json_object_object_add(prov, "source_file", json_object_new_string(x.file.c_str()));
        json_object_object_add(prov, "source_tensor", json_object_new_string(x.source.c_str()));
        json_object_object_add(prov, "source_layer", json_object_new_int(x.layer));
        json_object_object_add(prov, "source_quant_type", json_object_new_string(x.quant.c_str()));
        json_object_object_add(prov, "sha256", json_object_new_string(x.hash.c_str()));
        json_object_object_add(meta, x.name.c_str(), json_object_new_string(json_object_to_json_string_ext(prov, JSON_C_TO_STRING_PLAIN)));
        json_object_put(prov);
        json_object* entry = json_object_new_object();
        json_object_object_add(entry, "dtype", json_object_new_string("F16"));
        json_object* shape = json_object_new_array();
        if (!x.vector) json_object_array_add(shape, json_object_new_int64(x.rows));
        json_object_array_add(shape, json_object_new_int64(x.cols));
        json_object_object_add(entry, "shape", shape);
        json_object* offsets = json_object_new_array();
        json_object_array_add(offsets, json_object_new_int64(x.offset));
        json_object_array_add(offsets, json_object_new_int64(x.offset + x.data.size() * 2));
        json_object_object_add(entry, "data_offsets", offsets);
        json_object_object_add(root, x.name.c_str(), entry);
    }
    json_object_object_add(root, "__metadata__", meta);
    std::string header = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    json_object_put(root);
    header.append((8 - header.size() % 8) % 8, ' ');
    FILE* out = std::fopen(argv[2], "wb");
    if (!out) { std::perror(argv[2]); return 1; }
    uint64_t n = header.size();
    bool ok = std::fwrite(&n, 1, 8, out) == 8 && std::fwrite(header.data(), 1, n, out) == n;
    for (const auto& x : items) if (ok) ok = std::fwrite(x.data.data(), 2, x.data.size(), out) == x.data.size();
    if (std::fclose(out)) ok = false;
    if (!ok) { std::fprintf(stderr, "write failed\n"); return 1; }
    std::fprintf(stderr, "exported %zu tensors to %s\n", items.size(), argv[2]);
    return 0;
}
