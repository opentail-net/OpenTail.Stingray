// CPU reference for a pair of raw RGB24 256x256 LFM3 video frames.
// Build against the pinned llama.cpp mtmd and llama libraries.
#include "llama.h"
#include "mtmd.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 6 && argc != 7) {
        std::fprintf(stderr, "usage: ref <text.gguf> <mmproj.gguf> <first.rgb> <second.rgb> <output.f32> [--still]\n");
        return 2;
    }
    const bool still = argc == 7 && std::string(argv[6]) == "--still";
    constexpr size_t bytes = 256 * 256 * 3;
    std::vector<unsigned char> first(bytes), second(bytes);
    std::ifstream a(argv[3], std::ios::binary), b(argv[4], std::ios::binary);
    if (!a.read((char *) first.data(), bytes) || !b.read((char *) second.data(), bytes)) return 3;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 4;
    auto cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.warmup = false;
    cp.n_threads = 4;
    cp.print_timings = false;
    auto * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { llama_model_free(model); return 5; }
    auto * x = mtmd_bitmap_init(256, 256, first.data());
    auto * y = mtmd_bitmap_init(256, 256, second.data());
    mtmd_bitmap_set_mergeable(x, true);
    mtmd_bitmap_set_mergeable(y, true);
    mtmd_bitmap_set_is_video(x, true);
    mtmd_bitmap_set_is_video(y, true);
    mtmd_input_part px{nullptr, x}, py{nullptr, y};
    const mtmd_input_part * parts[] = {&px, &py};
    auto * chunks = mtmd_input_chunks_init();
    int status = mtmd_tokenize_from_parts(ctx, chunks, parts, still ? 1 : 2, false);
    int images = 0;
    if (status == 0) {
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const auto * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            ++images;
            size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
            if (rows != 64 || mtmd_encode_chunk(ctx, chunk) != 0) { status = 6; break; }
            std::ofstream output(argv[5], std::ios::binary);
            output.write((const char *) mtmd_get_output_embd(ctx), rows * 2048 * sizeof(float));
            if (!output) status = 7;
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(x);
    mtmd_bitmap_free(y);
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return status != 0 ? status : images == 1 ? 0 : 8;
}
