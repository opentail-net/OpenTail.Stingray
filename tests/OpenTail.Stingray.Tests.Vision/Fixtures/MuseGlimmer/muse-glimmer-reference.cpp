// CPU-only reference for Muse-Glimmer projected image tokens. See README.md.
#include "llama.h"
#include "mtmd.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <fstream>
#include <vector>

static bool capture(ggml_tensor * tensor, bool ask, void * user_data) {
    const char * name = ggml_get_name(tensor);
    const char * selected[] = {"after_posemb", "after_sp_perm", "pre_ln", "layer_out-0", "layer_out-3", "layer_out-49", "after_inv_perm", "encoder_out", "projected"};
    bool match = false;
    for (const char * candidate : selected) if (std::strcmp(name, candidate) == 0) match = true;
    if (ask) return match;
    if (!match) return true;
    auto * dir = static_cast<std::filesystem::path *>(user_data);
    std::vector<unsigned char> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    std::ofstream out(*dir / (std::string(name) + ".bin"), std::ios::binary);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return !!out;
}

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: muse-glimmer-reference TEXT_MODEL MMPROJ OUTDIR [DEBUGDIR|--video-pair]\n");
        return 2;
    }
    const bool video = argc == 5 && std::strcmp(argv[4], "--video-pair") == 0;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = 8;
    cp.warmup = false;
    cp.print_timings = false;
    std::filesystem::path debug_dir;
    if (argc == 5 && !video) {
        debug_dir = argv[4];
        std::filesystem::create_directories(debug_dir);
        cp.cb_eval = capture;
        cp.cb_eval_user_data = &debug_dir;
    }
    auto * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx || !mtmd_support_vision(ctx)) return 4;
    constexpr int dim = 6656;
    const int width = video ? 112 : 84, height = video ? 112 : 56;
    std::vector<unsigned char> rgb(width * height * 3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c)
                rgb[(y * width + x) * 3 + c] = (x * (c * 11 + 3) + y * (c * 7 + 5) + c * 73) & 255;
    auto * bitmap = mtmd_bitmap_init(width, height, rgb.data());
    mtmd_bitmap * second = nullptr;
    auto * chunks = mtmd_input_chunks_init();
    if (video) {
        for (auto & c : rgb) c = 255 - c;
        second = mtmd_bitmap_init(width, height, rgb.data());
        mtmd_bitmap_set_mergeable(bitmap, true);
        mtmd_bitmap_set_mergeable(second, true);
        mtmd_bitmap_set_is_video(bitmap, true);
        mtmd_bitmap_set_is_video(second, true);
        mtmd_input_part a{nullptr, bitmap}, b{nullptr, second};
        const mtmd_input_part * parts[] = {&a, &b};
        if (mtmd_tokenize_from_parts(ctx, chunks, parts, 2, false)) return 5;
    } else {
        const char * marker = mtmd_get_marker(ctx);
        mtmd_input_text text = { marker, std::char_traits<char>::length(marker), false, true };
        const mtmd_bitmap * images[] = { bitmap };
        if (mtmd_tokenize(ctx, chunks, &text, images, 1)) return 5;
    }
    const mtmd_input_chunk * image = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        auto * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) image = chunk;
    }
    if (!image || mtmd_encode_chunk(ctx, image)) return 6;
    size_t n = mtmd_input_chunk_get_n_tokens(image);
    float * output = mtmd_get_output_embd(ctx);
    if (!output || n != (video ? 4 : 6)) return 7;
    std::filesystem::path dir(argv[3]);
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / (video ? "video-pair.f32" : "projected.f32"), std::ios::binary);
    out.write(reinterpret_cast<const char *>(output), static_cast<std::streamsize>(n * dim * sizeof(float)));
    if (!out) return 8;
    std::printf("image=%dx%d tokens=%zu dim=%d\n", width, height, n, dim);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    if (second) mtmd_bitmap_free(second);
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
