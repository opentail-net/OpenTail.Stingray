// CPU-only mixed text/image EmbeddingGemma 2 reference using public llama.cpp APIs.
// Pinned revision and invocation are recorded in README.md.
#include "llama.h"
#include "mtmd.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: embeddinggemma2-image-reference TEXT_MODEL MMPROJ OUTDIR\n");
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_embd_inp(model) != 512 || llama_model_n_embd_out(model) != 768) return 3;
    auto cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = 8;
    cp.warmup = false;
    cp.print_timings = false;
    cp.image_min_tokens = 70;
    cp.image_max_tokens = 280;
    auto * vision = mtmd_init_from_file(argv[2], model, cp);
    if (!vision || !mtmd_support_vision(vision)) return 4;

    constexpr int width = 480, height = 432;
    std::vector<unsigned char> rgb(width * height * 3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c)
                rgb[(y * width + x) * 3 + c] = (x * (c * 11 + 3) + y * (c * 7 + 5) + c * 73) & 255;
    auto * bitmap = mtmd_bitmap_init(width, height, rgb.data());
    auto * chunks = mtmd_input_chunks_init();
    const char * marker = mtmd_get_marker(vision);
    mtmd_input_text text = { marker, std::char_traits<char>::length(marker), false, true };
    const mtmd_bitmap * images[] = { bitmap };
    if (mtmd_tokenize(vision, chunks, &text, images, 1)) return 5;
    const mtmd_input_chunk * image = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        auto * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) image = chunk;
    }
    if (!image || mtmd_encode_chunk(vision, image)) return 6;
    size_t n_image = mtmd_input_chunk_get_n_tokens(image);
    float * rows = mtmd_get_output_embd(vision);
    if (!rows || n_image != 90) return 7;

    auto ctxp = llama_context_default_params();
    ctxp.n_ctx = 512;
    ctxp.n_batch = 512;
    ctxp.n_ubatch = 512;
    ctxp.n_threads = 8;
    ctxp.n_threads_batch = 8;
    ctxp.embeddings = true;
    ctxp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    auto * ctx = llama_init_from_model(model, ctxp);
    if (!ctx) return 8;
    auto * batch = llama_batch_ext_init(ctx);
    auto * vocab = llama_model_get_vocab(model);
    int pos = 0;
    auto add_token = [&](llama_token id) {
        int idx = llama_batch_ext_add_token(batch, 0, id);
        if (idx < 0) return false;
        llama_pos p = pos++;
        return llama_batch_ext_set_pos(batch, idx, &p) && llama_batch_ext_set_output_embd(batch, idx, true);
    };
    auto add_text = [&](const std::string & s) {
        std::vector<llama_token> ids(s.size() + 32);
        int n = llama_tokenize(vocab, s.data(), (int)s.size(), ids.data(), (int)ids.size(), false, true);
        if (n < 0) return false;
        for (int i = 0; i < n; ++i) if (!add_token(ids[i])) return false;
        return true;
    };
    if (!add_token(llama_vocab_bos(vocab)) || !add_text("title: none | text: ") || !add_text("<|image>")) return 9;
    for (size_t i = 0; i < n_image; ++i) {
        llama_embd e = { rows + i * 512, 1, 512 };
        int idx = llama_batch_ext_add_embd(batch, 0, e);
        if (idx < 0) return 10;
        llama_pos p = pos++;
        if (!llama_batch_ext_set_pos(batch, idx, &p) || !llama_batch_ext_set_output_embd(batch, idx, true)) return 11;
    }
    if (!add_text("<image|>") || !add_text(" red and blue") || !add_token(llama_vocab_eos(vocab))) return 12;
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 13;
    float * embedding = llama_get_embeddings_seq(ctx, 0);
    if (!embedding) return 14;
    std::filesystem::path dir(argv[3]);
    std::filesystem::create_directories(dir);
    std::ofstream projected(dir / "projected.f32", std::ios::binary);
    projected.write(reinterpret_cast<const char *>(rows), n_image * 512 * sizeof(float));
    std::ofstream pooled(dir / "pooled.f32", std::ios::binary);
    pooled.write(reinterpret_cast<const char *>(embedding), 768 * sizeof(float));
    std::printf("image=%zux%zu tokens=%d output=768\n", n_image, size_t(512), pos);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(vision);
    llama_model_free(model);
    llama_backend_free();
    return projected && pooled ? 0 : 15;
}
