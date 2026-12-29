// CPU-only LFM3 TTS prompt and embedding feedback reference. See README.md.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

template<class T>
static bool save(const std::filesystem::path & path, const T * data, size_t count) {
    if (!data || !count) return false;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(T)));
    return !!out;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: lfm3-prompt-hidden-reference MODEL OUTDIR\n");
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    const auto * vocab = llama_model_get_vocab(model);
    const std::string prompt = "<|startoftext|><|im_start|>system\nPerform TTS in American English using a female voice.<|im_end|>\n<|im_start|>user\nHello, world.<|im_end|>\n<|im_start|>assistant\n<think></think><|audio_start|>";
    std::vector<llama_token> tokens(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.data(), static_cast<int>(prompt.size()),
                           tokens.data(), static_cast<int>(tokens.size()), false, true);
    if (n <= 0 || n >= 512) return 4;
    tokens.resize(n);
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 5;
    auto batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i == n - 1;
    }
    if (llama_decode(ctx, batch)) return 6;
    std::filesystem::path dir(argv[2]);
    std::filesystem::create_directories(dir);
    if (!save(dir / "prompt.tokens.i32", tokens.data(), tokens.size()) ||
        !save(dir / "prompt.hidden.f32", llama_get_embeddings_ith(ctx, -1), 2048)) return 7;
    auto feedback = llama_batch_init(1, 2048, 1);
    feedback.n_tokens = 1;
    for (int i = 0; i < 2048; ++i) feedback.embd[i] = float((i * 17 % 101) - 50) / 100.0f;
    feedback.pos[0] = n;
    feedback.n_seq_id[0] = 1;
    feedback.seq_id[0][0] = 0;
    feedback.logits[0] = 1;
    if (llama_decode(ctx, feedback)) return 8;
    if (!save(dir / "feedback.hidden.f32", llama_get_embeddings_ith(ctx, -1), 2048)) return 9;
    std::printf("prompt tokens=%d hidden=2048 feedback=2048\n", n);
    llama_batch_free(feedback);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
