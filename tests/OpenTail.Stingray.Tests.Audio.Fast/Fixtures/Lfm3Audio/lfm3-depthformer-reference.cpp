// Fixed-input LFM3 depthformer reference using the public llama.cpp libmtmd API.
// Build against the pinned CPU-only llama.cpp tree described in README.md.
#include "llama.h"
#include "mtmd.h"
#include "ggml-backend.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static bool write_f32(const std::filesystem::path & path, const float * data, size_t count) {
    if (!data || count == 0) return false;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
    return !!out;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: lfm3-depthformer-reference MODEL MMPROJ OUTDIR\n");
        return 2;
    }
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
    auto * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { llama_model_free(model); return 4; }
    auto sp = mtmd_gen_state_params_default();
    sp.seed = 0;
    auto * state = mtmd_gen_state_init(ctx, sp);
    if (!state) { mtmd_free(ctx); llama_model_free(model); return 5; }
    std::filesystem::path dir(argv[3]);
    std::filesystem::create_directories(dir);
    std::vector<float> hidden(2048);
    for (int i = 0; i < 2048; ++i) hidden[i] = float((i * 17 % 101) - 50) / 100.0f;
    bool ok = true;
    for (int mode = 0; mode < 3 && ok; ++mode) {
        std::vector<int32_t> codes(12);
        for (int cb = 0; cb < 12; ++cb)
            codes[cb] = mode == 0 || (mode == 1 && cb % 2) ? -1 : (cb * 131 + 7) % 2016;
        auto inp = mtmd_gen_inp_default(ctx);
        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.embd = hidden.data();
        inp.codes = codes.data();
        inp.n_codes = codes.size();
        inp.temp = 0;
        mtmd_gen_out out = {};
        if (mtmd_gen_audio_process(ctx, state, &inp, &out) != 0) { ok = false; break; }
        if (mode < 2) {
            const char * name = mode == 0 ? "masked" : "partial";
            ok = out.n_feats == 12 * 2017 && write_f32(dir / (std::string(name) + ".logits.f32"), out.feats, out.n_feats);
            std::printf("%s: %zu logits\n", name, out.n_feats);
        } else {
            ok = out.embd && write_f32(dir / "known.feedback.f32", out.embd, 2048);
            std::printf("known: 2048 feedback values\n");
        }
    }
    mtmd_gen_state_free(state);
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 6;
}
