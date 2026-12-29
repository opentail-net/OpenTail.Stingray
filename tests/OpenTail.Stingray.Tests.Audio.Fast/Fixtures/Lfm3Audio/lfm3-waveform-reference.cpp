// Fixed-code LFM3 waveform reference using the public llama.cpp libmtmd API.
// Build against the pinned CPU-only llama.cpp tree described in README.md.
#include "llama.h"
#include "mtmd.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct capture {
    std::vector<float> polar;
};

static bool capture_polar(ggml_tensor * tensor, bool ask, void * data) {
    // build_gen_wav names the final polar tensor "out_feats" after its
    // "polar_out" callback label, so the scheduler observes "out_feats".
    if (std::strcmp(tensor->name, "out_feats") != 0) return false;
    if (ask) return true;
    if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) return false;
    auto & out = static_cast<capture *>(data)->polar;
    const size_t offset = out.size();
    out.resize(offset + ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, out.data() + offset, 0, ggml_nbytes(tensor));
    return true;
}

static void write_f32(const std::filesystem::path & path, const std::vector<float> & data) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!stream) throw std::runtime_error("Cannot write reference output");
}

static bool run(mtmd_context * ctx, capture & cap, const std::vector<int32_t> & codes,
                const std::filesystem::path & dir, const char * name, bool split) {
    cap.polar.clear();
    auto params = mtmd_gen_state_params_default();
    params.seed = 0;
    mtmd_gen_state * state = mtmd_gen_state_init(ctx, params);
    if (!state) return false;
    std::vector<float> pcm;
    size_t pos = 0;
    while (pos < codes.size()) {
        size_t count = split ? std::min<size_t>(12, codes.size() - pos) : codes.size() - pos;
        auto input = mtmd_gen_inp_default(ctx);
        input.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        input.codes = const_cast<int32_t *>(codes.data() + pos);
        input.n_codes = count;
        mtmd_gen_out output = {};
        if (mtmd_gen_audio_process(ctx, state, &input, &output) != 0) {
            mtmd_gen_state_free(state);
            return false;
        }
        if (output.n_samples) pcm.insert(pcm.end(), output.audio, output.audio + output.n_samples);
        pos += count;
    }
    auto input = mtmd_gen_inp_default(ctx);
    input.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    input.codes = nullptr;
    input.n_codes = 0;
    mtmd_gen_out tail = {};
    if (mtmd_gen_audio_process(ctx, state, &input, &tail) != 0) {
        mtmd_gen_state_free(state);
        return false;
    }
    if (tail.n_samples) pcm.insert(pcm.end(), tail.audio, tail.audio + tail.n_samples);
    mtmd_gen_state_free(state);
    if (cap.polar.size() != 6 * 6 * 1282) {
        std::fprintf(stderr, "Unexpected polar count %zu\n", cap.polar.size());
        return false;
    }
    write_f32(dir / (std::string(name) + ".polar.f32"), cap.polar);
    write_f32(dir / (std::string(name) + ".pcm.f32"), pcm);
    std::printf("%s: %zu polar values, %zu PCM samples\n", name, cap.polar.size(), pcm.size());
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: lfm3-waveform-reference MODEL MMPROJ OUTDIR\n");
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    capture cap;
    auto cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = 8;
    cp.warmup = false;
    cp.print_timings = false;
    cp.cb_eval = capture_polar;
    cp.cb_eval_user_data = &cap;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { llama_model_free(model); return 4; }
    std::filesystem::path dir(argv[3]);
    std::filesystem::create_directories(dir);
    std::vector<int32_t> codes(6 * 12);
    for (int frame = 0; frame < 6; ++frame)
        for (int cb = 0; cb < 12; ++cb)
            codes[frame * 12 + cb] = (frame * 173 + cb * 131 + 7) % 2016;
    bool ok = run(ctx, cap, codes, dir, "whole", false) && run(ctx, cap, codes, dir, "split", true);
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 5;
}
