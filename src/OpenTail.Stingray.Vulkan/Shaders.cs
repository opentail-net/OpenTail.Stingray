namespace OpenTail.Stingray.Vulkan;

/// <summary>
/// GLSL compute shader source code for all inference operations.
/// Compiled to SPIR-V at runtime via ShaderCompiler.
/// </summary>
internal static class Shaders
{
    /// <summary>
    /// RMS Normalization: output[i] = input[i] / rms * weight[i]
    /// where rms = sqrt(mean(input^2) + eps).
    ///
    /// Uses workgroup shared memory for parallel reduction of sum-of-squares.
    /// Push constants: { uint n, float eps }.
    /// Bindings: 0=input, 1=weight, 2=output.
    /// Dispatch: 1 workgroup of 256 threads.
    /// </summary>
    internal const string RmsNorm = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Input  { float input_data[]; };
        layout(binding = 1) readonly buffer Weight { float weight_data[]; };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint n;
            float eps;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint gid = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;

            // Phase 1: each thread accumulates sum of squares for its stride
            float sum = 0.0;
            for (uint i = tid; i < n; i += 256) {
                float v = input_data[i];
                sum += v * v;
            }
            sdata[tid] = sum;
            barrier();

            // Phase 2: parallel reduction in shared memory
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }

            // Phase 3: compute scale factor
            float scale = inversesqrt(sdata[0] / float(n) + eps);

            // Phase 4: apply normalization and weight
            for (uint i = tid; i < n; i += 256) {
                output_data[i] = input_data[i] * scale * weight_data[i];
            }
        }
        """;

    /// <summary>
    /// Batched RMS Normalization: normalizes each of <c>num_tokens</c> independent rows of a
    /// <c>[num_tokens][n]</c> buffer in a single dispatch. Row r (token r) is normalized EXACTLY
    /// as the single-row <see cref="RmsNorm"/> — its own sum-of-squares reduction over its n
    /// elements, then scale + the shared <c>[n]</c> weight. Bit-identical to <c>num_tokens</c>
    /// separate <see cref="RmsNorm"/> calls (the per-row math is independent; floating-point
    /// reduction order within a row matches the single-row shader's 256-stride + tree reduction).
    ///
    /// One workgroup per row: row index r = <c>gl_WorkGroupID.x</c> (dispatch num_tokens groups).
    /// Push constants: { uint n, float eps, uint num_tokens }.
    /// Bindings: 0=input ([num_tokens][n]), 1=weight ([n], shared), 2=output ([num_tokens][n]).
    /// </summary>
    internal const string RmsNormBatched = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Input  { float input_data[]; };
        layout(binding = 1) readonly buffer Weight { float weight_data[]; };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint n;
            float eps;
            uint num_tokens;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
            if (row >= num_tokens) return;

            uint base_off = row * n;

            // Phase 1: each thread accumulates sum of squares for its stride within this row.
            float sum = 0.0;
            for (uint i = tid; i < n; i += 256) {
                float v = input_data[base_off + i];
                sum += v * v;
            }
            sdata[tid] = sum;
            barrier();

            // Phase 2: parallel reduction in shared memory.
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }

            // Phase 3: compute scale factor.
            float scale = inversesqrt(sdata[0] / float(n) + eps);

            // Phase 4: apply normalization and the shared weight.
            for (uint i = tid; i < n; i += 256) {
                output_data[base_off + i] = input_data[base_off + i] * scale * weight_data[i];
            }
        }
        """;

    /// <summary>
    /// Fused SiLU(gate) * up: gate[i] = gate[i] * sigmoid(gate[i]) * up[i]
    /// Push constants: { uint n }.
    /// Bindings: 0=gate (in/out), 1=up (in).
    /// </summary>
    internal const string SiLuMul = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Gate { float gate_data[]; };
        layout(binding = 1) readonly buffer Up { float up_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            float g = gate_data[i];
            gate_data[i] = g / (1.0 + exp(-g)) * up_data[i];
        }
        """;

    /// <summary>
    /// Fused tanh-approximate GELU(gate) * up (Gemma FFN activation):
    /// gate[i] = 0.5 * g * (1 + tanh(0.7978845608028654 * (g + 0.044715 * g^3))) * up[i]
    /// where g = gate[i]. Clone of <see cref="SiLuMul"/> with SiLU swapped for GELU-tanh.
    /// Push constants: { uint n }.
    /// Bindings: 0=gate (in/out), 1=up (in).
    /// Matches the CPU reference SimdKernels.GeluTanhMul / CUDA llm_gelu_tanh_mul.
    /// </summary>
    internal const string GeluTanhMul = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Gate { float gate_data[]; };
        layout(binding = 1) readonly buffer Up { float up_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            float g = gate_data[i];
            float inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
            // GLSL spec-defines tanh(x) as (e^x - e^-x)/(e^x + e^-x), and drivers implement it
            // literally: float32 exp overflows past ~88, so |inner| > ~44 yields inf/inf = NaN.
            // A Gemma 4 E4B gate value of g=20.3 gives inner=315 and produced exactly one NaN in
            // a 10240-wide FFN, which the following ffn_down matmul then spread across all 2560
            // output rows — the whole trunk dead from one element. |inner| > 10 already saturates
            // tanh to +/-1 within float32 precision, so the clamp is invisible to the result.
            // Mirrors the identical clamp in SimdKernels.GeluTanhMul (which is why the CPU
            // backend never showed this).
            inner = clamp(inner, -10.0, 10.0);
            gate_data[i] = 0.5 * g * (1.0 + tanh(inner)) * up_data[i];
        }
        """;

    /// <summary>
    /// SiLU (Swish) activation in-place: x[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i])).
    /// Push constants: { uint n }.
    /// Bindings: 0=x (in/out).
    /// Standalone (unfused) counterpart to <see cref="SiLuMul"/>; matches the CPU
    /// GdnKernels.SiLu / CUDA SiLUInPlace formula.
    /// </summary>
    internal const string SiLU = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            float x = x_data[i];
            x_data[i] = x / (1.0 + exp(-x));
        }
        """;

    /// <summary>
    /// Vector add in-place: dst[i] += src[i]
    /// Push constants: { uint n }.
    /// Bindings: 0=dst (in/out), 1=src (in).
    /// </summary>
    internal const string AddInPlace = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Dst { float dst_data[]; };
        layout(binding = 1) readonly buffer Src { float src_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            dst_data[i] += src_data[i];
        }
        """;

    /// <summary>
    /// Vector add in-place with scalar weight: dst[i] += scale * src[i]
    /// Push constants: { uint n, float scale }.
    /// Bindings: 0=dst (in/out), 1=src (in).
    /// </summary>
    internal const string AddScaledInPlace = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Dst { float dst_data[]; };
        layout(binding = 1) readonly buffer Src { float src_data[]; };

        layout(push_constant) uniform Params {
            uint n;
            float scale;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            dst_data[i] += scale * src_data[i];
        }
        """;

    /// <summary>
    /// In-place scalar multiply: data[i] *= scale for i in [0, n).
    /// Push constants: { uint n, float scale }.
    /// Bindings: 0=data (in/out).
    /// </summary>
    internal const string ScaleInPlace = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint n;
            float scale;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            data[i] *= scale;
        }
        """;

    /// <summary>
    /// xIELU (Apertus non-gated FFN), in place over the first n elements — mirrors
    /// SimdKernels.XieluInPlace: x > 0 ? aP*x*x + b*x : aN*(exp(min(x, eps)) - 1 - x) + b*x.
    /// </summary>
    internal const string Xielu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint n;
            float alphaN;
            float alphaP;
            float beta;
            float eps;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            float v = data[i];
            data[i] = v > 0.0
                ? alphaP * v * v + beta * v
                : alphaN * (exp(min(v, eps)) - 1.0 - v) + beta * v;
        }
        """;

    /// <summary>
    /// In-place final-logit softcap: x[i] = tanh(x[i] / cap) * cap for i in [0, n).
    /// Used by Gemma to clip extreme logits before sampling (cap=30).
    /// Push constants: { uint n, float cap } (reuses the ScaleParams layout, scale=cap).
    /// Bindings: 0=data (in/out).
    /// Matches the CPU reference SimdKernels.SoftcapInPlace / CUDA llm_softcap_inplace.
    /// </summary>
    internal const string Softcap = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint n;
            float cap;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            // Same overflow as GeluTanhMul: a pre-softcap logit above ~44*cap makes the driver's
            // tanh evaluate inf/inf = NaN. Clamping the argument to +/-10 is invisible to the
            // cap*tanh result and matches SimdKernels.SoftcapInPlace.
            data[i] = tanh(clamp(data[i] / cap, -10.0, 10.0)) * cap;
        }
        """;

    /// <summary>
    /// Raw buffer copy: dst_data[dst_offset + i] = src_data[src_offset + i] for i in [0, count).
    /// Operates on uint32 words (4-byte aligned). All offsets are in uint32 units.
    /// Push constants: { uint count, uint src_offset, uint dst_offset }.
    /// Bindings: 0=src (readonly), 1=dst (writeonly).
    /// Dispatch: ceil(count / 256) workgroups of 256 threads.
    /// </summary>
    internal const string BufferCopy = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Src { uint src_data[]; };
        layout(binding = 1) writeonly buffer Dst { uint dst_data[]; };

        layout(push_constant) uniform Params {
            uint count;
            uint src_offset;
            uint dst_offset;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= count) return;
            dst_data[dst_offset + i] = src_data[src_offset + i];
        }
        """;

    /// <summary>
    /// Fill a buffer with zeros.
    /// Push constants: { uint n }.
    /// Bindings: 0=dst (in/out).
    /// </summary>
    internal const string Clear = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Dst { float dst_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            dst_data[i] = 0.0;
        }
        """;

    /// <summary>
    /// Gated-DeltaNet depthwise causal conv1d for a single decode token. One thread per
    /// channel. State layout <c>[(kernel-1), channels]</c> row-major, oldest first; updated
    /// in place. Weight layout <c>[kernel, channels]</c>.
    ///   output[c] = weight[K-1,c]*x[c] + Σ_{k=0..K-2} weight[k,c]*state[k,c]
    ///   shift state: state[0..K-3] = state[1..K-2]; state[K-2] = x[c]
    /// Mirrors CUDA llm_gdn_conv1d_decode / CPU GdnKernels.CausalDepthwiseConv1dDecode.
    /// Push constants: { uint channels, uint kernel_size }.
    /// Bindings: 0=x (in), 1=state (in/out), 2=weight (in), 3=output (out).
    /// Dispatch: ceil(channels / 256) workgroups of 256 threads.
    /// </summary>
    internal const string GdnConv1dDecode = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer X     { float x_data[]; };
        layout(binding = 1)           buffer State { float state_data[]; };
        layout(binding = 2) readonly  buffer W     { float w_data[]; };
        layout(binding = 3) writeonly buffer O     { float o_data[]; };

        layout(push_constant) uniform Params {
            uint channels;
            uint kernel_size;
        };

        void main() {
            uint c = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (c >= channels) return;

            uint retained = kernel_size - 1u;

            // Read old state values into registers (kernel_size <= 4 in our models).
            float s_old[4];
            for (uint k = 0u; k < retained; k++)
                s_old[k] = state_data[k * channels + c];

            float x_c = x_data[c];
            float sum = w_data[retained * channels + c] * x_c;
            for (uint k = 0u; k < retained; k++)
                sum += w_data[k * channels + c] * s_old[k];
            o_data[c] = sum;

            // Shift state forward in time (drop oldest, append x).
            for (uint k = 0u; k + 1u < retained; k++)
                state_data[k * channels + c] = s_old[k + 1u];
            if (retained >= 1u)
                state_data[(retained - 1u) * channels + c] = x_c;
        }
        """;

    /// <summary>
    /// Gated-DeltaNet L2 normalization per head (no learned weights). One workgroup per head,
    /// 256-thread tree reduction. Matches GdnKernels.L2NormPerHead / CUDA llm_gdn_l2_norm_per_head:
    ///   scale = 1 / max(sqrt(Σ x²), eps).
    /// This differs from <see cref="HeadNormPure"/> which divides by sqrt(mean + eps). Operates on
    /// the sub-region of the bound buffer starting at <c>offset</c> float elements.
    /// Push constants: { uint head_dim, uint num_heads, float eps, uint offset }.
    /// Bindings: 0=data (in/out).
    /// Dispatch: num_heads workgroups of 256 threads.
    /// </summary>
    internal const string GdnL2NormPerHead = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data_buf[]; };

        layout(push_constant) uniform Params {
            uint head_dim;
            uint num_heads;
            float eps;
            uint offset;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint head = gl_WorkGroupID.x;
            if (head >= num_heads) return;

            uint base_off = offset + head * head_dim;

            float sum = 0.0;
            for (uint i = tid; i < head_dim; i += 256u) {
                float v = data_buf[base_off + i];
                sum += v * v;
            }
            sdata[tid] = sum;
            barrier();

            [[unroll]] for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }

            float norm = sqrt(sdata[0]);
            float divisor = norm > eps ? norm : eps;
            float inv = 1.0 / divisor;
            for (uint i = tid; i < head_dim; i += 256u) {
                data_buf[base_off + i] = data_buf[base_off + i] * inv;
            }
        }
        """;

    /// <summary>
    /// Gated-DeltaNet tile-heads (GQA-style broadcast). One thread per dst element.
    ///   dst[h_dst, j] = src[h_dst % src_heads, j] for h_dst in [0, src_heads*repeat).
    /// Matches GdnKernels.TileHeads / CUDA llm_gdn_tile_heads (tile, NOT torch repeat_interleave).
    /// <c>src_offset</c>/<c>dst_offset</c> are float-element offsets into the bound buffers.
    /// Push constants: { uint src_heads, uint repeat, uint head_dim, uint src_offset, uint dst_offset }.
    /// Bindings: 0=src (in), 1=dst (out).
    /// Dispatch: ceil(src_heads*repeat*head_dim / 256) workgroups of 256 threads.
    /// </summary>
    internal const string GdnTileHeads = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Src { float src_data[]; };
        layout(binding = 1) writeonly buffer Dst { float dst_data[]; };

        layout(push_constant) uniform Params {
            uint src_heads;
            uint repeat;
            uint head_dim;
            uint src_offset;
            uint dst_offset;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = src_heads * repeat * head_dim;
            if (idx >= total) return;
            uint j = idx % head_dim;
            uint h_dst = idx / head_dim;
            uint h_src = h_dst % src_heads;
            dst_data[dst_offset + idx] = src_data[src_offset + h_src * head_dim + j];
        }
        """;

    /// <summary>
    /// Gated-DeltaNet recurrence delta-rule scan for a single decode token (issue #356).
    /// One workgroup per v-head; <c>local_size_x = headDim</c> (HARDCODED 128 — both target
    /// models qwen36-35b-a3b / qwen36-27b-mtp have headDim=128, so every one of the 128
    /// invocations is active and reaches every <c>barrier()</c>). Each thread owns output
    /// column <c>j</c>. State layout <c>S[h*d*d + i*d + j]</c> (i=key axis, j=value/output
    /// axis), updated in place. Per head:
    ///   decay = exp(softplus(alpha_in[h]+dt_bias[h]) · ssm_a[h]); b = sigmoid(beta[h])
    ///   pass A: S *= decay; p[j] = Σ_i k[i]·S[i,j]
    ///   d[j]   = b·(v[j] − p[j])
    ///   pass B: S[i,j] += k[i]·d[j]; o[j] = (1/√d)·Σ_i q[i]·S[i,j]
    ///   o = RMSNorm(o)·norm_weight; o *= SiLU(z)
    /// Mirrors CUDA <c>llm_gdn_recurrence_decode</c> / CPU <c>GdnKernels.GdnRecurrenceDecode</c>
    /// op-for-op (full-precision exp/log/inversesqrt to track the CPU oracle tightly).
    /// Push constants: { uint hv, uint d, float norm_eps }.
    /// Bindings: 0=state (in/out), 1=q, 2=k, 3=v, 4=alpha_in, 5=beta, 6=ssm_a, 7=dt_bias,
    ///           8=norm_weight, 9=z (all readonly), 10=output (writeonly).
    /// Dispatch: hv workgroups of 128 threads.
    /// </summary>
    internal const string GdnRecurrenceDecode = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 128) in;

        layout(binding = 0)           buffer State  { float state_data[]; };
        layout(binding = 1) readonly  buffer Q      { float q_data[]; };
        layout(binding = 2) readonly  buffer K      { float k_data[]; };
        layout(binding = 3) readonly  buffer V      { float v_data[]; };
        layout(binding = 4) readonly  buffer AlphaIn{ float alpha_data[]; };
        layout(binding = 5) readonly  buffer Beta   { float beta_data[]; };
        layout(binding = 6) readonly  buffer SsmA   { float ssma_data[]; };
        layout(binding = 7) readonly  buffer DtBias { float dtbias_data[]; };
        layout(binding = 8) readonly  buffer NormW  { float normw_data[]; };
        layout(binding = 9) readonly  buffer Z      { float z_data[]; };
        layout(binding = 10) writeonly buffer O     { float o_data[]; };

        layout(push_constant) uniform Params {
            uint hv;
            uint d;
            float norm_eps;
        };

        shared float sK[128];
        shared float sQ[128];
        shared float sV[128];
        shared float sZ[128];
        shared float sNormW[128];
        shared float sP[128];
        shared float sD[128];
        shared float sRed[128];

        void main() {
            uint h = gl_WorkGroupID.x;
            uint j = gl_LocalInvocationID.x;

            // Load per-head Q, K, V, Z and per-dim norm weight into shared memory.
            uint hd_off = h * d;
            sK[j]     = k_data[hd_off + j];
            sQ[j]     = q_data[hd_off + j];
            sV[j]     = v_data[hd_off + j];
            sZ[j]     = z_data[hd_off + j];
            sNormW[j] = normw_data[j];
            barrier();

            // Per-head scalar gates.
            float alpha_x = alpha_data[h] + dtbias_data[h];
            float dt      = alpha_x >= 20.0 ? alpha_x : log(1.0 + exp(alpha_x));   // softplus
            float decay   = exp(dt * ssma_data[h]);
            float b_sc    = 1.0 / (1.0 + exp(-beta_data[h]));

            // d is fixed at 128 (== local_size_x == headDim, enforced by the wrapper). Using the
            // literal lets the SPIR-V compiler strength-reduce i*128 → i<<7 and unroll the loops.
            uint state_base = h * 16384u;   // h * d * d

            // Pass A: decay S, then accumulate p[j] = Σ_i k[i] · S[i,j].
            float p_local = 0.0;
            for (uint i = 0u; i < 128u; i++) {
                uint off = state_base + i * 128u + j;
                float sij = state_data[off] * decay;
                state_data[off] = sij;
                p_local += sK[i] * sij;
            }
            sP[j] = p_local;
            barrier();

            // Compute d[j].
            float d_j = b_sc * (sV[j] - sP[j]);
            sD[j] = d_j;
            barrier();

            // Pass B: rank-1 update S[i,j] += k[i] · d[j], fused with readout o[j].
            float o_local = 0.0;
            for (uint i = 0u; i < 128u; i++) {
                uint off = state_base + i * 128u + j;
                float sij = state_data[off] + sK[i] * d_j;
                state_data[off] = sij;
                o_local += sQ[i] * sij;
            }

            // Scale by 1/sqrt(d), d=128.
            o_local *= inversesqrt(128.0);

            // RMSNorm: scale = rsqrt(sumSq/d + eps), then o = o * scale * normWeight.
            sRed[j] = o_local * o_local;
            barrier();
            [[unroll]] for (uint s = 64u; s > 0u; s >>= 1) {
                if (j < s) sRed[j] += sRed[j + s];
                barrier();
            }
            float scale = inversesqrt(sRed[0] / 128.0 + norm_eps);

            float o_normed = o_local * scale * sNormW[j];

            // SiLU(z) gate.
            float zv = sZ[j];
            float silu = zv / (1.0 + exp(-zv));

            o_data[hd_off + j] = o_normed * silu;
        }
        """;

    // ════════════════════════════════════════════════════════════════════════════
    //  Issue #356 PR5a: batched + fused-scan GDN shaders for the one-dispatch-per-
    //  stage batched PREFILL trunk (PR5b consumes them). Each is BYTE-IDENTICAL to
    //  N sequential single-token GDN calls (same per-row / per-position arithmetic
    //  and reduction order as the PR1/PR2 single-token shaders above); only the
    //  per-token host dispatch overhead is removed. Mirror the CUDA #114-B / #290
    //  kernels (llm_gdn_*_batched / llm_gdn_recurrence_scan) op-for-op.
    // ════════════════════════════════════════════════════════════════════════════

    /// <summary>
    /// Batched GDN depthwise causal conv1d over a chunk of <c>n_tok</c> tokens (read-only
    /// state). Bit-identical to <c>n_tok</c> sequential <see cref="GdnConv1dDecode"/> calls.
    /// Each (channel, token) invocation computes <c>output[i,c]</c> reading the chunk inputs
    /// <c>x[n_tok, channels]</c> plus the carried pre-chunk <c>state[(K-1), channels]</c>
    /// (oldest-first); state is NOT mutated here (the advance is a separate dispatch, so all
    /// concurrent token groups read one snapshot). Sum order matches the single-token shader:
    /// current tap weight[K-1] first, then taps k=0..K-2 oldest→newest. Mirrors CUDA
    /// <c>llm_gdn_conv1d_decode_batched</c>.
    /// Push constants: { uint channels, uint kernel_size, uint n_tok }.
    /// Bindings: 0=x (in), 1=state (in, read-only), 2=weight (in), 3=output (out).
    /// Dispatch: (ceil(channels/256), n_tok) workgroups of 256 threads.
    /// </summary>
    internal const string GdnConv1dDecodeBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer X     { float x_data[]; };
        layout(binding = 1) readonly  buffer State { float state_data[]; };
        layout(binding = 2) readonly  buffer W     { float w_data[]; };
        layout(binding = 3) writeonly buffer O     { float o_data[]; };

        layout(push_constant) uniform Params {
            uint channels;
            uint kernel_size;
            uint n_tok;
        };

        void main() {
            uint c = gl_GlobalInvocationID.x;
            uint i = gl_WorkGroupID.y;
            if (c >= channels || i >= n_tok) return;

            int retained = int(kernel_size) - 1;
            float x_c = x_data[i * channels + c];
            float sum = w_data[uint(retained) * channels + c] * x_c;
            for (int k = 0; k < retained; k++) {
                int p = int(i) - retained + k;   // chunk-relative position of tap k
                float val = (p >= 0)
                    ? x_data[uint(p) * channels + c]
                    : state_data[uint(p + retained) * channels + c];
                sum += w_data[uint(k) * channels + c] * val;
            }
            o_data[i * channels + c] = sum;
        }
        """;

    /// <summary>
    /// Advance the GDN conv1d state past a chunk of <c>n_tok</c> tokens (matches the sequential
    /// state evolution after <c>n_tok</c> <see cref="GdnConv1dDecode"/> calls). Reproduces the
    /// retained-window exactly: <c>new_state[r,c]</c> is the chunk input at position
    /// <c>(n_tok-(K-1)+r)</c>, or the carried old state when that index is still before the chunk.
    /// All sources are read into a <c>float tmp[4]</c> (K-1 ≤ 4) BEFORE any write to tolerate the
    /// in-place aliasing of the small-N case. Mirrors CUDA <c>llm_gdn_conv1d_state_update_batched</c>.
    /// Push constants: { uint channels, uint kernel_size, uint n_tok }.
    /// Bindings: 0=x (in), 1=state (in/out).
    /// Dispatch: ceil(channels/256) workgroups of 256 threads.
    /// </summary>
    internal const string GdnConv1dStateUpdateBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer X     { float x_data[]; };
        layout(binding = 1)          buffer State { float state_data[]; };

        layout(push_constant) uniform Params {
            uint channels;
            uint kernel_size;
            uint n_tok;
        };

        void main() {
            uint c = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (c >= channels) return;

            int retained = int(kernel_size) - 1;
            float tmp[4];   // K-1 <= 4 for our models
            for (int r = 0; r < retained; r++) {
                int p = int(n_tok) - retained + r;
                tmp[r] = (p >= 0)
                    ? x_data[uint(p) * channels + c]
                    : state_data[uint(p + retained) * channels + c];
            }
            for (int r = 0; r < retained; r++)
                state_data[uint(r) * channels + c] = tmp[r];
        }
        """;

    /// <summary>
    /// #357 PR1: capture every batched-verify ring slot's GDN conv1d state in ONE launch. Slot
    /// <c>i</c> (i ∈ [0, <c>n_capture</c>)) receives the conv state the sequential decode loop would
    /// hold AFTER token <c>i</c> — byte-identical to <see cref="GdnConv1dStateUpdateBatched"/> with
    /// <c>n_tok = i+1</c>. Reads the PRE-update <c>state</c> (the caller runs this BEFORE advancing
    /// the live conv state). Per slot the retained window is <c>[i+1-(K-1) .. i]</c>, drawing from the
    /// carried pre-chunk <c>state</c> for the early-token (p &lt; 0) padding. <c>ring_float_offset</c>
    /// offsets to this layer's region in slot 0; <c>ring_slot_stride</c> is the float stride between
    /// consecutive slots. No barriers (pure per-(c,slot) writes). Mirrors CUDA
    /// <c>llm_gdn_conv1d_state_capture_ring</c> / <c>CudaBackend.GdnConv1dStateCaptureRing</c>.
    /// Push constants: { uint channels, uint kernel_size, uint ring_slot_stride, uint ring_float_offset, uint n_capture }.
    /// Bindings: 0=x (in), 1=state (in, read-only), 2=ring (out).
    /// Dispatch: (ceil(channels/256), n_capture) workgroups of 256 threads.
    /// </summary>
    internal const string GdnConv1dStateCaptureRing = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer X     { float x_data[]; };
        layout(binding = 1) readonly  buffer State { float state_data[]; };
        layout(binding = 2) writeonly buffer Ring  { float ring_data[]; };

        layout(push_constant) uniform Params {
            uint channels;
            uint kernel_size;
            uint ring_slot_stride;
            uint ring_float_offset;
            uint n_capture;
        };

        void main() {
            uint c = gl_GlobalInvocationID.x;
            uint slot = gl_WorkGroupID.y;
            if (c >= channels || slot >= n_capture) return;

            int retained = int(kernel_size) - 1;
            int n_eff = int(slot) + 1;   // state after processing tokens [0, n_eff)
            for (int r = 0; r < retained; r++) {
                int p = n_eff - retained + r;
                float v = (p >= 0)
                    ? x_data[uint(p) * channels + c]
                    : state_data[uint(p + retained) * channels + c];
                ring_data[ring_float_offset + slot * ring_slot_stride + uint(r) * channels + c] = v;
            }
        }
        """;

    /// <summary>
    /// Batched GDN L2-norm per head over <c>n_tok</c> rows. One workgroup per (head, token),
    /// 256-thread tree reduction. The bound buffer is the data region; <c>offset</c> is the float
    /// base (host-offset to the Q or K region), <c>row_stride</c> the per-token element stride
    /// (= conv channels). Per (head, token) ggml L2: <c>scale = 1 / max(sqrt(Σ x²), eps)</c>.
    /// Bit-identical to <c>n_tok</c> sequential <see cref="GdnL2NormPerHead"/> calls. Mirrors CUDA
    /// <c>llm_gdn_l2_norm_per_head_batched</c>.
    /// Push constants: { uint head_dim, uint num_heads, float eps, uint offset, uint row_stride, uint n_tok }.
    /// Bindings: 0=data (in/out).
    /// Dispatch: (num_heads, n_tok) workgroups of 256 threads.
    /// </summary>
    internal const string GdnL2NormPerHeadBatched = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data_buf[]; };

        layout(push_constant) uniform Params {
            uint head_dim;
            uint num_heads;
            float eps;
            uint offset;
            uint row_stride;
            uint n_tok;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint head = gl_WorkGroupID.x;
            uint i = gl_WorkGroupID.y;
            if (head >= num_heads || i >= n_tok) return;

            uint base_off = offset + i * row_stride + head * head_dim;

            float sum = 0.0;
            for (uint e = tid; e < head_dim; e += 256u) {
                float v = data_buf[base_off + e];
                sum += v * v;
            }
            sdata[tid] = sum;
            barrier();

            [[unroll]] for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }

            float norm = sqrt(sdata[0]);
            float divisor = norm > eps ? norm : eps;
            float inv = 1.0 / divisor;
            for (uint e = tid; e < head_dim; e += 256u)
                data_buf[base_off + e] = data_buf[base_off + e] * inv;
        }
        """;

    /// <summary>
    /// Batched GDN tile-heads (GQA-style broadcast) over <c>n_tok</c> rows. One thread per dst
    /// element: <c>dst[i,idx] = src[i*src_stride + (idx/head_dim % src_heads)*head_dim + idx%head_dim]</c>
    /// (tile, NOT torch repeat_interleave). <c>src_offset</c>/<c>dst_offset</c> are float base
    /// offsets (host-offset to Q or K region); <c>src_stride</c>/<c>dst_stride</c> are per-token
    /// strides (= conv channels / value_dim). Bit-identical to <c>n_tok</c> sequential
    /// <see cref="GdnTileHeads"/> calls. Mirrors CUDA <c>llm_gdn_tile_heads_batched</c>.
    /// Push constants: { uint src_heads, uint repeat, uint head_dim, uint src_offset, uint dst_offset, uint src_stride, uint dst_stride, uint n_tok }.
    /// Bindings: 0=src (in), 1=dst (out).
    /// Dispatch: (ceil(src_heads*repeat*head_dim/256), n_tok) workgroups of 256 threads.
    /// </summary>
    internal const string GdnTileHeadsBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Src { float src_data[]; };
        layout(binding = 1) writeonly buffer Dst { float dst_data[]; };

        layout(push_constant) uniform Params {
            uint src_heads;
            uint repeat;
            uint head_dim;
            uint src_offset;
            uint dst_offset;
            uint src_stride;
            uint dst_stride;
            uint n_tok;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x;
            uint i = gl_WorkGroupID.y;
            uint total = src_heads * repeat * head_dim;
            if (idx >= total || i >= n_tok) return;
            uint j = idx % head_dim;
            uint h_dst = idx / head_dim;
            uint h_src = h_dst % src_heads;
            dst_data[dst_offset + i * dst_stride + idx] =
                src_data[src_offset + i * src_stride + h_src * head_dim + j];
        }
        """;

    /// <summary>
    /// Fused sequential GDN recurrence scan over a chunk of <c>n_tok</c> tokens (issue #356 PR5a).
    /// ONE workgroup per v-head, <c>local_size_x = headDim</c> (HARDCODED 128 — same specialization
    /// as <see cref="GdnRecurrenceDecode"/>); each thread owns output column <c>j</c>. The workgroup
    /// loops the <c>n_tok</c> positions INTERNALLY, running the EXACT passes of the single-token
    /// decode at each step (decay→p[j]→d[j]→rank-1+readout→1/√d→RMSNorm→SiLU(z)) and carrying the
    /// per-head <c>D×D</c> state in the global state buffer between steps; a trailing
    /// <c>barrier()</c> makes the position boundary clean before the next step reloads shared inputs.
    /// This is the bit-identical fused form of <c>n_tok</c> sequential
    /// <see cref="GdnRecurrenceDecode"/> launches — NOT the parallel chunked-scan (which reorders
    /// the FP reductions). Mirrors CUDA <c>llm_gdn_recurrence_scan</c> op-for-op.
    ///
    /// Per-head input strides let q/k come from the tiled <c>[n_tok, value_dim]</c> buffers
    /// (q_stride/k_stride; head h at <c>i*stride + h*d</c>), v straight from the silu'd conv output
    /// <c>[n_tok, conv_ch]</c> at <c>v_head_off + h*d</c> (v_stride), z from <c>[n_tok, value_dim]</c>
    /// (z_stride), alpha/beta from <c>[n_tok, num_v_heads]</c>, output to <c>[n_tok, value_dim]</c>
    /// (o_stride).
    ///
    /// #290/#357 ring capture: when <c>n_capture &gt; 0</c> and <c>i &lt; n_capture</c>, each
    /// post-Pass-B state element is ALSO written into the ring buffer at
    /// <c>ring_scan_off + i*ring_slot_stride + state_base + ii*d + j</c> (the exact value the live
    /// state now holds → byte-identical to the device copy the per-position loop would issue). The
    /// ring binding is ALWAYS present; PR5a's prefill use and the unit test bind <c>state</c> as a
    /// placeholder and pass <c>n_capture = 0</c> so nothing is written (every ring store is guarded
    /// by <c>n_capture &gt; 0 &amp;&amp; i &lt; n_capture</c>). The scan arithmetic and the live
    /// state evolution are byte-unchanged regardless of capture.
    /// Push constants: { uint hv, uint d, float norm_eps, uint q_stride, uint k_stride, uint v_stride,
    ///   uint v_head_off, uint z_stride, uint o_stride, uint n_tok, uint ring_slot_stride,
    ///   uint n_capture, uint ring_scan_off }.
    /// Bindings: 0=state (in/out), 1=q, 2=k, 3=v, 4=alpha_in, 5=beta, 6=ssm_a, 7=dt_bias,
    ///   8=norm_weight, 9=z (all readonly), 10=output (writeonly), 11=ring (writeonly).
    /// Dispatch: hv workgroups of 128 threads (groupY=1; loops n_tok internally).
    /// </summary>
    internal const string GdnRecurrenceScan = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 128) in;

        layout(binding = 0)            buffer State  { float state_data[]; };
        layout(binding = 1) readonly   buffer Q      { float q_data[]; };
        layout(binding = 2) readonly   buffer K      { float k_data[]; };
        layout(binding = 3) readonly   buffer V      { float v_data[]; };
        layout(binding = 4) readonly   buffer AlphaIn{ float alpha_data[]; };
        layout(binding = 5) readonly   buffer Beta   { float beta_data[]; };
        layout(binding = 6) readonly   buffer SsmA   { float ssma_data[]; };
        layout(binding = 7) readonly   buffer DtBias { float dtbias_data[]; };
        layout(binding = 8) readonly   buffer NormW  { float normw_data[]; };
        layout(binding = 9) readonly   buffer Z      { float z_data[]; };
        layout(binding = 10) writeonly buffer O      { float o_data[]; };
        layout(binding = 11) writeonly buffer Ring   { float ring_data[]; };

        layout(push_constant) uniform Params {
            uint hv;
            uint d;
            float norm_eps;
            uint q_stride;
            uint k_stride;
            uint v_stride;
            uint v_head_off;
            uint z_stride;
            uint o_stride;
            uint n_tok;
            uint ring_slot_stride;
            uint n_capture;
            uint ring_scan_off;
            uint sigmoid_gate;
        };

        shared float sK[128];
        shared float sQ[128];
        shared float sV[128];
        shared float sZ[128];
        shared float sNormW[128];
        shared float sP[128];
        shared float sD[128];
        shared float sRed[128];

        void main() {
            uint h = gl_WorkGroupID.x;
            uint j = gl_LocalInvocationID.x;

            sNormW[j] = normw_data[j];          // layer-constant; each thread reads own j
            // d is fixed at 128 (== local_size_x == headDim, enforced by the wrapper). Using the
            // literal lets the SPIR-V compiler strength-reduce i*128 → i<<7 and unroll the loops.
            uint state_base = h * 16384u;       // h * d * d

            for (uint i = 0u; i < n_tok; i++) {
                uint qoff = i * q_stride + h * d;
                uint koff = i * k_stride + h * d;
                uint voff = i * v_stride + v_head_off + h * d;
                uint zoff = i * z_stride + h * d;
                sK[j] = k_data[koff + j];
                sQ[j] = q_data[qoff + j];
                sV[j] = v_data[voff + j];
                sZ[j] = z_data[zoff + j];
                barrier();

                float alpha_x = alpha_data[i * hv + h] + dtbias_data[h];
                float dt      = alpha_x >= 20.0 ? alpha_x : log(1.0 + exp(alpha_x));   // softplus
                float decay   = exp(dt * ssma_data[h]);
                float b_sc    = 1.0 / (1.0 + exp(-beta_data[i * hv + h]));

                // Pass A: decay S, accumulate p[j] = Σ_i k[i]·S[i,j].
                float p_local = 0.0;
                for (uint ii = 0u; ii < 128u; ii++) {
                    uint off = state_base + ii * 128u + j;
                    float sij = state_data[off] * decay;
                    state_data[off] = sij;
                    p_local += sK[ii] * sij;
                }
                sP[j] = p_local;
                barrier();

                float d_j = b_sc * (sV[j] - sP[j]);
                sD[j] = d_j;
                barrier();

                // Pass B: rank-1 update S[i,j] += k[i]·d[j], fused with readout o[j].
                // #290 ring capture: mirror each post-update element into ring slot i (same value
                // the live state now holds → byte-identical to the per-position device copy).
                bool capture = n_capture > 0u && i < n_capture;
                uint ring_i = ring_scan_off + i * ring_slot_stride + state_base;
                float o_local = 0.0;
                for (uint ii = 0u; ii < 128u; ii++) {
                    uint off = state_base + ii * 128u + j;
                    float sij = state_data[off] + sK[ii] * d_j;
                    state_data[off] = sij;
                    if (capture) ring_data[ring_i + ii * 128u + j] = sij;
                    o_local += sQ[ii] * sij;
                }
                o_local *= inversesqrt(128.0);

                sRed[j] = o_local * o_local;
                barrier();
                [[unroll]] for (uint s = 64u; s > 0u; s >>= 1) {
                    if (j < s) sRed[j] += sRed[j + s];
                    barrier();
                }
                float scale = inversesqrt(sRed[0] / 128.0 + norm_eps);
                float o_normed = o_local * scale * sNormW[j];

                float zv = sZ[j];
                float gate = (sigmoid_gate != 0u ? 1.0 : zv) / (1.0 + exp(-zv));
                o_data[i * o_stride + h * d + j] = o_normed * gate;
                barrier();                       // position boundary: next step reloads shared
            }
        }
        """;

    /// <summary>
    /// Chunk-parallel ("FlashQLA-style chunk_gated_delta_rule") GDN prefill scan over
    /// <c>n_tok</c> tokens (issue #356 PR5c). ONE workgroup per v-head, <c>local_size_x = headDim</c>
    /// (HARDCODED 128 — same specialization as <see cref="GdnRecurrenceScan"/>); thread <c>j</c> owns
    /// value-column <c>j</c> of the state, projections, pseudo-values and output. The workgroup walks
    /// the chunk grid (<c>GDN_CHUNK = 64</c> tokens per block) and resolves each block's intra-chunk
    /// delta-rule coupling by forward substitution over a fixed tile, rather than the per-token scan of
    /// <see cref="GdnRecurrenceScan"/>. Mirrors CUDA <c>llm_gdn_chunked_prefill</c> /
    /// CPU <c>GdnKernels.GdnRecurrenceChunkedPrefill</c> op-for-op.
    ///
    /// Numerically EQUAL to the sequential scan up to floating-point reduction order: the chunked form
    /// reorders the FP reductions, so it is argmax-stable but NOT byte-exact against
    /// <see cref="GdnRecurrenceScan"/> (the same parity class as the CUDA/CPU chunked path).
    ///
    /// Same per-head input strides as <see cref="GdnRecurrenceScan"/>: q/k from the tiled
    /// <c>[n_tok, value_dim]</c> buffers (q_stride/k_stride; head h at <c>i*stride + h*d</c>), v from
    /// the silu'd conv output <c>[n_tok, conv_ch]</c> at <c>v_head_off + h*d</c> (v_stride), z from
    /// <c>[n_tok, value_dim]</c> (z_stride), alpha/beta from <c>[n_tok, num_v_heads]</c>, output to
    /// <c>[n_tok, value_dim]</c> (o_stride). NO ring binding — chunked is clean-prefill only.
    ///
    /// Shared memory ≈ 34,560 bytes (<c>sNormW[128] + sCum/sG/sB[64] + sKK/sKQ[64*64] + sRed[128]</c>),
    /// over the 32 KB some GPUs guarantee — the wrapper gates on
    /// <c>VulkanBackend.SupportsGdnChunkedPrefill</c> and falls back to the scan otherwise.
    /// Push constants: { uint hv, uint d, float norm_eps, uint q_stride, uint k_stride, uint v_stride,
    ///   uint v_head_off, uint z_stride, uint o_stride, uint n_tok }.
    /// Bindings: 0=state (in/out), 1=q, 2=k, 3=v, 4=alpha_in, 5=beta, 6=ssm_a, 7=dt_bias,
    ///   8=norm_weight, 9=z (all readonly), 10=output (writeonly).
    /// Dispatch: hv workgroups of 128 threads (groupY=1; loops the chunk grid internally).
    /// </summary>
    internal const string GdnChunkedPrefill = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 128) in;

        layout(binding = 0)            buffer State  { float state_data[]; };
        layout(binding = 1) readonly   buffer Q      { float q_data[]; };
        layout(binding = 2) readonly   buffer K      { float k_data[]; };
        layout(binding = 3) readonly   buffer V      { float v_data[]; };
        layout(binding = 4) readonly   buffer AlphaIn{ float alpha_data[]; };
        layout(binding = 5) readonly   buffer Beta   { float beta_data[]; };
        layout(binding = 6) readonly   buffer SsmA   { float ssma_data[]; };
        layout(binding = 7) readonly   buffer DtBias { float dtbias_data[]; };
        layout(binding = 8) readonly   buffer NormW  { float normw_data[]; };
        layout(binding = 9) readonly   buffer Z      { float z_data[]; };
        layout(binding = 10) writeonly buffer O      { float o_data[]; };

        layout(push_constant) uniform Params {
            uint hv;
            uint d;
            float norm_eps;
            uint q_stride;
            uint k_stride;
            uint v_stride;
            uint v_head_off;
            uint z_stride;
            uint o_stride;
            uint n_tok;
        };

        // GDN_CHUNK = 64 (compile-time). d is fixed at 128 (== local_size_x == headDim).
        shared float sNormW[128];
        shared float sCum[64];          // cumulative log-decay (sequential)
        shared float sG[64];            // exp(cum_t)
        shared float sB[64];            // sigmoid(beta_t)
        shared float sKK[64 * 64];      // K_s·K_t  (lower triangle s<=t)
        shared float sKQ[64 * 64];      // K_s·Q_t  (lower triangle s<=t)
        shared float sRed[128];         // RMSNorm reduction

        void main() {
            uint h = gl_WorkGroupID.x;
            uint j = gl_LocalInvocationID.x;

            sNormW[j] = normw_data[j];          // layer-constant; each thread reads own j
            uint state_base = h * 16384u;       // h * d * d
            float inv_sqrt_d = inversesqrt(128.0);

            float projK[64];
            float projQ[64];
            float u[64];

            for (uint c0 = 0u; c0 < n_tok; c0 += 64u) {
                uint cN = n_tok - c0; if (cN > 64u) cN = 64u;

                // Per-token scalars: cumulative log-decay is sequential → thread 0 fills shared.
                if (j == 0u) {
                    float run = 0.0;
                    for (uint t = 0u; t < cN; t++) {
                        float ax = alpha_data[(c0 + t) * hv + h] + dtbias_data[h];
                        float dt = ax >= 20.0 ? ax : log(1.0 + exp(ax));     // softplus
                        run += dt * ssma_data[h];
                        sCum[t] = run;
                        sG[t]   = exp(run);
                        sB[t]   = 1.0 / (1.0 + exp(-beta_data[(c0 + t) * hv + h]));
                    }
                }
                barrier();

                // K·K and K·Q dot matrices (lower triangle s<=t); shared across all columns j.
                for (uint idx = j; idx < cN * cN; idx += 128u) {
                    uint t = idx / cN;
                    uint s = idx - t * cN;
                    if (s <= t) {
                        uint ks = (c0 + s) * k_stride + h * d;
                        uint kt = (c0 + t) * k_stride + h * d;
                        uint qt = (c0 + t) * q_stride + h * d;
                        float kk = 0.0, kq = 0.0;
                        for (uint i = 0u; i < 128u; i++) {
                            float ksi = k_data[ks + i];
                            kk += ksi * k_data[kt + i];
                            kq += ksi * q_data[qt + i];
                        }
                        sKK[t * 64u + s] = kk;
                        sKQ[t * 64u + s] = kq;
                    }
                }
                barrier();

                // S0 projections (column j): projK[t]=Σ_i K_t[i]·S0[i,j], projQ[t]=Σ_i Q_t[i]·S0[i,j].
                for (uint t = 0u; t < cN; t++) {
                    uint kt = (c0 + t) * k_stride + h * d;
                    uint qt = (c0 + t) * q_stride + h * d;
                    float pk = 0.0, pq = 0.0;
                    for (uint i = 0u; i < 128u; i++) {
                        float sij = state_data[state_base + i * 128u + j];
                        pk += k_data[kt + i] * sij;
                        pq += q_data[qt + i] * sij;
                    }
                    projK[t] = pk;
                    projQ[t] = pq;
                }

                // Forward substitution: u_t = b_t(v_t − g_t·projK_t) − Σ_{s<t} A[t,s] u_s.
                for (uint t = 0u; t < cN; t++) {
                    uint vt = (c0 + t) * v_stride + v_head_off + h * d;
                    float bt = sB[t];
                    float uj = bt * (v_data[vt + j] - sG[t] * projK[t]);
                    for (uint s = 0u; s < t; s++) {
                        float a = bt * exp(sCum[t] - sCum[s]) * sKK[t * 64u + s];
                        uj -= a * u[s];
                    }
                    u[t] = uj;
                }

                // Output + per-head RMSNorm + SiLU(z) gate.
                for (uint t = 0u; t < cN; t++) {
                    float o = sG[t] * projQ[t];
                    for (uint s = 0u; s <= t; s++)
                        o += exp(sCum[t] - sCum[s]) * sKQ[t * 64u + s] * u[s];
                    o *= inv_sqrt_d;

                    sRed[j] = o * o;
                    barrier();
                    [[unroll]] for (uint red = 64u; red > 0u; red >>= 1) {
                        if (j < red) sRed[j] += sRed[j + red];
                        barrier();
                    }
                    float scale = inversesqrt(sRed[0] / 128.0 + norm_eps);
                    float on = o * scale * sNormW[j];
                    float zv = z_data[(c0 + t) * z_stride + h * d + j];
                    float silu = zv / (1.0 + exp(-zv));
                    o_data[(c0 + t) * o_stride + h * d + j] = on * silu;
                    barrier();
                }

                // State carry: S[i,j] = g_{cN-1}·S[i,j] + Σ_s exp(cum_{cN-1}−cum_s)·K_s[i]·u_s.
                float gLast = sG[cN - 1u];
                float cumLast = sCum[cN - 1u];
                for (uint i = 0u; i < 128u; i++) {
                    uint off = state_base + i * 128u + j;
                    float acc = gLast * state_data[off];
                    for (uint s = 0u; s < cN; s++) {
                        uint ks = (c0 + s) * k_stride + h * d;
                        acc += exp(cumLast - sCum[s]) * k_data[ks + i] * u[s];
                    }
                    state_data[off] = acc;
                }
                barrier();   // chunk boundary: next chunk overwrites shared
            }
        }
        """;

    /// <summary>
    /// RoPE NEOX *partial* rotation: rotates only the first <c>rope_dim</c> of each
    /// <c>head_dim</c>-wide head and passes dims <c>[rope_dim, head_dim)</c> through untouched.
    /// qwen35moe/qwen36 Gated-Attention rotates only the first 64 of each 256-dim head; the
    /// frequency exponent uses <c>rope_dim</c> (NOT <c>head_dim</c>) — matching CUDA
    /// <c>llm_rope_neox_partial</c> and CPU <c>SimdKernels.ApplyRoPECachedNeoxPartial</c>.
    /// Pair layout: (i, i + rope_dim/2) for i ∈ [0, rope_dim/2). One thread per pair.
    /// Push constants: { uint num_heads, uint head_dim, uint rope_dim, int position, float theta }.
    /// Bindings: 0=x (in/out). Distinct from <see cref="RoPENeox"/>, which rotates the full head_dim.
    /// </summary>
    internal const string RoPENeoxPartial = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            uint rope_dim;
            int position;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint rope_half = rope_dim / 2u;
            uint total_pairs = num_heads * rope_half;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / rope_half;
            uint i = pair_idx % rope_half;

            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(rope_dim));
            float angle = float(position) * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint head_base = h * head_dim;
            uint a_idx = head_base + i;
            uint b_idx = head_base + i + rope_half;
            float x0 = x_data[a_idx];
            float x1 = x_data[b_idx];
            x_data[a_idx] = x0 * cos_a - x1 * sin_a;
            x_data[b_idx] = x0 * sin_a + x1 * cos_a;
            // Dims [rope_dim, head_dim) pass through untouched (never written).
        }
        """;

    /// <summary>
    /// Batched partial NEOX RoPE: the <see cref="RoPENeoxPartial"/> sibling of
    /// <see cref="RoPENeoxBatched"/>. Rotates only the first <c>rope_dim</c> of each
    /// <c>head_dim</c>-wide head over each of <c>n_tok</c> rows of a
    /// <c>[n_tok][num_heads*head_dim]</c> buffer in ONE dispatch; token t (row
    /// <c>gl_WorkGroupID.y</c>) uses position = <c>base_position + t</c>. The frequency exponent
    /// uses <c>rope_dim</c> (NOT <c>head_dim</c>) — matching CUDA <c>llm_rope_neox_partial_batched</c>
    /// and <see cref="RoPENeoxPartial"/>. Bit-identical to <c>n_tok</c> separate
    /// <see cref="RoPENeoxPartial"/> calls at positions base_position, base_position+1, ….
    /// Pair index = <c>gl_GlobalInvocationID.x</c>, token row t = <c>gl_WorkGroupID.y</c> (dispatch
    /// ceil(total_pairs/256) × n_tok groups). Dims <c>[rope_dim, head_dim)</c> pass through untouched.
    /// Push constants: { uint num_heads, uint head_dim, uint rope_dim, int position, float theta }
    /// (position carries base_position; n_tok comes from the dispatched Y group count).
    /// Bindings: 0=x (in/out).
    /// </summary>
    internal const string RoPENeoxPartialBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            uint rope_dim;
            int position;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x;
            uint token    = gl_WorkGroupID.y;
            uint rope_half = rope_dim / 2u;
            uint total_pairs = num_heads * rope_half;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / rope_half;
            uint i = pair_idx % rope_half;

            int pos = position + int(token);
            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(rope_dim));
            float angle = float(pos) * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint head_base = token * num_heads * head_dim + h * head_dim;
            uint a_idx = head_base + i;
            uint b_idx = head_base + i + rope_half;
            float x0 = x_data[a_idx];
            float x1 = x_data[b_idx];
            x_data[a_idx] = x0 * cos_a - x1 * sin_a;
            x_data[b_idx] = x0 * sin_a + x1 * cos_a;
            // Dims [rope_dim, head_dim) pass through untouched (never written).
        }
        """;

    /// <summary>
    /// Strided de-interleave of qwen35moe's Gated-Attention <c>[Q‖G]</c> output. The input
    /// <paramref name="qg"/> is laid out per head as <c>[Q[head_dim] ‖ G[head_dim]]</c>
    /// (stride <c>2*head_dim</c> per head); this splits it into contiguous
    /// <c>q[num_heads*head_dim]</c> and <c>g[num_heads*head_dim]</c>. Mirrors CUDA
    /// <c>llm_split_qg</c> op-for-op. One thread per (h, j).
    /// Push constants: { uint num_heads, uint head_dim }.
    /// Bindings: 0=qg (in), 1=q (out), 2=g (out).
    /// </summary>
    internal const string SplitQG = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer QG { float qg_data[]; };
        layout(binding = 1) writeonly buffer Q  { float q_data[]; };
        layout(binding = 2) writeonly buffer G  { float g_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = num_heads * head_dim;
            if (idx >= total) return;

            uint h = idx / head_dim;
            uint j = idx % head_dim;
            uint src_base = h * head_dim * 2u;
            // dst index == idx (h*head_dim + j); only the src stride needs the 2x.
            q_data[idx] = qg_data[src_base + j];
            g_data[idx] = qg_data[src_base + head_dim + j];
        }
        """;

    /// <summary>
    /// Batched strided de-interleave: applies <see cref="SplitQG"/> to each of <c>n_tok</c> rows of
    /// the <c>[n_tok][num_heads*head_dim*2]</c> input in ONE dispatch (the <see cref="SplitQG"/>
    /// sibling of the batched ops). The <paramref name="qg"/> row stride is
    /// <c>num_heads*head_dim*2</c>; the q/g row stride is <c>num_heads*head_dim</c>. Token index
    /// t = <c>gl_WorkGroupID.y</c>, (h, j) index = <c>gl_GlobalInvocationID.x</c>. Bit-identical to
    /// <c>n_tok</c> separate <see cref="SplitQG"/> calls. Mirrors CUDA <c>llm_split_qg_batched</c>.
    /// Push constants: { uint num_heads, uint head_dim } (n_tok from the dispatched Y group count).
    /// Bindings: 0=qg (in), 1=q (out), 2=g (out).
    /// </summary>
    internal const string SplitQGBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer QG { float qg_data[]; };
        layout(binding = 1) writeonly buffer Q  { float q_data[]; };
        layout(binding = 2) writeonly buffer G  { float g_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x;
            uint token = gl_WorkGroupID.y;
            uint total = num_heads * head_dim;
            if (idx >= total) return;

            uint h = idx / head_dim;
            uint j = idx % head_dim;
            uint qg_base  = token * num_heads * head_dim * 2u + h * head_dim * 2u;
            uint out_base = token * total + h * head_dim;
            q_data[out_base + j] = qg_data[qg_base + j];
            g_data[out_base + j] = qg_data[qg_base + head_dim + j];
        }
        """;

    /// <summary>
    /// Fused in-place sigmoid-gate: <c>x[i] *= 1/(1+exp(-gate[i]))</c>. Replaces a Sigmoid +
    /// ElementwiseMul pair for the qwen35moe Gated-Attention output gate. Mirrors CUDA
    /// <c>llm_sigmoid_mul_inplace</c>. One thread per element.
    /// Push constants: { uint n }.
    /// Bindings: 0=x (in/out), 1=gate (in).
    /// </summary>
    internal const string SigmoidMulInPlace = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };
        layout(binding = 1) readonly buffer Gate { float gate_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            x_data[i] *= 1.0 / (1.0 + exp(-gate_data[i]));
        }
        """;

    /// <summary>
    /// Per-head RMSNorm: applies RMSNorm independently to each head-sized chunk.
    /// data[h*head_dim + i] = data[h*head_dim + i] / rms_h * weight[i]
    /// where rms_h = sqrt(mean(data[h*head_dim .. (h+1)*head_dim]^2) + eps).
    ///
    /// One workgroup per head. Weight is [head_dim] shared across all heads.
    /// Push constants: { uint head_dim, uint num_heads, float eps }.
    /// Bindings: 0=data (in/out), 1=weight (in).
    /// Dispatch: num_heads workgroups of 256 threads.
    /// </summary>
    internal const string HeadNorm = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data   { float data_buf[]; };
        layout(binding = 1) readonly buffer Weight { float weight_data[]; };

        layout(push_constant) uniform Params {
            uint head_dim;
            uint num_heads;
            float eps;
            // 0 = weight is shared across heads (Qwen3 style, len = head_dim).
            // head_dim = per-channel weight (OLMoE style, len = num_heads*head_dim).
            uint weight_stride;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint head = gl_WorkGroupID.x;
            if (head >= num_heads) return;

            uint base_off = head * head_dim;
            uint w_off    = head * weight_stride;

            // Phase 1: accumulate sum of squares
            float sum = 0.0;
            for (uint i = tid; i < head_dim; i += 256) {
                float v = data_buf[base_off + i];
                sum += v * v;
            }
            sdata[tid] = sum;
            barrier();

            // Phase 2: parallel reduction
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }

            // Phase 3: normalize in-place with weight
            float scale = inversesqrt(sdata[0] / float(head_dim) + eps);
            for (uint i = tid; i < head_dim; i += 256) {
                data_buf[base_off + i] = data_buf[base_off + i] * scale * weight_data[w_off + i];
            }
        }
        """;

    /// <summary>
    /// Batched per-head RMSNorm: applies <see cref="HeadNorm"/> independently to each head of
    /// each of <c>num_tokens</c> rows in a <c>[num_tokens][num_heads*head_dim]</c> buffer, in a
    /// single dispatch. Processes <c>num_tokens * num_heads</c> head-groups: head index
    /// h = <c>gl_WorkGroupID.x</c>, token row r = <c>gl_WorkGroupID.y</c> (dispatch
    /// num_heads × num_tokens groups). The weight (shared <c>[head_dim]</c> for Qwen3, or
    /// per-channel <c>[num_heads*head_dim]</c> for OLMoE via weight_stride) is shared across rows.
    /// Bit-identical to <c>num_tokens</c> separate <see cref="HeadNorm"/> calls.
    /// Push constants: { uint head_dim, uint num_heads, float eps, uint weight_stride, uint num_tokens }.
    /// Bindings: 0=data ([num_tokens][num_heads*head_dim], in/out), 1=weight (in).
    /// </summary>
    internal const string HeadNormBatched = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data   { float data_buf[]; };
        layout(binding = 1) readonly buffer Weight { float weight_data[]; };

        layout(push_constant) uniform Params {
            uint head_dim;
            uint num_heads;
            float eps;
            // 0 = weight shared across heads (Qwen3, len = head_dim).
            // head_dim = per-channel weight (OLMoE, len = num_heads*head_dim).
            uint weight_stride;
            uint num_tokens;
        };

        shared float sdata[256];

        void main() {
            uint tid  = gl_LocalInvocationID.x;
            uint head = gl_WorkGroupID.x;
            uint row  = gl_WorkGroupID.y;
            if (head >= num_heads || row >= num_tokens) return;

            uint row_off  = row * num_heads * head_dim;
            uint base_off = row_off + head * head_dim;
            uint w_off    = head * weight_stride;

            // Phase 1: accumulate sum of squares for this token's head.
            float sum = 0.0;
            for (uint i = tid; i < head_dim; i += 256) {
                float v = data_buf[base_off + i];
                sum += v * v;
            }
            sdata[tid] = sum;
            barrier();

            // Phase 2: parallel reduction.
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }

            // Phase 3: normalize in-place with weight.
            float scale = inversesqrt(sdata[0] / float(head_dim) + eps);
            for (uint i = tid; i < head_dim; i += 256) {
                data_buf[base_off + i] = data_buf[base_off + i] * scale * weight_data[w_off + i];
            }
        }
        """;

    /// <summary>
    /// Per-head RMS normalization without learned weights (L2 normalize).
    /// Used for Llama4TextL2Norm in QK-norm.
    /// Push constants: { uint head_dim, uint num_heads, float eps }.
    /// </summary>
    internal const string HeadNormPure = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data_buf[]; };

        layout(push_constant) uniform Params {
            uint head_dim;
            uint num_heads;
            float eps;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint head = gl_WorkGroupID.x;
            if (head >= num_heads) return;

            uint base_off = head * head_dim;

            float sum = 0.0;
            for (uint i = tid; i < head_dim; i += 256) {
                float v = data_buf[base_off + i];
                sum += v * v;
            }
            sdata[tid] = sum;
            barrier();

            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }

            float scale = inversesqrt(sdata[0] / float(head_dim) + eps);
            for (uint i = tid; i < head_dim; i += 256) {
                data_buf[base_off + i] = data_buf[base_off + i] * scale;
            }
        }
        """;

    /// <summary>
    /// Element-wise multiply: output[i] = a[i] * b[i]
    /// Push constants: { uint n }.
    /// Bindings: 0=a, 1=b, 2=output.
    /// </summary>
    internal const string ElementwiseMul = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer BufA { float a_data[]; };
        layout(binding = 1) readonly buffer BufB { float b_data[]; };
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            c_data[i] = a_data[i] * b_data[i];
        }
        """;

    /// <summary>
    /// RoPE: interleaved pair rotation. Used by LLaMA, Mistral, SmolLM, etc.
    /// Push constants: { uint num_heads, uint head_dim, int position, float theta }.
    /// Bindings: 0=x (in/out).
    /// Each thread handles one pair (2 elements).
    /// </summary>
    internal const string RoPE = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            int position;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint half_dim = head_dim / 2;
            uint total_pairs = num_heads * half_dim;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / half_dim;
            uint i = pair_idx % half_dim;

            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(head_dim));
            float angle = float(position) * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint base_idx = h * head_dim + 2 * i;
            float x0 = x_data[base_idx];
            float x1 = x_data[base_idx + 1];
            x_data[base_idx]     = x0 * cos_a - x1 * sin_a;
            x_data[base_idx + 1] = x0 * sin_a + x1 * cos_a;
        }
        """;

    /// <summary>
    /// RoPE: NEOX/half rotation (pairs offset by head_dim/2). Used by Qwen, Phi, Gemma, Falcon, etc.
    /// </summary>
    internal const string RoPENeox = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            int position;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint half_dim = head_dim / 2;
            uint total_pairs = num_heads * half_dim;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / half_dim;
            uint i = pair_idx % half_dim;

            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(head_dim));
            float angle = float(position) * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint head_base = h * head_dim;
            uint a_idx = head_base + i;
            uint b_idx = head_base + i + half_dim;
            float x0 = x_data[a_idx];
            float x1 = x_data[b_idx];
            x_data[a_idx] = x0 * cos_a - x1 * sin_a;
            x_data[b_idx] = x0 * sin_a + x1 * cos_a;
        }
        """;

    /// <summary>
    /// Batched interleaved-pair RoPE: applies <see cref="RoPE"/> to each of <c>num_tokens</c>
    /// independent rows of a <c>[num_tokens][num_heads*head_dim]</c> buffer in one dispatch, where
    /// row r uses position = <c>base_pos + r</c> (per-token absolute position). Pair index in
    /// <c>gl_GlobalInvocationID.x</c>, token row r = <c>gl_WorkGroupID.y</c> (dispatch
    /// ceil(total_pairs/256) × num_tokens groups). Each row computes its own cos/sin from
    /// base_pos+r, so it is bit-identical to <c>num_tokens</c> separate <see cref="RoPE"/> calls
    /// with positions base_pos, base_pos+1, ….
    /// Push constants: { uint num_heads, uint head_dim, int base_pos, float theta }.
    /// Bindings: 0=x ([num_tokens][num_heads*head_dim], in/out).
    /// (num_tokens comes from the dispatched Y group count; no separate push-constant needed.)
    /// </summary>
    internal const string RoPEBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            int base_pos;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x;
            uint row      = gl_WorkGroupID.y;
            uint half_dim = head_dim / 2;
            uint total_pairs = num_heads * half_dim;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / half_dim;
            uint i = pair_idx % half_dim;

            int position = base_pos + int(row);
            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(head_dim));
            float angle = float(position) * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint row_off = row * num_heads * head_dim;
            uint base_idx = row_off + h * head_dim + 2 * i;
            float x0 = x_data[base_idx];
            float x1 = x_data[base_idx + 1];
            x_data[base_idx]     = x0 * cos_a - x1 * sin_a;
            x_data[base_idx + 1] = x0 * sin_a + x1 * cos_a;
        }
        """;

    /// <summary>
    /// Batched NEOX/half-rotation RoPE: the <see cref="RoPENeox"/> sibling of
    /// <see cref="RoPEBatched"/>. Applies NEOX RoPE to each of <c>num_tokens</c> rows of a
    /// <c>[num_tokens][num_heads*head_dim]</c> buffer in one dispatch; row r uses position
    /// = <c>base_pos + r</c>. Bit-identical to <c>num_tokens</c> separate <see cref="RoPENeox"/>
    /// calls. Push constants: { uint num_heads, uint head_dim, int base_pos, float theta }.
    /// Bindings: 0=x (in/out). Pair index = <c>gl_GlobalInvocationID.x</c>, token row =
    /// <c>gl_WorkGroupID.y</c>.
    /// </summary>
    internal const string RoPENeoxBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            int base_pos;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x;
            uint row      = gl_WorkGroupID.y;
            uint half_dim = head_dim / 2;
            uint total_pairs = num_heads * half_dim;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / half_dim;
            uint i = pair_idx % half_dim;

            int position = base_pos + int(row);
            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(head_dim));
            float angle = float(position) * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint row_off = row * num_heads * head_dim;
            uint head_base = row_off + h * head_dim;
            uint a_idx = head_base + i;
            uint b_idx = head_base + i + half_dim;
            float x0 = x_data[a_idx];
            float x1 = x_data[b_idx];
            x_data[a_idx] = x0 * cos_a - x1 * sin_a;
            x_data[b_idx] = x0 * sin_a + x1 * cos_a;
        }
        """;

    /// <summary>
    /// RoPE NEOX with a per-pair position (M-RoPE: Qwen2-VL / Qwen2.5-VL / Qwen3-VL image tokens, where each
    /// pair's section uses the token's t, h or w position). Identical to <see cref="RoPENeox"/> except the
    /// angle uses <c>pair_pos[i]</c> (binding 1, size head_dim/2) instead of the push-constant position.
    /// Mirrors the CPU <c>ForwardPass.FillMRopeCosSin</c> (ggml rope_multi: sections do not reset the ladder).
    /// Push constants: { uint num_heads, uint head_dim, int position (unused), float theta }.
    /// </summary>
    internal const string RoPENeoxPairPos = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };
        layout(binding = 1) readonly buffer PairPos { float pair_pos[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            int position;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint half_dim = head_dim / 2;
            uint total_pairs = num_heads * half_dim;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / half_dim;
            uint i = pair_idx % half_dim;

            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(head_dim));
            float angle = pair_pos[i] * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint head_base = h * head_dim;
            uint a_idx = head_base + i;
            uint b_idx = head_base + i + half_dim;
            float x0 = x_data[a_idx];
            float x1 = x_data[b_idx];
            x_data[a_idx] = x0 * cos_a - x1 * sin_a;
            x_data[b_idx] = x0 * sin_a + x1 * cos_a;
        }
        """;

    /// <summary>
    /// RoPE NEOX with per-half-dim freq_factors (Gemma 4 global / non-SWA layers). Identical to
    /// <see cref="RoPENeox"/> except each pair's frequency is divided by <c>freq_factors[i]</c>
    /// (binding 1, size head_dim/2), masking the high-frequency tail to ~identity for long
    /// context. Mirrors the CUDA <c>llm_rope_neox_with_factors</c> kernel and the CPU
    /// <c>SimdKernels.BuildRopeTable(..., globalFreqFactors)</c> path. llama.cpp gemma4.cpp:191
    /// applies this only to non-SWA layers; SWA layers use plain <see cref="RoPENeox"/>.
    /// Push constants: { uint num_heads, uint head_dim, int position, float theta }.
    /// </summary>
    internal const string RoPENeoxWithFactors = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };
        layout(binding = 1) readonly buffer FreqFactors { float freq_factors[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            int position;
            float theta;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint half_dim = head_dim / 2;
            uint total_pairs = num_heads * half_dim;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / half_dim;
            uint i = pair_idx % half_dim;

            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(head_dim));
            freq /= freq_factors[i];
            float angle = float(position) * freq;
            float cos_a = cos(angle);
            float sin_a = sin(angle);

            uint head_base = h * head_dim;
            uint a_idx = head_base + i;
            uint b_idx = head_base + i + half_dim;
            float x0 = x_data[a_idx];
            float x1 = x_data[b_idx];
            x_data[a_idx] = x0 * cos_a - x1 * sin_a;
            x_data[b_idx] = x0 * sin_a + x1 * cos_a;
        }
        """;

    /// <summary>
    /// Batched RoPE with per-pair frequency factors and a magnitude scale, NORM (interleaved) or
    /// NEOX (half) pairing — the generic form of <see cref="RoPEBatched"/>/<see cref="RoPENeoxBatched"/>
    /// for models that ship <c>rope_freqs.weight</c> (Llama-3.1-style scaling, Apertus) or LongRoPE
    /// <c>rope_factors_short/long</c>. Pair i of row r (position base_pos + r) rotates by
    /// (base_pos + r) * theta^(-2i/d) / freq_factors[i], and cos/sin are multiplied by mscale
    /// (LongRoPE's rope.scaling.attn_factor; 1 otherwise) — the same table the CPU pass builds
    /// (SimdKernels.BuildRopeTable with freqFactors, then ScaleInPlace by RopeAttnFactor).
    /// Only the leading rot_dim channels of each head_dim-wide head rotate (MLA's rope part; rot_dim =
    /// head_dim otherwise), with frequencies over rot_dim.
    /// Push constants: { uint num_heads, uint head_dim, int base_pos, float theta, uint neox, float mscale, uint rot_dim }.
    /// Bindings: 0=x ([num_tokens][num_heads*head_dim], in/out), 1=freq_factors[rot_dim/2].
    /// Dispatch ceil(num_heads*head_dim/2 / 256) x num_tokens groups.
    /// </summary>
    internal const string RoPEFactorsBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };
        layout(binding = 1) readonly buffer FreqFactors { float freq_factors[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            int base_pos;
            float theta;
            uint neox;
            float mscale;
            uint rot_dim;
        };

        void main() {
            uint pair_idx = gl_GlobalInvocationID.x;
            uint row      = gl_WorkGroupID.y;
            uint half_dim = rot_dim / 2;
            uint total_pairs = num_heads * half_dim;
            if (pair_idx >= total_pairs) return;

            uint h = pair_idx / half_dim;
            uint i = pair_idx % half_dim;

            int position = base_pos + int(row);
            float freq = 1.0 / pow(theta, 2.0 * float(i) / float(rot_dim)) / freq_factors[i];
            float angle = float(position) * freq;
            float cos_a = cos(angle) * mscale;
            float sin_a = sin(angle) * mscale;

            uint head_base = row * num_heads * head_dim + h * head_dim;
            uint a_idx = neox != 0u ? head_base + i : head_base + 2u * i;
            uint b_idx = neox != 0u ? head_base + i + half_dim : head_base + 2u * i + 1u;
            float x0 = x_data[a_idx];
            float x1 = x_data[b_idx];
            x_data[a_idx] = x0 * cos_a - x1 * sin_a;
            x_data[b_idx] = x0 * sin_a + x1 * cos_a;
        }
        """;

    /// <summary>
    /// Softmax in-place (3-pass: max, exp+sum, normalize).
    /// Uses workgroup shared memory for reductions.
    /// Push constants: { uint n }.
    /// Bindings: 0=x (in/out).
    /// Dispatch: 1 workgroup of 256 threads.
    /// </summary>
    internal const string Softmax = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params { uint n; };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;

            // Pass 1: find max
            float local_max = -1.0/0.0; // -inf
            for (uint i = tid; i < n; i += 256)
                local_max = max(local_max, x_data[i]);
            sdata[tid] = local_max;
            barrier();

            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            // No extra barrier needed — last reduction iteration's barrier
            // guarantees sdata[0] is visible to all threads

            // Pass 2: exp(x - max) and sum
            float local_sum = 0.0;
            for (uint i = tid; i < n; i += 256) {
                float e = exp(x_data[i] - max_val);
                x_data[i] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();

            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float sum_val = sdata[0];

            // Pass 3: normalize
            float inv_sum = 1.0 / sum_val;
            for (uint i = tid; i < n; i += 256)
                x_data[i] *= inv_sum;
        }
        """;

    /// <summary>
    /// Element-wise sigmoid in-place: x[i] = 1 / (1 + exp(-x[i])).
    /// Used for Llama-4 MoE router gating.
    /// Push constants: { uint n }.
    /// Bindings: 0=x (in/out).
    /// </summary>
    internal const string Sigmoid = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer X { float x_data[]; };

        layout(push_constant) uniform Params { uint n; };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            x_data[i] = 1.0 / (1.0 + exp(-x_data[i]));
        }
        """;

    /// <summary>
    /// Embedding lookup: copy one row from F32 embedding table to output.
    /// Push constants: { uint token_id, uint emb_dim }.
    /// Bindings: 0=embedding_table[vocab_size*emb_dim], 1=output[emb_dim].
    /// </summary>
    internal const string EmbedLookup = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer EmbTable { float emb_table[]; };
        layout(binding = 1) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint token_id;
            uint emb_dim;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= emb_dim) return;
            output_data[i] = emb_table[token_id * emb_dim + i];
        }
        """;

    /// <summary>
    /// Embedding lookup from Q4_K quantized table: dequantize one row to F32 output.
    /// 256 threads cooperate: each processes one block (256 elements) sequentially,
    /// with each thread handling one element per block.
    ///
    /// Push constants: { uint token_id, uint emb_dim }.
    /// Bindings: 0=quantized_table (uint8 via uint32[]), 1=output[emb_dim].
    /// Dispatch: 1 workgroup.
    /// </summary>
    internal const string EmbedLookupQ4K = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer EmbTable { uint emb_data[]; };
        layout(binding = 1) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint token_id;
            uint emb_dim;
        };

        shared uint blk[36]; // 144 bytes = one Q4_K block in shared memory

        uint sReadByte(uint byteOffset) {
            return (blk[byteOffset >> 2] >> ((byteOffset & 3) * 8)) & 0xFF;
        }

        float sReadHalf(uint byteOffset) {
            uint lo = sReadByte(byteOffset);
            uint hi = sReadByte(byteOffset + 1);
            return unpackHalf2x16(lo | (hi << 8)).x;
        }

        void sGetScaleMin(uint j, out float sc, out float m) {
            if (j < 4) {
                sc = float(sReadByte(4 + j) & 63);
                m  = float(sReadByte(4 + j + 4) & 63);
            } else {
                sc = float((sReadByte(4 + j + 4) & 0xF) | ((sReadByte(4 + j - 4) >> 6) << 4));
                m  = float((sReadByte(4 + j + 4) >> 4) | ((sReadByte(4 + j) >> 6) << 4));
            }
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint num_blocks = emb_dim >> 8; // emb_dim / 256

            // Byte offset to the start of this token's row
            uint bytes_per_row = num_blocks * 144;
            uint row_base = token_id * (bytes_per_row >> 2); // in uint32 units

            for (uint block = 0; block < num_blocks; block++) {
                // Cooperatively load 36 uint32s (144 bytes) into shared memory
                uint blk_word_base = row_base + (block * 144 >> 2);
                if (tid < 36)
                    blk[tid] = emb_data[blk_word_base + tid];
                barrier();

                // Each thread dequantizes its element
                uint chunk = tid >> 6;
                uint sub = tid & 63;
                bool is_upper = sub >= 32;
                uint byte_pos = sub & 31;

                float d = sReadHalf(0);
                float dmin = sReadHalf(2);

                uint si = chunk * 2 + (is_upper ? 1u : 0u);
                float sc, mn;
                sGetScaleMin(si, sc, mn);

                uint qbyte = sReadByte(16 + chunk * 32 + byte_pos);
                uint nibble = is_upper ? (qbyte >> 4) : (qbyte & 0xF);

                output_data[block * 256 + tid] = d * sc * float(nibble) - dmin * mn;

                barrier();
            }
        }
        """;

    /// <summary>
    /// Embedding lookup from a Q6_K quantized table: dequantize one row to F32 output.
    /// Mirrors the CUDA <c>llm_embed_lookup_q6k</c> kernel (and thus <see cref="MatVecQ6K"/>
    /// and the CPU <c>DequantQ6K</c>) — keeps a large Q6_K tied embedding (e.g. Gemma 4 12B,
    /// [3840, 262144] ≈ 787 MiB raw) off the F32 dequant path that would burn ~4 GB of VRAM.
    ///
    /// 256 threads cooperate: each processes one block (256 elements) sequentially, thread
    /// <c>tid</c> emitting element <c>tid</c> of each 256-element super-block.
    /// Q6_K block (210 bytes per 256 elements):
    ///   [0:128]   ql — lower 4 bits
    ///   [128:192] qh — upper 2 bits
    ///   [192:208] 16 int8 scales
    ///   [208:210] FP16 d (super-block scale)
    ///
    /// Push constants: { uint token_id, uint emb_dim }.
    /// Bindings: 0=quantized_table (uint8 via uint32[]), 1=output[emb_dim].
    /// Dispatch: 1 workgroup.
    /// </summary>
    internal const string EmbedLookupQ6K = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer EmbTable { uint emb_data[]; };
        layout(binding = 1) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint token_id;
            uint emb_dim;
        };

        // Read directly from global memory with absolute byte offsets (no shared
        // memory): Q6_K blocks are 210 bytes, so a block's start is not necessarily
        // 4-byte aligned, which would break a uint32-indexed shared-memory copy.
        // Same byte-addressing approach as MatVecQ6K's gByte.
        uint gByte(uint b) { return (emb_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }
        int  gInt8(uint b) { int v = int(gByte(b)); return v >= 128 ? v - 256 : v; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint num_blocks = emb_dim >> 8; // emb_dim / 256

            // Byte offset to the start of this token's row (210 bytes/block).
            uint bytes_per_row = num_blocks * 210;
            uint row_byte_base = token_id * bytes_per_row;

            uint lane = tid & 31u;          // 0..31
            uint g    = tid >> 5;           // group 0..7
            uint isc  = lane >> 4;          // 0 or 1 (scale half)

            for (uint block = 0; block < num_blocks; block++) {
                uint b0 = row_byte_base + block * 210;

                float d = unpackHalf2x16(gByte(b0 + 208) | (gByte(b0 + 209) << 8)).x;
                float scale = d * float(gInt8(b0 + 192 + 2u * g + isc));

                // ql byte: groups {0,2}->ql0, {1,3}->ql1, {4,6}->ql2, {5,7}->ql3 (+lane).
                uint ql_index = (g < 4u) ? (g & 1u) : (2u + (g & 1u));
                uint ql_byte  = gByte(b0 + ql_index * 32u + lane);
                uint high     = (g >> 1) & 1u;  // groups 2,3,6,7 use the high nibble
                uint nib      = (high != 0u) ? (ql_byte >> 4) : (ql_byte & 0xFu);

                // qh: groups 0-3 from qh0 (offset 128), 4-7 from qh1 (160); 2-bit field per group.
                uint qh_byte = (g < 4u) ? gByte(b0 + 128 + lane) : gByte(b0 + 160 + lane);
                uint shift   = 2u * (g & 3u);
                int q = int(nib | (((qh_byte >> shift) & 3u) << 4)) - 32;

                output_data[block * 256 + tid] = scale * float(q);
            }
        }
        """;

    /// <summary>
    /// Embedding lookup from a Q3_K quantized table: dequantize one row to F32 output.
    /// Mirrors the CPU <c>DequantQ3K</c> (Dequantize.cs) bit-for-bit — added so a large Q3_K
    /// tied/untied embedding (e.g. qwen35 hybrid-GDN's [5120, 248320] token_embd.weight, 521 MiB
    /// raw) doesn't fall through to the generic F32-expand path, which would balloon it to
    /// ~4.7 GiB and exceed a single VkBuffer's storage-buffer range.
    ///
    /// Q3_K block (110 bytes per 256 elements):
    ///   [0:32]    hmask — 1 high bit per element
    ///   [32:96]   qs — 2 low bits per element, 4 per byte
    ///   [96:108]  12 bytes packed 6-bit scales (16 scales, ggml aux[] encoding)
    ///   [108:110] FP16 d (super-block scale)
    ///
    /// 256 threads cooperate: each processes one block (256 elements) sequentially, thread
    /// <c>tid</c> emitting element <c>tid</c> of each 256-element super-block. Per-thread index
    /// decomposition (n_iter/j/half/l) mirrors the CPU's nested n/j/l loop order exactly so the
    /// scale index, hmask bit, and qs byte/shift line up with ggml's dequantize_row_q3_K.
    ///
    /// Push constants: { uint token_id, uint emb_dim }.
    /// Bindings: 0=quantized_table (uint8 via uint32[]), 1=output[emb_dim].
    /// Dispatch: 1 workgroup.
    /// </summary>
    internal const string EmbedLookupQ3K = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer EmbTable { uint emb_data[]; };
        layout(binding = 1) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint token_id;
            uint emb_dim;
        };

        uint gByte(uint b) { return (emb_data[b >> 2] >> ((b & 3) * 8)) & 0xFFu; }

        void main() {
            uint tid = gl_LocalInvocationID.x; // 0..255: one output element per block
            uint num_blocks = emb_dim >> 8;    // emb_dim / 256

            const uint kmask1 = 0x03030303u;
            const uint kmask2 = 0x0f0f0f0fu;

            uint bytes_per_row = num_blocks * 110u;
            uint row_byte_base = token_id * bytes_per_row;

            // Decompose tid into the same (n_iter, j, half, l) indices the CPU's nested
            // "for n in {0,128}; for j in 0..3; for half in {0,1}; for l in 0..15" loop visits,
            // in the same visitation order (so tid == the CPU loop's flat output index).
            uint n_iter = tid >> 7;   // 0 or 1  (n = 0 or 128)
            uint k = tid & 127u;
            uint j = k >> 5;         // 0..3
            uint kk = k & 31u;
            uint half_ = kk >> 4;    // 0 or 1
            uint l = kk & 15u;

            uint hmaskByteIdx = l + half_ * 16u;
            uint qsByteIdx    = 32u + n_iter * 32u + l + half_ * 16u;
            uint bitIndex     = n_iter * 4u + j;
            uint shift        = j * 2u;
            uint scaleIdx     = n_iter * 8u + j * 2u + half_;
            uint m            = 1u << bitIndex;

            for (uint block = 0; block < num_blocks; block++) {
                uint b0 = row_byte_base + block * 110u;

                // Unpack 16 six-bit scales from the 12-byte packed region (bytes 96..107),
                // exactly mirroring ggml's aux[] manipulation.
                uint w0 = gByte(b0+96)  | (gByte(b0+97)  << 8) | (gByte(b0+98)  << 16) | (gByte(b0+99)  << 24);
                uint w1 = gByte(b0+100) | (gByte(b0+101) << 8) | (gByte(b0+102) << 16) | (gByte(b0+103) << 24);
                uint w2 = gByte(b0+104) | (gByte(b0+105) << 8) | (gByte(b0+106) << 16) | (gByte(b0+107) << 24);

                uint aux0 = (w0 & kmask2)        | (((w2 >> 0) & kmask1) << 4);
                uint aux1 = (w1 & kmask2)        | (((w2 >> 2) & kmask1) << 4);
                uint aux2 = ((w0 >> 4) & kmask2) | (((w2 >> 4) & kmask1) << 4);
                uint aux3 = ((w1 >> 4) & kmask2) | (((w2 >> 6) & kmask1) << 4);

                uint scByte;
                if (scaleIdx < 4u)       scByte = (aux0 >> (scaleIdx * 8u)) & 0xFFu;
                else if (scaleIdx < 8u)  scByte = (aux1 >> ((scaleIdx - 4u) * 8u)) & 0xFFu;
                else if (scaleIdx < 12u) scByte = (aux2 >> ((scaleIdx - 8u) * 8u)) & 0xFFu;
                else                     scByte = (aux3 >> ((scaleIdx - 12u) * 8u)) & 0xFFu;

                float dAll = unpackHalf2x16(gByte(b0 + 108) | (gByte(b0 + 109) << 8)).x;
                float dl = dAll * (float(scByte) - 32.0);

                uint hbit = gByte(b0 + hmaskByteIdx) & m;
                uint qbyte = gByte(b0 + qsByteIdx);
                int q = int((qbyte >> shift) & 3u) - (hbit != 0u ? 0 : 4);

                output_data[block * 256u + tid] = dl * float(q);
            }
        }
        """;

    /// <summary>
    /// Copy K and V vectors into the KV cache at the given position.
    /// Push constants: { uint kv_dim, uint position, uint max_seq_len }.
    /// Bindings: 0=k_input[kv_dim], 1=v_input[kv_dim], 2=k_cache[max_seq_len*kv_dim], 3=v_cache[max_seq_len*kv_dim].
    /// </summary>
    internal const string KvAppend = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer KIn  { float k_input[]; };
        layout(binding = 1) readonly buffer VIn  { float v_input[]; };
        layout(binding = 2) buffer KCache { float k_cache[]; };
        layout(binding = 3) buffer VCache { float v_cache[]; };

        layout(push_constant) uniform Params {
            uint kv_dim;
            uint position;
            uint max_seq_len;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= kv_dim) return;
            uint offset = position * kv_dim + i;
            k_cache[offset] = k_input[i];
            v_cache[offset] = v_input[i];
        }
        """;

    /// <summary>
    /// Batched fp32 <see cref="KvAppend"/> (issue #308): appends K rows of K/V into the cache in ONE
    /// dispatch. 2D grid <c>(ceil(kv_dim/256), K)</c>: column = <c>gl_GlobalInvocationID.x</c> (guarded
    /// against <c>kv_dim</c>), token row = <c>gl_WorkGroupID.y</c>. Row r is written at cache slot
    /// <c>base_pos + r</c>, reading input row r at <c>r * kv_dim</c>. Bit-identical to K separate
    /// <see cref="KvAppend"/> calls at positions base_pos, base_pos+1, … (same element addressing,
    /// no ring modulo). Push constants reuse the <see cref="KvAppend"/> layout (<c>position</c>
    /// carries base_pos). Bindings: 0=k_input[K*kv_dim], 1=v_input[K*kv_dim], 2=k_cache, 3=v_cache.
    /// </summary>
    internal const string KvAppendBatched = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer KIn  { float k_input[]; };
        layout(binding = 1) readonly buffer VIn  { float v_input[]; };
        layout(binding = 2) buffer KCache { float k_cache[]; };
        layout(binding = 3) buffer VCache { float v_cache[]; };

        layout(push_constant) uniform Params {
            uint kv_dim;
            uint position;     // base_pos; row r writes slot base_pos + r
            uint max_seq_len;
        };

        void main() {
            uint col = gl_GlobalInvocationID.x;
            uint row = gl_WorkGroupID.y;
            if (col >= kv_dim) return;
            // Same element address as the single KvAppend: (position + row) * kv_dim + col.
            uint cache_off = (position + row) * kv_dim + col;
            uint in_off    = row * kv_dim + col;
            k_cache[cache_off] = k_input[in_off];
            v_cache[cache_off] = v_input[in_off];
        }
        """;

    /// <summary>
    /// Scaled dot-product attention with GQA support.
    /// One workgroup per query head. Each workgroup computes:
    ///   scores[t] = Q_h · K[t, kvHead] / sqrt(headDim) for t=0..seqLen
    ///   softmax(scores)
    ///   output[h] = sum(scores[t] * V[t, kvHead])
    ///
    /// For seq_len &lt;= 4096: stores all scores in shared memory — single Q·K pass,
    /// then softmax, then value accumulation. Matches the TqAttention approach.
    /// For seq_len &gt; 4096: triple-pass with Q·K recomputation (correctness over performance).
    ///
    /// Push constants: { uint num_heads, uint num_kv_heads, uint head_dim, uint seq_len, uint max_seq_len }.
    /// Bindings: 0=Q[num_heads*head_dim], 1=K_cache[max_seq_len*kv_dim], 2=V_cache[max_seq_len*kv_dim], 3=output[num_heads*head_dim].
    /// </summary>
    internal const string Attention = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q     { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { float k_cache[]; };
        layout(binding = 2) readonly buffer VCache { float v_cache[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };
        layout(binding = 4) buffer ScoresScratch   { float scores_scratch[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint max_seq_len;
            uint window;        // SWA: attend only [start_seq, seq_len); 0 = full attention
        };

        // Score-storage strategy mirrors the CUDA `llm_attention` kernel:
        //   • seq_len ≤ MAX_SHARED_SCORES (4096): fast path uses shared memory.
        //   • seq_len > 4096: spills to scores_scratch[h*max_seq_len .. +seq_len).
        // The fast path does not touch the scratch buffer, but Vulkan descriptors
        // require it to be bound — callers pass a 1-float placeholder when the
        // whole context is guaranteed to fit in shared memory.
        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];   // reduction scratch

        void main() {
            uint h = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint q_off = h * head_dim;
            uint out_off = h * head_dim;

            // Sliding-window bound (Gemma SWA layers): mirror the CPU ForwardPass.Attention
            // start_seq = window > 0 ? max(0, seq_len - window) : 0. Computed with the uint
            // underflow guard (window < seq_len) so window==0 OR window>=seq_len ⇒ full attention.
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;

            bool use_shared = (seq_len <= MAX_SHARED_SCORES);
            uint scratch_base = h * max_seq_len;

            // ─── Phase 1: per-position Q·K scores over [start_seq, seq_len) ───
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                for (uint d = 0; d < head_dim; d++)
                    dot += q_data[q_off + d] * k_cache[k_off + d];
                float score = dot * scale;
                if (use_shared) scores[t] = score;
                else            scores_scratch[scratch_base + t] = score;
            }
            // Pad the shared tail so the max scan ignores stale slots. The masked-off head
            // ([0, start_seq)) is never read because every scan below starts at start_seq.
            if (use_shared) {
                for (uint t = seq_len + tid; t < MAX_SHARED_SCORES; t += 256)
                    scores[t] = -1.0/0.0;
            }
            barrier();

            // ─── Phase 2: in-place softmax over [start_seq, seq_len) ───
            float local_max = -1.0/0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                local_max = max(local_max, s);
            }
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            float local_sum = 0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                float e = exp(s - max_val);
                if (use_shared) scores[t] = e;
                else            scores_scratch[scratch_base + t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                if (use_shared) scores[t] *= inv_sum;
                else            scores_scratch[scratch_base + t] *= inv_sum;
            }
            barrier();

            // ─── Phase 3: weighted V sum over [start_seq, seq_len). K is NOT re-derived here. ───
            for (uint d = tid; d < head_dim; d += 256) {
                float sum = 0.0;
                for (uint t = start_seq; t < seq_len; t++) {
                    float weight = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                    uint v_off = t * kv_dim + kv_head * head_dim;
                    sum += weight * v_cache[v_off + d];
                }
                out_data[out_off + d] = sum;
            }
        }
        """;

    /// <summary>
    /// <see cref="Attention"/> with gpt-oss attention sinks: one learned logit per query head joins
    /// the softmax max and denominator but has no value row, so it only absorbs probability mass
    /// (GptOssGraph.SoftmaxWithSink). Same bindings plus 5=sinks[num_heads]; same push constants,
    /// including the SWA window.
    /// </summary>
    internal const string AttentionSinks = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q     { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { float k_cache[]; };
        layout(binding = 2) readonly buffer VCache { float v_cache[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };
        layout(binding = 4) buffer ScoresScratch   { float scores_scratch[]; };
        layout(binding = 5) readonly buffer Sinks  { float sinks[]; };   // one logit per query head

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint max_seq_len;
            uint window;        // SWA: attend only [start_seq, seq_len); 0 = full attention
        };

        // Score-storage strategy mirrors the CUDA `llm_attention` kernel:
        //   • seq_len ≤ MAX_SHARED_SCORES (4096): fast path uses shared memory.
        //   • seq_len > 4096: spills to scores_scratch[h*max_seq_len .. +seq_len).
        // The fast path does not touch the scratch buffer, but Vulkan descriptors
        // require it to be bound — callers pass a 1-float placeholder when the
        // whole context is guaranteed to fit in shared memory.
        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];   // reduction scratch

        void main() {
            uint h = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint q_off = h * head_dim;
            uint out_off = h * head_dim;

            // Sliding-window bound (Gemma SWA layers): mirror the CPU ForwardPass.Attention
            // start_seq = window > 0 ? max(0, seq_len - window) : 0. Computed with the uint
            // underflow guard (window < seq_len) so window==0 OR window>=seq_len ⇒ full attention.
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;

            bool use_shared = (seq_len <= MAX_SHARED_SCORES);
            uint scratch_base = h * max_seq_len;

            // ─── Phase 1: per-position Q·K scores over [start_seq, seq_len) ───
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                for (uint d = 0; d < head_dim; d++)
                    dot += q_data[q_off + d] * k_cache[k_off + d];
                float score = dot * scale;
                if (use_shared) scores[t] = score;
                else            scores_scratch[scratch_base + t] = score;
            }
            // Pad the shared tail so the max scan ignores stale slots. The masked-off head
            // ([0, start_seq)) is never read because every scan below starts at start_seq.
            if (use_shared) {
                for (uint t = seq_len + tid; t < MAX_SHARED_SCORES; t += 256)
                    scores[t] = -1.0/0.0;
            }
            barrier();

            // ─── Phase 2: in-place softmax over [start_seq, seq_len) ───
            float local_max = -1.0/0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                local_max = max(local_max, s);
            }
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = max(sdata[0], sinks[h]);   // the sink joins the max
            barrier();

            float local_sum = 0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                float e = exp(s - max_val);
                if (use_shared) scores[t] = e;
                else            scores_scratch[scratch_base + t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / (sdata[0] + exp(sinks[h] - max_val));   // ...and the denominator
            barrier();

            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                if (use_shared) scores[t] *= inv_sum;
                else            scores_scratch[scratch_base + t] *= inv_sum;
            }
            barrier();

            // ─── Phase 3: weighted V sum over [start_seq, seq_len). K is NOT re-derived here. ───
            for (uint d = tid; d < head_dim; d += 256) {
                float sum = 0.0;
                for (uint t = start_seq; t < seq_len; t++) {
                    float weight = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                    uint v_off = t * kv_dim + kv_head * head_dim;
                    sum += weight * v_cache[v_off + d];
                }
                out_data[out_off + d] = sum;
            }
        }
        """;

    /// <summary>
    /// Matrix-vector multiply over MXFP4 weights (gpt-oss experts), 8 rows per workgroup like
    /// <see cref="MatVecQ4_0"/>. Block = 1 E8M0 scale byte + 16 bytes of 4-bit codes (element k in
    /// the low nibble of byte k, element k+16 in the high nibble), 17 bytes per 32 elements. Values
    /// and scale mirror Dequantize.DequantMxfp4 exactly (value table x half-scale E8M0).
    /// row_offset addresses one expert inside a layer's stacked [experts*rows][cols] tensor.
    /// Push constants: { uint rows, uint cols, uint row_offset }.
    /// </summary>
    internal const string MatVecMxfp4 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint row_offset;
        };

        shared float sdata[256];

        const float KVALUES[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
                                            0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }

        float e8m0Half(uint e) {
            return uintBitsToFloat(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 5;
            uint boff_base = (row_offset + row) * num_blocks * 17u;

            float acc = 0.0;
            uint blkHalf = lane >> 4;
            uint bidx    = lane & 15;
            for (uint pair = 0; pair < num_blocks; pair += 2) {
                uint blk = pair + blkHalf;
                if (blk >= num_blocks) continue;
                uint b0 = boff_base + blk * 17u;
                float d = e8m0Half(gByte(b0));
                uint qbyte = gByte(b0 + 1u + bidx);
                uint e0 = blk * 32 + bidx;
                acc += d * KVALUES[qbyte & 0xFu] * input_data[e0];
                acc += d * KVALUES[qbyte >> 4]   * input_data[e0 + 16];
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;
    /// <summary>
    /// Experiment: MXFP4 mat-vec with one 17-byte block per lane (five unaligned 32-bit loads, 32 values decoded with a packed
    /// 4-bit magnitude constant instead of a dynamically indexed array) and the input read as aligned vec4s. 8 rows x 32 lanes per
    /// workgroup, same push constants and dispatch as <see cref="MatVecMxfp4"/>. Requires cols % 32 == 0.
    /// </summary>
    internal const string MatVecMxfp4V2 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer InputV  { vec4 in4[]; };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint row_offset;
        };

        shared float sdata[256];

        // FP4 (E2M1) magnitudes 0,1,2,3,4,6,8,12 (twice the real value; the E8M0 scale below carries the halving), one per nibble.
        const uint LUT = 0xC8643210u;
        float fp4(uint n) {
            float m = float((LUT >> ((n & 7u) * 4u)) & 0xFu);
            return (n & 8u) != 0u ? -m : m;
        }

        uint rw(uint off) {
            uint lo = weights_data[off >> 2];
            uint sh = (off & 3u) * 8u;
            return sh == 0u ? lo : (lo >> sh) | (weights_data[(off >> 2) + 1u] << (32u - sh));
        }

        float e8m0Half(uint e) {
            return uintBitsToFloat(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint lane = tid & 31u;
            uint row = gl_WorkGroupID.x * 8u + (tid >> 5);
            float acc = 0.0;
            if (row < rows) {
                uint num_blocks = cols >> 5;
                uint boff = (row_offset + row) * num_blocks * 17u;
                for (uint blk = lane; blk < num_blocks; blk += 32u) {
                    uint b0 = boff + blk * 17u;
                    float d = e8m0Half(rw(b0) & 0xFFu);
                    uint ib = blk * 8u;
                    float s = 0.0;
                    [[unroll]] for (uint w = 0u; w < 4u; w++) {
                        uint q = rw(b0 + 1u + 4u * w);
                        vec4 lo = vec4(fp4(q & 0xFu), fp4((q >> 8) & 0xFu), fp4((q >> 16) & 0xFu), fp4((q >> 24) & 0xFu));
                        vec4 hi = vec4(fp4((q >> 4) & 0xFu), fp4((q >> 12) & 0xFu), fp4((q >> 20) & 0xFu), fp4((q >> 28) & 0xFu));
                        s += dot(lo, in4[ib + w]) + dot(hi, in4[ib + 4u + w]);
                    }
                    acc += d * s;
                }
            }
            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16u; s > 0u; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0u && row < rows) output_data[row] = sdata[tid];
        }
        """;


    /// <summary>
    /// Matrix-vector multiply over Q2_K weights, 8 rows per workgroup (32 lanes per row). Block =
    /// 256 elements in 84 bytes: [0:16] scales (low nibble scale, high nibble min), [16:80] 2-bit
    /// codes, [80:82] FP16 d, [82:84] FP16 dmin — Dequantize.DequantQ2K's layout. Element
    /// e = lane + 32*i (i = 0..7): half n = i/4 picks the 32-byte qs group and the scale octet, j = i%4
    /// the 2-bit shift, and the lane's half (lane/16) and offset (lane%16) the byte inside it.
    /// Push constants: { uint rows, uint cols, uint row_offset }.
    /// </summary>
    internal const string MatVecQ2K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint row_offset;
        };

        shared float sdata[256];

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;
            uint boff_base = (row_offset + row) * num_blocks * 84u;
            uint half_ = lane >> 4;
            uint l = lane & 15u;

            float acc = 0.0;
            for (uint blk = 0; blk < num_blocks; blk++) {
                uint b0 = boff_base + blk * 84u;
                float d    = unpackHalf2x16(gByte(b0 + 80u) | (gByte(b0 + 81u) << 8)).x;
                float dmin = unpackHalf2x16(gByte(b0 + 82u) | (gByte(b0 + 83u) << 8)).x;
                uint xbase = blk * 256u;
                [[unroll]] for (uint n = 0; n < 2u; n++) {
                    uint qbyte = gByte(b0 + 16u + n * 32u + half_ * 16u + l);
                    [[unroll]] for (uint j = 0; j < 4u; j++) {
                        uint sc = gByte(b0 + n * 8u + j * 2u + half_);
                        float q = float((qbyte >> (2u * j)) & 3u);
                        uint e = xbase + n * 128u + j * 32u + lane;
                        acc += (d * float(sc & 0xFu) * q - dmin * float(sc >> 4)) * input_data[e];
                    }
                }
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply over IQ4_NL weights: <see cref="MatVecQ4_0"/>'s layout (FP16 d + 16
    /// bytes, element k low nibble of byte k, k+16 high nibble) with the non-linear 16-entry
    /// codebook instead of (nibble - 8). Mirrors Dequantize.DequantIq4Nl.
    /// Push constants: { uint rows, uint cols, uint row_offset }.
    /// </summary>
    internal const string MatVecIQ4NL = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint row_offset;
        };

        shared float sdata[256];

        const float KVALUES[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
                                            1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 5;
            uint boff_base = (row_offset + row) * num_blocks * 18u;

            float acc = 0.0;
            uint blkHalf = lane >> 4;
            uint bidx    = lane & 15;
            for (uint pair = 0; pair < num_blocks; pair += 2) {
                uint blk = pair + blkHalf;
                if (blk >= num_blocks) continue;
                uint b0 = boff_base + blk * 18u;
                float d = unpackHalf2x16(gByte(b0) | (gByte(b0 + 1u) << 8)).x;
                uint qbyte = gByte(b0 + 2u + bidx);
                uint e0 = blk * 32 + bidx;
                acc += d * KVALUES[qbyte & 0xFu] * input_data[e0];
                acc += d * KVALUES[qbyte >> 4]   * input_data[e0 + 16];
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// gpt-oss "OAI" SwiGLU, in place into gate: x = min(gate, limit), g = clamp(up, -limit, limit),
    /// gate = x * sigmoid(alpha * x) * (1 + g). Mirrors GptOssGraph.SwigluOai.
    /// Push constants: { uint n, float alpha, float limit }.
    /// </summary>
    internal const string SwigluOai = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Gate { float gate_data[]; };
        layout(binding = 1) readonly buffer Up { float up_data[]; };

        layout(push_constant) uniform Params {
            uint n;
            float alpha;
            float limit;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            float x = min(gate_data[i], limit);
            float g = clamp(up_data[i], -limit, limit);
            gate_data[i] = x / (1.0 + exp(-alpha * x)) * (1.0 + g);
        }
        """;

    /// <summary>
    /// Batched fp32 attention (issue #308): the spec-decode batched-verify crux. Runs K queries in
    /// ONE dispatch over a 2D grid <c>num_heads × num_queries</c> workgroups, where query qi (at
    /// absolute position <c>base_pos + qi</c>) attends causally over <c>[0, base_pos + qi]</c> — i.e.
    /// query qi's <c>seq_len_i = base_pos + qi + 1</c>. This reproduces the causal-among-K behavior of
    /// K separate single-query <see cref="Attention"/> calls at seqLens base_pos+1 … base_pos+K
    /// WITHOUT the per-token gather/scatter.
    ///
    /// CRITICAL — bit-exactness: each <c>(h, qi)</c> workgroup is an INDEPENDENT copy of the
    /// single-query <see cref="Attention"/> ≤4096 shared-memory fast path with <c>seq_len = seq_len_i</c>
    /// and <c>window = 0</c> (no SWA — spec verify never windows). Score iteration order, the
    /// <c>sdata[256]</c> tree reduce, the <c>exp</c>/<c>inv_sum</c> softmax, and the Phase-3 V-sum
    /// order are kept VERBATIM, so the result is bit-identical to the single-query shader. The shared
    /// <c>scores[]</c> tail is padded with -inf up to <c>seq_len_i</c> (per-row bound, NOT a fixed
    /// seqLen) so the max scan ignores stale slots. There is no split-KV / scratch fallback here:
    /// the caller restricts the batched attention to <c>base_pos + K ≤ 4096</c>.
    ///
    /// Q is read from <c>q_data</c> at <c>qi*(num_heads*head_dim) + h*head_dim</c> and output written
    /// to <c>out_data</c> at the same offset (no gather/scatter). K/V are read from the cache exactly
    /// like the single-query shader (<c>t*kv_dim + kv_head*head_dim + d</c>, GQA
    /// <c>kv_head = h/(num_heads/num_kv_heads)</c>, scale <c>inversesqrt(head_dim)</c>).
    ///
    /// Push constants: { uint num_heads, num_kv_heads, head_dim, base_pos, max_seq_len, num_queries }.
    /// Bindings: 0=q_data[K*num_heads*head_dim], 1=K_cache, 2=V_cache, 3=out_data[K*num_heads*head_dim].
    /// </summary>
    /// <summary>
    /// Flash-attention-style batched attention: the weight-amortizing sibling of
    /// <see cref="AttentionBatched"/>, fixing the two defects that made long-prompt Vulkan prefill
    /// collapse (docs/perf-loop-progress.md iteration 30 measured 75.4 -> 6.5 t/s from 43 to 3218
    /// prompt tokens).
    ///
    /// <para><b>1. K/V is read once per HEAD, not once per query.</b> <see cref="AttentionBatched"/>
    /// dispatches a numHeads x numQueries grid, so every query workgroup independently walks the
    /// entire K cache and then the entire V cache — 16x redundant traffic at a 16-token prefill
    /// chunk. Here one workgroup owns a head and serves all its queries from a single streaming
    /// pass, so each K/V element is fetched once and reused across every query.</para>
    ///
    /// <para><b>2. No materialised score array.</b> <see cref="AttentionBatched"/> allocates a fixed
    /// <c>shared float scores[4096]</c> (16 KB) regardless of sequence length, capping GCN
    /// occupancy at ~3 workgroups/CU. Online softmax keeps only a running max and sum per query, so
    /// shared usage here is ~4.7 KB and independent of sequence length.</para>
    ///
    /// <para>Online softmax per tile: m_new = max(m_old, max(tile)); rescale = exp(m_old - m_new);
    /// l_new = l_old*rescale + sum(p); acc_new = acc_old*rescale + sum(p*V); output = acc / l.
    /// Accumulators live in REGISTERS (each thread owns up to MAX_ACC of the numQueries*head_dim
    /// slots, strided by the workgroup size) rather than shared memory, which is what keeps the
    /// shared footprint small.</para>
    ///
    /// <para>Causal masking is PER QUERY — query qi sits at absolute position basePos+qi and may
    /// attend [0, basePos+qi] — so different queries in the same workgroup mask the same tile
    /// differently. Every query attends at least position 0, so l is never zero. A fully-masked
    /// later tile yields m_tile = -inf, m_new = m_old (finite), rescale = 1 and p = 0, which is why
    /// the -inf guard below only needs to cover m_new itself being -inf.</para>
    ///
    /// Bindings: 0 = Q [numQueries][numHeads*headDim], 1 = K cache, 2 = V cache,
    /// 3 = out [numQueries][numHeads*headDim]. Grid: numHeads workgroups. fp32 KV only.
    /// Limits: headDim &lt;= 128, numQueries &lt;= 16 (both enforced by the caller).
    /// </summary>
    internal const string AttentionBatchedFlash =
        AttentionBatchedFlashHead + "\n" + AttentionBatchedFlashAccessFp32 + "\n" + AttentionBatchedFlashBody;

    /// <summary>
    /// <see cref="AttentionBatchedFlash"/> reading a 16-bit-narrowed KV cache (the
    /// <c>STINGRAY_KV_DTYPE=bf16</c> store, which is physically <c>unpackHalf2x16</c> pairs —
    /// see <see cref="AttentionBatchedBf16"/>). Identical kernel otherwise.
    ///
    /// <para><b>Why this exists.</b> <c>GpuForwardPass</c> gated the flash kernel on
    /// <c>_kvDType == Float32</c>, so a narrowed KV cache silently fell back to
    /// <see cref="AttentionBatchedBf16"/> — the pre-flash kernel whose per-(head, query) dispatch
    /// re-reads the whole K/V cache for every query and whose 16 KB <c>scores[4096]</c> caps
    /// occupancy. Measured cost of that fallback on the reference part: prefill 84.6 → 61.8 t/s at
    /// 320 prompt tokens, and 49.3 → 20.3 t/s at 2898 — a gap that widens with context exactly as
    /// an O(N²) kernel against a tiled one should. bf16 was buying a 48% decode win and paying for
    /// it with a 2.4x prefill loss, purely because this variant did not exist.</para>
    ///
    /// <para>The flash kernel stages K and V into shared memory before any arithmetic, so the
    /// narrowing touches exactly two loads; everything downstream reads the same
    /// <c>shared float kvs[]</c>. That is why the two variants share their entire body.</para>
    /// </summary>
    internal const string AttentionBatchedFlashBf16 =
        AttentionBatchedFlashHead + "\n" + AttentionBatchedFlashAccessBf16 + "\n" + AttentionBatchedFlashBody;

    // Shared prologue/body/accessor split (see MatVecBatchedQ4KInt8 for the same technique):
    // `private` const = fragment, `internal` const = complete shader. SpirvGen and
    // VulkanPrecompiledShaderTests both key off that distinction.
    private const string AttentionBatchedFlashHead = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define TILE     32u
        #define MAX_Q    16u
        #define MAX_HD   128u
        #define WG       256u
        #define MAX_ACC  8

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q      { float q_data[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };
        """;

    private const string AttentionBatchedFlashAccessFp32 = """
        layout(binding = 1) readonly buffer KCache { float k_cache[]; };
        layout(binding = 2) readonly buffer VCache { float v_cache[]; };

        float readK(uint i) { return k_cache[i]; }
        float readV(uint i) { return v_cache[i]; }
        """;

    // Two 16-bit values per uint, low half first — the exact layout KvAppendBf16 writes and
    // AttentionBatchedBf16 reads. Element i lives in word i>>1, component i&1. kv_dim and
    // head_dim are both even (the constructor rejects odd head dims), so a head never starts
    // mid-word and this indexing cannot straddle.
    private const string AttentionBatchedFlashAccessBf16 = """
        layout(binding = 1) readonly buffer KCache { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache { uint v_cache[]; };

        float readK(uint i) { return unpackHalf2x16(k_cache[i >> 1u])[i & 1u]; }
        float readV(uint i) { return unpackHalf2x16(v_cache[i >> 1u])[i & 1u]; }
        """;

    private const string AttentionBatchedFlashBody = """
        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint base_pos;      // query qi is at absolute position base_pos + qi
            uint max_seq_len;
            uint num_queries;   // K
        };

        // ~4.7 KB total, independent of sequence length.
        shared float kvs[TILE * MAX_HD];   // K tile, then reused for the V tile
        shared float sc[MAX_Q * TILE];     // tile scores, overwritten in place with probabilities
        shared float mrun[MAX_Q];          // running max per query
        shared float lrun[MAX_Q];          // running sum per query
        shared float resc[MAX_Q];          // this tile's rescale factor per query

        void main() {
            uint h   = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads) return;

            uint kv_head    = h / (num_heads / num_kv_heads);
            uint kv_dim     = num_kv_heads * head_dim;
            uint row_stride = num_heads * head_dim;
            float scale     = inversesqrt(float(head_dim));

            uint kv_len   = base_pos + num_queries;
            uint accSlots = num_queries * head_dim;

            const float NEG_INF = -1.0 / 0.0;

            float accReg[MAX_ACC];
            [[unroll]] for (uint i = 0u; i < MAX_ACC; i++) accReg[i] = 0.0;

            if (tid < num_queries) {
                mrun[tid] = NEG_INF;
                lrun[tid] = 0.0;
            }
            barrier();

            for (uint tile_start = 0u; tile_start < kv_len; tile_start += TILE) {
                // Load the K tile once for the whole head; every query below reuses it.
                for (uint idx = tid; idx < TILE * head_dim; idx += WG) {
                    uint t = idx / head_dim;
                    uint d = idx - t * head_dim;
                    uint t_abs = tile_start + t;
                    kvs[idx] = (t_abs < kv_len)
                        ? readK(t_abs * kv_dim + kv_head * head_dim + d)
                        : 0.0;
                }
                barrier();

                // Scores for every (query, tile position), causally masked per query.
                for (uint idx = tid; idx < num_queries * TILE; idx += WG) {
                    uint q = idx / TILE;
                    uint t = idx - q * TILE;
                    uint t_abs = tile_start + t;
                    float sv = NEG_INF;
                    if (t_abs <= base_pos + q) {
                        float dot = 0.0;
                        uint qo = q * row_stride + h * head_dim;
                        for (uint d = 0u; d < head_dim; d++)
                            dot += q_data[qo + d] * kvs[t * head_dim + d];
                        sv = dot * scale;
                    }
                    sc[idx] = sv;
                }
                barrier();

                // Online softmax update, one thread per query.
                if (tid < num_queries) {
                    float mt = NEG_INF;
                    for (uint t = 0u; t < TILE; t++)
                        mt = max(mt, sc[tid * TILE + t]);

                    float mo = mrun[tid];
                    float mn = max(mo, mt);
                    // mn is -inf only if nothing has been seen yet AND this tile is fully masked,
                    // which cannot happen (every query attends position 0). Guarded anyway so the
                    // -inf minus -inf that would yield NaN is never evaluated.
                    float rs = (mn == NEG_INF) ? 1.0 : exp(mo - mn);

                    float ls = 0.0;
                    for (uint t = 0u; t < TILE; t++) {
                        float pv = (mn == NEG_INF) ? 0.0 : exp(sc[tid * TILE + t] - mn);
                        sc[tid * TILE + t] = pv;
                        ls += pv;
                    }
                    mrun[tid] = mn;
                    lrun[tid] = lrun[tid] * rs + ls;
                    resc[tid] = rs;
                }
                barrier();

                // Reuse the tile buffer for V — the scores have already been consumed into sc.
                for (uint idx = tid; idx < TILE * head_dim; idx += WG) {
                    uint t = idx / head_dim;
                    uint d = idx - t * head_dim;
                    uint t_abs = tile_start + t;
                    kvs[idx] = (t_abs < kv_len)
                        ? readV(t_abs * kv_dim + kv_head * head_dim + d)
                        : 0.0;
                }
                barrier();

                // acc = acc*rescale + sum_t p[q][t] * V[t][d]; accumulators stay in registers.
                [[unroll]] for (uint i = 0u; i < MAX_ACC; i++) {
                    uint sIdx = tid + i * WG;
                    if (sIdx < accSlots) {
                        uint q = sIdx / head_dim;
                        uint d = sIdx - q * head_dim;
                        float a = accReg[i] * resc[q];
                        for (uint t = 0u; t < TILE; t++)
                            a += sc[q * TILE + t] * kvs[t * head_dim + d];
                        accReg[i] = a;
                    }
                }
                barrier();   // before the next tile overwrites kvs
            }

            [[unroll]] for (uint i = 0u; i < MAX_ACC; i++) {
                uint sIdx = tid + i * WG;
                if (sIdx < accSlots) {
                    uint q = sIdx / head_dim;
                    uint d = sIdx - q * head_dim;
                    out_data[q * row_stride + h * head_dim + d] = accReg[i] / lrun[q];
                }
            }
        }
        """;

    internal const string AttentionBatched = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q     { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { float k_cache[]; };
        layout(binding = 2) readonly buffer VCache { float v_cache[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint base_pos;      // query qi is at absolute position base_pos + qi
            uint max_seq_len;
            uint num_queries;   // K
        };

        // seq_len_i = base_pos + qi + 1 ≤ base_pos + K, and the caller guarantees base_pos + K ≤ 4096,
        // so the whole causal range always fits in shared memory — no scratch-spill path here.
        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];   // reduction scratch

        void main() {
            uint h   = gl_WorkGroupID.x;
            uint qi  = gl_WorkGroupID.y;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads || qi >= num_queries) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint row_stride = num_heads * head_dim;
            uint q_off   = qi * row_stride + h * head_dim;
            uint out_off = qi * row_stride + h * head_dim;

            // Per-query causal length: query qi (abs pos base_pos+qi) attends [0, base_pos+qi].
            // window = 0 (no SWA), start_seq = 0.
            uint seq_len_i = base_pos + qi + 1u;

            // ─── Phase 1: per-position Q·K scores over [0, seq_len_i) ───
            for (uint t = tid; t < seq_len_i; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                for (uint d = 0; d < head_dim; d++)
                    dot += q_data[q_off + d] * k_cache[k_off + d];
                scores[t] = dot * scale;
            }
            // No tail padding needed: every later phase (max scan, exp/sum, V-aggregate) is
            // strictly bounded by seq_len_i, so scores[t >= seq_len_i] is never read.
            barrier();

            // ─── Phase 2: in-place softmax over [0, seq_len_i) ───
            float local_max = -1.0/0.0;
            for (uint t = tid; t < seq_len_i; t += 256)
                local_max = max(local_max, scores[t]);
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            float local_sum = 0.0;
            for (uint t = tid; t < seq_len_i; t += 256) {
                float e = exp(scores[t] - max_val);
                scores[t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            for (uint t = tid; t < seq_len_i; t += 256)
                scores[t] *= inv_sum;
            barrier();

            // ─── Phase 3: weighted V sum over [0, seq_len_i). ───
            for (uint d = tid; d < head_dim; d += 256) {
                float sum = 0.0;
                for (uint t = 0; t < seq_len_i; t++) {
                    uint v_off = t * kv_dim + kv_head * head_dim;
                    sum += scores[t] * v_cache[v_off + d];
                }
                out_data[out_off + d] = sum;
            }
        }
        """;

    /// <summary>
    /// bf16 (issue #308 follow-up / #332) variant of <see cref="AttentionBatched"/>: control flow,
    /// per-query causal range (<c>seq_len_i = base_pos + qi + 1</c>), no-tail-pad, and 2D grid
    /// (<c>num_heads × num_queries</c>) are IDENTICAL to the fp32 <see cref="AttentionBatched"/>; the
    /// only difference is the K/V cache buffers (bindings 1, 2) are <c>uint[]</c> holding IEEE fp16
    /// packed two-per-uint (<c>unpackHalf2x16</c> on read), using the SAME read idiom as the
    /// single-query <see cref="AttentionBf16"/>. All scores / softmax / value accumulation stay fp32,
    /// so each <c>(h, qi)</c> workgroup is bit-identical to a single-query <see cref="AttentionBf16"/>
    /// call at <c>seq_len = base_pos + qi + 1</c>. No scratch-spill (caller restricts base_pos+K ≤ 4096).
    ///
    /// Push constants: { uint num_heads, num_kv_heads, head_dim, base_pos, max_seq_len, num_queries }.
    /// Bindings: 0=q_data (float), 1=K_cache (uint, packed fp16×2), 2=V_cache (uint, packed fp16×2),
    ///           3=out_data (float).
    /// </summary>
    internal const string AttentionBatchedBf16 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q     { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache { uint v_cache[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint base_pos;      // query qi is at absolute position base_pos + qi
            uint max_seq_len;
            uint num_queries;   // K
        };

        // seq_len_i = base_pos + qi + 1 ≤ base_pos + K ≤ 4096 ⇒ the whole causal range fits in
        // shared memory; no scratch-spill path (matches the fp32 AttentionBatched).
        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];   // reduction scratch

        void main() {
            uint h   = gl_WorkGroupID.x;
            uint qi  = gl_WorkGroupID.y;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads || qi >= num_queries) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint row_stride = num_heads * head_dim;
            uint q_off   = qi * row_stride + h * head_dim;
            uint out_off = qi * row_stride + h * head_dim;

            // Per-query causal length: query qi (abs pos base_pos+qi) attends [0, base_pos+qi].
            uint seq_len_i = base_pos + qi + 1u;

            // ─── Phase 1: per-position Q·K scores over [0, seq_len_i) ───
            for (uint t = tid; t < seq_len_i; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                // Read each packed fp16 word once (two K elements at a time) — same idiom as the
                // single-query AttentionBf16. k_off is even (head_dim even, see GpuForwardPass guard).
                uint k_off_half = k_off >> 1;
                for (uint dh = 0; dh < (head_dim >> 1); dh++) {
                    uint d = dh << 1;
                    vec2 kv = unpackHalf2x16(k_cache[k_off_half + dh]);
                    dot += q_data[q_off + d] * kv.x + q_data[q_off + d + 1u] * kv.y;
                }
                scores[t] = dot * scale;
            }
            // No tail padding needed: every later phase is strictly bounded by seq_len_i.
            barrier();

            // ─── Phase 2: in-place softmax over [0, seq_len_i) ───
            float local_max = -1.0/0.0;
            for (uint t = tid; t < seq_len_i; t += 256)
                local_max = max(local_max, scores[t]);
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            float local_sum = 0.0;
            for (uint t = tid; t < seq_len_i; t += 256) {
                float e = exp(scores[t] - max_val);
                scores[t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            for (uint t = tid; t < seq_len_i; t += 256)
                scores[t] *= inv_sum;
            barrier();

            // ─── Phase 3: weighted V sum over [0, seq_len_i). K is NOT re-derived here. ───
            for (uint d = tid; d < head_dim; d += 256) {
                // Each thread owns ONE output dim d (threads 256 apart, so adjacent d can't be
                // paired). Hoist the per-d word/component selection out of the t-loop and walk the
                // V row word base incrementally — same idiom as the single-query AttentionBf16.
                uint d_half = d >> 1;
                uint component = d & 1u;
                uint v_off_half = (kv_head * head_dim) >> 1;   // t = 0 row word base
                uint kv_dim_half = kv_dim >> 1;
                float sum = 0.0;
                for (uint t = 0; t < seq_len_i; t++) {
                    float vv = unpackHalf2x16(v_cache[v_off_half + d_half])[component];
                    sum += scores[t] * vv;
                    v_off_half += kv_dim_half;
                }
                out_data[out_off + d] = sum;
            }
        }
        """;

    /// <summary>
    /// q8_0 (issue #308 follow-up / #332) variant of <see cref="AttentionBatched"/>: control flow,
    /// per-query causal range (<c>seq_len_i = base_pos + qi + 1</c>), no-tail-pad, and 2D grid
    /// (<c>num_heads × num_queries</c>) are IDENTICAL to the fp32 <see cref="AttentionBatched"/>; the
    /// only difference is the K/V cache buffers (bindings 1, 2) are <c>uint[]</c> holding ggml
    /// <c>block_q8_0</c> (34 bytes/block: fp16 scale + 32 int8), read via the SAME byte-gather +
    /// dequant idiom as the single-query <see cref="AttentionQ8_0"/>. All scores / softmax / value
    /// accumulation stay fp32, so each <c>(h, qi)</c> workgroup is bit-identical to a single-query
    /// <see cref="AttentionQ8_0"/> call at <c>seq_len = base_pos + qi + 1</c>. No scratch-spill (caller
    /// restricts base_pos+K ≤ 4096). kv_dim%32==0, so blocks never straddle a KV row.
    ///
    /// Push constants: { uint num_heads, num_kv_heads, head_dim, base_pos, max_seq_len, num_queries }.
    /// Bindings: 0=q_data (float), 1=K_cache (uint, block_q8_0), 2=V_cache (uint, block_q8_0),
    ///           3=out_data (float).
    /// </summary>
    internal const string AttentionBatchedQ8_0 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q     { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache { uint v_cache[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint base_pos;      // query qi is at absolute position base_pos + qi
            uint max_seq_len;
            uint num_queries;   // K
        };

        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];   // reduction scratch

        // Sign-extend a single int8 byte in one bitfieldExtract (no ternary branch) — same as
        // the single-query AttentionQ8_0.
        int gInt8K(uint b) { return bitfieldExtract(int(k_cache[b >> 2]), int((b & 3u) * 8u), 8); }
        int gInt8V(uint b) { return bitfieldExtract(int(v_cache[b >> 2]), int((b & 3u) * 8u), 8); }

        float loadK(uint e) {
            uint blk = e >> 5; uint lane = e & 31u; uint b0 = blk * 34u;
            uint w = k_cache[b0 >> 2];
            float dsc = unpackHalf2x16((w >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
            return dsc * float(gInt8K(b0 + 2u + lane));
        }
        float loadV(uint e) {
            uint blk = e >> 5; uint lane = e & 31u; uint b0 = blk * 34u;
            uint w = v_cache[b0 >> 2];
            float dsc = unpackHalf2x16((w >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
            return dsc * float(gInt8V(b0 + 2u + lane));
        }

        void main() {
            uint h   = gl_WorkGroupID.x;
            uint qi  = gl_WorkGroupID.y;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads || qi >= num_queries) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint row_stride = num_heads * head_dim;
            uint q_off   = qi * row_stride + h * head_dim;
            uint out_off = qi * row_stride + h * head_dim;

            uint seq_len_i = base_pos + qi + 1u;

            // ─── Phase 1: per-position Q·K scores over [0, seq_len_i) ───
            for (uint t = tid; t < seq_len_i; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                for (uint d = 0; d < head_dim; d++)
                    dot += q_data[q_off + d] * loadK(k_off + d);
                scores[t] = dot * scale;
            }
            barrier();

            // ─── Phase 2: in-place softmax over [0, seq_len_i) ───
            float local_max = -1.0/0.0;
            for (uint t = tid; t < seq_len_i; t += 256)
                local_max = max(local_max, scores[t]);
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            float local_sum = 0.0;
            for (uint t = tid; t < seq_len_i; t += 256) {
                float e = exp(scores[t] - max_val);
                scores[t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            for (uint t = tid; t < seq_len_i; t += 256)
                scores[t] *= inv_sum;
            barrier();

            // ─── Phase 3: weighted V sum over [0, seq_len_i). K is NOT re-derived here. ───
            for (uint d = tid; d < head_dim; d += 256) {
                float sum = 0.0;
                for (uint t = 0; t < seq_len_i; t++) {
                    uint v_off = t * kv_dim + kv_head * head_dim;
                    sum += scores[t] * loadV(v_off + d);
                }
                out_data[out_off + d] = sum;
            }
        }
        """;

    /// <summary>
    /// bf16 (issue #308 follow-up / #332) variant of <see cref="KvAppendBatched"/>: appends K rows of
    /// K/V from the packed <c>[K][kvDim]</c> inputs into the cache in ONE dispatch (row r at slot
    /// base_pos + r), storing IEEE fp16 packed two-per-uint (<c>packHalf2x16</c>) — the SAME write
    /// idiom as the single-token <see cref="KvAppendBf16"/>. 2D grid (<c>ceil((kvDim/2)/256), K</c>),
    /// one thread per 2 elements (kv_dim even). Bit-identical to K separate <see cref="KvAppendBf16"/>
    /// calls. Indexes the cache identically to fp32 (<c>(base_pos + row) * kv_dim + i</c>, word-granular).
    ///
    /// Push constants: { uint kv_dim, position (base_pos), max_seq_len }.
    /// Bindings: 0=k_input[K*kv_dim] (float), 1=v_input[K*kv_dim] (float),
    ///           2=k_cache (uint, packed fp16×2), 3=v_cache (uint, packed fp16×2).
    /// </summary>
    internal const string KvAppendBatchedBf16 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer KIn  { float k_input[]; };
        layout(binding = 1) readonly buffer VIn  { float v_input[]; };
        layout(binding = 2) buffer KCache { uint k_cache[]; };
        layout(binding = 3) buffer VCache { uint v_cache[]; };

        layout(push_constant) uniform Params {
            uint kv_dim;
            uint position;     // base_pos; row r writes slot base_pos + r
            uint max_seq_len;
        };

        void main() {
            uint w = gl_GlobalInvocationID.x;
            uint row = gl_WorkGroupID.y;
            uint half_dim = kv_dim >> 1;   // kv_dim is even (numKvHeads*headDim)
            if (w >= half_dim) return;
            uint i = w << 1;
            // Same element address as fp32 ((position + row) * kv_dim + i), expressed in words.
            uint row_word = (position + row) * half_dim;
            uint in_elem  = row * kv_dim + i;   // first of the 2 source float elements (element-granular)
            k_cache[row_word + w] = packHalf2x16(vec2(k_input[in_elem], k_input[in_elem + 1u]));
            v_cache[row_word + w] = packHalf2x16(vec2(v_input[in_elem], v_input[in_elem + 1u]));
        }
        """;

    /// <summary>
    /// q8_0 (issue #308 follow-up / #332) variant of <see cref="KvAppendBatched"/>: appends K rows of
    /// K/V from the packed <c>[K][kvDim]</c> inputs into the cache in ONE dispatch (row r at slot
    /// base_pos + r), block-quantizing into ggml <c>block_q8_0</c> (34 bytes/block) with the SAME
    /// amax→quant + masked-atomic-byte-store idiom as the single-token <see cref="KvAppendQ8_0"/>. 2D
    /// grid (<c>ceil((kvDim/32)/256), K</c>), one thread per 32-element block. Bit-identical to K
    /// separate <see cref="KvAppendQ8_0"/> calls: every thread (across ALL blocks AND rows) owns a
    /// DISJOINT set of destination bytes; the only sharing is at seam uint words (between adjacent
    /// blocks within a row and, when blocks_per_row is odd, between the last block of one row and the
    /// first of the next), which the masked atomicAnd+atomicOr byte writer makes correct under any
    /// interleaving. So the result is independent of dispatch order. Indexes the cache identically to fp32
    /// (<c>(base_pos + row) * kv_dim + i</c>, expressed in blocks). kv_dim%32==0.
    ///
    /// Push constants: { uint kv_dim, position (base_pos), max_seq_len }.
    /// Bindings: 0=k_input[K*kv_dim] (float), 1=v_input[K*kv_dim] (float),
    ///           2=k_cache (uint, block_q8_0), 3=v_cache (uint, block_q8_0).
    /// </summary>
    internal const string KvAppendBatchedQ8_0 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer KIn  { float k_input[]; };
        layout(binding = 1) readonly buffer VIn  { float v_input[]; };
        layout(binding = 2) buffer KCache { uint k_cache[]; };
        layout(binding = 3) buffer VCache { uint v_cache[]; };

        layout(push_constant) uniform Params {
            uint kv_dim;
            uint position;     // base_pos; row r writes slot base_pos + r
            uint max_seq_len;
        };

        // Masked-atomic byte writers: clear the target byte, then OR in the value. Disjoint bytes
        // within a shared uint stay correct under any interleaving — same as KvAppendQ8_0.
        void sByteK(uint b, uint val) {
            uint w = b >> 2; uint sh = (b & 3u) * 8u;
            atomicAnd(k_cache[w], ~(0xFFu << sh));
            atomicOr (k_cache[w], (val & 0xFFu) << sh);
        }
        void sByteV(uint b, uint val) {
            uint w = b >> 2; uint sh = (b & 3u) * 8u;
            atomicAnd(v_cache[w], ~(0xFFu << sh));
            atomicOr (v_cache[w], (val & 0xFFu) << sh);
        }

        void main() {
            uint blk = gl_GlobalInvocationID.x;
            uint row = gl_WorkGroupID.y;
            uint blocks_per_row = kv_dim >> 5;   // kv_dim % 32 == 0
            if (blk >= blocks_per_row) return;

            // Same element address as fp32 ((position + row) * kv_dim + i), expressed in blocks.
            uint dst_block = (position + row) * blocks_per_row + blk;
            uint b0 = dst_block * 34u;
            uint src = row * kv_dim + (blk << 5);   // first source element of this block

            // ── K block ──
            {
                float amax = 0.0;
                for (uint j = 0u; j < 32u; j++)
                    amax = max(amax, abs(k_input[src + j]));
                float d = amax / 127.0;
                float invd = (d < 1e-30) ? 0.0 : (1.0 / d);
                uint dh = packHalf2x16(vec2(d, 0.0)) & 0xFFFFu;
                sByteK(b0, dh & 0xFFu);
                sByteK(b0 + 1u, dh >> 8);
                for (uint j = 0u; j < 32u; j++) {
                    int q = clamp(int(round(k_input[src + j] * invd)), -127, 127);
                    sByteK(b0 + 2u + j, uint(q & 0xFF));
                }
            }
            // ── V block ──
            {
                float amax = 0.0;
                for (uint j = 0u; j < 32u; j++)
                    amax = max(amax, abs(v_input[src + j]));
                float d = amax / 127.0;
                float invd = (d < 1e-30) ? 0.0 : (1.0 / d);
                uint dh = packHalf2x16(vec2(d, 0.0)) & 0xFFFFu;
                sByteV(b0, dh & 0xFFu);
                sByteV(b0 + 1u, dh >> 8);
                for (uint j = 0u; j < 32u; j++) {
                    int q = clamp(int(round(v_input[src + j] * invd)), -127, 127);
                    sByteV(b0 + 2u + j, uint(q & 0xFF));
                }
            }
        }
        """;

    /// <summary>
    /// bf16 (issue #311) variant of <see cref="KvAppend"/>: the K/V cache buffers store
    /// IEEE fp16 packed two-per-uint via core-GLSL <c>packHalf2x16</c> (no device extension).
    /// The user-facing <c>--kv-type bf16</c> means "half-width KV"; Vulkan stores fp16
    /// because for the small-magnitude KV values fp16 is more precise than bf16. Arithmetic
    /// elsewhere stays fp32 — only the stored value is narrowed.
    ///
    /// CRITICAL: this indexes the cache IDENTICALLY to the fp32 <see cref="KvAppend"/>
    /// (<c>position * kv_dim + i</c> element addressing, just expressed in words because
    /// each word holds 2 elements). There is NO <c>% max_seq_len</c> ring modulo, matching
    /// the fp32 shader exactly. kv_dim is always even (numKvHeads*headDim), so we dispatch
    /// one thread per 2 elements (word granular).
    ///
    /// Push constants: { uint kv_dim, uint position, uint max_seq_len } — unchanged.
    /// Bindings: 0=k_input[kv_dim] (float), 1=v_input[kv_dim] (float),
    ///           2=k_cache (uint, packed fp16×2), 3=v_cache (uint, packed fp16×2).
    /// </summary>
    internal const string KvAppendBf16 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer KIn  { float k_input[]; };
        layout(binding = 1) readonly buffer VIn  { float v_input[]; };
        layout(binding = 2) buffer KCache { uint k_cache[]; };
        layout(binding = 3) buffer VCache { uint v_cache[]; };

        layout(push_constant) uniform Params {
            uint kv_dim;
            uint position;
            uint max_seq_len;
        };

        void main() {
            uint w = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint half_dim = kv_dim >> 1;   // kv_dim is even (numKvHeads*headDim)
            if (w >= half_dim) return;
            uint i = w << 1;
            // Same element address as fp32 (position * kv_dim + i), expressed in words.
            uint row_word = position * half_dim;
            k_cache[row_word + w] = packHalf2x16(vec2(k_input[i], k_input[i + 1u]));
            v_cache[row_word + w] = packHalf2x16(vec2(v_input[i], v_input[i + 1u]));
        }
        """;

    /// <summary>
    /// bf16 (issue #311) variant of <see cref="Attention"/>: control flow is IDENTICAL to
    /// the fp32 shader; the only difference is that the K/V cache buffers (bindings 1, 2)
    /// are <c>uint[]</c> holding IEEE fp16 packed two-per-uint (<c>packHalf2x16</c> on
    /// write, <c>unpackHalf2x16</c> on read), so every element read becomes an unpack +
    /// lane-select. All scores / softmax / value accumulation stay fp32 — the arithmetic is
    /// bit-identical to the fp32 Attention; only the stored K/V mantissa is narrowed.
    /// scores_scratch (binding 4) stays fp32. The <c>inversesqrt(head_dim)</c> scale is kept
    /// exactly as the fp32 shader has it.
    ///
    /// Push constants: { uint num_heads, num_kv_heads, head_dim, seq_len, max_seq_len } — unchanged.
    /// Bindings: 0=Q (float), 1=K_cache (uint, packed fp16×2), 2=V_cache (uint, packed fp16×2),
    ///           3=output (float), 4=scores_scratch (float).
    /// </summary>
    internal const string AttentionBf16 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q     { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache { uint v_cache[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };
        layout(binding = 4) buffer ScoresScratch   { float scores_scratch[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint max_seq_len;
            uint window;        // SWA: attend only [start_seq, seq_len); 0 = full attention
        };

        // Score-storage strategy mirrors the fp32 Attention shader.
        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];   // reduction scratch

        void main() {
            uint h = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint q_off = h * head_dim;
            uint out_off = h * head_dim;

            // SWA bound — mirrors the fp32 Attention shader (CPU ForwardPass.Attention).
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;

            bool use_shared = (seq_len <= MAX_SHARED_SCORES);
            uint scratch_base = h * max_seq_len;

            // ─── Phase 1: per-position Q·K scores over [start_seq, seq_len) ───
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                // Read each packed fp16 word once (two K elements at a time). k_off is even
                // (head_dim is even — see the GpuForwardPass guard) so k_off>>1 is the exact
                // word base and consecutive d,d+1 are the two halves of word k_off_half+dh.
                uint k_off_half = k_off >> 1;
                for (uint dh = 0; dh < (head_dim >> 1); dh++) {
                    uint d = dh << 1;
                    vec2 kv = unpackHalf2x16(k_cache[k_off_half + dh]);
                    dot += q_data[q_off + d] * kv.x + q_data[q_off + d + 1u] * kv.y;
                }
                float score = dot * scale;
                if (use_shared) scores[t] = score;
                else            scores_scratch[scratch_base + t] = score;
            }
            if (use_shared) {
                for (uint t = seq_len + tid; t < MAX_SHARED_SCORES; t += 256)
                    scores[t] = -1.0/0.0;
            }
            barrier();

            // ─── Phase 2: in-place softmax over [start_seq, seq_len) ───
            float local_max = -1.0/0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                local_max = max(local_max, s);
            }
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            float local_sum = 0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                float e = exp(s - max_val);
                if (use_shared) scores[t] = e;
                else            scores_scratch[scratch_base + t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                if (use_shared) scores[t] *= inv_sum;
                else            scores_scratch[scratch_base + t] *= inv_sum;
            }
            barrier();

            // ─── Phase 3: weighted V sum over [start_seq, seq_len). K is NOT re-derived here. ───
            for (uint d = tid; d < head_dim; d += 256) {
                // Each thread owns ONE output dim d (threads are 256 apart, so adjacent d can't
                // be paired). Hoist the per-d word/component selection out of the t-loop and walk
                // the V row word base incrementally. v_off = t*kv_dim + kv_head*head_dim is even
                // (head_dim is even — see the GpuForwardPass guard), so v_off>>1 is the exact word.
                uint d_half = d >> 1;
                uint component = d & 1u;
                uint v_off_half = ((start_seq * kv_dim) + kv_head * head_dim) >> 1;   // t = start_seq row word base
                uint kv_dim_half = kv_dim >> 1;
                float sum = 0.0;
                for (uint t = start_seq; t < seq_len; t++) {
                    float weight = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                    float vv = unpackHalf2x16(v_cache[v_off_half + d_half])[component];
                    sum += weight * vv;
                    v_off_half += kv_dim_half;
                }
                out_data[out_off + d] = sum;
            }
        }
        """;

    /// <summary>
    /// q8_0 (issue #325) variant of <see cref="KvAppend"/>: block-quantizes the K/V vectors
    /// into the cache as ggml <c>block_q8_0</c> (34 bytes = fp16 scale + 32 int8, per 32
    /// elements; ~4× smaller than fp32). Mirrors the CUDA <c>llm_kv_append_q8_0</c> /
    /// <c>opentail-llm_q8_append_one</c> ground truth: per 32-element block, <c>amax = max(|x|)</c>,
    /// <c>d = amax / 127</c>, <c>invd = (d &lt; 1e-30) ? 0 : 1/d</c> (the 1e-30 guard avoids
    /// 0*inf=NaN — replicated verbatim), <c>q = clamp(round(x*invd), -127, 127)</c>.
    ///
    /// Dispatched ONE THREAD PER 32-ELEMENT BLOCK (not a subgroup — subgroup width is
    /// hardware-dependent; one-thread-per-block sidesteps that). Each thread owns all 34
    /// bytes of its destination block. Because the cache is bound as <c>uint[]</c> and a
    /// 34-byte block is not 4-aligned, adjacent blocks share the seam <c>uint</c> word but
    /// write DISJOINT bytes; the masked <c>atomicAnd</c>+<c>atomicOr</c> byte writer makes the
    /// disjoint-bitfield RMW correct under any thread interleaving (the atomicAnd clears the
    /// byte first, so ring-reuse overwrites cleanly — no zero-init needed).
    ///
    /// CRITICAL: indexes the cache IDENTICALLY to the fp32 <see cref="KvAppend"/>
    /// (<c>position * kv_dim + i</c> element addressing, expressed in blocks). No
    /// <c>% max_seq_len</c> ring modulo, matching the fp32/bf16 shaders. kv_dim is always a
    /// multiple of 32 (enforced in GpuForwardPass), so a KV row's blocks never straddle a row.
    ///
    /// Push constants: { uint kv_dim, position, max_seq_len } — unchanged.
    /// Bindings: 0=k_input[kv_dim] (float), 1=v_input[kv_dim] (float),
    ///           2=k_cache (uint, packed block_q8_0), 3=v_cache (uint, packed block_q8_0).
    /// </summary>
    internal const string KvAppendQ8_0 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer KIn  { float k_input[]; };
        layout(binding = 1) readonly buffer VIn  { float v_input[]; };
        layout(binding = 2) buffer KCache { uint k_cache[]; };
        layout(binding = 3) buffer VCache { uint v_cache[]; };

        layout(push_constant) uniform Params {
            uint kv_dim;
            uint position;
            uint max_seq_len;
        };

        // Masked-atomic byte writers: clear the target byte, then OR in the value.
        // Disjoint bytes within a shared uint stay correct under any interleaving.
        void sByteK(uint b, uint val) {
            uint w = b >> 2; uint sh = (b & 3u) * 8u;
            atomicAnd(k_cache[w], ~(0xFFu << sh));
            atomicOr (k_cache[w], (val & 0xFFu) << sh);
        }
        void sByteV(uint b, uint val) {
            uint w = b >> 2; uint sh = (b & 3u) * 8u;
            atomicAnd(v_cache[w], ~(0xFFu << sh));
            atomicOr (v_cache[w], (val & 0xFFu) << sh);
        }

        void main() {
            uint blk = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint blocks_per_row = kv_dim >> 5;   // kv_dim % 32 == 0
            if (blk >= blocks_per_row) return;

            // Same element address as fp32 (position * kv_dim + i), expressed in blocks.
            uint dst_block = position * blocks_per_row + blk;
            uint b0 = dst_block * 34u;
            uint src = blk << 5;                 // first source element of this block

            // ── K block ──
            {
                float amax = 0.0;
                for (uint j = 0u; j < 32u; j++)
                    amax = max(amax, abs(k_input[src + j]));
                float d = amax / 127.0;
                float invd = (d < 1e-30) ? 0.0 : (1.0 / d);
                uint dh = packHalf2x16(vec2(d, 0.0)) & 0xFFFFu;
                sByteK(b0, dh & 0xFFu);
                sByteK(b0 + 1u, dh >> 8);
                for (uint j = 0u; j < 32u; j++) {
                    int q = clamp(int(round(k_input[src + j] * invd)), -127, 127);
                    sByteK(b0 + 2u + j, uint(q & 0xFF));
                }
            }
            // ── V block ──
            {
                float amax = 0.0;
                for (uint j = 0u; j < 32u; j++)
                    amax = max(amax, abs(v_input[src + j]));
                float d = amax / 127.0;
                float invd = (d < 1e-30) ? 0.0 : (1.0 / d);
                uint dh = packHalf2x16(vec2(d, 0.0)) & 0xFFFFu;
                sByteV(b0, dh & 0xFFu);
                sByteV(b0 + 1u, dh >> 8);
                for (uint j = 0u; j < 32u; j++) {
                    int q = clamp(int(round(v_input[src + j] * invd)), -127, 127);
                    sByteV(b0 + 2u + j, uint(q & 0xFF));
                }
            }
        }
        """;

    /// <summary>
    /// q8_0 (issue #325) variant of <see cref="Attention"/>: control flow is IDENTICAL to the
    /// fp32 shader; the only difference is that the K/V cache buffers (bindings 1, 2) are
    /// <c>uint[]</c> holding ggml <c>block_q8_0</c> (34 bytes/block: fp16 scale + 32 int8), so
    /// every element read becomes a byte-gather + dequant <c>value = fp16(d) * int8</c>. All
    /// scores / softmax / value accumulation stay fp32 — only the stored K/V is narrowed.
    /// scores_scratch (binding 4) stays fp32. The <c>inversesqrt(head_dim)</c> scale is kept
    /// exactly as the fp32 shader has it. Element addressing (<c>off = t*kv_dim + kv_head*head_dim</c>,
    /// <c>e = off + d</c>) is identical to fp32/bf16; per element <c>blk=e&gt;&gt;5</c>,
    /// <c>lane=e&amp;31</c>, <c>b0=blk*34</c>. kv_dim%32==0, so blocks never straddle a KV row.
    ///
    /// Push constants: { uint num_heads, num_kv_heads, head_dim, seq_len, max_seq_len } — unchanged.
    /// Bindings: 0=Q (float), 1=K_cache (uint, block_q8_0), 2=V_cache (uint, block_q8_0),
    ///           3=output (float), 4=scores_scratch (float).
    /// </summary>
    internal const string AttentionQ8_0 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q     { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache { uint v_cache[]; };
        layout(binding = 3) buffer Out             { float out_data[]; };
        layout(binding = 4) buffer ScoresScratch   { float scores_scratch[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint max_seq_len;
            uint window;        // SWA: attend only [start_seq, seq_len); 0 = full attention
        };

        // Score-storage strategy mirrors the fp32 Attention shader.
        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];   // reduction scratch

        // Sign-extend a single int8 byte in one bitfieldExtract (no ternary branch).
        int gInt8K(uint b) { return bitfieldExtract(int(k_cache[b >> 2]), int((b & 3u) * 8u), 8); }
        int gInt8V(uint b) { return bitfieldExtract(int(v_cache[b >> 2]), int((b & 3u) * 8u), 8); }

        float loadK(uint e) {
            uint blk = e >> 5; uint lane = e & 31u; uint b0 = blk * 34u;
            // b0 = blk*34 is even, so the two scale bytes [b0, b0+1] live in the same uint word.
            uint w = k_cache[b0 >> 2];
            float dsc = unpackHalf2x16((w >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
            return dsc * float(gInt8K(b0 + 2u + lane));
        }
        float loadV(uint e) {
            uint blk = e >> 5; uint lane = e & 31u; uint b0 = blk * 34u;
            uint w = v_cache[b0 >> 2];
            float dsc = unpackHalf2x16((w >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
            return dsc * float(gInt8V(b0 + 2u + lane));
        }

        void main() {
            uint h = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint q_off = h * head_dim;
            uint out_off = h * head_dim;

            // SWA bound — mirrors the fp32 Attention shader (CPU ForwardPass.Attention).
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;

            bool use_shared = (seq_len <= MAX_SHARED_SCORES);
            uint scratch_base = h * max_seq_len;

            // ─── Phase 1: per-position Q·K scores over [start_seq, seq_len) ───
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                for (uint d = 0; d < head_dim; d++)
                    dot += q_data[q_off + d] * loadK(k_off + d);
                float score = dot * scale;
                if (use_shared) scores[t] = score;
                else            scores_scratch[scratch_base + t] = score;
            }
            if (use_shared) {
                for (uint t = seq_len + tid; t < MAX_SHARED_SCORES; t += 256)
                    scores[t] = -1.0/0.0;
            }
            barrier();

            // ─── Phase 2: in-place softmax over [start_seq, seq_len) ───
            float local_max = -1.0/0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                local_max = max(local_max, s);
            }
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            float local_sum = 0.0;
            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                float e = exp(s - max_val);
                if (use_shared) scores[t] = e;
                else            scores_scratch[scratch_base + t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            for (uint t = start_seq + tid; t < seq_len; t += 256) {
                if (use_shared) scores[t] *= inv_sum;
                else            scores_scratch[scratch_base + t] *= inv_sum;
            }
            barrier();

            // ─── Phase 3: weighted V sum over [start_seq, seq_len). K is NOT re-derived here. ───
            for (uint d = tid; d < head_dim; d += 256) {
                float sum = 0.0;
                for (uint t = start_seq; t < seq_len; t++) {
                    float weight = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                    uint v_off = t * kv_dim + kv_head * head_dim;
                    sum += weight * loadV(v_off + d);
                }
                out_data[out_off + d] = sum;
            }
        }
        """;

    /// <summary>
    /// SnapKV (issue #59) — per-head attention scoring across a layer's K cache.
    /// Mirrors the CUDA `llm_snapkv_score` kernel: one workgroup per query head,
    /// 256 threads. Phase 1 computes causal-masked dot(q_head, k_cache[t, kvHead, :]) * scale
    /// for every t in [0, prompt_len); Phase 2 runs an in-place softmax over the
    /// valid prefix; Phase 3 atomicAdds the post-softmax weights into a global
    /// per-position accumulator.
    ///
    /// Vulkan core has no native float atomicAdd, so binding 2 is bound twice —
    /// once as f32 ScoreAccum for readers, once as u32 ScoreAccumAtomic for the
    /// compare-and-swap loop. The two views share the same VkBuffer (same bit
    /// pattern; only the binding type differs).
    ///
    /// Push constants: { uint num_heads, num_kv_heads, head_dim, prompt_len, q_abs_pos, max_seq_len }.
    /// Bindings:
    ///   0 = Q (readonly)
    ///   1 = K cache (readonly)
    ///   2 = score_accum, f32 view (coherent, atomic CAS via the u32 alias on the same buffer)
    ///   3 = scores_scratch (writeonly, only used when prompt_len &gt; 4096)
    /// </summary>
    internal const string SnapKvScore = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q      { float q_data[]; };
        layout(binding = 1) readonly buffer KCache { float k_cache[]; };
        // The CUDA reference does a direct float atomicAdd here; Vulkan core
        // exposes only integer atomics, so we keep the storage f32 (callers
        // download it as floats) but mutate it through a uint alias via
        // atomicCompSwap. Same buffer bound twice — the bit pattern of one
        // view IS the bit pattern of the other.
        layout(binding = 2) coherent buffer ScoreAccumAtomic { uint accum_uint[]; };
        // Spill buffer for the > 4096 path: written in Phase 1, re-read in
        // Phase 2 (max-reduce + softmax) and Phase 3 (atomicAdd), so no
        // writeonly qualifier here.
        layout(binding = 3) buffer ScoresScratch   { float scores_scratch[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint prompt_len;
            uint q_abs_pos;
            uint max_seq_len;
        };

        const uint MAX_STORED_SCORES = 4096u;
        shared float scores[MAX_STORED_SCORES];
        shared float sdata[256];

        void atomicAddFloat(uint idx, float value) {
            // Compare-and-swap loop on the uint reinterpretation of the f32 word.
            // The CUDA path uses native float atomicAdd; this matches its semantics
            // (last-writer-wins associative accumulate) on Vulkan core.
            uint oldBits = accum_uint[idx];
            while (true) {
                float oldVal = uintBitsToFloat(oldBits);
                float newVal = oldVal + value;
                uint newBits = floatBitsToUint(newVal);
                uint prev = atomicCompSwap(accum_uint[idx], oldBits, newBits);
                if (prev == oldBits) return;
                oldBits = prev;
            }
        }

        void main() {
            uint h = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim  = num_kv_heads * head_dim;
            float scale  = inversesqrt(float(head_dim));
            uint q_off   = h * head_dim;

            bool use_shared = (prompt_len <= MAX_STORED_SCORES);
            uint scratch_base = h * max_seq_len;

            // ─── Phase 1: per-position causal-masked Q·K dot ───
            for (uint t = tid; t < prompt_len; t += 256) {
                float score;
                if (t > q_abs_pos) {
                    score = -1.0/0.0;
                } else {
                    float dot = 0.0;
                    uint k_off = t * kv_dim + kv_head * head_dim;
                    for (uint d = 0; d < head_dim; d++)
                        dot += q_data[q_off + d] * k_cache[k_off + d];
                    score = dot * scale;
                }
                if (use_shared) scores[t] = score;
                else            scores_scratch[scratch_base + t] = score;
            }
            // Pad shared tail so max-reduce ignores stale slots. Scratch reads
            // iterate only [0, prompt_len), so no padding needed there.
            if (use_shared) {
                for (uint t = prompt_len + tid; t < MAX_STORED_SCORES; t += 256)
                    scores[t] = -1.0/0.0;
            }
            barrier();

            // ─── Phase 2a: max over [0, prompt_len) ───
            float local_max = -1.0/0.0;
            for (uint t = tid; t < prompt_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                local_max = max(local_max, s);
            }
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            // ─── Phase 2b: exp(s - max), sum, normalize ───
            float local_sum = 0.0;
            for (uint t = tid; t < prompt_len; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                float e = (s == -1.0/0.0) ? 0.0 : exp(s - max_val);
                if (use_shared) scores[t] = e;
                else            scores_scratch[scratch_base + t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            // ─── Phase 3: atomicAdd softmax weight into global accumulator ───
            for (uint t = tid; t < prompt_len; t += 256) {
                if (t > q_abs_pos) continue;
                float w = (use_shared ? scores[t] : scores_scratch[scratch_base + t]) * inv_sum;
                atomicAddFloat(t, w);
            }
        }
        """;

    /// <summary>
    /// SnapKV (issue #59) — gather kept positions of one KV ring (K or V) into a
    /// dense <c>[K * kv_dim]</c> prefix of <c>dst</c>. <c>src</c> and <c>dst</c> MUST be
    /// different buffers; the destination is later copied back over the ring's
    /// <c>[0, K * kv_dim)</c> region by the caller.
    ///
    /// Each thread copies one float from src[keep[blockIdx.y] * kv_dim + d] to
    /// dst[blockIdx.y * kv_dim + d]. Grid = (ceil(kv_dim/256), K, 1), block 256.
    ///
    /// Push constants: { uint K, kv_dim }.
    /// Bindings: 0=src (readonly), 1=dst (writeonly), 2=keep_positions (readonly int32).
    /// </summary>
    internal const string KvCompact = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Src  { float src_data[]; };
        layout(binding = 1) writeonly buffer Dst  { float dst_data[]; };
        layout(binding = 2) readonly  buffer Keep { int   keep_positions[]; };

        layout(push_constant) uniform Params {
            uint K;
            uint kv_dim;
        };

        void main() {
            uint i = gl_WorkGroupID.y;
            if (i >= K) return;
            uint d = gl_GlobalInvocationID.x;
            if (d >= kv_dim) return;

            uint src_pos = uint(keep_positions[i]);
            uint src_off = src_pos * kv_dim + d;
            uint dst_off = i       * kv_dim + d;
            dst_data[dst_off] = src_data[src_off];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with Q6_K dequantization.
    /// Same pattern as Q4_K but different block layout.
    /// Q6_K block (210 bytes per 256 elements):
    ///   [0:128]   ql — lower 4 bits
    ///   [128:192] qh — upper 2 bits
    ///   [192:208] 16 int8 scales
    ///   [208:210] FP16 d (super-block scale)
    /// </summary>
    internal const string MatVecQ6K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 rows per workgroup, 32 threads per row = 256 threads.
        // Q6_K block layout (210 bytes per 256 elements):
        //   [0:128]   ql — lower 4-bit nibbles (two 64-byte halves)
        //   [128:192] qh — upper 2-bit pairs (two 32-byte halves)
        //   [192:208] 16 int8 scale values
        //   [208:210] FP16 super-block scale d
        // Thread layout: each lane handles 8 elements (lane, lane+32, ..., lane+224)
        // which all share l = lane within their respective groups — no shared memory needed.
        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }
        int  gInt8(uint b) { int v = int(gByte(b)); return v >= 128 ? v - 256 : v; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;
            uint boff_base = row * num_blocks * 210;

            float acc = 0.0;

            for (uint block = 0; block < num_blocks; block++) {
                uint b0 = boff_base + block * 210;

                float d = unpackHalf2x16(gByte(b0 + 208) | (gByte(b0 + 209) << 8)).x;

                // Precompute the 8 scale floats needed by this lane.
                // isc = lane>>4 selects lower (0) or upper (1) sub-scale row per group.
                uint isc = lane >> 4;
                float sc0 = d * float(gInt8(b0 + 192 + isc));
                float sc1 = d * float(gInt8(b0 + 194 + isc));
                float sc2 = d * float(gInt8(b0 + 196 + isc));
                float sc3 = d * float(gInt8(b0 + 198 + isc));
                float sc4 = d * float(gInt8(b0 + 200 + isc));
                float sc5 = d * float(gInt8(b0 + 202 + isc));
                float sc6 = d * float(gInt8(b0 + 204 + isc));
                float sc7 = d * float(gInt8(b0 + 206 + isc));

                // Load the 6 quantized bytes needed by this lane.
                // Byte layout: groups 0,1 share nibbles from the same byte; 2,3 use upper nibble.
                uint ql0 = gByte(b0 + lane);          // half=0, ql[lane]
                uint ql1 = gByte(b0 + 32 + lane);     // half=0, ql[32+lane]
                uint ql2 = gByte(b0 + 64 + lane);     // half=1, ql[64+lane]
                uint ql3 = gByte(b0 + 96 + lane);     // half=1, ql[96+lane]
                uint qh0 = gByte(b0 + 128 + lane);    // half=0, qh[lane]
                uint qh1 = gByte(b0 + 160 + lane);    // half=1, qh[32+lane]

                uint base_elem = block * 256;

                acc += sc0 * float(int((ql0 & 0xF)        | (((qh0 >> 0) & 3) << 4)) - 32) * input_data[base_elem +       lane];
                acc += sc1 * float(int((ql1 & 0xF)        | (((qh0 >> 2) & 3) << 4)) - 32) * input_data[base_elem +  32 + lane];
                acc += sc2 * float(int(((ql0 >> 4) & 0xF) | (((qh0 >> 4) & 3) << 4)) - 32) * input_data[base_elem +  64 + lane];
                acc += sc3 * float(int(((ql1 >> 4) & 0xF) | (((qh0 >> 6) & 3) << 4)) - 32) * input_data[base_elem +  96 + lane];
                acc += sc4 * float(int((ql2 & 0xF)        | (((qh1 >> 0) & 3) << 4)) - 32) * input_data[base_elem + 128 + lane];
                acc += sc5 * float(int((ql3 & 0xF)        | (((qh1 >> 2) & 3) << 4)) - 32) * input_data[base_elem + 160 + lane];
                acc += sc6 * float(int(((ql2 >> 4) & 0xF) | (((qh1 >> 4) & 3) << 4)) - 32) * input_data[base_elem + 192 + lane];
                acc += sc7 * float(int(((ql3 >> 4) & 0xF) | (((qh1 >> 6) & 3) << 4)) - 32) * input_data[base_elem + 224 + lane];
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with F32 weights.
    /// Each workgroup computes one output row.
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=weights (float), 1=input (float), 2=output (float).
    /// </summary>
    internal const string MatVecF32 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 rows per workgroup, 32 threads per row = 256 threads.
        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { float weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            float acc = 0.0;
            uint base_off = row * cols;
            for (uint i = lane; i < cols; i += THREADS_PER_ROW)
                acc += weights_data[base_off + i] * input_data[i];

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// F16 matrix-vector multiply: weight matrix stored as packed FP16 (2 halves per uint32,
    /// read via <c>unpackHalf2x16</c> — same packing as <see cref="VulkanBackend.UploadHalf"/>).
    /// Used for GGUF dtypes with no raw Vulkan matvec kernel (e.g. IQ4_XS, IQ3_S, IQ3_XXS, Q3_K,
    /// Q2_K, IQ2_S, IQ4_NL): dequantizing those to F16 instead of F32 halves the on-GPU footprint
    /// of the CPU-side dequant-and-upload fallback. <paramref name="cols"/> must be even (true
    /// for every model dimension in this codebase).
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=weights (packed fp16 via uint32[]), 1=input[cols], 2=output[rows].
    /// </summary>
    internal const string MatVecF16 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 rows per workgroup, 32 threads per row = 256 threads.
        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; }; // 2x fp16/uint32
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint half_pairs = cols >> 1;
            uint base_off = row * half_pairs;

            float acc = 0.0;
            for (uint i = lane; i < half_pairs; i += THREADS_PER_ROW) {
                vec2 w2 = unpackHalf2x16(weights_data[base_off + i]);
                acc += w2.x * input_data[2u * i] + w2.y * input_data[2u * i + 1u];
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with Q4_K dequantization.
    /// Each workgroup computes one output row.
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=quantized weights (uint8), 1=input vector (float), 2=output (float).
    ///
    /// Q4_K block layout (144 bytes per 256 elements):
    ///   [0:2]   FP16 d (super-block scale)
    ///   [2:4]   FP16 dmin (super-block minimum)
    ///   [4:16]  12 bytes packed 6-bit scales/mins
    ///   [16:144] 128 bytes 4-bit quantized values
    /// </summary>
    internal const string MatVecQ4K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 rows per workgroup, 32 threads per row = 256 threads.
        // Register-based scale precomputation. Shared memory reduction.
        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        // Input aliased as vec4: with the coalesced weight read below, each lane's 4 elements are
        // 4 CONSECUTIVE floats, so they are exactly one 16-byte vec4 load instead of four scalar
        // loads. cols is always a multiple of 256, so the array divides evenly and every index
        // used here is 4-aligned by construction.
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        // One block's partial dot for this lane. Split out so the two-blocks-per-iteration main
        // loop and the odd-block tail share a single implementation rather than duplicating it.
        //
        // Coalesced weight read: the strided form this replaces had each lane extract ONE byte from
        // a dword shared with 3 neighbours (byte_pos >> 2 collapses 4 lanes onto one address), so
        // 32 lanes touched only 8 distinct dwords = 32 B per instruction. A Q4_K block stores its
        // 256 elements as exactly 32 nibble-dwords and a row group has exactly 32 lanes, so lane L
        // owns dword L outright: 32 lanes touch 32 distinct dwords = 128 B. The mapping is a
        // re-derivation, not an approximation — with c = lane >> 3 and j = lane & 7 the old address
        // term chunk*8 + (byte_pos >> 2) equals lane identically. Lane L's dword holds byte_pos
        // 4j..4j+3 of chunk c; each byte's low nibble is element c*64 + byte_pos (scale index c*2)
        // and its high nibble is element c*64 + 32 + byte_pos (scale c*2+1).
        //
        // qw is passed in rather than loaded here so the caller can issue several blocks' weight
        // loads back-to-back before any of them is consumed.
        float blockDot(uint word_base, uint qw, uint block, uint c, uint j) {
            vec2 dm = unpackHalf2x16(weights_data[word_base]);
            float d = dm.x;
            float dmin = dm.y;

            // Preload scale/min into registers (3 global reads instead of ~32)
            uint sm0 = weights_data[word_base + 1];
            uint sm1 = weights_data[word_base + 2];
            uint sm2 = weights_data[word_base + 3];

            // Unpack ONLY the two sub-block scales this lane uses (si = 2c and 2c+1) instead of
            // materialising all 8 pairs. Two reasons, the second being the real one:
            //   * it drops ~14 of 16 scale unpacks per lane per block, and
            //   * dsc/dmn were indexed by a RUNTIME value (c = lane >> 3), and a dynamically
            //     indexed local array is not register-addressable — AMD backs it with scratch
            //     memory, so every block iteration wrote 16 floats to scratch to read 4 back.
            // Encodings match the ggml Q4_K layout the array form spelled out:
            //   si < 4  : 6-bit scale/min packed at byte si of sm0 / sm1
            //   si >= 4 : low 4 bits at nibble (si-4) of sm2, high 2 bits from sm0 / sm1
            uint siLo = c * 2u, siHi = c * 2u + 1u;
            float sLo, mLo, sHi, mHi;
            if (siLo < 4u) {
                uint shL = siLo * 8u, shH = siHi * 8u;
                sLo = d    * float((sm0 >> shL) & 63u);
                mLo = dmin * float((sm1 >> shL) & 63u);
                sHi = d    * float((sm0 >> shH) & 63u);
                mHi = dmin * float((sm1 >> shH) & 63u);
            } else {
                uint tL = (siLo - 4u) * 8u, tH = (siHi - 4u) * 8u;
                sLo = d    * float(((sm2 >> tL)        & 0xFu) | (((sm0 >> (6u + tL)) & 3u) << 4));
                mLo = dmin * float(((sm2 >> (4u + tL)) & 0xFu) | (((sm1 >> (6u + tL)) & 3u) << 4));
                sHi = d    * float(((sm2 >> tH)        & 0xFu) | (((sm0 >> (6u + tH)) & 3u) << 4));
                mHi = dmin * float(((sm2 >> (4u + tH)) & 0xFu) | (((sm1 >> (6u + tH)) & 3u) << 4));
            }

            // (block*256 + c*64 + j*4) / 4 — the vec4 index of this lane's 4 low elements; its 4
            // high elements sit 32 floats = 8 vec4s later. With the coalesced weight read each
            // lane's 4 elements are consecutive, so they are one 16-byte load rather than four.
            uint vi = block * 64 + c * 16 + j;
            vec4 vLo = input_vec4[vi];
            vec4 vHi = input_vec4[vi + 8];

            float s = 0.0;
            [[unroll]] for (uint b = 0; b < 4; b++) {
                uint qbyte = (qw >> (b * 8)) & 0xFF;
                s += (sLo * float(qbyte & 0xFu) - mLo) * vLo[b];
                s += (sHi * float(qbyte >> 4)   - mHi) * vHi[b];
            }
            return s;
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;
            uint word_row_base = row * num_blocks * 36;

            // Loop-invariant: depend only on the lane, so hoist out of the block loop.
            uint c = lane >> 3;                 // Q4_K sub-chunk 0..3
            uint j = lane & 7;                  // dword within that chunk

            float acc = 0.0;

            // TWO blocks per iteration, with both weight loads issued BEFORE either is consumed.
            // At the QKV/O shape a row is only 8 blocks, so the single-block loop had one
            // outstanding weight load at a time and the wave spent most of its life waiting on
            // memory latency rather than bandwidth — the shape measured ~60% of ceiling while the
            // 4x-longer FFN rows reached 94%. Two independent chains give the memory system
            // something to overlap. (A plain [[unroll]] hint does NOT achieve this: num_blocks
            // comes from a runtime push constant, so the compiler cannot unroll the loop and
            // instead only raises register pressure — measured as a ~12% isolated LOSS.)
            uint blk = 0;
            for (; blk + 2u <= num_blocks; blk += 2u) {
                uint wb0 = word_row_base + blk * 36;
                uint wb1 = wb0 + 36;
                uint qw0 = weights_data[wb0 + 4 + lane];
                uint qw1 = weights_data[wb1 + 4 + lane];
                acc += blockDot(wb0, qw0, blk,      c, j);
                acc += blockDot(wb1, qw1, blk + 1u, c, j);
            }
            // Odd trailing block, if any.
            for (; blk < num_blocks; blk++) {
                uint wb = word_row_base + blk * 36;
                acc += blockDot(wb, weights_data[wb + 4 + lane], blk, c, j);
            }

            // Shared-memory tree reduction rather than a subgroup op: this device reports
            // minSubgroupSize == maxSubgroupSize == 64, so issue #318's requiredSubgroupSize=32
            // pin cannot apply and a plain subgroupAdd would sum ACROSS two rows (the original
            // Wave64 bug). A subgroupClusteredAdd(acc, 32) variant WAS built and measured as the
            // obvious fix for the barrier cost — it was bit-identical but gave NO speedup
            // (6.82/8.38/8.62 vs 7.07/8.61/8.60 GB/s), so these barriers are not what limits this
            // kernel. Reverted rather than carry an extra subgroup-extension requirement for
            // nothing. See docs/perf-loop-progress.md iteration 27.
            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with raw IQ4_XS dequantization (no F16-expand-then-upload
    /// fallback needed — docs/4-performance/gpu/084-vulkan-large-tensor-sharding-plan.md: IQ4_XS is the single
    /// largest source of avoidable GPU-memory expansion in "UD"/dynamic-quant checkpoints like
    /// qwen35, so a native kernel here is worth more than the other IQ dtypes combined).
    ///
    /// Same proven 8-rows/32-threads-per-row/shared-memory-tree-reduction topology as
    /// <see cref="MatVecQ4K"/> — deliberately NOT <c>subgroupAdd</c> with 64-lane rows: this
    /// device reports a fixed 64-wide hardware subgroup, so a plain <c>subgroupAdd</c> over a
    /// 64-lane "row" would silently sum ACROSS two logical rows (see MatVecQ4K's own comment for
    /// the exact prior incident this would reproduce).
    ///
    /// IQ4_XS block (256 elements / 136 bytes = 34 uint32 words), matching
    /// <c>Dequantize.DecodeIq4XsBlock</c> bit-for-bit:
    ///   bytes 0:1   d (FP16, super-block scale)
    ///   bytes 2:3   scalesH (uint16, 2 bits × 8 groups)
    ///   bytes 4:7   scalesL[4] (4 bits × 8 groups, packed 2/byte)
    ///   bytes 8:135 qs[128] (4-bit codebook indices, 2 per byte)
    /// 8 groups of 32 elements each; each group's 6-bit scale (4 bits low + 2 bits high) selects
    /// a per-group multiplier, and each element's 4-bit nibble indexes IQ4_NL's 16-entry
    /// non-linear codebook (shared with IQ4_NL, NOT a grid/vector codebook like the other IQ
    /// formats). <paramref name="cols"/> must be a multiple of 256, true for every dimension in
    /// this codebase's architectures.
    ///
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=quantized weights (uint8 via uint32[]), 1=input[cols], 2=output[rows].
    /// </summary>
    internal const string MatVecIQ4XS = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weight_data[]; };
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        // ggml kvalues_iq4nl — also used by IQ4_XS (IqCodebooks.Iq4NlCodebook in C#).
        const float IQ4_NL[16] = float[](
            -127.0, -104.0, -83.0, -65.0,
             -49.0,  -35.0, -22.0, -10.0,
               1.0,   13.0,  25.0,  38.0,
              53.0,   69.0,  89.0, 113.0
        );

        shared float sdata[256];
        // Codebook staged in LDS: a dynamically indexed const array can be lowered to per-thread scratch.
        shared float kv[16];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            if (tid < 16u) kv[tid] = IQ4_NL[tid];
            barrier();
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8u;             // cols / 256
            const uint words_per_block = 34u;         // 136 bytes / 4
            uint word_row_base = row * num_blocks * words_per_block;

            // Coalesced read (the MatVecQ4K scheme): block = d(2) scales_h(2) scales_l[4] qs[128], and group
            // g's 32 elements are qs[16g..16g+16) (low nibble = element i, high = element 16+i). Lane
            // L = 4g + p owns qs dword L outright: elements 32g+4p..+3 (low nibbles) and 32g+16+4p..+3 (high).
            uint g = lane >> 2u, p = lane & 3u;
            float acc = 0.0;
            for (uint b = 0; b < num_blocks; b++) {
                uint wb = word_row_base + b * words_per_block;
                uint dWord = weight_data[wb];
                uint qw = weight_data[wb + 2u + lane];
                uint scL = weight_data[wb + 1u];
                uint ls = ((scL >> (4u * g)) & 0xFu) | (((dWord >> (16u + 2u * g)) & 3u) << 4u);
                float dl = unpackHalf2x16(dWord).x * float(int(ls) - 32);
                uint vi = b * 64u + g * 8u + p;
                vec4 xLo = input_vec4[vi], xHi = input_vec4[vi + 4u];
                vec4 wLo, wHi;
                [[unroll]] for (uint t = 0; t < 4u; t++) {
                    wLo[t] = kv[(qw >> (8u * t)) & 0xFu];
                    wHi[t] = kv[(qw >> (8u * t + 4u)) & 0xFu];
                }
                acc += dl * (dot(wLo, xLo) + dot(wHi, xHi));
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with raw IQ3_S dequantization (docs/084-vulkan-large-tensor-
    /// sharding-plan.md, Follow-up 7 — the second-largest F16-fallback contributor after
    /// IQ4_XS). Same proven 8-rows/32-threads-per-row/shared-memory-tree-reduction topology as
    /// <see cref="MatVecQ4K"/>/<see cref="MatVecIQ4XS"/> (NOT subgroupAdd — see MatVecIQ4XS's
    /// remarks for why on this fixed-64-lane-subgroup device).
    ///
    /// IQ3_S block (256 elements / 110 bytes), matching <c>Dequantize.DecodeIq3SBlock</c>
    /// bit-for-bit:
    ///   bytes 0:1     d (FP16, super-block scale)
    ///   bytes 2:65    qs[64] (grid indices, low 8 bits; a 9th bit comes from qh)
    ///   bytes 66:73   qh[8] (2 bits/index-pair, sign-extended into the grid index)
    ///   bytes 74:105  signs[32] (8 sign bits per 8-element half-group)
    ///   bytes 106:109 scales[4] (4-bit nibble per 32-element group, linear: 1+2*nibble)
    ///
    /// Each of the 32 lanes in a row owns one contiguous 8-element group (lane == the CPU
    /// decoder's flat group-visitation index, 0..31); within a lane's group, elements 0..3 come
    /// from one 512-entry grid lookup and elements 4..7 from a second, each grid entry packing 4
    /// UNSIGNED magnitude bytes with sign applied separately via the sign-mask byte (mirrors the
    /// CPU decoder's <c>(byte)(grid1 >> (8*j))</c> — deliberately not sign-extended).
    /// <paramref name="cols"/> must be a multiple of 256.
    ///
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=quantized weights (uint8 via uint32[]), 1=input[cols], 2=output[rows].
    /// </summary>
    internal const string MatVecIQ3S = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weight_data[]; };
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        // ggml iq3s_grid (IqCodebooks.Iq3SGrid in C#) — 512 entries, 4 packed unsigned magnitude
        // bytes each. Generated mechanically from the C# source (do not hand-edit; regenerate
        // from IqCodebooks.Iq3SGrid if that table ever changes).
        const uint IQ3S_GRID[512] = uint[](
                0x01010101U, 0x01010103U, 0x01010105U, 0x0101010bU, 0x0101010fU, 0x01010301U, 0x01010303U, 0x01010305U,
                0x01010309U, 0x0101030dU, 0x01010501U, 0x01010503U, 0x0101050bU, 0x01010707U, 0x01010901U, 0x01010905U,
                0x0101090bU, 0x0101090fU, 0x01010b03U, 0x01010b07U, 0x01010d01U, 0x01010d05U, 0x01010f03U, 0x01010f09U,
                0x01010f0fU, 0x01030101U, 0x01030103U, 0x01030105U, 0x01030109U, 0x01030301U, 0x01030303U, 0x0103030bU,
                0x01030501U, 0x01030507U, 0x0103050fU, 0x01030703U, 0x0103070bU, 0x01030909U, 0x01030d03U, 0x01030d0bU,
                0x01030f05U, 0x01050101U, 0x01050103U, 0x0105010bU, 0x0105010fU, 0x01050301U, 0x01050307U, 0x0105030dU,
                0x01050503U, 0x0105050bU, 0x01050701U, 0x01050709U, 0x01050905U, 0x0105090bU, 0x0105090fU, 0x01050b03U,
                0x01050b07U, 0x01050f01U, 0x01050f07U, 0x01070107U, 0x01070303U, 0x0107030bU, 0x01070501U, 0x01070505U,
                0x01070703U, 0x01070707U, 0x0107070dU, 0x01070909U, 0x01070b01U, 0x01070b05U, 0x01070d0fU, 0x01070f03U,
                0x01070f0bU, 0x01090101U, 0x01090307U, 0x0109030fU, 0x01090503U, 0x01090509U, 0x01090705U, 0x01090901U,
                0x01090907U, 0x01090b03U, 0x01090f01U, 0x010b0105U, 0x010b0109U, 0x010b0501U, 0x010b0505U, 0x010b050dU,
                0x010b0707U, 0x010b0903U, 0x010b090bU, 0x010b090fU, 0x010b0d0dU, 0x010b0f07U, 0x010d010dU, 0x010d0303U,
                0x010d0307U, 0x010d0703U, 0x010d0b05U, 0x010d0f03U, 0x010f0101U, 0x010f0105U, 0x010f0109U, 0x010f0501U,
                0x010f0505U, 0x010f050dU, 0x010f0707U, 0x010f0b01U, 0x010f0b09U, 0x03010101U, 0x03010103U, 0x03010105U,
                0x03010109U, 0x03010301U, 0x03010303U, 0x03010307U, 0x0301030bU, 0x0301030fU, 0x03010501U, 0x03010505U,
                0x03010703U, 0x03010709U, 0x0301070dU, 0x03010b09U, 0x03010b0dU, 0x03010d03U, 0x03010f05U, 0x03030101U,
                0x03030103U, 0x03030107U, 0x0303010dU, 0x03030301U, 0x03030309U, 0x03030503U, 0x03030701U, 0x03030707U,
                0x03030903U, 0x03030b01U, 0x03030b05U, 0x03030f01U, 0x03030f0dU, 0x03050101U, 0x03050305U, 0x0305030bU,
                0x0305030fU, 0x03050501U, 0x03050509U, 0x03050705U, 0x03050901U, 0x03050907U, 0x03050b0bU, 0x03050d01U,
                0x03050f05U, 0x03070103U, 0x03070109U, 0x0307010fU, 0x03070301U, 0x03070307U, 0x03070503U, 0x0307050fU,
                0x03070701U, 0x03070709U, 0x03070903U, 0x03070d05U, 0x03070f01U, 0x03090107U, 0x0309010bU, 0x03090305U,
                0x03090309U, 0x03090703U, 0x03090707U, 0x03090905U, 0x0309090dU, 0x03090b01U, 0x03090b09U, 0x030b0103U,
                0x030b0301U, 0x030b0307U, 0x030b0503U, 0x030b0701U, 0x030b0705U, 0x030b0b03U, 0x030d0501U, 0x030d0509U,
                0x030d050fU, 0x030d0909U, 0x030d090dU, 0x030f0103U, 0x030f0107U, 0x030f0301U, 0x030f0305U, 0x030f0503U,
                0x030f070bU, 0x030f0903U, 0x030f0d05U, 0x030f0f01U, 0x05010101U, 0x05010103U, 0x05010107U, 0x0501010bU,
                0x0501010fU, 0x05010301U, 0x05010305U, 0x05010309U, 0x0501030dU, 0x05010503U, 0x05010507U, 0x0501050fU,
                0x05010701U, 0x05010705U, 0x05010903U, 0x05010907U, 0x0501090bU, 0x05010b01U, 0x05010b05U, 0x05010d0fU,
                0x05010f01U, 0x05010f07U, 0x05010f0bU, 0x05030101U, 0x05030105U, 0x05030301U, 0x05030307U, 0x0503030fU,
                0x05030505U, 0x0503050bU, 0x05030703U, 0x05030709U, 0x05030905U, 0x05030b03U, 0x05050103U, 0x05050109U,
                0x0505010fU, 0x05050503U, 0x05050507U, 0x05050701U, 0x0505070fU, 0x05050903U, 0x05050b07U, 0x05050b0fU,
                0x05050f03U, 0x05050f09U, 0x05070101U, 0x05070105U, 0x0507010bU, 0x05070303U, 0x05070505U, 0x05070509U,
                0x05070703U, 0x05070707U, 0x05070905U, 0x05070b01U, 0x05070d0dU, 0x05090103U, 0x0509010fU, 0x05090501U,
                0x05090507U, 0x05090705U, 0x0509070bU, 0x05090903U, 0x05090f05U, 0x05090f0bU, 0x050b0109U, 0x050b0303U,
                0x050b0505U, 0x050b070fU, 0x050b0901U, 0x050b0b07U, 0x050b0f01U, 0x050d0101U, 0x050d0105U, 0x050d010fU,
                0x050d0503U, 0x050d0b0bU, 0x050d0d03U, 0x050f010bU, 0x050f0303U, 0x050f050dU, 0x050f0701U, 0x050f0907U,
                0x050f0b01U, 0x07010105U, 0x07010303U, 0x07010307U, 0x0701030bU, 0x0701030fU, 0x07010505U, 0x07010703U,
                0x07010707U, 0x0701070bU, 0x07010905U, 0x07010909U, 0x0701090fU, 0x07010b03U, 0x07010d07U, 0x07010f03U,
                0x07030103U, 0x07030107U, 0x0703010bU, 0x07030309U, 0x07030503U, 0x07030507U, 0x07030901U, 0x07030d01U,
                0x07030f05U, 0x07030f0dU, 0x07050101U, 0x07050305U, 0x07050501U, 0x07050705U, 0x07050709U, 0x07050b01U,
                0x07070103U, 0x07070301U, 0x07070309U, 0x07070503U, 0x07070507U, 0x0707050fU, 0x07070701U, 0x07070903U,
                0x07070907U, 0x0707090fU, 0x07070b0bU, 0x07070f07U, 0x07090107U, 0x07090303U, 0x0709030dU, 0x07090505U,
                0x07090703U, 0x07090b05U, 0x07090d01U, 0x07090d09U, 0x070b0103U, 0x070b0301U, 0x070b0305U, 0x070b050bU,
                0x070b0705U, 0x070b0909U, 0x070b0b0dU, 0x070b0f07U, 0x070d030dU, 0x070d0903U, 0x070f0103U, 0x070f0107U,
                0x070f0501U, 0x070f0505U, 0x070f070bU, 0x09010101U, 0x09010109U, 0x09010305U, 0x09010501U, 0x09010509U,
                0x0901050fU, 0x09010705U, 0x09010903U, 0x09010b01U, 0x09010f01U, 0x09030105U, 0x0903010fU, 0x09030303U,
                0x09030307U, 0x09030505U, 0x09030701U, 0x0903070bU, 0x09030907U, 0x09030b03U, 0x09030b0bU, 0x09050103U,
                0x09050107U, 0x09050301U, 0x0905030bU, 0x09050503U, 0x09050707U, 0x09050901U, 0x09050b0fU, 0x09050d05U,
                0x09050f01U, 0x09070109U, 0x09070303U, 0x09070307U, 0x09070501U, 0x09070505U, 0x09070703U, 0x0907070bU,
                0x09090101U, 0x09090105U, 0x09090509U, 0x0909070fU, 0x09090901U, 0x09090f03U, 0x090b010bU, 0x090b010fU,
                0x090b0503U, 0x090b0d05U, 0x090d0307U, 0x090d0709U, 0x090d0d01U, 0x090f0301U, 0x090f030bU, 0x090f0701U,
                0x090f0907U, 0x090f0b03U, 0x0b010105U, 0x0b010301U, 0x0b010309U, 0x0b010505U, 0x0b010901U, 0x0b010909U,
                0x0b01090fU, 0x0b010b05U, 0x0b010d0dU, 0x0b010f09U, 0x0b030103U, 0x0b030107U, 0x0b03010bU, 0x0b030305U,
                0x0b030503U, 0x0b030705U, 0x0b030f05U, 0x0b050101U, 0x0b050303U, 0x0b050507U, 0x0b050701U, 0x0b05070dU,
                0x0b050b07U, 0x0b070105U, 0x0b07010fU, 0x0b070301U, 0x0b07050fU, 0x0b070909U, 0x0b070b03U, 0x0b070d0bU,
                0x0b070f07U, 0x0b090103U, 0x0b090109U, 0x0b090501U, 0x0b090705U, 0x0b09090dU, 0x0b0b0305U, 0x0b0b050dU,
                0x0b0b0b03U, 0x0b0b0b07U, 0x0b0d0905U, 0x0b0f0105U, 0x0b0f0109U, 0x0b0f0505U, 0x0d010303U, 0x0d010307U,
                0x0d01030bU, 0x0d010703U, 0x0d010707U, 0x0d010d01U, 0x0d030101U, 0x0d030501U, 0x0d03050fU, 0x0d030d09U,
                0x0d050305U, 0x0d050709U, 0x0d050905U, 0x0d050b0bU, 0x0d050d05U, 0x0d050f01U, 0x0d070101U, 0x0d070309U,
                0x0d070503U, 0x0d070901U, 0x0d09050bU, 0x0d090907U, 0x0d090d05U, 0x0d0b0101U, 0x0d0b0107U, 0x0d0b0709U,
                0x0d0b0d01U, 0x0d0d010bU, 0x0d0d0901U, 0x0d0f0303U, 0x0d0f0307U, 0x0f010101U, 0x0f010109U, 0x0f01010fU,
                0x0f010501U, 0x0f010505U, 0x0f01070dU, 0x0f010901U, 0x0f010b09U, 0x0f010d05U, 0x0f030105U, 0x0f030303U,
                0x0f030509U, 0x0f030907U, 0x0f03090bU, 0x0f050103U, 0x0f050109U, 0x0f050301U, 0x0f05030dU, 0x0f050503U,
                0x0f050701U, 0x0f050b03U, 0x0f070105U, 0x0f070705U, 0x0f07070bU, 0x0f070b07U, 0x0f090103U, 0x0f09010bU,
                0x0f090307U, 0x0f090501U, 0x0f090b01U, 0x0f0b0505U, 0x0f0b0905U, 0x0f0d0105U, 0x0f0d0703U, 0x0f0f0101U
        );

        shared float sdata[256];
        // Grid staged in LDS: a dynamically indexed const array can be lowered to per-thread scratch.
        shared uint gridS[512];

        // Reads one byte at an absolute byte offset into the weight buffer (blocks aren't
        // 4-byte aligned, so this can't be a plain word index).
        uint load_u8(uint byteOffset) {
            uint word = weight_data[byteOffset >> 2u];
            return (word >> ((byteOffset & 3u) * 8u)) & 0xFFu;
        }

        // A 2-byte field at an even offset never straddles a dword (110-byte blocks are 2-byte aligned).
        uint load_u16(uint byteOffset) {
            return (weight_data[byteOffset >> 2u] >> ((byteOffset & 2u) * 8u)) & 0xFFFFu;
        }

        vec4 signedGrid(uint g, uint signs) {
            return vec4(float(g & 0xFFu), float((g >> 8u) & 0xFFu), float((g >> 16u) & 0xFFu), float(g >> 24u))
                 * vec4((signs & 1u) != 0u ? -1.0 : 1.0, (signs & 2u) != 0u ? -1.0 : 1.0,
                        (signs & 4u) != 0u ? -1.0 : 1.0, (signs & 8u) != 0u ? -1.0 : 1.0);
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            gridS[tid] = IQ3S_GRID[tid];
            gridS[tid + 256u] = IQ3S_GRID[tid + 256u];
            barrier();
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8u;              // cols / 256
            const uint bytes_per_block = 110u;
            uint byte_row_base = row * num_blocks * bytes_per_block;

            // lane IS the CPU decoder's flat (ib32, half, l) group index (0..31): each lane
            // decodes one 8-element group per block, elements [lane*8, lane*8+8).
            uint combinedIdx = lane >> 2u;      // (ib32/2)*2+half, 0..7
            uint l = lane & 3u;                 // 0..3
            uint ib32Idx = combinedIdx >> 1u;   // 0..3 (scales[] index)
            uint halfSel = combinedIdx & 1u;    // 0 or 1 (low/high scale nibble)

            float acc = 0.0;
            for (uint b = 0; b < num_blocks; b++) {
                uint blk = byte_row_base + b * bytes_per_block;
                float d = unpackHalf2x16(load_u16(blk)).x;
                uint scaleNibble = (load_u8(blk + 106u + ib32Idx) >> (4u * halfSel)) & 0xFu;
                float db = d * (1.0 + 2.0 * float(scaleNibble));

                uint qhByte = load_u8(blk + 66u + combinedIdx);
                uint qs = load_u16(blk + 2u + combinedIdx * 8u + 2u * l);
                uint gridIdx1 = (qs & 0xFFu) | ((qhByte << (8u - 2u * l)) & 256u);
                uint gridIdx2 = (qs >> 8u) | ((qhByte << (7u - 2u * l)) & 256u);
                uint signByte = load_u8(blk + 74u + combinedIdx * 4u + l);

                uint vi = (b * 256u + lane * 8u) >> 2u;
                acc += db * (dot(signedGrid(gridS[gridIdx1], signByte), input_vec4[vi])
                           + dot(signedGrid(gridS[gridIdx2], signByte >> 4u), input_vec4[vi + 1u]));
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with raw IQ3_XXS dequantization, so IQ3_XXS weights stay compressed on the GPU (3.06 bpw)
    /// instead of the F16 fallback (16 bpw). Same 8-rows / 32-lanes-per-row / shared-memory tree-reduction topology as
    /// <see cref="MatVecIQ3S"/>.
    ///
    /// IQ3_XXS block (256 elements / 98 bytes), matching <c>Dequantize.DequantIq3Xxs</c>:
    ///   bytes 0:1    d (FP16)
    ///   bytes 2:65   qs[64] (8-bit indices into the 256-entry grid; 8 per 32-element group)
    ///   bytes 66:97  scales_and_signs: one little-endian uint32 per 32-element group — four 7-bit sign-pattern indices
    ///                (into ksigns_iq2xs) in bits 0..27, scale in bits 28..31: db = d * (0.5 + scale) * 0.5
    /// Lane = ib32 * 4 + l: each lane decodes the 8 elements [lane*8, lane*8+8) of a block from grid entries 2l, 2l+1.
    /// Push constants: { uint rows, uint cols }. Bindings: 0=weights, 1=input[cols], 2=output[rows].
    /// </summary>
    internal const string MatVecIQ3XXS = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weight_data[]; };
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        // ggml iq3xxs_grid (IqCodebooks.Iq3XxsGrid) — generated mechanically from the C# source.
        const uint IQ3XXS_GRID[256] = uint[](
        0x04040404U, 0x04040414U, 0x04040424U, 0x04040c0cU, 0x04040c1cU, 0x04040c3eU, 0x04041404U, 0x04041414U,
        0x04041c0cU, 0x04042414U, 0x04043e1cU, 0x04043e2cU, 0x040c040cU, 0x040c041cU, 0x040c0c04U, 0x040c0c14U,
        0x040c140cU, 0x040c142cU, 0x040c1c04U, 0x040c1c14U, 0x040c240cU, 0x040c2c24U, 0x040c3e04U, 0x04140404U,
        0x04140414U, 0x04140424U, 0x04140c0cU, 0x04141404U, 0x04141414U, 0x04141c0cU, 0x04141c1cU, 0x04141c3eU,
        0x04142c0cU, 0x04142c3eU, 0x04143e2cU, 0x041c040cU, 0x041c043eU, 0x041c0c04U, 0x041c0c14U, 0x041c142cU,
        0x041c3e04U, 0x04240c1cU, 0x04241c3eU, 0x04242424U, 0x04242c3eU, 0x04243e1cU, 0x04243e2cU, 0x042c040cU,
        0x042c043eU, 0x042c1c14U, 0x042c2c14U, 0x04341c2cU, 0x04343424U, 0x043e0c04U, 0x043e0c24U, 0x043e0c34U,
        0x043e241cU, 0x043e340cU, 0x0c04040cU, 0x0c04041cU, 0x0c040c04U, 0x0c040c14U, 0x0c04140cU, 0x0c04141cU,
        0x0c041c04U, 0x0c041c14U, 0x0c041c24U, 0x0c04243eU, 0x0c042c04U, 0x0c0c0404U, 0x0c0c0414U, 0x0c0c0c0cU,
        0x0c0c1404U, 0x0c0c1414U, 0x0c14040cU, 0x0c14041cU, 0x0c140c04U, 0x0c140c14U, 0x0c14140cU, 0x0c141c04U,
        0x0c143e14U, 0x0c1c0404U, 0x0c1c0414U, 0x0c1c1404U, 0x0c1c1c0cU, 0x0c1c2434U, 0x0c1c3434U, 0x0c24040cU,
        0x0c24042cU, 0x0c242c04U, 0x0c2c1404U, 0x0c2c1424U, 0x0c2c2434U, 0x0c2c3e0cU, 0x0c34042cU, 0x0c3e1414U,
        0x0c3e2404U, 0x14040404U, 0x14040414U, 0x14040c0cU, 0x14040c1cU, 0x14041404U, 0x14041414U, 0x14041434U,
        0x14041c0cU, 0x14042414U, 0x140c040cU, 0x140c041cU, 0x140c042cU, 0x140c0c04U, 0x140c0c14U, 0x140c140cU,
        0x140c1c04U, 0x140c341cU, 0x140c343eU, 0x140c3e04U, 0x14140404U, 0x14140414U, 0x14140c0cU, 0x14140c3eU,
        0x14141404U, 0x14141414U, 0x14141c3eU, 0x14142404U, 0x14142c2cU, 0x141c040cU, 0x141c0c04U, 0x141c0c24U,
        0x141c3e04U, 0x141c3e24U, 0x14241c2cU, 0x14242c1cU, 0x142c041cU, 0x142c143eU, 0x142c240cU, 0x142c3e24U,
        0x143e040cU, 0x143e041cU, 0x143e0c34U, 0x143e242cU, 0x1c04040cU, 0x1c040c04U, 0x1c040c14U, 0x1c04140cU,
        0x1c04141cU, 0x1c042c04U, 0x1c04342cU, 0x1c043e14U, 0x1c0c0404U, 0x1c0c0414U, 0x1c0c1404U, 0x1c0c1c0cU,
        0x1c0c2424U, 0x1c0c2434U, 0x1c14040cU, 0x1c14041cU, 0x1c140c04U, 0x1c14142cU, 0x1c142c14U, 0x1c143e14U,
        0x1c1c0c0cU, 0x1c1c1c1cU, 0x1c241c04U, 0x1c24243eU, 0x1c243e14U, 0x1c2c0404U, 0x1c2c0434U, 0x1c2c1414U,
        0x1c2c2c2cU, 0x1c340c24U, 0x1c341c34U, 0x1c34341cU, 0x1c3e1c1cU, 0x1c3e3404U, 0x24040424U, 0x24040c3eU,
        0x24041c2cU, 0x24041c3eU, 0x24042c1cU, 0x24042c3eU, 0x240c3e24U, 0x24141404U, 0x24141c3eU, 0x24142404U,
        0x24143404U, 0x24143434U, 0x241c043eU, 0x241c242cU, 0x24240424U, 0x24242c0cU, 0x24243424U, 0x242c142cU,
        0x242c241cU, 0x242c3e04U, 0x243e042cU, 0x243e0c04U, 0x243e0c14U, 0x243e1c04U, 0x2c040c14U, 0x2c04240cU,
        0x2c043e04U, 0x2c0c0404U, 0x2c0c0434U, 0x2c0c1434U, 0x2c0c2c2cU, 0x2c140c24U, 0x2c141c14U, 0x2c143e14U,
        0x2c1c0414U, 0x2c1c2c1cU, 0x2c240c04U, 0x2c24141cU, 0x2c24143eU, 0x2c243e14U, 0x2c2c0414U, 0x2c2c1c0cU,
        0x2c342c04U, 0x2c3e1424U, 0x2c3e2414U, 0x34041424U, 0x34042424U, 0x34042434U, 0x34043424U, 0x340c140cU,
        0x340c340cU, 0x34140c3eU, 0x34143424U, 0x341c1c04U, 0x341c1c34U, 0x34242424U, 0x342c042cU, 0x342c2c14U,
        0x34341c1cU, 0x343e041cU, 0x343e140cU, 0x3e04041cU, 0x3e04042cU, 0x3e04043eU, 0x3e040c04U, 0x3e041c14U,
        0x3e042c14U, 0x3e0c1434U, 0x3e0c2404U, 0x3e140c14U, 0x3e14242cU, 0x3e142c14U, 0x3e1c0404U, 0x3e1c0c2cU,
        0x3e1c1c1cU, 0x3e1c3404U, 0x3e24140cU, 0x3e24240cU, 0x3e2c0404U, 0x3e2c0414U, 0x3e2c1424U, 0x3e341c04U
        );

        // ggml ksigns_iq2xs (IqCodebooks.KSignsIq2Xs) — generated mechanically from the C# source.
        const uint KSIGNS_IQ2XS[128] = uint[](
          0u, 129u, 130u,   3u, 132u,   5u,   6u, 135u, 136u,   9u,  10u, 139u,  12u, 141u, 142u,  15u,
        144u,  17u,  18u, 147u,  20u, 149u, 150u,  23u,  24u, 153u, 154u,  27u, 156u,  29u,  30u, 159u,
        160u,  33u,  34u, 163u,  36u, 165u, 166u,  39u,  40u, 169u, 170u,  43u, 172u,  45u,  46u, 175u,
         48u, 177u, 178u,  51u, 180u,  53u,  54u, 183u, 184u,  57u,  58u, 187u,  60u, 189u, 190u,  63u,
        192u,  65u,  66u, 195u,  68u, 197u, 198u,  71u,  72u, 201u, 202u,  75u, 204u,  77u,  78u, 207u,
         80u, 209u, 210u,  83u, 212u,  85u,  86u, 215u, 216u,  89u,  90u, 219u,  92u, 221u, 222u,  95u,
         96u, 225u, 226u,  99u, 228u, 101u, 102u, 231u, 232u, 105u, 106u, 235u, 108u, 237u, 238u, 111u,
        240u, 113u, 114u, 243u, 116u, 245u, 246u, 119u, 120u, 249u, 250u, 123u, 252u, 125u, 126u, 255u
        );

        shared float sdata[256];
        // Codebooks staged in LDS: a dynamically indexed const array can be lowered to per-thread scratch.
        shared uint gridS[256];
        shared uint ksignsS[128];

        // 98-byte blocks are only 2-byte aligned, so a 4-byte field may straddle two dwords.
        uint load_u32(uint byteOffset) {
            uint w = byteOffset >> 2u, sh = (byteOffset & 3u) * 8u;
            uint a = weight_data[w];
            return sh == 0u ? a : (a >> sh) | (weight_data[w + 1u] << (32u - sh));
        }

        // A 2-byte field at an even offset never straddles a dword.
        uint load_u16(uint byteOffset) {
            return (weight_data[byteOffset >> 2u] >> ((byteOffset & 2u) * 8u)) & 0xFFFFu;
        }

        vec4 signedGrid(uint g, uint signs) {
            return vec4(float(g & 0xFFu), float((g >> 8u) & 0xFFu), float((g >> 16u) & 0xFFu), float(g >> 24u))
                 * vec4((signs & 1u) != 0u ? -1.0 : 1.0, (signs & 2u) != 0u ? -1.0 : 1.0,
                        (signs & 4u) != 0u ? -1.0 : 1.0, (signs & 8u) != 0u ? -1.0 : 1.0);
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            gridS[tid] = IQ3XXS_GRID[tid];
            if (tid < 128u) ksignsS[tid] = KSIGNS_IQ2XS[tid];
            barrier();
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8u;
            const uint bytes_per_block = 98u;
            uint byte_row_base = row * num_blocks * bytes_per_block;
            uint ib32 = lane >> 2u;   // 0..7
            uint l = lane & 3u;       // 0..3

            float acc = 0.0;
            for (uint b = 0; b < num_blocks; b++) {
                uint blk = byte_row_base + b * bytes_per_block;
                float d = unpackHalf2x16(load_u16(blk)).x;
                uint aux32 = load_u32(blk + 66u + ib32 * 4u);
                float db = d * (0.5 + float(aux32 >> 28u)) * 0.5;
                uint signByte = ksignsS[(aux32 >> (7u * l)) & 127u];
                uint qs2 = load_u16(blk + 2u + ib32 * 8u + 2u * l);
                uint vi = (b * 256u + lane * 8u) >> 2u;
                acc += db * (dot(signedGrid(gridS[qs2 & 0xFFu], signByte), input_vec4[vi])
                           + dot(signedGrid(gridS[qs2 >> 8u], signByte >> 4u), input_vec4[vi + 1u]));
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with raw Q3_K dequantization (3.4375 bpw kept on the GPU instead of the F16 fallback),
    /// matching <c>Dequantize.DequantQ3K</c>. Block (256 elements / 110 bytes): hmask[32] (bytes 0..31), qs[64] (32..95),
    /// scales[12] (96..107: 16 six-bit scales, low nibbles in 96..103, high 2 bits in 104..107), d FP16 (108..109).
    /// Element e: n = e/128, j = (e%128)/32, k = e%32; q = ((qs[32 + 32n + k] >> 2j) &amp; 3) − (hmask[k] bit (4n+j) ? 0 : 4);
    /// scale index 8n + 2j + (k ≥ 16), value (scale − 32) * d. Lane owns elements [lane*8, lane*8+8) (never crosses a
    /// 16-element scale group). Same 8-rows / 32-lanes / tree-reduction topology as <see cref="MatVecIQ3S"/>.
    /// Push constants: { uint rows, uint cols }. Bindings: 0=weights, 1=input[cols], 2=output[rows].
    /// </summary>
    internal const string MatVecQ3K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weight_data[]; };
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        uint load_u8(uint byteOffset) {
            uint word = weight_data[byteOffset >> 2u];
            return (word >> ((byteOffset & 3u) * 8u)) & 0xFFu;
        }

        // 110-byte blocks are only 2-byte aligned, so a 4-byte field may straddle two dwords.
        uint load_u32(uint byteOffset) {
            uint w = byteOffset >> 2u, sh = (byteOffset & 3u) * 8u;
            uint a = weight_data[w];
            return sh == 0u ? a : (a >> sh) | (weight_data[w + 1u] << (32u - sh));
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8u;
            const uint bytes_per_block = 110u;
            uint byte_row_base = row * num_blocks * bytes_per_block;

            // Lane owns 8 consecutive elements e0..e0+7 = 8 consecutive qs bytes (2-bit field `shift`)
            // and 8 consecutive hmask bytes (bit `mbit`), all under one 16-element sub-block scale s.
            uint e0 = lane * 8u;
            uint n = e0 >> 7u;
            uint j = (e0 & 127u) >> 5u;
            uint k0 = e0 & 31u;
            uint s = 8u * n + 2u * j + (k0 >= 16u ? 1u : 0u);
            uint shift = 2u * j;
            uint mbit = 1u << (4u * n + j);
            uint qsOff = 32u + 32u * n + k0;
            uint scOff = (s < 8u) ? 96u + s : 96u + s - 8u;
            uint scSh = (s < 8u) ? 0u : 4u;
            uint hiOff = 104u + (s & 3u), hiSh = 2u * (s >> 2u);

            float acc = 0.0;
            for (uint b = 0; b < num_blocks; b++) {
                uint blk = byte_row_base + b * bytes_per_block;
                uint q0 = load_u32(blk + qsOff), q1 = load_u32(blk + qsOff + 4u);
                uint h0 = load_u32(blk + k0), h1 = load_u32(blk + k0 + 4u);
                float d = unpackHalf2x16(load_u32(blk + 108u) & 0xFFFFu).x;
                uint lowNib = (load_u8(blk + scOff) >> scSh) & 0xFu;
                uint hi2 = (load_u8(blk + hiOff) >> hiSh) & 3u;
                float dl = d * float(int(lowNib | (hi2 << 4u)) - 32);
                uint vi = (b * 256u + e0) >> 2u;
                vec4 x0 = input_vec4[vi], x1 = input_vec4[vi + 1u];
                vec4 w0, w1;
                [[unroll]] for (uint t = 0; t < 4u; t++) {
                    uint bs = t * 8u;
                    w0[t] = float(int((q0 >> (bs + shift)) & 3u) - (((h0 >> bs) & mbit) != 0u ? 0 : 4));
                    w1[t] = float(int((q1 >> (bs + shift)) & 3u) - (((h1 >> bs) & mbit) != 0u ? 0 : 4));
                }
                acc += dl * (dot(w0, x0) + dot(w1, x1));
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint st = 16; st > 0; st >>= 1) {
                if (lane < st) sdata[tid] += sdata[tid + st];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with raw IQ2_S dequantization (2.5625 bpw kept on the GPU), matching
    /// <c>Dequantize.DequantIq2S</c>. Block (256 elements / 82 bytes): d FP16, qsLow[32] (2..33), signs[32] (34..65),
    /// qh[8] (66..73), scales[8] (74..81). Lane = ib32*4 + l owns elements [lane*8, lane*8+8): 10-bit grid index
    /// qsLow[lane] | ((qh[ib32] &lt;&lt; (8 − 2l)) &amp; 0x300) into the 1024-entry 8-byte grid (stored here as lo/hi uint
    /// pairs), sign byte signs[lane], scale d * (0.5 + nibble) * 0.25 (low nibble for l &lt; 2, high for l ≥ 2).
    /// Push constants: { uint rows, uint cols }. Bindings: 0=weights, 1=input[cols], 2=output[rows].
    /// </summary>
    internal const string MatVecIQ2S = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weight_data[]; };
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        // ggml iq2s_grid (IqCodebooks.Iq2SGrid), 1024 x 8 bytes as (lo, hi) uint pairs — generated mechanically.
        const uint IQ2S_GRID[2048] = uint[](
                0x08080808U, 0x08080808U,0x0808082bU, 0x08080808U,0x08081919U, 0x08080808U,0x08082b08U, 0x08080808U,
                0x08082b2bU, 0x08080808U,0x08190819U, 0x08080808U,0x08191908U, 0x08080808U,0x0819192bU, 0x08080808U,
                0x08192b19U, 0x08080808U,0x082b0808U, 0x08080808U,0x082b082bU, 0x08080808U,0x082b1919U, 0x08080808U,
                0x082b2b08U, 0x08080808U,0x19080819U, 0x08080808U,0x19081908U, 0x08080808U,0x1908192bU, 0x08080808U,
                0x19082b19U, 0x08080808U,0x19190808U, 0x08080808U,0x1919082bU, 0x08080808U,0x19191919U, 0x08080808U,
                0x19192b08U, 0x08080808U,0x192b0819U, 0x08080808U,0x192b1908U, 0x08080808U,0x192b192bU, 0x08080808U,
                0x192b2b19U, 0x08080808U,0x2b080808U, 0x08080808U,0x2b08082bU, 0x08080808U,0x2b081919U, 0x08080808U,
                0x2b082b08U, 0x08080808U,0x2b190819U, 0x08080808U,0x2b191908U, 0x08080808U,0x2b2b0808U, 0x08080808U,
                0x2b2b1919U, 0x08080808U,0x2b2b2b2bU, 0x08080808U,0x08080819U, 0x08080819U,0x08081908U, 0x08080819U,
                0x0808192bU, 0x08080819U,0x08082b19U, 0x08080819U,0x08190808U, 0x08080819U,0x0819082bU, 0x08080819U,
                0x08191919U, 0x08080819U,0x08192b08U, 0x08080819U,0x082b0819U, 0x08080819U,0x082b1908U, 0x08080819U,
                0x19080808U, 0x08080819U,0x1908082bU, 0x08080819U,0x19081919U, 0x08080819U,0x19082b08U, 0x08080819U,
                0x19190819U, 0x08080819U,0x19191908U, 0x08080819U,0x1919192bU, 0x08080819U,0x19192b19U, 0x08080819U,
                0x192b0808U, 0x08080819U,0x192b1919U, 0x08080819U,0x192b2b08U, 0x08080819U,0x2b080819U, 0x08080819U,
                0x2b081908U, 0x08080819U,0x2b190808U, 0x08080819U,0x2b19082bU, 0x08080819U,0x2b191919U, 0x08080819U,
                0x2b2b0819U, 0x08080819U,0x2b2b1908U, 0x08080819U,0x08080808U, 0x0808082bU,0x0808082bU, 0x0808082bU,
                0x08081919U, 0x0808082bU,0x08082b08U, 0x0808082bU,0x08190819U, 0x0808082bU,0x08191908U, 0x0808082bU,
                0x082b0808U, 0x0808082bU,0x082b2b2bU, 0x0808082bU,0x19080819U, 0x0808082bU,0x19081908U, 0x0808082bU,
                0x1908192bU, 0x0808082bU,0x19082b19U, 0x0808082bU,0x19190808U, 0x0808082bU,0x19191919U, 0x0808082bU,
                0x2b080808U, 0x0808082bU,0x2b081919U, 0x0808082bU,0x2b082b2bU, 0x0808082bU,0x2b191908U, 0x0808082bU,
                0x2b2b082bU, 0x0808082bU,0x08080819U, 0x08081908U,0x08081908U, 0x08081908U,0x0808192bU, 0x08081908U,
                0x08082b19U, 0x08081908U,0x08190808U, 0x08081908U,0x0819082bU, 0x08081908U,0x08191919U, 0x08081908U,
                0x08192b08U, 0x08081908U,0x082b0819U, 0x08081908U,0x082b1908U, 0x08081908U,0x082b192bU, 0x08081908U,
                0x082b2b19U, 0x08081908U,0x19080808U, 0x08081908U,0x1908082bU, 0x08081908U,0x19081919U, 0x08081908U,
                0x19082b08U, 0x08081908U,0x19082b2bU, 0x08081908U,0x19190819U, 0x08081908U,0x19191908U, 0x08081908U,
                0x1919192bU, 0x08081908U,0x19192b19U, 0x08081908U,0x192b0808U, 0x08081908U,0x192b082bU, 0x08081908U,
                0x192b1919U, 0x08081908U,0x2b080819U, 0x08081908U,0x2b081908U, 0x08081908U,0x2b08192bU, 0x08081908U,
                0x2b082b19U, 0x08081908U,0x2b190808U, 0x08081908U,0x2b191919U, 0x08081908U,0x2b192b08U, 0x08081908U,
                0x2b2b0819U, 0x08081908U,0x2b2b1908U, 0x08081908U,0x08080808U, 0x08081919U,0x0808082bU, 0x08081919U,
                0x08081919U, 0x08081919U,0x08082b08U, 0x08081919U,0x08082b2bU, 0x08081919U,0x08190819U, 0x08081919U,
                0x08191908U, 0x08081919U,0x0819192bU, 0x08081919U,0x08192b19U, 0x08081919U,0x082b0808U, 0x08081919U,
                0x082b1919U, 0x08081919U,0x082b2b08U, 0x08081919U,0x19080819U, 0x08081919U,0x19081908U, 0x08081919U,
                0x1908192bU, 0x08081919U,0x19082b19U, 0x08081919U,0x19190808U, 0x08081919U,0x1919082bU, 0x08081919U,
                0x19191919U, 0x08081919U,0x19192b08U, 0x08081919U,0x192b0819U, 0x08081919U,0x192b1908U, 0x08081919U,
                0x2b080808U, 0x08081919U,0x2b08082bU, 0x08081919U,0x2b081919U, 0x08081919U,0x2b082b08U, 0x08081919U,
                0x2b190819U, 0x08081919U,0x2b191908U, 0x08081919U,0x2b2b0808U, 0x08081919U,0x08080819U, 0x0808192bU,
                0x08081908U, 0x0808192bU,0x0808192bU, 0x0808192bU,0x08082b19U, 0x0808192bU,0x08190808U, 0x0808192bU,
                0x08191919U, 0x0808192bU,0x19080808U, 0x0808192bU,0x19081919U, 0x0808192bU,0x19082b08U, 0x0808192bU,
                0x19190819U, 0x0808192bU,0x19191908U, 0x0808192bU,0x192b0808U, 0x0808192bU,0x2b080819U, 0x0808192bU,
                0x2b081908U, 0x0808192bU,0x2b190808U, 0x0808192bU,0x08080808U, 0x08082b08U,0x0808082bU, 0x08082b08U,
                0x08081919U, 0x08082b08U,0x08082b08U, 0x08082b08U,0x08190819U, 0x08082b08U,0x08191908U, 0x08082b08U,
                0x0819192bU, 0x08082b08U,0x08192b19U, 0x08082b08U,0x082b0808U, 0x08082b08U,0x082b1919U, 0x08082b08U,
                0x082b2b2bU, 0x08082b08U,0x19080819U, 0x08082b08U,0x19081908U, 0x08082b08U,0x1908192bU, 0x08082b08U,
                0x19082b19U, 0x08082b08U,0x19190808U, 0x08082b08U,0x1919082bU, 0x08082b08U,0x19191919U, 0x08082b08U,
                0x19192b08U, 0x08082b08U,0x192b0819U, 0x08082b08U,0x192b1908U, 0x08082b08U,0x2b080808U, 0x08082b08U,
                0x2b081919U, 0x08082b08U,0x2b191908U, 0x08082b08U,0x2b2b2b2bU, 0x08082b08U,0x08080819U, 0x08082b19U,
                0x08081908U, 0x08082b19U,0x08190808U, 0x08082b19U,0x0819082bU, 0x08082b19U,0x08191919U, 0x08082b19U,
                0x08192b08U, 0x08082b19U,0x082b0819U, 0x08082b19U,0x19080808U, 0x08082b19U,0x19081919U, 0x08082b19U,
                0x19082b08U, 0x08082b19U,0x19190819U, 0x08082b19U,0x19191908U, 0x08082b19U,0x192b0808U, 0x08082b19U,
                0x2b080819U, 0x08082b19U,0x2b190808U, 0x08082b19U,0x08080808U, 0x08082b2bU,0x08190819U, 0x08082b2bU,
                0x08191908U, 0x08082b2bU,0x082b082bU, 0x08082b2bU,0x082b2b08U, 0x08082b2bU,0x082b2b2bU, 0x08082b2bU,
                0x19190808U, 0x08082b2bU,0x2b192b19U, 0x08082b2bU,0x08080819U, 0x08190808U,0x08081908U, 0x08190808U,
                0x0808192bU, 0x08190808U,0x08082b19U, 0x08190808U,0x08190808U, 0x08190808U,0x0819082bU, 0x08190808U,
                0x08191919U, 0x08190808U,0x08192b08U, 0x08190808U,0x082b0819U, 0x08190808U,0x082b1908U, 0x08190808U,
                0x082b192bU, 0x08190808U,0x19080808U, 0x08190808U,0x1908082bU, 0x08190808U,0x19081919U, 0x08190808U,
                0x19082b08U, 0x08190808U,0x19190819U, 0x08190808U,0x19191908U, 0x08190808U,0x1919192bU, 0x08190808U,
                0x19192b19U, 0x08190808U,0x192b0808U, 0x08190808U,0x192b082bU, 0x08190808U,0x192b1919U, 0x08190808U,
                0x192b2b08U, 0x08190808U,0x2b080819U, 0x08190808U,0x2b081908U, 0x08190808U,0x2b08192bU, 0x08190808U,
                0x2b190808U, 0x08190808U,0x2b191919U, 0x08190808U,0x2b192b08U, 0x08190808U,0x2b2b0819U, 0x08190808U,
                0x2b2b1908U, 0x08190808U,0x08080808U, 0x08190819U,0x0808082bU, 0x08190819U,0x08081919U, 0x08190819U,
                0x08082b08U, 0x08190819U,0x08082b2bU, 0x08190819U,0x08190819U, 0x08190819U,0x08191908U, 0x08190819U,
                0x0819192bU, 0x08190819U,0x08192b19U, 0x08190819U,0x082b0808U, 0x08190819U,0x082b082bU, 0x08190819U,
                0x082b1919U, 0x08190819U,0x082b2b08U, 0x08190819U,0x19080819U, 0x08190819U,0x19081908U, 0x08190819U,
                0x1908192bU, 0x08190819U,0x19082b19U, 0x08190819U,0x19190808U, 0x08190819U,0x1919082bU, 0x08190819U,
                0x19191919U, 0x08190819U,0x19192b08U, 0x08190819U,0x192b0819U, 0x08190819U,0x192b1908U, 0x08190819U,
                0x2b080808U, 0x08190819U,0x2b08082bU, 0x08190819U,0x2b081919U, 0x08190819U,0x2b082b08U, 0x08190819U,
                0x2b190819U, 0x08190819U,0x2b191908U, 0x08190819U,0x08080819U, 0x0819082bU,0x08081908U, 0x0819082bU,
                0x08082b19U, 0x0819082bU,0x08190808U, 0x0819082bU,0x08191919U, 0x0819082bU,0x082b0819U, 0x0819082bU,
                0x082b1908U, 0x0819082bU,0x19080808U, 0x0819082bU,0x19081919U, 0x0819082bU,0x19190819U, 0x0819082bU,
                0x19191908U, 0x0819082bU,0x2b080819U, 0x0819082bU,0x2b081908U, 0x0819082bU,0x2b190808U, 0x0819082bU,
                0x08080808U, 0x08191908U,0x0808082bU, 0x08191908U,0x08081919U, 0x08191908U,0x08082b08U, 0x08191908U,
                0x08190819U, 0x08191908U,0x08191908U, 0x08191908U,0x0819192bU, 0x08191908U,0x08192b19U, 0x08191908U,
                0x082b0808U, 0x08191908U,0x082b1919U, 0x08191908U,0x082b2b08U, 0x08191908U,0x19080819U, 0x08191908U,
                0x19081908U, 0x08191908U,0x1908192bU, 0x08191908U,0x19082b19U, 0x08191908U,0x19190808U, 0x08191908U,
                0x1919082bU, 0x08191908U,0x19191919U, 0x08191908U,0x19192b08U, 0x08191908U,0x192b0819U, 0x08191908U,
                0x192b1908U, 0x08191908U,0x2b080808U, 0x08191908U,0x2b08082bU, 0x08191908U,0x2b081919U, 0x08191908U,
                0x2b082b08U, 0x08191908U,0x2b190819U, 0x08191908U,0x2b191908U, 0x08191908U,0x2b2b0808U, 0x08191908U,
                0x08080819U, 0x08191919U,0x08081908U, 0x08191919U,0x0808192bU, 0x08191919U,0x08082b19U, 0x08191919U,
                0x08190808U, 0x08191919U,0x0819082bU, 0x08191919U,0x08191919U, 0x08191919U,0x08192b08U, 0x08191919U,
                0x082b0819U, 0x08191919U,0x082b1908U, 0x08191919U,0x19080808U, 0x08191919U,0x1908082bU, 0x08191919U,
                0x19081919U, 0x08191919U,0x19082b08U, 0x08191919U,0x19190819U, 0x08191919U,0x19191908U, 0x08191919U,
                0x192b0808U, 0x08191919U,0x2b080819U, 0x08191919U,0x2b081908U, 0x08191919U,0x2b190808U, 0x08191919U,
                0x08080808U, 0x0819192bU,0x08081919U, 0x0819192bU,0x08082b08U, 0x0819192bU,0x08190819U, 0x0819192bU,
                0x08191908U, 0x0819192bU,0x082b0808U, 0x0819192bU,0x19080819U, 0x0819192bU,0x19081908U, 0x0819192bU,
                0x19190808U, 0x0819192bU,0x2b080808U, 0x0819192bU,0x2b2b2b2bU, 0x0819192bU,0x08080819U, 0x08192b08U,
                0x08081908U, 0x08192b08U,0x0808192bU, 0x08192b08U,0x08082b19U, 0x08192b08U,0x08190808U, 0x08192b08U,
                0x08191919U, 0x08192b08U,0x08192b08U, 0x08192b08U,0x082b0819U, 0x08192b08U,0x19080808U, 0x08192b08U,
                0x1908082bU, 0x08192b08U,0x19081919U, 0x08192b08U,0x19082b08U, 0x08192b08U,0x19190819U, 0x08192b08U,
                0x19191908U, 0x08192b08U,0x192b0808U, 0x08192b08U,0x2b080819U, 0x08192b08U,0x2b081908U, 0x08192b08U,
                0x08080808U, 0x08192b19U,0x0808082bU, 0x08192b19U,0x08081919U, 0x08192b19U,0x08082b08U, 0x08192b19U,
                0x08190819U, 0x08192b19U,0x08191908U, 0x08192b19U,0x082b0808U, 0x08192b19U,0x19080819U, 0x08192b19U,
                0x19081908U, 0x08192b19U,0x19190808U, 0x08192b19U,0x192b2b19U, 0x08192b19U,0x2b2b082bU, 0x08192b19U,
                0x08081908U, 0x08192b2bU,0x08190808U, 0x08192b2bU,0x19080808U, 0x08192b2bU,0x1919192bU, 0x08192b2bU,
                0x08080808U, 0x082b0808U,0x0808082bU, 0x082b0808U,0x08081919U, 0x082b0808U,0x08082b08U, 0x082b0808U,
                0x08190819U, 0x082b0808U,0x08191908U, 0x082b0808U,0x0819192bU, 0x082b0808U,0x08192b19U, 0x082b0808U,
                0x082b0808U, 0x082b0808U,0x082b1919U, 0x082b0808U,0x082b2b2bU, 0x082b0808U,0x19080819U, 0x082b0808U,
                0x19081908U, 0x082b0808U,0x19190808U, 0x082b0808U,0x1919082bU, 0x082b0808U,0x19191919U, 0x082b0808U,
                0x192b1908U, 0x082b0808U,0x2b080808U, 0x082b0808U,0x2b082b2bU, 0x082b0808U,0x2b191908U, 0x082b0808U,
                0x2b2b2b2bU, 0x082b0808U,0x08080819U, 0x082b0819U,0x08081908U, 0x082b0819U,0x08190808U, 0x082b0819U,
                0x0819082bU, 0x082b0819U,0x08191919U, 0x082b0819U,0x082b0819U, 0x082b0819U,0x19080808U, 0x082b0819U,
                0x1908082bU, 0x082b0819U,0x19081919U, 0x082b0819U,0x19190819U, 0x082b0819U,0x19191908U, 0x082b0819U,
                0x192b0808U, 0x082b0819U,0x2b080819U, 0x082b0819U,0x2b081908U, 0x082b0819U,0x2b190808U, 0x082b0819U,
                0x08080808U, 0x082b082bU,0x08082b2bU, 0x082b082bU,0x082b082bU, 0x082b082bU,0x082b2b08U, 0x082b082bU,
                0x082b2b2bU, 0x082b082bU,0x19081908U, 0x082b082bU,0x19190808U, 0x082b082bU,0x2b082b08U, 0x082b082bU,
                0x2b082b2bU, 0x082b082bU,0x2b2b2b08U, 0x082b082bU,0x08080819U, 0x082b1908U,0x08081908U, 0x082b1908U,
                0x0808192bU, 0x082b1908U,0x08082b19U, 0x082b1908U,0x08190808U, 0x082b1908U,0x08191919U, 0x082b1908U,
                0x08192b08U, 0x082b1908U,0x082b0819U, 0x082b1908U,0x082b1908U, 0x082b1908U,0x19080808U, 0x082b1908U,
                0x1908082bU, 0x082b1908U,0x19081919U, 0x082b1908U,0x19082b08U, 0x082b1908U,0x19190819U, 0x082b1908U,
                0x19191908U, 0x082b1908U,0x192b0808U, 0x082b1908U,0x2b080819U, 0x082b1908U,0x2b081908U, 0x082b1908U,
                0x2b190808U, 0x082b1908U,0x08080808U, 0x082b1919U,0x08081919U, 0x082b1919U,0x08082b08U, 0x082b1919U,
                0x08190819U, 0x082b1919U,0x08191908U, 0x082b1919U,0x082b0808U, 0x082b1919U,0x19080819U, 0x082b1919U,
                0x19081908U, 0x082b1919U,0x19190808U, 0x082b1919U,0x192b192bU, 0x082b1919U,0x2b080808U, 0x082b1919U,
                0x08080819U, 0x082b192bU,0x08081908U, 0x082b192bU,0x08190808U, 0x082b192bU,0x19080808U, 0x082b192bU,
                0x19192b19U, 0x082b192bU,0x08080808U, 0x082b2b08U,0x08081919U, 0x082b2b08U,0x08190819U, 0x082b2b08U,
                0x08191908U, 0x082b2b08U,0x19080819U, 0x082b2b08U,0x19081908U, 0x082b2b08U,0x19190808U, 0x082b2b08U,
                0x2b082b2bU, 0x082b2b08U,0x2b2b2b2bU, 0x082b2b08U,0x08080819U, 0x082b2b19U,0x08081908U, 0x082b2b19U,
                0x08190808U, 0x082b2b19U,0x2b191919U, 0x082b2b19U,0x08082b2bU, 0x082b2b2bU,0x082b082bU, 0x082b2b2bU,
                0x192b1908U, 0x082b2b2bU,0x2b082b08U, 0x082b2b2bU,0x2b082b2bU, 0x082b2b2bU,0x08080819U, 0x19080808U,
                0x08081908U, 0x19080808U,0x0808192bU, 0x19080808U,0x08082b19U, 0x19080808U,0x08190808U, 0x19080808U,
                0x0819082bU, 0x19080808U,0x08191919U, 0x19080808U,0x08192b08U, 0x19080808U,0x08192b2bU, 0x19080808U,
                0x082b0819U, 0x19080808U,0x082b1908U, 0x19080808U,0x082b192bU, 0x19080808U,0x19080808U, 0x19080808U,
                0x1908082bU, 0x19080808U,0x19081919U, 0x19080808U,0x19082b08U, 0x19080808U,0x19082b2bU, 0x19080808U,
                0x19190819U, 0x19080808U,0x19191908U, 0x19080808U,0x1919192bU, 0x19080808U,0x19192b19U, 0x19080808U,
                0x192b0808U, 0x19080808U,0x192b082bU, 0x19080808U,0x192b1919U, 0x19080808U,0x2b080819U, 0x19080808U,
                0x2b081908U, 0x19080808U,0x2b190808U, 0x19080808U,0x2b191919U, 0x19080808U,0x2b192b08U, 0x19080808U,
                0x2b2b0819U, 0x19080808U,0x2b2b1908U, 0x19080808U,0x08080808U, 0x19080819U,0x0808082bU, 0x19080819U,
                0x08081919U, 0x19080819U,0x08082b08U, 0x19080819U,0x08190819U, 0x19080819U,0x08191908U, 0x19080819U,
                0x0819192bU, 0x19080819U,0x08192b19U, 0x19080819U,0x082b0808U, 0x19080819U,0x082b082bU, 0x19080819U,
                0x082b1919U, 0x19080819U,0x19080819U, 0x19080819U,0x19081908U, 0x19080819U,0x1908192bU, 0x19080819U,
                0x19082b19U, 0x19080819U,0x19190808U, 0x19080819U,0x1919082bU, 0x19080819U,0x19191919U, 0x19080819U,
                0x19192b08U, 0x19080819U,0x192b0819U, 0x19080819U,0x192b1908U, 0x19080819U,0x2b080808U, 0x19080819U,
                0x2b08082bU, 0x19080819U,0x2b081919U, 0x19080819U,0x2b082b08U, 0x19080819U,0x2b190819U, 0x19080819U,
                0x2b191908U, 0x19080819U,0x2b2b0808U, 0x19080819U,0x08080819U, 0x1908082bU,0x08081908U, 0x1908082bU,
                0x08190808U, 0x1908082bU,0x0819082bU, 0x1908082bU,0x08191919U, 0x1908082bU,0x08192b08U, 0x1908082bU,
                0x082b1908U, 0x1908082bU,0x19080808U, 0x1908082bU,0x19081919U, 0x1908082bU,0x19082b08U, 0x1908082bU,
                0x19190819U, 0x1908082bU,0x19191908U, 0x1908082bU,0x192b0808U, 0x1908082bU,0x2b080819U, 0x1908082bU,
                0x2b081908U, 0x1908082bU,0x08080808U, 0x19081908U,0x0808082bU, 0x19081908U,0x08081919U, 0x19081908U,
                0x08082b08U, 0x19081908U,0x08082b2bU, 0x19081908U,0x08190819U, 0x19081908U,0x08191908U, 0x19081908U,
                0x0819192bU, 0x19081908U,0x08192b19U, 0x19081908U,0x082b0808U, 0x19081908U,0x082b082bU, 0x19081908U,
                0x082b1919U, 0x19081908U,0x082b2b08U, 0x19081908U,0x19080819U, 0x19081908U,0x19081908U, 0x19081908U,
                0x1908192bU, 0x19081908U,0x19082b19U, 0x19081908U,0x19190808U, 0x19081908U,0x1919082bU, 0x19081908U,
                0x19191919U, 0x19081908U,0x19192b08U, 0x19081908U,0x192b0819U, 0x19081908U,0x192b1908U, 0x19081908U,
                0x2b080808U, 0x19081908U,0x2b08082bU, 0x19081908U,0x2b081919U, 0x19081908U,0x2b082b08U, 0x19081908U,
                0x2b190819U, 0x19081908U,0x2b191908U, 0x19081908U,0x2b2b0808U, 0x19081908U,0x08080819U, 0x19081919U,
                0x08081908U, 0x19081919U,0x0808192bU, 0x19081919U,0x08082b19U, 0x19081919U,0x08190808U, 0x19081919U,
                0x0819082bU, 0x19081919U,0x08191919U, 0x19081919U,0x08192b08U, 0x19081919U,0x082b0819U, 0x19081919U,
                0x082b1908U, 0x19081919U,0x19080808U, 0x19081919U,0x1908082bU, 0x19081919U,0x19081919U, 0x19081919U,
                0x19082b08U, 0x19081919U,0x19190819U, 0x19081919U,0x19191908U, 0x19081919U,0x192b0808U, 0x19081919U,
                0x192b2b2bU, 0x19081919U,0x2b080819U, 0x19081919U,0x2b081908U, 0x19081919U,0x2b190808U, 0x19081919U,
                0x08080808U, 0x1908192bU,0x0808082bU, 0x1908192bU,0x08081919U, 0x1908192bU,0x08082b08U, 0x1908192bU,
                0x08190819U, 0x1908192bU,0x08191908U, 0x1908192bU,0x082b0808U, 0x1908192bU,0x19080819U, 0x1908192bU,
                0x19081908U, 0x1908192bU,0x19190808U, 0x1908192bU,0x2b080808U, 0x1908192bU,0x2b2b1919U, 0x1908192bU,
                0x08080819U, 0x19082b08U,0x08081908U, 0x19082b08U,0x08082b19U, 0x19082b08U,0x08190808U, 0x19082b08U,
                0x0819082bU, 0x19082b08U,0x08191919U, 0x19082b08U,0x08192b08U, 0x19082b08U,0x082b0819U, 0x19082b08U,
                0x082b1908U, 0x19082b08U,0x19080808U, 0x19082b08U,0x1908082bU, 0x19082b08U,0x19081919U, 0x19082b08U,
                0x19082b08U, 0x19082b08U,0x19190819U, 0x19082b08U,0x19191908U, 0x19082b08U,0x192b0808U, 0x19082b08U,
                0x2b081908U, 0x19082b08U,0x2b190808U, 0x19082b08U,0x08080808U, 0x19082b19U,0x0808082bU, 0x19082b19U,
                0x08081919U, 0x19082b19U,0x08082b08U, 0x19082b19U,0x08190819U, 0x19082b19U,0x08191908U, 0x19082b19U,
                0x082b0808U, 0x19082b19U,0x19080819U, 0x19082b19U,0x19081908U, 0x19082b19U,0x19190808U, 0x19082b19U,
                0x2b080808U, 0x19082b19U,0x2b19192bU, 0x19082b19U,0x08080819U, 0x19082b2bU,0x08081908U, 0x19082b2bU,
                0x08190808U, 0x19082b2bU,0x19080808U, 0x19082b2bU,0x08080808U, 0x19190808U,0x0808082bU, 0x19190808U,
                0x08081919U, 0x19190808U,0x08082b08U, 0x19190808U,0x08190819U, 0x19190808U,0x08191908U, 0x19190808U,
                0x0819192bU, 0x19190808U,0x08192b19U, 0x19190808U,0x082b0808U, 0x19190808U,0x082b082bU, 0x19190808U,
                0x082b1919U, 0x19190808U,0x082b2b08U, 0x19190808U,0x19080819U, 0x19190808U,0x19081908U, 0x19190808U,
                0x1908192bU, 0x19190808U,0x19082b19U, 0x19190808U,0x19190808U, 0x19190808U,0x1919082bU, 0x19190808U,
                0x19191919U, 0x19190808U,0x19192b08U, 0x19190808U,0x192b0819U, 0x19190808U,0x192b1908U, 0x19190808U,
                0x2b080808U, 0x19190808U,0x2b08082bU, 0x19190808U,0x2b081919U, 0x19190808U,0x2b082b08U, 0x19190808U,
                0x2b190819U, 0x19190808U,0x2b191908U, 0x19190808U,0x08080819U, 0x19190819U,0x08081908U, 0x19190819U,
                0x0808192bU, 0x19190819U,0x08082b19U, 0x19190819U,0x08190808U, 0x19190819U,0x0819082bU, 0x19190819U,
                0x08191919U, 0x19190819U,0x08192b08U, 0x19190819U,0x082b0819U, 0x19190819U,0x082b1908U, 0x19190819U,
                0x19080808U, 0x19190819U,0x1908082bU, 0x19190819U,0x19081919U, 0x19190819U,0x19082b08U, 0x19190819U,
                0x19190819U, 0x19190819U,0x19191908U, 0x19190819U,0x192b0808U, 0x19190819U,0x2b080819U, 0x19190819U,
                0x2b081908U, 0x19190819U,0x2b190808U, 0x19190819U,0x08080808U, 0x1919082bU,0x08081919U, 0x1919082bU,
                0x08082b08U, 0x1919082bU,0x08190819U, 0x1919082bU,0x08191908U, 0x1919082bU,0x082b0808U, 0x1919082bU,
                0x19080819U, 0x1919082bU,0x19081908U, 0x1919082bU,0x19190808U, 0x1919082bU,0x192b2b19U, 0x1919082bU,
                0x2b080808U, 0x1919082bU,0x08080819U, 0x19191908U,0x08081908U, 0x19191908U,0x0808192bU, 0x19191908U,
                0x08082b19U, 0x19191908U,0x08190808U, 0x19191908U,0x0819082bU, 0x19191908U,0x08191919U, 0x19191908U,
                0x08192b08U, 0x19191908U,0x082b0819U, 0x19191908U,0x082b1908U, 0x19191908U,0x19080808U, 0x19191908U,
                0x1908082bU, 0x19191908U,0x19081919U, 0x19191908U,0x19082b08U, 0x19191908U,0x19190819U, 0x19191908U,
                0x19191908U, 0x19191908U,0x192b0808U, 0x19191908U,0x2b080819U, 0x19191908U,0x2b081908U, 0x19191908U,
                0x2b190808U, 0x19191908U,0x08080808U, 0x19191919U,0x0808082bU, 0x19191919U,0x08081919U, 0x19191919U,
                0x08082b08U, 0x19191919U,0x08190819U, 0x19191919U,0x08191908U, 0x19191919U,0x082b0808U, 0x19191919U,
                0x19080819U, 0x19191919U,0x19081908U, 0x19191919U,0x19190808U, 0x19191919U,0x2b080808U, 0x19191919U,
                0x08080819U, 0x1919192bU,0x08081908U, 0x1919192bU,0x08190808U, 0x1919192bU,0x082b192bU, 0x1919192bU,
                0x19080808U, 0x1919192bU,0x08080808U, 0x19192b08U,0x0808082bU, 0x19192b08U,0x08081919U, 0x19192b08U,
                0x08082b08U, 0x19192b08U,0x08190819U, 0x19192b08U,0x08191908U, 0x19192b08U,0x082b0808U, 0x19192b08U,
                0x19080819U, 0x19192b08U,0x19081908U, 0x19192b08U,0x19190808U, 0x19192b08U,0x19192b2bU, 0x19192b08U,
                0x2b080808U, 0x19192b08U,0x08080819U, 0x19192b19U,0x08081908U, 0x19192b19U,0x08190808U, 0x19192b19U,
                0x19080808U, 0x19192b19U,0x08080808U, 0x19192b2bU,0x08192b19U, 0x19192b2bU,0x2b081919U, 0x19192b2bU,
                0x2b2b2b08U, 0x19192b2bU,0x08080819U, 0x192b0808U,0x08081908U, 0x192b0808U,0x0808192bU, 0x192b0808U,
                0x08190808U, 0x192b0808U,0x0819082bU, 0x192b0808U,0x08191919U, 0x192b0808U,0x08192b08U, 0x192b0808U,
                0x082b0819U, 0x192b0808U,0x082b1908U, 0x192b0808U,0x19080808U, 0x192b0808U,0x19081919U, 0x192b0808U,
                0x19082b08U, 0x192b0808U,0x19190819U, 0x192b0808U,0x19191908U, 0x192b0808U,0x192b0808U, 0x192b0808U,
                0x2b081908U, 0x192b0808U,0x2b190808U, 0x192b0808U,0x08080808U, 0x192b0819U,0x0808082bU, 0x192b0819U,
                0x08081919U, 0x192b0819U,0x08082b08U, 0x192b0819U,0x08190819U, 0x192b0819U,0x08191908U, 0x192b0819U,
                0x082b0808U, 0x192b0819U,0x19080819U, 0x192b0819U,0x19081908U, 0x192b0819U,0x19190808U, 0x192b0819U,
                0x2b080808U, 0x192b0819U,0x2b192b19U, 0x192b0819U,0x08081908U, 0x192b082bU,0x08190808U, 0x192b082bU,
                0x19080808U, 0x192b082bU,0x1919192bU, 0x192b082bU,0x2b2b0819U, 0x192b082bU,0x08080808U, 0x192b1908U,
                0x08081919U, 0x192b1908U,0x08082b08U, 0x192b1908U,0x08190819U, 0x192b1908U,0x08191908U, 0x192b1908U,
                0x082b0808U, 0x192b1908U,0x19080819U, 0x192b1908U,0x19081908U, 0x192b1908U,0x19190808U, 0x192b1908U,
                0x2b080808U, 0x192b1908U,0x08080819U, 0x192b1919U,0x08081908U, 0x192b1919U,0x08190808U, 0x192b1919U,
                0x19080808U, 0x192b1919U,0x19082b2bU, 0x192b1919U,0x192b2b08U, 0x192b1919U,0x2b19082bU, 0x192b1919U,
                0x08080808U, 0x192b192bU,0x2b191908U, 0x192b192bU,0x08080819U, 0x192b2b08U,0x08081908U, 0x192b2b08U,
                0x08190808U, 0x192b2b08U,0x192b1919U, 0x192b2b08U,0x2b192b08U, 0x192b2b08U,0x08080808U, 0x192b2b19U,
                0x082b2b2bU, 0x192b2b19U,0x1908082bU, 0x192b2b2bU,0x2b2b0819U, 0x192b2b2bU,0x08080808U, 0x2b080808U,
                0x0808082bU, 0x2b080808U,0x08081919U, 0x2b080808U,0x08082b08U, 0x2b080808U,0x08190819U, 0x2b080808U,
                0x08191908U, 0x2b080808U,0x08192b19U, 0x2b080808U,0x082b0808U, 0x2b080808U,0x082b1919U, 0x2b080808U,
                0x19080819U, 0x2b080808U,0x19081908U, 0x2b080808U,0x19190808U, 0x2b080808U,0x1919082bU, 0x2b080808U,
                0x19191919U, 0x2b080808U,0x19192b08U, 0x2b080808U,0x192b0819U, 0x2b080808U,0x2b080808U, 0x2b080808U,
                0x2b081919U, 0x2b080808U,0x2b190819U, 0x2b080808U,0x2b191908U, 0x2b080808U,0x08080819U, 0x2b080819U,
                0x08081908U, 0x2b080819U,0x08082b19U, 0x2b080819U,0x08190808U, 0x2b080819U,0x0819082bU, 0x2b080819U,
                0x08191919U, 0x2b080819U,0x08192b08U, 0x2b080819U,0x082b0819U, 0x2b080819U,0x082b1908U, 0x2b080819U,
                0x19080808U, 0x2b080819U,0x1908082bU, 0x2b080819U,0x19081919U, 0x2b080819U,0x19082b08U, 0x2b080819U,
                0x19190819U, 0x2b080819U,0x19191908U, 0x2b080819U,0x2b080819U, 0x2b080819U,0x2b081908U, 0x2b080819U,
                0x2b190808U, 0x2b080819U,0x2b2b2b19U, 0x2b080819U,0x08080808U, 0x2b08082bU,0x08081919U, 0x2b08082bU,
                0x08082b2bU, 0x2b08082bU,0x08190819U, 0x2b08082bU,0x08191908U, 0x2b08082bU,0x19080819U, 0x2b08082bU,
                0x19081908U, 0x2b08082bU,0x19190808U, 0x2b08082bU,0x08080819U, 0x2b081908U,0x08081908U, 0x2b081908U,
                0x0808192bU, 0x2b081908U,0x08082b19U, 0x2b081908U,0x08190808U, 0x2b081908U,0x0819082bU, 0x2b081908U,
                0x08191919U, 0x2b081908U,0x08192b08U, 0x2b081908U,0x082b0819U, 0x2b081908U,0x19080808U, 0x2b081908U,
                0x1908082bU, 0x2b081908U,0x19081919U, 0x2b081908U,0x19082b08U, 0x2b081908U,0x19190819U, 0x2b081908U,
                0x19191908U, 0x2b081908U,0x192b0808U, 0x2b081908U,0x2b080819U, 0x2b081908U,0x2b081908U, 0x2b081908U,
                0x2b190808U, 0x2b081908U,0x08080808U, 0x2b081919U,0x0808082bU, 0x2b081919U,0x08081919U, 0x2b081919U,
                0x08082b08U, 0x2b081919U,0x08190819U, 0x2b081919U,0x08191908U, 0x2b081919U,0x082b0808U, 0x2b081919U,
                0x19080819U, 0x2b081919U,0x19081908U, 0x2b081919U,0x19190808U, 0x2b081919U,0x2b080808U, 0x2b081919U,
                0x2b082b2bU, 0x2b081919U,0x08080819U, 0x2b08192bU,0x08081908U, 0x2b08192bU,0x08190808U, 0x2b08192bU,
                0x082b2b19U, 0x2b08192bU,0x19080808U, 0x2b08192bU,0x08080808U, 0x2b082b08U,0x08081919U, 0x2b082b08U,
                0x08190819U, 0x2b082b08U,0x08191908U, 0x2b082b08U,0x19080819U, 0x2b082b08U,0x19081908U, 0x2b082b08U,
                0x19190808U, 0x2b082b08U,0x2b2b082bU, 0x2b082b08U,0x08080819U, 0x2b082b19U,0x08081908U, 0x2b082b19U,
                0x19080808U, 0x2b082b19U,0x192b1919U, 0x2b082b19U,0x082b082bU, 0x2b082b2bU,0x19192b08U, 0x2b082b2bU,
                0x19192b2bU, 0x2b082b2bU,0x2b08082bU, 0x2b082b2bU,0x2b2b082bU, 0x2b082b2bU,0x08080819U, 0x2b190808U,
                0x08081908U, 0x2b190808U,0x08082b19U, 0x2b190808U,0x08190808U, 0x2b190808U,0x0819082bU, 0x2b190808U,
                0x08191919U, 0x2b190808U,0x08192b08U, 0x2b190808U,0x082b1908U, 0x2b190808U,0x19080808U, 0x2b190808U,
                0x1908082bU, 0x2b190808U,0x19081919U, 0x2b190808U,0x19082b08U, 0x2b190808U,0x19190819U, 0x2b190808U,
                0x19191908U, 0x2b190808U,0x192b0808U, 0x2b190808U,0x2b080819U, 0x2b190808U,0x2b081908U, 0x2b190808U,
                0x2b190808U, 0x2b190808U,0x08080808U, 0x2b190819U,0x08081919U, 0x2b190819U,0x08190819U, 0x2b190819U,
                0x08191908U, 0x2b190819U,0x19080819U, 0x2b190819U,0x19081908U, 0x2b190819U,0x19190808U, 0x2b190819U,
                0x19192b2bU, 0x2b190819U,0x08080819U, 0x2b19082bU,0x08081908U, 0x2b19082bU,0x08190808U, 0x2b19082bU,
                0x19080808U, 0x2b19082bU,0x2b2b192bU, 0x2b19082bU,0x08080808U, 0x2b191908U,0x0808082bU, 0x2b191908U,
                0x08081919U, 0x2b191908U,0x08082b08U, 0x2b191908U,0x08190819U, 0x2b191908U,0x08191908U, 0x2b191908U,
                0x082b0808U, 0x2b191908U,0x19080819U, 0x2b191908U,0x19081908U, 0x2b191908U,0x19190808U, 0x2b191908U,
                0x2b080808U, 0x2b191908U,0x2b19192bU, 0x2b191908U,0x08080819U, 0x2b191919U,0x08081908U, 0x2b191919U,
                0x08190808U, 0x2b191919U,0x19080808U, 0x2b191919U,0x2b192b08U, 0x2b191919U,0x2b2b0819U, 0x2b191919U,
                0x08080808U, 0x2b19192bU,0x1908192bU, 0x2b19192bU,0x192b1908U, 0x2b19192bU,0x08080819U, 0x2b192b08U,
                0x08081908U, 0x2b192b08U,0x08190808U, 0x2b192b08U,0x082b192bU, 0x2b192b08U,0x19080808U, 0x2b192b08U,
                0x2b2b2b19U, 0x2b192b08U,0x08080808U, 0x2b192b19U,0x19082b19U, 0x2b192b19U,0x1919082bU, 0x2b192b19U,
                0x2b190808U, 0x2b192b2bU,0x08080808U, 0x2b2b0808U,0x08081919U, 0x2b2b0808U,0x08082b2bU, 0x2b2b0808U,
                0x08191908U, 0x2b2b0808U,0x082b082bU, 0x2b2b0808U,0x082b2b2bU, 0x2b2b0808U,0x19080819U, 0x2b2b0808U,
                0x19081908U, 0x2b2b0808U,0x19190808U, 0x2b2b0808U,0x2b2b082bU, 0x2b2b0808U,0x2b2b2b2bU, 0x2b2b0808U,
                0x19080808U, 0x2b2b0819U,0x192b1919U, 0x2b2b0819U,0x0808082bU, 0x2b2b082bU,0x08082b2bU, 0x2b2b082bU,
                0x082b082bU, 0x2b2b082bU,0x082b2b08U, 0x2b2b082bU,0x082b2b2bU, 0x2b2b082bU,0x2b08082bU, 0x2b2b082bU,
                0x2b082b08U, 0x2b2b082bU,0x2b082b2bU, 0x2b2b082bU,0x2b2b2b08U, 0x2b2b082bU,0x08080819U, 0x2b2b1908U,
                0x08081908U, 0x2b2b1908U,0x08190808U, 0x2b2b1908U,0x19080808U, 0x2b2b1908U,0x2b082b19U, 0x2b2b1908U,
                0x2b2b1908U, 0x2b2b1908U,0x08080808U, 0x2b2b1919U,0x08192b19U, 0x2b2b1919U,0x19190819U, 0x2b2b192bU,
                0x08082b2bU, 0x2b2b2b08U,0x082b2b08U, 0x2b2b2b08U,0x2b2b082bU, 0x2b2b2b08U,0x19191908U, 0x2b2b2b19U,
                0x2b08192bU, 0x2b2b2b19U,0x08082b08U, 0x2b2b2b2bU,0x08082b2bU, 0x2b2b2b2bU,0x082b0808U, 0x2b2b2b2bU,
                0x082b082bU, 0x2b2b2b2bU,0x082b2b08U, 0x2b2b2b2bU,0x2b082b08U, 0x2b2b2b2bU,0x2b2b2b2bU, 0x2b2b2b2bU
        );

        shared float sdata[256];
        // Grid staged in LDS: a dynamically indexed const array can be lowered to per-thread scratch.
        shared uint gridS[2048];

        uint load_u8(uint byteOffset) {
            uint word = weight_data[byteOffset >> 2u];
            return (word >> ((byteOffset & 3u) * 8u)) & 0xFFu;
        }

        vec4 signedGrid(uint g, uint signs) {
            return vec4(float(g & 0xFFu), float((g >> 8u) & 0xFFu), float((g >> 16u) & 0xFFu), float(g >> 24u))
                 * vec4((signs & 1u) != 0u ? -1.0 : 1.0, (signs & 2u) != 0u ? -1.0 : 1.0,
                        (signs & 4u) != 0u ? -1.0 : 1.0, (signs & 8u) != 0u ? -1.0 : 1.0);
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            [[unroll]] for (uint i = 0; i < 8u; i++) gridS[tid + 256u * i] = IQ2S_GRID[tid + 256u * i];
            barrier();
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8u;
            const uint bytes_per_block = 82u;
            uint byte_row_base = row * num_blocks * bytes_per_block;
            uint ib32 = lane >> 2u;
            uint l = lane & 3u;

            float acc = 0.0;
            for (uint b = 0; b < num_blocks; b++) {
                uint blk = byte_row_base + b * bytes_per_block;
                float d = unpackHalf2x16(weight_data[blk >> 2u] >> ((blk & 2u) * 8u)).x;
                uint scaleByte = load_u8(blk + 74u + ib32);
                float dl = d * (0.5 + float((scaleByte >> (l < 2u ? 0u : 4u)) & 0xFu)) * 0.25;
                uint idx = load_u8(blk + 2u + lane) | ((load_u8(blk + 66u + ib32) << (8u - 2u * l)) & 0x300u);
                uint signByte = load_u8(blk + 34u + lane);
                uint vi = (b * 256u + lane * 8u) >> 2u;
                acc += dl * (dot(signedGrid(gridS[2u * idx], signByte), input_vec4[vi])
                           + dot(signedGrid(gridS[2u * idx + 1u], signByte >> 4u), input_vec4[vi + 1u]));
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint st = 16; st > 0; st >>= 1) {
                if (lane < st) sdata[tid] += sdata[tid + st];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Batched (weight-stationary) matrix-vector multiply with Q4_K dequantization —
    /// the core weight-amortization for Vulkan speculative decoding (issue #308).
    ///
    /// Computes <c>nTok</c> independent matvecs against the SAME Q4_K weight matrix. The
    /// expensive part (reading + unpacking each weight nibble from VRAM) is done ONCE per
    /// output element and then multiplied into <c>nTok</c> accumulators (one per input
    /// vector), so the weight is read from VRAM once for all K tokens instead of K times.
    /// Only the per-token input reads are repeated.
    ///
    /// Bindings: 0=quantized weights (uint8), 1=inputs (float, row-major [nTok][cols]),
    /// 2=outputs (float, row-major [nTok][rows]). Push constants: { uint rows, uint cols, uint nTok }.
    ///
    /// BIT-EXACT vs nTok separate single-row <see cref="MatVecQ4K"/> calls: the element
    /// iteration order, the per-element dequant, and the shared-memory reduction are IDENTICAL
    /// to the single-row shader — only the k (token) dimension is added on top. The same
    /// floating-point accumulation order is therefore preserved per (row, token).
    ///
    /// local_size_x = 256 (8 rows × 32 lanes) using workgroup shared-memory tree reduction,
    /// robust across all subgroup sizes (Wave16, Wave32, Wave64, Wave128).
    ///
    /// nTok is capped at 8 (the acc[] register array size; matches the spec-decode draft cap).
    /// </summary>
    internal const string MatVecBatchedQ4K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 rows per workgroup, 32 threads per row = 256 threads.
        // Register-based scale precomputation. Shared memory reduction.
        #define N_ROWS 8
        #define THREADS_PER_ROW 32
        #define MAX_NTOK 16

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        // Input aliased as vec4 (see MatVecQ4K): with the coalesced weight read each lane's 4
        // elements are 4 consecutive floats = one 16-byte load. cols is a multiple of 256, so
        // k*cols is 4-aligned and every index below divides evenly.
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint nTok;
        };

        shared float sdata[256];

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;
            uint word_row_base = row * num_blocks * 36;

            float acc[MAX_NTOK];
            [[unroll]] for (uint k = 0; k < MAX_NTOK; k++) acc[k] = 0.0;

            for (uint block = 0; block < num_blocks; block++) {
                uint word_base = word_row_base + block * 36;

                vec2 dm = unpackHalf2x16(weights_data[word_base]);
                float d = dm.x;
                float dmin = dm.y;

                // Preload scale/min into registers (3 global reads instead of ~32)
                uint sm0 = weights_data[word_base + 1];
                uint sm1 = weights_data[word_base + 2];
                uint sm2 = weights_data[word_base + 3];

                // Unpack ONLY this lane's two sub-block scales — same reasoning as MatVecQ4K:
                // dsc/dmn were indexed by the runtime value c = lane >> 3, and a dynamically
                // indexed local array is not register-addressable, so AMD backs it with scratch
                // memory (16 floats written per block to read 4 back). Measured on the single-row
                // kernel: 20.5 -> 30.5 GB/s at the FFN shape.
                uint c = lane >> 3;                 // Q4_K sub-chunk 0..3
                uint siLo = c * 2u, siHi = c * 2u + 1u;
                float sLo, mLo, sHi, mHi;
                if (siLo < 4u) {
                    uint shL = siLo * 8u, shH = siHi * 8u;
                    sLo = d    * float((sm0 >> shL) & 63u);
                    mLo = dmin * float((sm1 >> shL) & 63u);
                    sHi = d    * float((sm0 >> shH) & 63u);
                    mHi = dmin * float((sm1 >> shH) & 63u);
                } else {
                    uint tL = (siLo - 4u) * 8u, tH = (siHi - 4u) * 8u;
                    sLo = d    * float(((sm2 >> tL)        & 0xFu) | (((sm0 >> (6u + tL)) & 3u) << 4));
                    mLo = dmin * float(((sm2 >> (4u + tL)) & 0xFu) | (((sm1 >> (6u + tL)) & 3u) << 4));
                    sHi = d    * float(((sm2 >> tH)        & 0xFu) | (((sm0 >> (6u + tH)) & 3u) << 4));
                    mHi = dmin * float(((sm2 >> (4u + tH)) & 0xFu) | (((sm1 >> (6u + tH)) & 3u) << 4));
                }

                // Coalesced weight read (lane L owns dword L) PLUS vec4 input loads. Both halves
                // are required; two earlier shapes of this loop were each a ~2x end-to-end LOSS
                // (prefill 21.9 -> 10.9 t/s both times) and are worth not re-deriving:
                //   1. Coalesced weights with SCALAR input loads. Giving lane L dword L forces its
                //      elements to c*64 + j*4 + b, so scalar loads stride 4 floats across lanes;
                //      this kernel re-reads the input nTok times, so uncoalescing it dominates.
                //   2. vec4 input, but indexed INSIDE the byte loop (input_vec4[vi][b]). That
                //      reloads each vec4 four times, which costs more than the coalescing saves.
                // The version below fixes both: unpack the dword's 8 weights once, then hoist the
                // two vec4 loads OUT of the byte loop so each token costs exactly two 16-byte
                // accesses. Net +64% prefill (21.9 -> 36.0 t/s). See perf-loop iteration 28.
                uint j = lane & 7;                  // dword within that chunk
                uint qw = weights_data[word_base + 4 + lane];
                uint viBase = block * 64 + c * 16 + j;   // vec4 index within one token's row

                // Unpack this dword's 8 weights ONCE (shared across all nTok inputs), then loop
                // tokens with the input hoisted OUT of the byte loop: each token costs exactly two
                // 16-byte vec4 loads, not eight scalar loads and not four redundant vec4 reloads.
                float wLo[4], wHi[4];
                [[unroll]] for (uint b = 0; b < 4; b++) {
                    uint qbyte = (qw >> (b * 8)) & 0xFF;
                    wLo[b] = sLo * float(qbyte & 0xFu) - mLo;
                    wHi[b] = sHi * float(qbyte >> 4)   - mHi;
                }
                // Iterate to the COMPILE-TIME bound and predicate, rather than to the runtime
                // nTok. acc[] is a per-lane register array; indexing it with a runtime k makes it
                // dynamically addressed, which is not register-addressable, so the backend spills
                // the whole accumulator set to scratch memory — in the innermost loop of the
                // kernel. Unrolling on MAX_NTOK makes every acc[] index a constant. nTok is a push
                // constant, hence uniform across the workgroup, so the predicate is uniform too.
                [[unroll]] for (uint k = 0; k < MAX_NTOK; k++) {
                    if (k >= nTok) continue;
                    uint vi = k * (cols >> 2) + viBase;
                    vec4 vLo = input_vec4[vi];
                    vec4 vHi = input_vec4[vi + 8];
                    [[unroll]] for (uint b = 0; b < 4; b++)
                        acc[k] += wLo[b] * vLo[b] + wHi[b] * vHi[b];
                }
            }

            // Same reason as the accumulation loop: a constant k keeps acc[] in registers. The
            // reduction runs for all MAX_NTOK slots so every barrier() stays in unconditional,
            // fully uniform control flow; only the store is predicated. Prefill runs at the full
            // nTok = MAX_NTOK in the common case, so the extra reductions cost nothing there, and
            // a reduction is cheap next to the block loop that feeds it.
            [[unroll]] for (uint k = 0; k < MAX_NTOK; k++) {
                sdata[tid] = acc[k];
                barrier();
                [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                    if (lane < s) sdata[tid] += sdata[tid + s];
                    barrier();
                }
                if (lane == 0 && k < nTok)
                    output_data[k * rows + row] = sdata[tid];
                barrier();
            }
        }
        """;

    /// <summary>
    /// Quantize FP32 activations → Q8_1 (per 32-element sub-block), int8 path for the DP4A
    /// batched Q4_K matvec (issue #308 P0/P1). Mirrors CUDA's <c>llm_quantize_q8_1</c> exactly:
    /// per 32-element sub-block compute <c>amax = max|x|</c> over the 32 lanes, <c>d = amax/127</c>,
    /// <c>q = clamp(round(x/d), -127, 127)</c> (int8), and <c>qsum = Σq</c>. Each 32-element
    /// sub-block emits ONE 36-byte Q8_1 block:
    ///   bytes [0:2]  = fp16 d
    ///   bytes [2:4]  = fp16 (d · qsum)   (the min-bias scale `s` — only the Q4_K MMQ reads it)
    ///   bytes [4:36] = 32 × int8 quants
    /// Input is row-major <c>[nTok][cols]</c> FP32; output is row-major
    /// <c>[nTok][cols/32 × 36 bytes]</c> (one block per 32 input elements). 36 % 4 == 0, so each
    /// 36-byte block is exactly 9 word-aligned, mutually disjoint uints — the header is word 0
    /// ({d, s}) and the 32 int8 quants fill words 1..8. The output binds as a <c>uint[]</c> SSBO
    /// and every word is written PLAINLY (no atomics, no pre-zero dependency): lanes 0..7 each
    /// assemble one quant word from 4 lanes' int8s via shared memory, and lane 0 writes
    /// the header. Each output word is written by exactly one lane.
    ///
    /// local_size_x = 256 → 8 sub-blocks per workgroup, 32 lanes each, using workgroup shared memory
    /// for max/sum reductions and packing, robust across all subgroup sizes (Wave16, Wave32, Wave64).
    ///
    /// Bindings: 0 = input (float, [nTok][cols]), 1 = output (uint, Q8_1 packed bytes).
    /// Push constants: { uint rows, uint cols, uint nTok } — `rows` is unused (kept for the shared
    /// MatVecBatchedParams push-constant struct); the dispatch covers nTok·(cols/32) sub-blocks.
    /// </summary>
    internal const string QuantizeQ8_1 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 sub-blocks per workgroup, 32 lanes per sub-block = 256 threads.
        #define SUBBLOCKS_PER_WG 8

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Input  { float input_data[]; };
        layout(binding = 1) writeonly buffer Output { uint  out_data[];   };

        layout(push_constant) uniform Params {
            uint rows;   // unused (shared param struct)
            uint cols;
            uint nTok;
        };

        shared float sdata_f[256];
        shared int   sdata_i[256];
        shared uint  sdata_u[256];

        void main() {
            uint tid  = gl_LocalInvocationID.x;
            uint lane = tid & 31u;

            uint sub_blocks_per_tok = cols >> 5;            // cols / 32
            uint total_sub_blocks   = nTok * sub_blocks_per_tok;
            uint sb = gl_WorkGroupID.x * SUBBLOCKS_PER_WG + (tid >> 5);
            if (sb >= total_sub_blocks) return;

            uint tok    = sb / sub_blocks_per_tok;
            uint sb_tok = sb - tok * sub_blocks_per_tok;    // sub-block index within the token

            float val = input_data[tok * cols + sb_tok * 32u + lane];

            // amax / d / q / qsum over the 32-lane sub-block via shared memory reduction
            sdata_f[tid] = abs(val);
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata_f[tid] = max(sdata_f[tid], sdata_f[tid + s]);
                barrier();
            }
            float a    = sdata_f[tid & ~31u];
            float d    = a / 127.0;
            float invd = (d == 0.0) ? 0.0 : (1.0 / d);
            int   q    = clamp(int(round(val * invd)), -127, 127);

            sdata_i[tid] = q;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata_i[tid] += sdata_i[tid + s];
                barrier();
            }
            int   qsum = sdata_i[tid & ~31u];

            // 36-byte Q8_1 block = 9 aligned, disjoint words: word 0 = {fp16 d, fp16 d·qsum},
            // words 1..8 = 32 int8 quants. Each output word written by exactly one lane.
            uint word_base = sb * 9u;
            uint qb = uint(q) & 0xFFu;                       // this lane's int8 quant (low byte)

            sdata_u[tid] = qb;
            barrier();

            uint sb_base = tid & ~31u;
            uint src = (lane * 4u) & 31u;                    // in-range for all lanes; only lane<8 stores
            uint b0 = sdata_u[sb_base + src + 0u];
            uint b1 = sdata_u[sb_base + src + 1u];
            uint b2 = sdata_u[sb_base + src + 2u];
            uint b3 = sdata_u[sb_base + src + 3u];
            if (lane < 8u)
                out_data[word_base + 1u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);

            if (lane == 0u) {
                uint d_bits = packHalf2x16(vec2(d, 0.0)) & 0xFFFFu;
                uint s_bits = packHalf2x16(vec2(d * float(qsum), 0.0)) & 0xFFFFu;
                out_data[word_base] = d_bits | (s_bits << 16u);
            }
        }
        """;

    /// <summary>
    /// Minimal correctness probe for the <c>GL_EXT_integer_dot_product</c>
    /// <c>dotPacked4x8AccSatEXT</c> intrinsic (perf-loop task #6).
    ///
    /// <para>The int8 matvec kernels replaced the intrinsic with a hand-written
    /// <c>dot4x8</c> loop because it returned materially wrong results on this codebase's
    /// AMD GCN/Vega reference driver. That workaround is unconditional, so hardware where the
    /// intrinsic <i>is</i> correct pays for a driver bug it does not have. This shader exists to
    /// answer the prerequisite question empirically: <b>is a cheap standalone probe able to detect
    /// the fault at all?</b> If a trivial dispatch of the intrinsic returns correct values on the
    /// very device whose real kernels it corrupts, then no isolated probe can gate the fast path
    /// and the gate must run the actual kernel instead.</para>
    ///
    /// <para>Bindings: 0 = operand pairs (uint, [2·count]: <c>[2i]</c> = packed weight bytes,
    /// <c>[2i+1]</c> = packed activation bytes), 1 = results (float, [count]). Push constants:
    /// { uint count }. Results are written as float because every value this probe can produce
    /// (|dot| ≤ 4·127·127 = 64516) is exactly representable, so the float round-trip is lossless
    /// and the readback can reuse the ordinary <c>Download</c> path.</para>
    ///
    /// <para>The signed×signed <c>(int, int, int)</c> overload is the one the kernels used: their
    /// weight operand holds either 4-bit nibbles (0..15) or already-biased <c>q6−32</c> bytes, and
    /// the activation operand holds signed int8 — so signed interpretation is correct for both.</para>
    /// </summary>
    internal const string IntegerDotProbe = """
        #version 450
        #extension GL_EXT_integer_dot_product : require

        layout(local_size_x = 64) in;

        layout(binding = 0) readonly buffer Ops     { uint ops[];        };
        layout(binding = 1) writeonly buffer Result { float results[];   };

        layout(push_constant) uniform Params { uint count; };

        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i >= count) return;
            results[i] = float(dotPacked4x8AccSatEXT(int(ops[2u * i]), int(ops[2u * i + 1u]), 0));
        }
        """;

    /// <summary>
    /// Batched (weight-stationary) Q4_K matvec via int8-activation DP4A — the make-or-break
    /// weight-amortization for Vulkan speculative decoding (issue #308 P1). Drop-in replacement
    /// for <see cref="MatVecBatchedQ4K"/> when <c>VK_KHR_shader_integer_dot_product</c> is present;
    /// the FP variant remains the fallback. Mirrors CUDA's <c>llm_matvec_q4k_ws_n</c> exactly.
    ///
    /// The expensive per-weight work (read the Q4_K nibble word, unpack the 6-bit (sc, mn) pair,
    /// fold super_d·sc / super_dmin·mn — all token-INVARIANT) is hoisted ONCE per output element.
    /// The per-token inner cost collapses from 8 FP loads+FMAs/weight-word to: load one int8
    /// activation word + its fp16 scale, then two 4-term dot products
    ///   dot = ⟨nibbles, q_act⟩,   sum = ⟨0x01010101, q_act⟩ (the Σq min-bias),
    /// and fold the scales onto the int32 dot. Identity (per 32-element sub-block):
    ///   Σ w·a = (super_d · sc · d8) · Σ(nibble · q)  −  (super_dmin · mn · d8) · Σq.
    /// The activation is read from the Q8_1 buffer (<see cref="QuantizeQ8_1"/>), NOT FP32.
    ///
    /// LOSSY (int8 activation quant) but ARGMAX-STABLE vs <see cref="MatVecBatchedQ4K"/> — the same
    /// trade-off as the CUDA DP4A path.
    ///
    /// <para><b>Uses <c>manualDot4x8u</c>, NOT the <c>GL_EXT_integer_dot_product</c>
    /// <c>dotPacked4x8AccSatEXT</c> intrinsic.</b> The intrinsic is broken for this kernel's call
    /// pattern on this codebase's AMD GCN/Vega reference driver, exactly as it is in the sibling
    /// <see cref="MatVecBatchedQ6KInt8"/>. It was measured at <b>4-8% relative error</b> against the
    /// FP <c>MatVecQ4K</c> path at the trunk's real shapes (2048×2048, 8192×2048, 2048×8192) —
    /// versus the ~0.4% that int8 activation quantization alone should cost. Compounded across 24
    /// layers that produced completely wrong logits, which silently broke Vulkan speculative-decode
    /// verify (<c>GpuForwardPass.BatchVerifyBatched</c>) and any other <c>MatMulBatched</c> consumer.
    /// The pre-existing parity test did not catch it because its <c>maxAbs &lt; 1.0</c> tolerance on
    /// small, well-conditioned synthetic weights cannot distinguish a 4-8% relative error; the
    /// regression test added alongside this fix asserts a RELATIVE bound at the real shapes instead.</para>
    ///
    /// Lane→element layout is IDENTICAL to <see cref="MatVecBatchedQ4K"/> / the single-row
    /// MatVecQ4K (chunk = lane>>3, the 8 weight uints per chunk, sub-block 2·chunk = low nibbles,
    /// 2·chunk+1 = high nibbles), so the dp4a sum reproduces the same weight·activation pairing.
    ///
    /// Bindings: 0 = Q4_K weights (uint8), 1 = Q8_1 activations (uint, [nTok][cols/32 × 36 B]),
    /// 2 = outputs (float, row-major [nTok][rows]). Push constants: { uint rows, uint cols, uint nTok }.
    /// local_size_x = 256 (8 rows × 32 lanes) using workgroup shared-memory tree reduction,
    /// robust across all subgroup sizes (Wave16, Wave32, Wave64, Wave128).
    /// </summary>
    internal const string MatVecBatchedQ4KInt8 = Q4KInt8Head + "\n" + Q4KInt8DotManual + "\n" + Q4KInt8Body;

    /// <summary>
    /// <see cref="MatVecBatchedQ4KInt8"/> with the hand-written dot replaced by the
    /// <c>dotPacked4x8AccSatEXT</c> intrinsic — byte-for-byte the same kernel otherwise
    /// (perf-loop task #6).
    ///
    /// <para>Exists so the two can be compared on real hardware at real shapes instead of by
    /// argument. The isolated probe (<see cref="IntegerDotProbe"/>) showed that on the AMD Vega
    /// reference part the intrinsic's fault requires a sign-extended weight byte, which THIS
    /// kernel's operands (4-bit nibbles, and the <c>0x01010101</c> ones vector) can never have —
    /// so the intrinsic ought to be exactly equivalent here. Whether it actually is, inside a
    /// kernel with this one's register pressure, is a question only a measurement can answer.</para>
    /// </summary>
    internal const string MatVecBatchedQ4KInt8Dp4a = Q4KInt8Head + "\n" + Q4KInt8DotIntrinsic + "\n" + Q4KInt8Body;

    // Shared prologue. Split out so the manual and intrinsic variants cannot drift apart: the ONLY
    // difference between them is which dot4x8u body gets concatenated in the middle. Const-string
    // concatenation stays a compile-time constant, so SpirvGen's `IsLiteral` reflection still sees
    // both variants and precompiles each to SPIR-V.
    private const string Q4KInt8Head = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        """;

    // Manual 4-term signed dot — see the doc comment on MatVecBatchedQ4KInt8. Operand A holds
    // UNSIGNED payloads at every call site here (nibbles 0..15, or the ones vector), so it is NOT
    // sign-extended; operand B is the signed int8 activations, which is. That asymmetry mirrors
    // what the intrinsic's operands actually mean at these call sites.
    private const string Q4KInt8DotManual = """
        int dot4x8u(uint packedW, uint packedA) {
            int sum = 0;
            [[unroll]] for (uint t = 0u; t < 4u; t++) {
                int w = int((packedW >> (t * 8u)) & 0xFFu);
                int a = int((packedA >> (t * 8u)) & 0xFFu); if (a >= 128) a -= 256;
                sum += w * a;
            }
            return sum;
        }
        """;

    // The GL_EXT_integer_dot_product intrinsic. Sign-extends BOTH operands, which is a no-op for
    // this kernel's weight operands (all bytes < 0x80), so it is mathematically identical to the
    // manual version above at every call site in this shader.
    private const string Q4KInt8DotIntrinsic = """
        #extension GL_EXT_integer_dot_product : require

        int dot4x8u(uint packedW, uint packedA) {
            return dotPacked4x8AccSatEXT(int(packedW), int(packedA), 0);
        }
        """;

    private const string Q4KInt8Body = """
        #define N_ROWS 8
        #define THREADS_PER_ROW 32
        #define MAX_NTOK 16

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Acts    { uint act_data[];     }; // Q8_1 packed
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint nTok;
        };

        shared float sdata[256];

        // Read a uint at an arbitrary BYTE offset from the (uint-typed) Q8_1 buffer. The Q8_1
        // 36-byte stride keeps every header 4-aligned, but the 4-int8 activation reads at
        // byte_off ∈ {0,4,…,28} land at base+4, which is 4-aligned too (block base is a multiple
        // of 36 → base%4 == 0). So a direct word index suffices; assert via the >>2.
        uint actWord(uint byteAddr) { return act_data[byteAddr >> 2]; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;                 // 256-element super-blocks per row
            uint word_row_base = row * num_blocks * 36u; // 36 uints per super-block

            // Q8_1 activation row stride: (cols/32) sub-blocks × 36 bytes.
            uint tok_byte_stride = (cols >> 5) * 36u;

            uint chunk     = lane >> 3;                  // 0..3
            uint byte_off  = (lane & 7u) * 4u;           // 0,4,…,28
            uint q4_offset = 4u + chunk * 8u + (lane & 7u);

            float acc[MAX_NTOK];
            [[unroll]] for (uint k = 0; k < MAX_NTOK; k++) acc[k] = 0.0;

            for (uint block = 0; block < num_blocks; block++) {
                uint word_base = word_row_base + block * 36u;

                vec2 dm = unpackHalf2x16(weights_data[word_base]);
                float super_d    = dm.x;
                float super_dmin = dm.y;

                uint sm0 = weights_data[word_base + 1];
                uint sm1 = weights_data[word_base + 2];
                uint sm2 = weights_data[word_base + 3];

                // Unpack this lane's two 6-bit (sc, mn) pairs: lo = sub-block 2·chunk, hi = 2·chunk+1.
                uint sc_lo, mn_lo, sc_hi, mn_hi;
                if (chunk == 0u) {
                    sc_lo = (sm0)        & 63u; mn_lo = (sm1)        & 63u;
                    sc_hi = (sm0 >>  8u) & 63u; mn_hi = (sm1 >>  8u) & 63u;
                } else if (chunk == 1u) {
                    sc_lo = (sm0 >> 16u) & 63u; mn_lo = (sm1 >> 16u) & 63u;
                    sc_hi = (sm0 >> 24u) & 63u; mn_hi = (sm1 >> 24u) & 63u;
                } else if (chunk == 2u) {
                    sc_lo = (sm2         & 0xFu) | (((sm0 >>  6u) & 3u) << 4u);
                    mn_lo = ((sm2 >>  4u) & 0xFu) | (((sm1 >>  6u) & 3u) << 4u);
                    sc_hi = ((sm2 >>  8u) & 0xFu) | (((sm0 >> 14u) & 3u) << 4u);
                    mn_hi = ((sm2 >> 12u) & 0xFu) | (((sm1 >> 14u) & 3u) << 4u);
                } else {
                    sc_lo = ((sm2 >> 16u) & 0xFu) | (((sm0 >> 22u) & 3u) << 4u);
                    mn_lo = ((sm2 >> 20u) & 0xFu) | (((sm1 >> 22u) & 3u) << 4u);
                    sc_hi = ((sm2 >> 24u) & 0xFu) | (((sm0 >> 30u) & 3u) << 4u);
                    mn_hi = ((sm2 >> 28u) & 0xFu) | (((sm1 >> 30u) & 3u) << 4u);
                }

                // Load this lane's weight word once; split into 4 low + 4 high nibbles.
                uint wq    = weights_data[word_base + q4_offset];
                uint wq_lo = wq & 0x0F0F0F0Fu;          // 4 low nibbles  → sub-block 2·chunk
                uint wq_hi = (wq >> 4u) & 0x0F0F0F0Fu;  // 4 high nibbles → sub-block 2·chunk+1

                // Token-invariant folded scales (weight read amortized across all nTok tokens).
                float sd_sc_lo = super_d    * float(sc_lo);
                float sm_mn_lo = super_dmin * float(mn_lo);
                float sd_sc_hi = super_d    * float(sc_hi);
                float sm_mn_hi = super_dmin * float(mn_hi);

                // Q8_1 byte base for the two sub-blocks (within a token's activation row).
                uint q81_base_lo = (block * 8u + chunk * 2u)      * 36u;
                uint q81_base_hi = (block * 8u + chunk * 2u + 1u) * 36u;

                for (uint k = 0; k < nTok; k++) {
                    uint tok_base = k * tok_byte_stride;

                    // fp16 activation scale d8 (low 16 bits of each block header).
                    float d8_lo = unpackHalf2x16(actWord(tok_base + q81_base_lo)).x;
                    float d8_hi = unpackHalf2x16(actWord(tok_base + q81_base_hi)).x;

                    // 4 int8 activations per sub-block at byte offset (4 + byte_off).
                    uint act_lo = actWord(tok_base + q81_base_lo + 4u + byte_off);
                    uint act_hi = actWord(tok_base + q81_base_hi + 4u + byte_off);

                    // dp4a (unsigned nibbles × signed int8 acts): dot(4 nibbles, 4 int8 acts) plus
                    // Σq via dot(0x01010101, acts). dot4x8u is supplied by the concatenated variant
                    // prologue — either the hand-written loop or the dotPacked4x8AccSatEXT
                    // intrinsic — so both variants share this body verbatim.
                    int dot_lo = dot4x8u(wq_lo,       act_lo);
                    int dot_hi = dot4x8u(wq_hi,       act_hi);
                    int sum_lo = dot4x8u(0x01010101u, act_lo);
                    int sum_hi = dot4x8u(0x01010101u, act_hi);

                    acc[k] += (sd_sc_lo * d8_lo) * float(dot_lo) - (sm_mn_lo * d8_lo) * float(sum_lo);
                    acc[k] += (sd_sc_hi * d8_hi) * float(dot_hi) - (sm_mn_hi * d8_hi) * float(sum_hi);
                }
            }

            for (uint k = 0; k < nTok; k++) {
                sdata[tid] = acc[k];
                barrier();
                [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                    if (lane < s) sdata[tid] += sdata[tid + s];
                    barrier();
                }
                if (lane == 0)
                    output_data[k * rows + row] = sdata[tid];
                barrier();
            }
        }
        """;

    /// <summary>
    /// Batched (M=K) weight-stationary matrix-vector multiply with Q6_K dequantization —
    /// the Q6_K sibling of <see cref="MatVecBatchedQ4K"/>. Q4_K_M models pack most weights
    /// as Q4_K but keep ffn_down and token_embd/output as Q6_K, so the batched trunk needs
    /// a Q6_K batched matvec too (issue #308). Computes <c>output[k][row] = Σ_c W[row][c] *
    /// input[k][c]</c> for k ∈ [0, nTok). The expensive part (reading + unpacking each weight
    /// from VRAM) is done ONCE per output element and then multiplied into <c>nTok</c>
    /// accumulators (one per input vector), so the weight is read from VRAM once for all K
    /// tokens instead of K times. Only the per-token input reads are repeated.
    ///
    /// Bindings: 0=quantized weights (uint8), 1=inputs (float, row-major [nTok][cols]),
    /// 2=outputs (float, row-major [nTok][rows]). Push constants: { uint rows, uint cols, uint nTok }.
    ///
    /// BIT-EXACT vs nTok separate single-row <see cref="MatVecQ6K"/> calls: the element
    /// iteration order (the 8 explicit per-lane elements at lane, lane+32, …, lane+224), the
    /// per-element Q6_K dequant, and the shared-memory reduction are IDENTICAL to the single-row
    /// shader — only the k (token) dimension is added on top. The same floating-point
    /// accumulation order is therefore preserved per (row, token).
    ///
    /// local_size_x = 256 (8 rows × 32 lanes) using workgroup shared-memory tree reduction,
    /// robust across all subgroup sizes (Wave16, Wave32, Wave64, Wave128).
    ///
    /// nTok is capped at 8 (the acc[] register array size; matches the spec-decode draft cap).
    /// </summary>
    internal const string MatVecBatchedQ6K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 rows per workgroup, 32 threads per row = 256 threads.
        // Q6_K block layout (210 bytes per 256 elements):
        //   [0:128]   ql — lower 4-bit nibbles (two 64-byte halves)
        //   [128:192] qh — upper 2-bit pairs (two 32-byte halves)
        //   [192:208] 16 int8 scale values
        //   [208:210] FP16 super-block scale d
        // Thread layout: each lane handles 8 elements (lane, lane+32, ..., lane+224).
        #define N_ROWS 8
        #define THREADS_PER_ROW 32
        #define MAX_NTOK 16

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint nTok;
        };

        shared float sdata[256];

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }
        int  gInt8(uint b) { int v = int(gByte(b)); return v >= 128 ? v - 256 : v; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;
            uint boff_base = row * num_blocks * 210;

            float acc[MAX_NTOK];
            [[unroll]] for (uint k = 0; k < MAX_NTOK; k++) acc[k] = 0.0;

            for (uint block = 0; block < num_blocks; block++) {
                uint b0 = boff_base + block * 210;

                float d = unpackHalf2x16(gByte(b0 + 208) | (gByte(b0 + 209) << 8)).x;

                // Precompute the 8 scale floats needed by this lane.
                // isc = lane>>4 selects lower (0) or upper (1) sub-scale row per group.
                uint isc = lane >> 4;
                float sc0 = d * float(gInt8(b0 + 192 + isc));
                float sc1 = d * float(gInt8(b0 + 194 + isc));
                float sc2 = d * float(gInt8(b0 + 196 + isc));
                float sc3 = d * float(gInt8(b0 + 198 + isc));
                float sc4 = d * float(gInt8(b0 + 200 + isc));
                float sc5 = d * float(gInt8(b0 + 202 + isc));
                float sc6 = d * float(gInt8(b0 + 204 + isc));
                float sc7 = d * float(gInt8(b0 + 206 + isc));

                // Load the 6 quantized bytes needed by this lane.
                // Byte layout: groups 0,1 share nibbles from the same byte; 2,3 use upper nibble.
                uint ql0 = gByte(b0 + lane);          // half=0, ql[lane]
                uint ql1 = gByte(b0 + 32 + lane);     // half=0, ql[32+lane]
                uint ql2 = gByte(b0 + 64 + lane);     // half=1, ql[64+lane]
                uint ql3 = gByte(b0 + 96 + lane);     // half=1, ql[96+lane]
                uint qh0 = gByte(b0 + 128 + lane);    // half=0, qh[lane]
                uint qh1 = gByte(b0 + 160 + lane);    // half=1, qh[32+lane]

                uint base_elem = block * 256;

                // Each weight value w is dequantized ONCE here, then multiplied into all nTok
                // input accumulators. Same element order + same w as single-row MatVecQ6K.
                float w0 = sc0 * float(int((ql0 & 0xF)        | (((qh0 >> 0) & 3) << 4)) - 32);
                float w1 = sc1 * float(int((ql1 & 0xF)        | (((qh0 >> 2) & 3) << 4)) - 32);
                float w2 = sc2 * float(int(((ql0 >> 4) & 0xF) | (((qh0 >> 4) & 3) << 4)) - 32);
                float w3 = sc3 * float(int(((ql1 >> 4) & 0xF) | (((qh0 >> 6) & 3) << 4)) - 32);
                float w4 = sc4 * float(int((ql2 & 0xF)        | (((qh1 >> 0) & 3) << 4)) - 32);
                float w5 = sc5 * float(int((ql3 & 0xF)        | (((qh1 >> 2) & 3) << 4)) - 32);
                float w6 = sc6 * float(int(((ql2 >> 4) & 0xF) | (((qh1 >> 4) & 3) << 4)) - 32);
                float w7 = sc7 * float(int(((ql3 >> 4) & 0xF) | (((qh1 >> 6) & 3) << 4)) - 32);

                for (uint k = 0; k < nTok; k++) {
                    uint in_base = k * cols + base_elem + lane;
                    acc[k] += w0 * input_data[in_base];
                    acc[k] += w1 * input_data[in_base +  32];
                    acc[k] += w2 * input_data[in_base +  64];
                    acc[k] += w3 * input_data[in_base +  96];
                    acc[k] += w4 * input_data[in_base + 128];
                    acc[k] += w5 * input_data[in_base + 160];
                    acc[k] += w6 * input_data[in_base + 192];
                    acc[k] += w7 * input_data[in_base + 224];
                }
            }

            for (uint k = 0; k < nTok; k++) {
                sdata[tid] = acc[k];
                barrier();
                [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                    if (lane < s) sdata[tid] += sdata[tid + s];
                    barrier();
                }
                if (lane == 0)
                    output_data[k * rows + row] = sdata[tid];
                barrier();
            }
        }
        """;

    /// <summary>
    /// Batched (weight-stationary) Q6_K matvec via int8-activation DP4A — the Q6_K sibling of
    /// <see cref="MatVecBatchedQ4KInt8"/> (issue #308 P2). Q4_K_M models keep ffn_down and
    /// token_embd/output as Q6_K, so the Q4_K-only int8 path of P1 left ~⅓ of the trunk on the
    /// slow FP <see cref="MatVecBatchedQ6K"/>; this shader pushes Q6_K onto the same DP4A path so
    /// the WHOLE spec-decode trunk amortizes the weight read across all nTok draft tokens. Drop-in
    /// replacement for <see cref="MatVecBatchedQ6K"/> when <c>VK_KHR_shader_integer_dot_product</c>
    /// is present; the FP variant remains the fallback. Mirrors CUDA's Q6_K decode-MMQ int8 dot.
    ///
    /// The expensive per-weight work (read the ql/qh bytes, reconstruct the 6-bit quant, fold the
    /// int8 sub-scale and super-block d — all token-INVARIANT) is hoisted ONCE per output element.
    /// The per-token inner cost collapses to: load one int8 activation word + its fp16 scale, then
    /// one 4-term signed dot product via <c>manualDot4x8</c> below. Q6_K has NO min/dmin term
    /// (unlike Q4_K), so the identity is simpler — no Σq bias, no 0x01010101 dot:
    ///   Σ w·a = (d · scale · d8) · Σ((q6 − 32) · q8)   over each group of 4 elements.
    /// The activation is read from the SAME Q8_1 buffer as the Q4_K int8 path
    /// (<see cref="QuantizeQ8_1"/>) — Q6_K reuses the identical int8 activations, no new quant.
    ///
    /// LOSSY (int8 activation quant) but ARGMAX-STABLE vs <see cref="MatVecBatchedQ6K"/> — the same
    /// trade-off as the CUDA DP4A path and the Q4_K int8 sibling. Spec-decode verify accepts on
    /// argmax, so greedy spec stays lossless; the parity test relaxes to argmax-match + maxAbs &lt; 1.0.
    ///
    /// The int8 weight is <c>(q6 − 32) ∈ [−32, 31]</c>, which fits signed int8 — packed 4 per uint
    /// for the signed dp4a. Lane→element layout: each lane owns 8 CONTIGUOUS columns
    /// <c>lane·8 .. lane·8+7</c> of the 256-element super-block (32 lanes × 8 = 256), split into two
    /// dp4a groups of 4 contiguous columns. Each group lands wholly inside one 32-element Q8_1
    /// sub-block (its 4 int8 activations are one aligned word) and inside one 16-element Q6_K scale
    /// group (scale index <c>lane/2</c>, shared by both groups of the lane). This differs from the
    /// FP shader's strided per-lane element order, but it pairs each weight column with its OWN
    /// activation column — the products Σ w[c]·a[c] are identical (only the FP reduction order
    /// changes, which argmax-stability permits). The per-column (q6 − 32) reconstruction reuses the
    /// exact ql/qh nibble + qh-pair-shift recipe of <see cref="MatVecBatchedQ6K"/> / MatVecQ6K
    /// (column c → l = c%32, j = c/32), so the dequantized quant matches the FP path bit-for-bit.
    ///
    /// Bindings: 0 = Q6_K weights (uint8), 1 = Q8_1 activations (uint, [nTok][cols/32 × 36 B]),
    /// 2 = outputs (float, row-major [nTok][rows]). Push constants: { uint rows, uint cols, uint nTok }.
    /// local_size_x = 256 (8 rows × 32 lanes) using workgroup shared-memory tree reduction,
    /// robust across all subgroup sizes (Wave16, Wave32, Wave64, Wave128).
    ///
    /// Uses a manual 4-term scalar dot (<c>manualDot4x8</c>) instead of the
    /// <c>GL_EXT_integer_dot_product</c> <c>dotPacked4x8AccSatEXT</c> intrinsic. On this codebase's
    /// AMD GCN/Vega reference hardware, the intrinsic produced wildly wrong results for this
    /// kernel's call pattern specifically — confirmed by a hand-computed C# reference
    /// reimplementation matching the FP path to within int8 quant noise (~0.1 abs on values in the
    /// hundreds) while the intrinsic's output differed by 10-40%. The sibling
    /// <see cref="MatVecBatchedQ4KInt8"/> kernel calls the same intrinsic four times with a
    /// different operand pattern. It was ORIGINALLY BELIEVED UNAFFECTED because its parity test
    /// passed — that conclusion was WRONG. The test's <c>maxAbs &lt; 1.0</c> tolerance on small,
    /// well-conditioned synthetic weights cannot see a relative error, and re-measuring at the real
    /// trunk shapes showed 4-8% relative error there too. Both kernels now use a manual dot.
    /// Treat <c>dotPacked4x8AccSatEXT</c> as UNUSABLE on this driver rather than as a
    /// per-call-site quirk, and gate any future use behind a relative-error test at production
    /// shapes, not an absolute tolerance on a toy matrix.
    /// </summary>
    /// <summary>
    /// Tiled Q4_K matrix-MATRIX multiply (Path 2) — both operands staged in shared memory.
    /// </summary>
    /// <remarks>
    /// <para><b>Why this exists.</b> <see cref="MatVecBatchedQ4K"/> is a matrix-<i>vector</i> kernel
    /// with register blocking over tokens: <c>acc[MAX_NTOK]</c> is one VGPR per token, which caps it
    /// at 16 and forces prefill to re-stream the whole model every 16 tokens. Measured on a
    /// 931-token prompt: 53.3 GiB of weight traffic for a 1 GiB model, 59 passes. Sweeping the chunk
    /// size fits <c>time ≈ weight_GiB/12.33 + 8.04s</c>, so weights are ~35% of prefill and the
    /// ceiling from removing them entirely is 1.54x.</para>
    ///
    /// <para><b>Shape follows llama.cpp's <c>mul_mm.comp</c>.</b> That backend switches from matvec
    /// to a tiled GEMM at <c>n &gt; 8</c> (<c>mul_mat_vec_max_cols = 8</c>, ggml-vulkan.cpp:9771), so
    /// all of its prefill takes this shape and none of it takes ours. It stages both operands
    /// (<c>buf_a</c>/<c>buf_b</c>), dequantizes the quantized operand into shared memory once, and
    /// computes a per-thread <c>TM x TN</c> register tile. The <c>+1</c> row padding below is its
    /// <c>SHMEM_STRIDE = BK/2 + 1</c> trick: without it every thread in the M direction reads
    /// <c>r*BK + kk</c> with <c>BK</c> a multiple of 32, so all rows land in the same LDS bank.</para>
    ///
    /// <para><b>Tiling.</b> BM=64 rows x BN=16 tokens per workgroup, stepped BK=64 elements at a
    /// time. BK=64 is not arbitrary: it is exactly one Q4_K "c-chunk" — 8 dwords whose low nibbles
    /// are sub-block 2c and whose high nibbles are sub-block 2c+1, sharing one pair of 6-bit
    /// scale/min values. That makes the dequant in the staging loop identical in structure to the
    /// incumbent kernel's, so the two can be compared without a second variable.</para>
    ///
    /// <para><b>Not bit-exact vs Path 1</b>, and cannot be: the K-accumulation order differs (one
    /// running sum per output here, versus a per-lane partial sum plus a shared-memory tree
    /// reduction there). Path 1 remains the default until this is measured better end-to-end AND no
    /// worse on perplexity — the same bar the CPU's Path 2 had to clear.</para>
    ///
    /// <para>Bindings: 0 = Q4_K weights (uint), 1 = inputs (vec4, row-major [nTok][cols]),
    /// 2 = outputs (float, row-major [nTok][rows]). Push constants { rows, cols, nTok }.
    /// Dispatch: ceil(rows / BM) workgroups. Requires nTok &lt;= BN and cols % 256 == 0.</para>
    /// </remarks>
    internal const string MatMulTiledQ4K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define BM 64        // output rows per workgroup
        #define BN 16        // tokens per workgroup (must be >= nTok)
        #define BK 64        // elements per K-step = one Q4_K c-chunk (2 sub-blocks)
        #define TM 2         // rows per thread
        #define TN 2         // tokens per thread (BN/TN must be 256/(BM/TM) = 8)
        #define STRIDE (BK + 1)   // +1: LDS bank-conflict padding (see mul_mm.comp SHMEM_STRIDE)

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint nTok;
        };

        shared float buf_a[BM * STRIDE];   // dequantized weights [row][k]
        shared float buf_b[BN * STRIDE];   // activations         [token][k]

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_base = gl_WorkGroupID.x * BM;

            uint num_blocks = cols >> 8;          // 256-element Q4_K blocks
            uint num_ksteps = num_blocks << 2;    // 4 c-chunks of 64 per block

            // 32 threads span M (64/TM), 8 span N (16/TN) = 256.
            uint tm_i = tid % (BM / TM);
            uint tn_i = tid / (BM / TM);

            float acc[TM][TN];
            [[unroll]] for (uint i = 0; i < TM; i++)
                [[unroll]] for (uint j = 0; j < TN; j++) acc[i][j] = 0.0;

            for (uint ks = 0; ks < num_ksteps; ks++) {
                uint block = ks >> 2;
                uint c     = ks & 3u;

                // ---- stage A: BM rows x BK dequantized weights (512 (row,dword) pairs / 256 thr) ----
                [[unroll]] for (uint pass = 0; pass < 2u; pass++) {
                    uint t = tid + pass * 256u;
                    uint r = t >> 3;              // row within the tile, 0..63
                    uint j = t & 7u;              // dword within the c-chunk, 0..7
                    uint row = row_base + r;
                    float sLo = 0.0, mLo = 0.0, sHi = 0.0, mHi = 0.0;
                    uint qw = 0u;
                    if (row < rows) {
                        uint wb = row * num_blocks * 36u + block * 36u;
                        vec2 dm = unpackHalf2x16(weights_data[wb]);
                        float d = dm.x, dmin = dm.y;
                        uint sm0 = weights_data[wb + 1u];
                        uint sm1 = weights_data[wb + 2u];
                        uint sm2 = weights_data[wb + 3u];
                        // Same 6-bit scale/min unpack as MatVecBatchedQ4K, for sub-blocks 2c / 2c+1.
                        uint siLo = c * 2u, siHi = c * 2u + 1u;
                        if (siLo < 4u) {
                            uint shL = siLo * 8u, shH = siHi * 8u;
                            sLo = d    * float((sm0 >> shL) & 63u);
                            mLo = dmin * float((sm1 >> shL) & 63u);
                            sHi = d    * float((sm0 >> shH) & 63u);
                            mHi = dmin * float((sm1 >> shH) & 63u);
                        } else {
                            uint tL = (siLo - 4u) * 8u, tH = (siHi - 4u) * 8u;
                            sLo = d    * float(((sm2 >> tL)        & 0xFu) | (((sm0 >> (6u + tL)) & 3u) << 4));
                            mLo = dmin * float(((sm2 >> (4u + tL)) & 0xFu) | (((sm1 >> (6u + tL)) & 3u) << 4));
                            sHi = d    * float(((sm2 >> tH)        & 0xFu) | (((sm0 >> (6u + tH)) & 3u) << 4));
                            mHi = dmin * float(((sm2 >> (4u + tH)) & 0xFu) | (((sm1 >> (6u + tH)) & 3u) << 4));
                        }
                        qw = weights_data[wb + 4u + c * 8u + j];
                    }
                    // Rows past the end stage zeros, so the compute loop needs no bounds test.
                    [[unroll]] for (uint b = 0; b < 4u; b++) {
                        uint qb = (qw >> (b * 8u)) & 0xFFu;
                        buf_a[r * STRIDE + j * 4u + b]        = sLo * float(qb & 0xFu) - mLo;
                        buf_a[r * STRIDE + 32u + j * 4u + b]  = sHi * float(qb >> 4)   - mHi;
                    }
                }

                // ---- stage B: BN tokens x BK activations (BN*16 vec4 over 256 threads) ----
                // BN=32 needs two passes; at BN=16 this was exactly one. Tokens past nTok stage
                // zeros so the compute loop needs no bounds test.
                [[unroll]] for (uint pass = 0; pass < (BN * 16u) / 256u; pass++) {
                    uint t = tid + pass * 256u;
                    uint k = t >> 4;              // token, 0..BN-1
                    uint v = t & 15u;             // vec4 within the 64-element chunk
                    vec4 val = (k < nTok) ? input_vec4[k * (cols >> 2) + ks * 16u + v] : vec4(0.0);
                    uint o = k * STRIDE + v * 4u;
                    buf_b[o]      = val.x;
                    buf_b[o + 1u] = val.y;
                    buf_b[o + 2u] = val.z;
                    buf_b[o + 3u] = val.w;
                }

                barrier();

                [[unroll]] for (uint kk = 0; kk < BK; kk++) {
                    float a[TM], bv[TN];
                    [[unroll]] for (uint i = 0; i < TM; i++) a[i]  = buf_a[(tm_i * TM + i) * STRIDE + kk];
                    [[unroll]] for (uint j = 0; j < TN; j++) bv[j] = buf_b[(tn_i * TN + j) * STRIDE + kk];
                    [[unroll]] for (uint i = 0; i < TM; i++)
                        [[unroll]] for (uint j = 0; j < TN; j++) acc[i][j] += a[i] * bv[j];
                }

                barrier();
            }

            [[unroll]] for (uint i = 0; i < TM; i++) {
                uint row = row_base + tm_i * TM + i;
                if (row < rows) {
                    [[unroll]] for (uint j = 0; j < TN; j++) {
                        uint k = tn_i * TN + j;
                        if (k < nTok) output_data[k * rows + row] = acc[i][j];
                    }
                }
            }
        }
        """;

    /// <summary>
    /// Tiled Q6_K GEMM — the Q6_K twin of <see cref="MatMulTiledQ4K"/>, same BM/BN/BK/TM/TN and the
    /// same LDS layout, differing only in the dequant that fills <c>buf_a</c>.
    /// <para>Exists to stop Path 2 declining <c>ffn_down</c> (Q6_K, 1 dispatch per layer). While it
    /// declined, every raise of the token tile was capped by the Path 1 fallback's nTok &lt;= 16
    /// throw, so BN could not grow past 16 and the tiled kernel amortized no more weight traffic
    /// than the matvec it replaced.</para>
    /// <para><b>BK=64 lands exactly on a Q6_K scale-group pair.</b> Element <c>lane + 32*j</c>
    /// (lane 0..31, j 0..7) means group j owns the contiguous run [32j, 32j+32), so a 64-element
    /// k-step c covers groups 2c and 2c+1 — no group is ever split across a k-step, and each thread
    /// needs one ql byte pair, one qh byte and two scales. The Q4_K kernel gets the same property
    /// from its c-chunks; that the two layouts agree at BK=64 is why one tile shape serves both.</para>
    /// Push constants: { uint rows, uint cols, uint nTok }.
    /// Bindings: 0=weights (Q6_K), 1=activations (nTok x cols, fp32), 2=output (nTok x rows).
    /// </summary>
    internal const string MatMulTiledQ6K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define BM 64        // output rows per workgroup
        #define BN 16        // tokens per workgroup (must be >= nTok)
        #define BK 64        // elements per K-step = one Q6_K scale-group PAIR
        #define TM 2         // rows per thread
        #define TN 2         // tokens per thread (BN/TN must be 256/(BM/TM) = 8)
        #define STRIDE (BK + 1)   // +1: LDS bank-conflict padding (see mul_mm.comp SHMEM_STRIDE)

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { vec4 input_vec4[]; };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint nTok;
        };

        shared float buf_a[BM * STRIDE];   // dequantized weights [row][k]
        shared float buf_b[BN * STRIDE];   // activations         [token][k]

        // Q6_K rows are 210 bytes and therefore NOT dword-aligned; every access goes through a
        // byte gather. Same helpers as MatVecBatchedQ6K so the two cannot drift.
        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }
        int  gInt8(uint b) { int v = int(gByte(b)); return v >= 128 ? v - 256 : v; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_base = gl_WorkGroupID.x * BM;

            uint num_blocks = cols >> 8;          // 256-element Q6_K blocks
            uint num_ksteps = num_blocks << 2;    // 4 group-pairs of 64 per block

            uint tm_i = tid % (BM / TM);
            uint tn_i = tid / (BM / TM);

            float acc[TM][TN];
            [[unroll]] for (uint i = 0; i < TM; i++)
                [[unroll]] for (uint j = 0; j < TN; j++) acc[i][j] = 0.0;

            for (uint ks = 0; ks < num_ksteps; ks++) {
                uint block = ks >> 2;
                uint c     = ks & 3u;
                uint half_ = c >> 1;              // 0 = ql[0:64]/qh[0:32], 1 = ql[64:128]/qh[32:64]
                uint nib   = c & 1u;              // 0 = low nibble, 1 = high nibble
                uint nsh   = nib * 4u;

                // ---- stage A: BM rows x BK dequantized weights (2048 (row,lane) pairs / 256 thr) ----
                // Each (row,lane) yields TWO values: group 2c at position `lane` and group 2c+1 at
                // position `lane + 32`, which is exactly the [0,64) k-step window.
                [[unroll]] for (uint pass = 0; pass < 8u; pass++) {
                    uint t = tid + pass * 256u;
                    uint r = t >> 5;              // row within the tile, 0..63
                    uint lane = t & 31u;          // 0..31
                    uint row = row_base + r;
                    float wLo = 0.0, wHi = 0.0;
                    if (row < rows) {
                        uint b0 = row * num_blocks * 210u + block * 210u;
                        float d = unpackHalf2x16(gByte(b0 + 208u) | (gByte(b0 + 209u) << 8)).x;
                        uint isc = lane >> 4;     // lower/upper sub-scale row, as in MatVecBatchedQ6K
                        float scLo = d * float(gInt8(b0 + 192u + c * 4u + isc));
                        float scHi = d * float(gInt8(b0 + 192u + c * 4u + 2u + isc));

                        uint qlA = gByte(b0 + half_ * 64u + lane);
                        uint qlB = gByte(b0 + half_ * 64u + 32u + lane);
                        uint qh  = gByte(b0 + 128u + half_ * 32u + lane);

                        wLo = scLo * float(int(((qlA >> nsh) & 0xFu) | (((qh >> nsh)        & 3u) << 4)) - 32);
                        wHi = scHi * float(int(((qlB >> nsh) & 0xFu) | (((qh >> (nsh + 2u)) & 3u) << 4)) - 32);
                    }
                    // Rows past the end stage zeros, so the compute loop needs no bounds test.
                    buf_a[r * STRIDE + lane]        = wLo;
                    buf_a[r * STRIDE + 32u + lane]  = wHi;
                }

                // ---- stage B: BN tokens x BK activations (BN*16 vec4 over 256 threads) ----
                // BN=32 needs two passes; at BN=16 this was exactly one. Tokens past nTok stage
                // zeros so the compute loop needs no bounds test.
                [[unroll]] for (uint pass = 0; pass < (BN * 16u) / 256u; pass++) {
                    uint t = tid + pass * 256u;
                    uint k = t >> 4;              // token, 0..BN-1
                    uint v = t & 15u;             // vec4 within the 64-element chunk
                    vec4 val = (k < nTok) ? input_vec4[k * (cols >> 2) + ks * 16u + v] : vec4(0.0);
                    uint o = k * STRIDE + v * 4u;
                    buf_b[o]      = val.x;
                    buf_b[o + 1u] = val.y;
                    buf_b[o + 2u] = val.z;
                    buf_b[o + 3u] = val.w;
                }

                barrier();

                [[unroll]] for (uint kk = 0; kk < BK; kk++) {
                    float a[TM], bv[TN];
                    [[unroll]] for (uint i = 0; i < TM; i++) a[i]  = buf_a[(tm_i * TM + i) * STRIDE + kk];
                    [[unroll]] for (uint j = 0; j < TN; j++) bv[j] = buf_b[(tn_i * TN + j) * STRIDE + kk];
                    [[unroll]] for (uint i = 0; i < TM; i++)
                        [[unroll]] for (uint j = 0; j < TN; j++) acc[i][j] += a[i] * bv[j];
                }

                barrier();
            }

            [[unroll]] for (uint i = 0; i < TM; i++) {
                uint row = row_base + tm_i * TM + i;
                if (row < rows) {
                    [[unroll]] for (uint j = 0; j < TN; j++) {
                        uint k = tn_i * TN + j;
                        if (k < nTok) output_data[k * rows + row] = acc[i][j];
                    }
                }
            }
        }
        """;

    internal const string MatVecBatchedQ6KInt8 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        // 8 rows per workgroup, 32 threads per row = 256 threads.
        // Q6_K block layout (210 bytes per 256 elements):
        //   [0:128]   ql — lower 4-bit nibbles (two 64-byte halves)
        //   [128:192] qh — upper 2-bit pairs (two 32-byte halves)
        //   [192:208] 16 int8 scale values
        //   [208:210] FP16 super-block scale d
        // Lane layout: each lane owns 8 contiguous columns lane*8 .. lane*8+7, split into
        // two dp4a groups of 4 contiguous columns. Both groups share scale index lane/2.
        #define N_ROWS 8
        #define THREADS_PER_ROW 32
        #define MAX_NTOK 16

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Acts    { uint act_data[];     }; // Q8_1 packed
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
            uint nTok;
        };

        shared float sdata[256];

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }
        // Read a uint at a 4-aligned BYTE offset of the (uint-typed) Q8_1 buffer (see Q4K int8).
        uint actWord(uint byteAddr) { return act_data[byteAddr >> 2]; }

        int manualDot4x8(uint packedW, uint packedA) {
            int sum = 0;
            [[unroll]] for (uint t = 0u; t < 4u; t++) {
                int w = int((packedW >> (t * 8u)) & 0xFFu); if (w >= 128) w -= 256;
                int a = int((packedA >> (t * 8u)) & 0xFFu); if (a >= 128) a -= 256;
                sum += w * a;
            }
            return sum;
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;                 // 256-element super-blocks per row
            uint boff_base  = row * num_blocks * 210u;   // Q6_K weights are byte-addressed (210 B/block)

            // Q8_1 activation row stride: (cols/32) sub-blocks × 36 bytes.
            uint tok_byte_stride = (cols >> 5) * 36u;

            // This lane's 8 contiguous columns within a block: groupA = base0..+3, groupB = base1..+3.
            uint base0   = lane * 8u;        // first column of group A within the block
            uint base1   = base0 + 4u;       // first column of group B
            uint isc     = lane >> 1;        // shared Q6_K scale index (lane/2) for both groups

            // Group A column j = base0/32; group B column j = base1/32 (constant within a 4-group).
            uint jA = base0 >> 5;            // 0..7
            uint jB = base1 >> 5;
            uint lA = base0 & 31u;           // first of 4 consecutive ql/qh lanes
            uint lB = base1 & 31u;

            // ql byte base + high-nibble flag + qh byte base + qh 2-bit shift, per j (mirrors the
            // MatVecBatchedQ6K per-element extraction; see /tmp derivation in PR notes).
            //   j: 0->(ql 0,  lo, qh 128, sh0) 1->(ql 32, lo, qh 128, sh2) 2->(ql 0,  hi, qh 128, sh4)
            //      3->(ql 32, hi, qh 128, sh6) 4->(ql 64, lo, qh 160, sh0) 5->(ql 96, lo, qh 160, sh2)
            //      6->(ql 64, hi, qh 160, sh4) 7->(ql 96, hi, qh 160, sh6)
            uint qlbaseA = ((jA & 1u) == 0u) ? ((jA < 4u) ? 0u : 64u) : ((jA < 4u) ? 32u : 96u);
            uint qlbaseB = ((jB & 1u) == 0u) ? ((jB < 4u) ? 0u : 64u) : ((jB < 4u) ? 32u : 96u);
            bool hiA = (jA == 2u) || (jA == 3u) || (jA == 6u) || (jA == 7u);
            bool hiB = (jB == 2u) || (jB == 3u) || (jB == 6u) || (jB == 7u);
            uint qhbaseA = (jA < 4u) ? 128u : 160u;
            uint qhbaseB = (jB < 4u) ? 128u : 160u;
            uint qhshA = (jA & 3u) * 2u;     // 0,2,4,6
            uint qhshB = (jB & 3u) * 2u;

            // Q8_1 byte base for each group's sub-block + the 4-int8 word offset within it.
            uint subA      = base0 >> 5;     // == jA (sub-block index within the block)
            uint subB      = base1 >> 5;
            uint wordOffA  = (base0 & 31u);  // int8 position of the 4-group within its sub-block (0,4,..,28)
            uint wordOffB  = (base1 & 31u);

            float acc[MAX_NTOK];
            [[unroll]] for (uint k = 0; k < MAX_NTOK; k++) acc[k] = 0.0;

            for (uint block = 0; block < num_blocks; block++) {
                uint b0 = boff_base + block * 210u;

                float d = unpackHalf2x16(gByte(b0 + 208u) | (gByte(b0 + 209u) << 8u)).x;
                int   sc = int(gByte(b0 + 192u + isc));
                sc = (sc >= 128) ? sc - 256 : sc;           // int8 sub-scale
                float dsc = d * float(sc);                   // token-invariant folded scale (both groups)

                // Reconstruct the 4 int8 weights (q6 − 32) ∈ [−32,31] for each group, pack 4/int.
                uint wpackA = 0u, wpackB = 0u;
                [[unroll]] for (uint t = 0u; t < 4u; t++) {
                    uint qlA = gByte(b0 + qlbaseA + lA + t);
                    uint qhA = gByte(b0 + qhbaseA + lA + t);
                    int  q6A = int((hiA ? ((qlA >> 4u) & 0xFu) : (qlA & 0xFu)) | (((qhA >> qhshA) & 3u) << 4u)) - 32;
                    wpackA |= (uint(q6A) & 0xFFu) << (t * 8u);

                    uint qlB = gByte(b0 + qlbaseB + lB + t);
                    uint qhB = gByte(b0 + qhbaseB + lB + t);
                    int  q6B = int((hiB ? ((qlB >> 4u) & 0xFu) : (qlB & 0xFu)) | (((qhB >> qhshB) & 3u) << 4u)) - 32;
                    wpackB |= (uint(q6B) & 0xFFu) << (t * 8u);
                }

                // Q8_1 byte base for the two sub-blocks (within a token's activation row).
                uint q81_base_A = (block * 8u + subA) * 36u;
                uint q81_base_B = (block * 8u + subB) * 36u;

                for (uint k = 0; k < nTok; k++) {
                    uint tok_base = k * tok_byte_stride;

                    // fp16 activation scale d8 (low 16 bits of each sub-block header).
                    float d8A = unpackHalf2x16(actWord(tok_base + q81_base_A)).x;
                    float d8B = unpackHalf2x16(actWord(tok_base + q81_base_B)).x;

                    // 4 int8 activations per group at byte offset (4 + wordOff).
                    uint actA = actWord(tok_base + q81_base_A + 4u + wordOffA);
                    uint actB = actWord(tok_base + q81_base_B + 4u + wordOffB);

                    // Signed×signed dp4a: Σ((q6−32)·q8). NO min term (Q6_K has no dmin). The Sat
                    // overload is inert here (|partial| ≤ 4·32·127 = 16256, far below int32 overflow).
                    int dotA = manualDot4x8(wpackA, actA);
                    int dotB = manualDot4x8(wpackB, actB);

                    acc[k] += (dsc * d8A) * float(dotA) + (dsc * d8B) * float(dotB);
                }
            }

            for (uint k = 0; k < nTok; k++) {
                sdata[tid] = acc[k];
                barrier();
                [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                    if (lane < s) sdata[tid] += sdata[tid + s];
                    barrier();
                }
                if (lane == 0)
                    output_data[k * rows + row] = sdata[tid];
                barrier();
            }
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with Q5_K dequantization.
    /// Each workgroup computes 8 output rows (8 rows × 32 lanes = 256 threads).
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=quantized weights (uint8), 1=input vector (float), 2=output (float).
    ///
    /// Q5_K block layout (176 bytes per 256 elements):
    ///   [0:2]     FP16 d (super-block scale)
    ///   [2:4]     FP16 dmin (super-block minimum)
    ///   [4:16]    12 bytes packed 6-bit (scale, min) pairs (8 pairs, same packing as Q4_K)
    ///   [16:48]   qh[32] — high bit per element (one bit, 8 polarities × 32 lanes)
    ///   [48:176]  ql[128] — lower 4 bits, two elements per byte
    /// Dequant per chunk c∈0..3, lane l∈0..31 (matches CPU DequantQ5K / CUDA llm_matvec_q5k):
    ///   y[64c+l]    = d*sc[2c]  * ((ql[32c+l]&amp;0xF) + (qh[l]&amp;(1&lt;&lt;2c)   ?16:0)) - dmin*m[2c]
    ///   y[64c+l+32] = d*sc[2c+1]* ((ql[32c+l]>>4)  + (qh[l]&amp;(1&lt;&lt;(2c+1))?16:0)) - dmin*m[2c+1]
    /// The 6-bit (scale, min) unpack reuses the exact Q4_K logic (Q5_K packs scales
    /// identically); Q5_K only adds the qh high bit (+16) per quant. The super-block
    /// d/dmin and the 12 scale/min bytes occupy bytes [0:16] of each 176-byte block,
    /// which is 4-byte aligned, so they're read as four aligned uint words (like
    /// MatVecQ4K); the per-lane qh/ql bytes are byte-granular and use the byte-gather
    /// helper. Mirrors the CUDA llm_matvec_q5k kernel and the CPU DequantQ5K path.
    /// </summary>
    internal const string MatVecQ5K = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 8;            // cols / 256
            uint boff_base = row * num_blocks * 176;

            float acc = 0.0;

            for (uint block = 0; block < num_blocks; block++) {
                uint b0 = boff_base + block * 176;

                // b0 is always a multiple of 176 (hence 4-byte aligned), so the first
                // 16 bytes (d/dmin + 12 scale/min bytes) read as four aligned uint words,
                // exactly like MatVecQ4K — 4 global reads instead of 16 gByte gathers.
                uint word_base = b0 >> 2;
                vec2 dm = unpackHalf2x16(weights_data[word_base]);
                float d    = dm.x;
                float dmin = dm.y;

                // 12 packed scale/min bytes at b0+4 (identical packing to Q4_K).
                // sm0 = scales[0..3], sm1 = scales[4..7], sm2 = scales[8..11].
                uint sm0 = weights_data[word_base + 1];
                uint sm1 = weights_data[word_base + 2];
                uint sm2 = weights_data[word_base + 3];

                float dsc[8], dmn[8];
                dsc[0] = d * float((sm0) & 63);         dmn[0] = dmin * float((sm1) & 63);
                dsc[1] = d * float((sm0 >> 8) & 63);    dmn[1] = dmin * float((sm1 >> 8) & 63);
                dsc[2] = d * float((sm0 >> 16) & 63);   dmn[2] = dmin * float((sm1 >> 16) & 63);
                dsc[3] = d * float((sm0 >> 24) & 63);   dmn[3] = dmin * float((sm1 >> 24) & 63);
                dsc[4] = d * float((sm2 & 0xF) | (((sm0 >> 6) & 3) << 4));
                dmn[4] = dmin * float(((sm2 >> 4) & 0xF) | (((sm1 >> 6) & 3) << 4));
                dsc[5] = d * float(((sm2 >> 8) & 0xF) | (((sm0 >> 14) & 3) << 4));
                dmn[5] = dmin * float(((sm2 >> 12) & 0xF) | (((sm1 >> 14) & 3) << 4));
                dsc[6] = d * float(((sm2 >> 16) & 0xF) | (((sm0 >> 22) & 3) << 4));
                dmn[6] = dmin * float(((sm2 >> 20) & 0xF) | (((sm1 >> 22) & 3) << 4));
                dsc[7] = d * float(((sm2 >> 24) & 0xF) | (((sm0 >> 30) & 3) << 4));
                dmn[7] = dmin * float(((sm2 >> 28) & 0xF) | (((sm1 >> 30) & 3) << 4));

                // High bit for this lane: one qh byte per lane (qh[lane]), bits 2c / 2c+1
                // select the +16 polarity for chunk c low/high nibble respectively.
                uint qh_byte = gByte(b0 + 16 + lane);
                uint base_elem = block * 256;

                [[unroll]] for (uint c = 0; c < 4; c++) {
                    uint ql_byte = gByte(b0 + 48 + c * 32 + lane);
                    uint low4 = ql_byte & 0xF;
                    uint hi4  = (ql_byte >> 4) & 0xF;

                    uint u1 = 1u << (2u * c);
                    uint u2 = u1 << 1;
                    float hLo = (qh_byte & u1) != 0u ? 16.0 : 0.0;
                    float hHi = (qh_byte & u2) != 0u ? 16.0 : 0.0;

                    uint si = 2u * c;
                    uint elem_lo = base_elem + c * 64 + lane;
                    acc += (dsc[si]     * (float(low4) + hLo) - dmn[si])     * input_data[elem_lo];
                    acc += (dsc[si + 1] * (float(hi4)  + hHi) - dmn[si + 1]) * input_data[elem_lo + 32];
                }
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Q8_0 mat-vec, one 34-byte block per lane: the 32 int8 values are read as eight 32-bit words (block starts are even, so the
    /// bytes are either word-aligned or shifted by exactly 16 bits), converted with <c>bitfieldExtract</c>, and dotted against the
    /// input read as aligned vec4s; the half-precision scale is read once per block. Replaces the one-byte-per-lane kernel
    /// (<see cref="MatVecQ8_0"/>). Same bindings, push constants and dispatch (8 rows x 32 lanes per workgroup). Requires cols % 32 == 0.
    /// </summary>
    internal const string MatVecQ8_0V2 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer InputV  { vec4 in4[]; };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        vec4 i8x4(uint q) {
            return vec4(float(bitfieldExtract(int(q), 0, 8)), float(bitfieldExtract(int(q), 8, 8)),
                        float(bitfieldExtract(int(q), 16, 8)), float(bitfieldExtract(int(q), 24, 8)));
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint lane = tid & 31u;
            uint row = gl_WorkGroupID.x * 8u + (tid >> 5);
            float acc = 0.0;
            if (row < rows) {
                uint nb = cols >> 5;
                uint boff = row * nb * 34u;
                for (uint blk = lane; blk < nb; blk += 32u) {
                    uint b0 = boff + blk * 34u;                       // even
                    uint sw = weights_data[b0 >> 2];
                    float d = unpackHalf2x16((b0 & 2u) != 0u ? (sw >> 16) : (sw & 0xFFFFu)).x;
                    uint o = b0 + 2u;                                 // start of the 32 int8 values, also even
                    uint i0 = o >> 2;
                    uint sh = (o & 2u) * 8u;                          // 0 or 16
                    uint w[9];
                    [[unroll]] for (uint j = 0u; j < 9u; j++) w[j] = (sh == 0u && j == 8u) ? 0u : weights_data[i0 + j];
                    uint ib = blk * 8u;
                    float s = 0.0;
                    [[unroll]] for (uint j = 0u; j < 8u; j++) {
                        uint q = sh == 0u ? w[j] : ((w[j] >> 16) | (w[j + 1u] << 16));
                        s += dot(i8x4(q), in4[ib + j]);
                    }
                    acc += d * s;
                }
            }
            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16u; s > 0u; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0u && row < rows) output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Q4_0 mat-vec, one 18-byte block per lane: the 16 packed bytes are read as four words, low nibbles are elements 0-15 and high
    /// nibbles elements 16-31 (value = (nibble - 8) * d), input read as aligned vec4s. Replaces the one-element-per-lane kernel
    /// (<see cref="MatVecQ4_0"/>). Same bindings, push constants and dispatch. Requires cols % 32 == 0.
    /// </summary>
    internal const string MatVecQ4_0V2 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer InputV  { vec4 in4[]; };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        vec4 nib4(uint q, uint shift) {
            return vec4(float(int((q >> shift) & 0xFu) - 8), float(int((q >> (shift + 8u)) & 0xFu) - 8),
                        float(int((q >> (shift + 16u)) & 0xFu) - 8), float(int((q >> (shift + 24u)) & 0xFu) - 8));
        }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint lane = tid & 31u;
            uint row = gl_WorkGroupID.x * 8u + (tid >> 5);
            float acc = 0.0;
            if (row < rows) {
                uint nb = cols >> 5;
                uint boff = row * nb * 18u;
                for (uint blk = lane; blk < nb; blk += 32u) {
                    uint b0 = boff + blk * 18u;                       // even
                    uint sw = weights_data[b0 >> 2];
                    float d = unpackHalf2x16((b0 & 2u) != 0u ? (sw >> 16) : (sw & 0xFFFFu)).x;
                    uint o = b0 + 2u;
                    uint i0 = o >> 2;
                    uint sh = (o & 2u) * 8u;
                    uint w[5];
                    [[unroll]] for (uint j = 0u; j < 5u; j++) w[j] = (sh == 0u && j == 4u) ? 0u : weights_data[i0 + j];
                    uint ib = blk * 8u;
                    float s = 0.0;
                    [[unroll]] for (uint j = 0u; j < 4u; j++) {
                        uint q = sh == 0u ? w[j] : ((w[j] >> 16) | (w[j + 1u] << 16));
                        s += dot(nib4(q, 0u), in4[ib + j]) + dot(nib4(q, 4u), in4[ib + 4u + j]);
                    }
                    acc += d * s;
                }
            }
            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16u; s > 0u; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0u && row < rows) output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with Q8_0 dequantization.
    /// Each workgroup computes 8 output rows (8 rows × 32 lanes = 256 threads).
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=quantized weights (uint8), 1=input vector (float), 2=output (float).
    ///
    /// Q8_0 block layout (34 bytes per 32 elements):
    ///   [0:2]  FP16 d (block scale)
    ///   [2:34] 32 int8 quantized values
    /// Dequant: value = d * int8. One lane handles one element per block.
    /// Mirrors the CUDA llm_matvec_q8_0 kernel and the CPU DequantQ8_0 path.
    /// </summary>
    internal const string MatVecQ8_0 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }
        int  gInt8(uint b) { int v = int(gByte(b)); return v >= 128 ? v - 256 : v; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 5;            // cols / 32
            uint boff_base = row * num_blocks * 34;

            float acc = 0.0;
            for (uint block = 0; block < num_blocks; block++) {
                uint b0 = boff_base + block * 34;
                float d = unpackHalf2x16(gByte(b0) | (gByte(b0 + 1) << 8)).x;
                int q = gInt8(b0 + 2 + lane);
                acc += d * float(q) * input_data[block * 32 + lane];
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    /// <summary>
    /// Matrix-vector multiply with Q4_0 dequantization.
    /// Each workgroup computes 8 output rows (8 rows × 32 lanes = 256 threads).
    /// Push constants: { uint rows, uint cols }.
    /// Bindings: 0=quantized weights (uint8), 1=input vector (float), 2=output (float).
    ///
    /// Q4_0 block layout (18 bytes per 32 elements):
    ///   [0:2]  FP16 d (block scale)
    ///   [2:18] 16 bytes of packed 4-bit nibbles (two signed nibbles per byte)
    /// Element j (0..15) = low nibble of qs[j]; element j+16 = high nibble of qs[j].
    /// Dequant: value = (nibble - 8) * d. One lane handles one element per block.
    /// Mirrors the CUDA llm_matvec_q4_0 kernel and the CPU DequantQ4_0 path.
    /// </summary>
    internal const string MatVecQ4_0 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define N_ROWS 8
        #define THREADS_PER_ROW 32

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Weights { uint weights_data[]; };
        layout(binding = 1) readonly buffer Input   { float input_data[]; };
        layout(binding = 2) writeonly buffer Output  { float output_data[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint cols;
        };

        shared float sdata[256];

        uint gByte(uint b) { return (weights_data[b >> 2] >> ((b & 3) * 8)) & 0xFF; }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint row_in_wg = tid / THREADS_PER_ROW;
            uint lane = tid % THREADS_PER_ROW;
            uint row = gl_WorkGroupID.x * N_ROWS + row_in_wg;
            if (row >= rows) return;

            uint num_blocks = cols >> 5;            // cols / 32
            uint boff_base = row * num_blocks * 18;

            float acc = 0.0;
            // TWO blocks per iteration. A Q4_0 block has only 16 qs bytes for its 32 elements, so
            // the natural "lane L takes element L" mapping makes lanes L and L+16 read the SAME
            // byte — 32 lanes touch just 16 distinct bytes, half what Q8_0's 32-byte blocks manage,
            // and Q4_0 measured at almost exactly half Q8_0's bandwidth (17.9 vs 31.6 GB/s).
            // Instead each lane owns one byte outright and unpacks BOTH its nibbles, with the wave
            // split across two consecutive blocks: 32 distinct bytes per instruction, and half as
            // many iterations, which also halves the redundant per-lane reload of the block scale
            // d (all 32 lanes were computing the same d from two byte reads every iteration).
            // Byte k of a block holds element k in its low nibble and element k+16 in its high one.
            uint blkHalf = lane >> 4;               // which of the two blocks this lane serves
            uint bidx    = lane & 15;               // byte within that block's 16 qs bytes
            for (uint pair = 0; pair < num_blocks; pair += 2) {
                uint blk = pair + blkHalf;
                if (blk >= num_blocks) continue;    // odd block count: the tail half-wave idles
                uint b0 = boff_base + blk * 18;
                float d = unpackHalf2x16(gByte(b0) | (gByte(b0 + 1) << 8)).x;
                uint qbyte = gByte(b0 + 2 + bidx);
                uint e0 = blk * 32 + bidx;
                acc += d * float(int(qbyte & 0xF) - 8) * input_data[e0];
                acc += d * float(int(qbyte >> 4)  - 8) * input_data[e0 + 16];
            }

            sdata[tid] = acc;
            barrier();
            [[unroll]] for (uint s = 16; s > 0; s >>= 1) {
                if (lane < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            if (lane == 0)
                output_data[row] = sdata[tid];
        }
        """;

    // ================================================================
    //  TurboQuant KV Cache Compression Shaders
    // ================================================================

    /// <summary>
    /// Rotate query vectors for TurboQuant: WHT + sign flip per KV head.
    /// One workgroup per query head. 128 threads per workgroup.
    /// Push constants: { uint num_heads, uint num_kv_heads, uint head_dim }.
    /// Bindings: 0=q_input[num_heads*head_dim], 1=rotated_q[num_heads*head_dim], 2=sign_patterns[num_kv_heads*head_dim].
    /// </summary>
    internal const string TqRotateQuery = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 128) in;

        layout(binding = 0) readonly buffer QIn      { float q_input[]; };
        layout(binding = 1) buffer QOut              { float rotated_q[]; };
        layout(binding = 2) readonly buffer Signs    { float sign_patterns[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
        };

        shared float sdata[128];

        void main() {
            uint h = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads || tid >= head_dim) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint q_off = h * head_dim;
            uint sign_off = kv_head * head_dim;

            // Load query into shared memory
            sdata[tid] = q_input[q_off + tid];
            barrier();

            // In-place WHT butterfly
            [[unroll]] for (uint stride = 64; stride >= 1; stride >>= 1) {
                barrier();
                uint pair = (tid / stride) * (stride * 2) + (tid % stride);
                float a = sdata[pair];
                float b = sdata[pair + stride];
                sdata[pair] = a + b;
                sdata[pair + stride] = a - b;
            }
            barrier();

            // Normalize and apply sign flip
            float scale = 1.0 / sqrt(float(head_dim));
            rotated_q[q_off + tid] = sdata[tid] * scale * sign_patterns[sign_off + tid];
        }
        """;

    /// <summary>
    /// TurboQuant KV cache append: applies WHT + sign flip + quantization,
    /// then packs into 3-bit compressed format.
    /// Workgroup of 128 threads (one per dimension).
    /// Push constants: { uint kv_dim, uint head_dim, uint position, uint max_seq_len, uint num_kv_heads }.
    /// Bindings: 0=k_input[kv_dim], 1=v_input[kv_dim], 2=k_cache_tq[...], 3=v_cache_tq[...],
    ///           4=sign_patterns[num_kv_heads*head_dim], 5=codebook[8], 6=boundaries[7].
    /// Each workgroup handles one KV head.
    /// </summary>
    internal const string TqKvAppend = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 128) in;

        layout(binding = 0) readonly buffer KIn      { float k_input[]; };
        layout(binding = 1) readonly buffer VIn      { float v_input[]; };
        layout(binding = 2) buffer KCacheTQ          { uint k_cache_tq[]; };
        layout(binding = 3) buffer VCacheTQ          { uint v_cache_tq[]; };
        layout(binding = 4) readonly buffer Signs    { float sign_patterns[]; };
        layout(binding = 5) readonly buffer Codebook { float codebook[8]; };
        layout(binding = 6) readonly buffer Bounds   { float boundaries[7]; };

        layout(push_constant) uniform Params {
            uint kv_dim;
            uint head_dim;
            uint position;
            uint max_seq_len;
            uint num_kv_heads;
            uint block_bytes;    // bytes per compressed block (52 for 3-bit d=128)
        };

        shared float sdata[128];  // shared memory for WHT butterfly

        // Walsh-Hadamard transform (in-place butterfly, 128 elements)
        void wht_128() {
            uint tid = gl_LocalInvocationID.x;
            [[unroll]] for (uint stride = 64; stride >= 1; stride >>= 1) {
                barrier();
                uint pair = (tid / stride) * (stride * 2) + (tid % stride);
                float a = sdata[pair];
                float b = sdata[pair + stride];
                sdata[pair] = a + b;
                sdata[pair + stride] = a - b;
            }
            barrier();
            float scale = 1.0 / sqrt(float(head_dim));
            sdata[tid] *= scale;
            barrier();
        }

        // Find quantization bin for a normalized value
        int find_bin(float val) {
            int bin = 0;
            [[unroll]] for (int i = 0; i < 7; i++) {
                if (val >= boundaries[i]) bin = i + 1;
                else break;
            }
            return bin;
        }

        // Quantize shared memory data and write a compressed block to the key cache.
        void quantize_and_pack_k(uint cache_offset) {
            uint tid = gl_LocalInvocationID.x;

            // Compute L2 norm via parallel reduction
            float val = sdata[tid];
            sdata[tid] = val * val;
            barrier();
            [[unroll]] for (uint s = 64; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float norm = sqrt(sdata[0]);

            // Restore and normalize
            barrier();
            sdata[tid] = val;
            barrier();
            float inv_norm = (norm > 0.0) ? (1.0 / norm) : 0.0;
            float normalized = sdata[tid] * inv_norm;

            // Quantize to 3-bit index
            int idx = find_bin(normalized);

            // Thread 0 writes the FP16 norm
            // Pack 3-bit indices into uint array (each uint holds ~10 indices)
            barrier();

            // We store as: [FP16 norm as uint16 in first 2 bytes][48 bytes of packed 3-bit indices]
            // Using uint buffer: first uint has norm in lower 16 bits + first ~10 indices
            // Simpler approach: pack indices into shared memory, then write cooperatively

            // Each thread contributes its 3-bit index. We pack 10 indices per uint (30 bits).
            // 128 indices / 10 = 13 uints (last has 8 indices).
            // But for simplicity and correctness, pack bit-by-bit.

            // Store indices to shared memory
            sdata[tid] = float(idx);
            barrier();

            // Thread 0 writes the entire block
            if (tid == 0) {
                // Write FP16 norm as the first 2 bytes (stored in first uint, low 16 bits)
                uint norm_bits = packHalf2x16(vec2(norm, 0.0));

                // Pack 128 3-bit indices into 48 bytes = 12 uints
                uint packed[13]; // 13 uints = 52 bytes = our block
                packed[0] = norm_bits & 0xFFFFu; // first 2 bytes are norm

                // Pack bits starting at byte offset 2 (bit offset 16 within packed[0])
                uint bit_pos = 16; // start after norm
                for (uint i = 0; i < 128; i++) {
                    uint index3 = uint(sdata[i]) & 0x7u;
                    uint word_idx = bit_pos / 32;
                    uint bit_off = bit_pos % 32;
                    if (i == 0 && word_idx == 0) {
                        packed[word_idx] |= (index3 << bit_off);
                    } else {
                        if (bit_off == 0 && (i == 0 || (bit_pos % 32) == 0))
                            packed[word_idx] = 0;
                        packed[word_idx] |= (index3 << bit_off);
                    }
                    if (bit_off > 29) { // overflow into next uint
                        uint next_word = word_idx + 1;
                        if (bit_off > 29) packed[next_word] |= (index3 >> (32 - bit_off));
                    }
                    bit_pos += 3;
                }

                // Write packed block to cache buffer
                uint base_idx = cache_offset / 4; // uint offset
                uint num_uints = (block_bytes + 3) / 4;
                for (uint w = 0; w < num_uints; w++)
                    k_cache_tq[base_idx + w] = (w < 13) ? packed[w] : 0u;
            }
        }

        // Quantize shared memory data and write a compressed block to the value cache.
        void quantize_and_pack_v(uint cache_offset) {
            uint tid = gl_LocalInvocationID.x;

            float val = sdata[tid];
            sdata[tid] = val * val;
            barrier();
            [[unroll]] for (uint s = 64; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float norm = sqrt(sdata[0]);

            barrier();
            sdata[tid] = val;
            barrier();
            float inv_norm = (norm > 0.0) ? (1.0 / norm) : 0.0;
            float normalized = sdata[tid] * inv_norm;

            int idx = find_bin(normalized);

            barrier();
            sdata[tid] = float(idx);
            barrier();

            if (tid == 0) {
                uint norm_bits = packHalf2x16(vec2(norm, 0.0));
                uint packed[13];
                packed[0] = norm_bits & 0xFFFFu;

                uint bit_pos = 16;
                for (uint i = 0; i < 128; i++) {
                    uint index3 = uint(sdata[i]) & 0x7u;
                    uint word_idx = bit_pos / 32;
                    uint bit_off = bit_pos % 32;
                    if (i == 0 && word_idx == 0) {
                        packed[word_idx] |= (index3 << bit_off);
                    } else {
                        if (bit_off == 0 && (i == 0 || (bit_pos % 32) == 0))
                            packed[word_idx] = 0;
                        packed[word_idx] |= (index3 << bit_off);
                    }
                    if (bit_off > 29) {
                        uint next_word = word_idx + 1;
                        if (bit_off > 29) packed[next_word] |= (index3 >> (32 - bit_off));
                    }
                    bit_pos += 3;
                }

                uint base_idx = cache_offset / 4;
                uint num_uints = (block_bytes + 3) / 4;
                for (uint w = 0; w < num_uints; w++)
                    v_cache_tq[base_idx + w] = (w < 13) ? packed[w] : 0u;
            }
        }

        void main() {
            uint kv_head = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (kv_head >= num_kv_heads || tid >= head_dim) return;

            uint head_offset = kv_head * head_dim;
            uint byte_offset = position * num_kv_heads * block_bytes + kv_head * block_bytes;

            // --- Compress Key ---
            sdata[tid] = k_input[head_offset + tid];
            barrier();
            wht_128();
            // Apply sign flip
            sdata[tid] *= sign_patterns[head_offset + tid];
            barrier();
            quantize_and_pack_k(byte_offset);

            barrier();

            // --- Compress Value ---
            sdata[tid] = v_input[head_offset + tid];
            barrier();
            wht_128();
            sdata[tid] *= sign_patterns[head_offset + tid];
            barrier();
            quantize_and_pack_v(byte_offset);
        }
        """;

    /// <summary>
    /// TurboQuant attention: fused dequant-dot for compressed KV cache.
    /// One workgroup per query head. Tiles over sequence positions.
    /// Handles both compressed (TQ) positions and FP16 recent window.
    ///
    /// Push constants: { uint num_heads, uint num_kv_heads, uint head_dim,
    ///                    uint tq_seq_len, uint fp16_seq_len, uint max_seq_len,
    ///                    uint block_bytes }.
    /// Bindings: 0=Q[num_heads*head_dim], 1=rotated_Q[num_heads*head_dim],
    ///           2=k_cache_tq[...], 3=v_cache_tq[...],
    ///           4=k_cache_fp16[...], 5=v_cache_fp16[...],
    ///           6=output[num_heads*head_dim], 7=codebook[8],
    ///           8=scores_scratch[num_heads * max_seq_len]  (long-context spill).
    ///
    /// Score-storage strategy mirrors the CUDA kernel `llm_tq_attention`:
    ///   • total_seq ≤ MAX_SHARED_SCORES (4096): hot path uses shared memory.
    ///   • total_seq > 4096: spills to `scores_scratch[h*max_seq_len .. +total_seq)`.
    /// The fast path does not touch the scratch buffer, but Vulkan descriptor sets
    /// require it to be bound regardless — the caller passes a 1-float placeholder
    /// when max_seq_len ≤ 4096.
    /// </summary>
    internal const string TqAttention = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q             { float q_data[]; };
        layout(binding = 1) readonly buffer RotQ          { float rotated_q[]; };
        layout(binding = 2) readonly buffer KCacheTQ      { uint k_cache_tq[]; };
        layout(binding = 3) readonly buffer VCacheTQ      { uint v_cache_tq[]; };
        layout(binding = 4) readonly buffer KCacheFP16    { float k_cache_fp16[]; };
        layout(binding = 5) readonly buffer VCacheFP16    { float v_cache_fp16[]; };
        layout(binding = 6) buffer Out                    { float out_data[]; };
        layout(binding = 7) readonly buffer Codebook      { float codebook[8]; };
        layout(binding = 8) buffer ScoresScratch          { float scores_scratch[]; };
        layout(binding = 9) readonly buffer Signs         { float sign_patterns[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint tq_seq_len;      // number of TQ-compressed positions
            uint fp16_seq_len;    // number of FP16 recent positions
            uint max_seq_len;
            uint block_bytes;
        };

        const uint MAX_SHARED_SCORES = 4096u;
        shared float scores[MAX_SHARED_SCORES];
        shared float sdata[256];    // reduction scratch

        float tq_dequant_dot_k(uint block_base_uint, uint kv_head) {
            float dot = 0.0;
            uint q_off = gl_WorkGroupID.x * head_dim;
            for (uint d = 0; d < head_dim; d++) {
                uint bit_pos = 16u + d * 3u;
                uint word_idx = block_base_uint + bit_pos / 32u;
                uint bit_off = bit_pos & 31u;
                uint raw = k_cache_tq[word_idx] >> bit_off;
                if (bit_off > 29u) raw |= k_cache_tq[word_idx + 1u] << (32u - bit_off);
                int idx = int(raw & 0x7u);
                dot += codebook[idx] * rotated_q[q_off + d];
            }
            return dot;
        }

        void main() {
            uint h = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            if (h >= num_heads) return;

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim = num_kv_heads * head_dim;
            float scale = inversesqrt(float(head_dim));
            uint q_off = h * head_dim;
            uint out_off = h * head_dim;
            uint total_seq = tq_seq_len + fp16_seq_len;

            bool use_shared = (total_seq <= MAX_SHARED_SCORES);
            uint scratch_base = h * max_seq_len;

            // ─── Phase 1a: per-position scores for TQ-compressed positions ───
            for (uint t = tid; t < tq_seq_len; t += 256) {
                uint block_byte_off = t * num_kv_heads * block_bytes + kv_head * block_bytes;
                uint block_base_uint = block_byte_off / 4u;

                // FP16 per-block norm packed in first 2 bytes of the block.
                uint norm_word = k_cache_tq[block_base_uint];
                float norm = unpackHalf2x16(norm_word).x;

                float dot = tq_dequant_dot_k(block_base_uint, kv_head);
                float score = dot * norm * scale;
                if (use_shared) scores[t] = score;
                else            scores_scratch[scratch_base + t] = score;
            }

            // ─── Phase 1b: FP16 recent-window positions ───
            for (uint t = tid; t < fp16_seq_len; t += 256) {
                float dot = 0.0;
                uint k_off = t * kv_dim + kv_head * head_dim;
                for (uint d = 0; d < head_dim; d++)
                    dot += q_data[q_off + d] * k_cache_fp16[k_off + d];
                float score = dot * scale;
                if (use_shared) scores[tq_seq_len + t] = score;
                else            scores_scratch[scratch_base + tq_seq_len + t] = score;
            }

            // Pad the shared tail with -inf so the max scan ignores stale slots.
            // The scratch path's scans iterate only [0, total_seq), so no padding needed.
            if (use_shared) {
                for (uint t = total_seq + tid; t < MAX_SHARED_SCORES; t += 256)
                    scores[t] = -1.0/0.0;
            }

            barrier();

            // ─── Phase 2: in-place softmax over [0, total_seq) ───
            // Max.
            float local_max = -1.0/0.0;
            for (uint t = tid; t < total_seq; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                local_max = max(local_max, s);
            }
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
                barrier();
            }
            float max_val = sdata[0];
            barrier();

            // Exp + sum.
            float local_sum = 0.0;
            for (uint t = tid; t < total_seq; t += 256) {
                float s = use_shared ? scores[t] : scores_scratch[scratch_base + t];
                float e = exp(s - max_val);
                if (use_shared) scores[t] = e;
                else            scores_scratch[scratch_base + t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                barrier();
            }
            float inv_sum = 1.0 / sdata[0];
            barrier();

            // Normalize → softmax weight per position.
            for (uint t = tid; t < total_seq; t += 256) {
                if (use_shared) scores[t] *= inv_sum;
                else            scores_scratch[scratch_base + t] *= inv_sum;
            }
            barrier();

            // ─── Phase 3: weighted V sum into output[head, :] ───
            // The TQ V codes are stored ROTATED (TqKvAppend applies WHT·1/sqrt(D)·sign
            // to V), so the compressed-region aggregate is built in the rotated domain,
            // un-rotated ONCE per head (deferred sign flip + inverse WHT — issue #435),
            // then the FP16 recent-window contribution adds on top in the original domain.

            // 3a — compressed-region aggregate in the rotated domain (sdata reused;
            // head_dim ≤ 256 → one slot per output dim).
            for (uint d = tid; d < head_dim; d += 256) {
                float acc = 0.0;
                for (uint t = 0; t < tq_seq_len; t++) {
                    float weight = use_shared ? scores[t] : scores_scratch[scratch_base + t];

                    uint block_byte_off = t * num_kv_heads * block_bytes + kv_head * block_bytes;
                    uint block_base_uint = block_byte_off / 4u;
                    uint norm_word = v_cache_tq[block_base_uint];
                    float norm = unpackHalf2x16(norm_word).x;

                    uint bit_pos = 16u + d * 3u;
                    uint word_idx = block_base_uint + bit_pos / 32u;
                    uint bit_off = bit_pos & 31u;
                    uint raw = v_cache_tq[word_idx] >> bit_off;
                    if (bit_off > 29u) raw |= v_cache_tq[word_idx + 1u] << (32u - bit_off);
                    int idx = int(raw & 0x7u);

                    acc += weight * codebook[idx] * norm;
                }
                sdata[d] = acc;
            }
            barrier();

            // 3b — deferred sign flip + inverse WHT (once per head). v = Hn·D·rot_acc:
            // the per-head sign pattern first, then the normalized WHT (an involution;
            // 1/sqrt(D) folded in at readout below).
            uint sign_off = kv_head * head_dim;
            if (tid < head_dim) sdata[tid] *= sign_patterns[sign_off + tid];
            barrier();
            for (uint stride = head_dim >> 1u; stride >= 1u; stride >>= 1u) {
                if (tid < (head_dim >> 1u)) {
                    uint pair = (tid / stride) * (stride * 2u) + (tid % stride);
                    float a = sdata[pair];
                    float b = sdata[pair + stride];
                    sdata[pair] = a + b;
                    sdata[pair + stride] = a - b;
                }
                barrier();
            }
            // Exact 1/sqrt(D) (not inversesqrt) to mirror the CPU WalshHadamard.Transform
            // normalization this un-rotate inverts — same convention as TqRotateQuery.
            float wht_scale = 1.0 / sqrt(float(head_dim));

            // 3c — FP16 recent-window V contribution (original domain) + output write.
            for (uint d = tid; d < head_dim; d += 256) {
                float sum_val = (tq_seq_len > 0u) ? sdata[d] * wht_scale : 0.0;
                for (uint t = 0; t < fp16_seq_len; t++) {
                    float weight = use_shared
                        ? scores[tq_seq_len + t]
                        : scores_scratch[scratch_base + tq_seq_len + t];
                    uint v_off = t * kv_dim + kv_head * head_dim;
                    sum_val += weight * v_cache_fp16[v_off + d];
                }

                out_data[out_off + d] = sum_val;
            }
        }
        """;

    // ================================================================
    //  DiT / Diffusion Shaders
    // ================================================================

    /// <summary>
    /// Tiled SGEMM: C[M,N] = A[M,K] × B[N,K]^T
    /// A is activations [M rows, K cols], B is weights [N rows, K cols] (row = one output neuron's weights).
    /// Uses 16×16 shared-memory tiles with +1 column padding to avoid bank conflicts.
    ///
    /// Push constants: { uint M, uint N, uint K }.
    /// Bindings: 0=A (readonly), 1=B (readonly), 2=C (writeonly).
    /// Dispatch: (ceil(M/16), ceil(N/16), 1) with local_size=(16,16,1).
    /// </summary>
    internal const string SgemmF32 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

        layout(push_constant) uniform PC {
            uint M;
            uint N;
            uint K;
            uint aOffset;
        } pc;

        layout(binding = 0) readonly  buffer BufA { float a_data[]; };   // [M, K] activations
        layout(binding = 1) readonly  buffer BufB { float b_data[]; };   // [N, K] weights
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };   // [M, N] output

        shared float tileA[32][17]; // 32x16 tile with +1 padding
        shared float tileB[32][17];

        void main() {
            uint tx = gl_LocalInvocationID.x;
            uint ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;

            uint row_base = gl_WorkGroupID.x * 32u;
            uint col_base = gl_WorkGroupID.y * 32u;

            float acc[4][4];
            [[unroll]] for (uint i = 0u; i < 4u; i++)
                [[unroll]] for (uint j = 0u; j < 4u; j++)
                    acc[i][j] = 0.0;

            uint numTiles = (pc.K + 15u) / 16u;

            for (uint t = 0u; t < numTiles; t++) {
                uint k_base = t * 16u;

                // Load tileA [32, 16] using 64 threads (8 elements per thread)
                [[unroll]] for (uint p = 0u; p < 8u; p++) {
                    uint idx = tid * 8u + p;
                    uint r = idx >> 4;
                    uint c = idx & 15u;
                    uint gm = row_base + r;
                    uint gk = k_base + c;
                    tileA[r][c] = (gm < pc.M && gk < pc.K) ? a_data[gm * pc.K + gk + pc.aOffset] : 0.0;
                }

                // Load tileB [32, 16] using 64 threads (8 elements per thread)
                [[unroll]] for (uint p = 0u; p < 8u; p++) {
                    uint idx = tid * 8u + p;
                    uint r = idx >> 4;
                    uint c = idx & 15u;
                    uint gn = col_base + r;
                    uint gk = k_base + c;
                    tileB[r][c] = (gn < pc.N && gk < pc.K) ? b_data[gn * pc.K + gk] : 0.0;
                }

                barrier();

                [[unroll]] for (uint k = 0u; k < 16u; k++) {
                    float a0 = tileA[tx * 4u + 0u][k];
                    float a1 = tileA[tx * 4u + 1u][k];
                    float a2 = tileA[tx * 4u + 2u][k];
                    float a3 = tileA[tx * 4u + 3u][k];

                    float b0 = tileB[ty * 4u + 0u][k];
                    float b1 = tileB[ty * 4u + 1u][k];
                    float b2 = tileB[ty * 4u + 2u][k];
                    float b3 = tileB[ty * 4u + 3u][k];

                    acc[0][0] += a0 * b0;  acc[0][1] += a0 * b1;  acc[0][2] += a0 * b2;  acc[0][3] += a0 * b3;
                    acc[1][0] += a1 * b0;  acc[1][1] += a1 * b1;  acc[1][2] += a1 * b2;  acc[1][3] += a1 * b3;
                    acc[2][0] += a2 * b0;  acc[2][1] += a2 * b1;  acc[2][2] += a2 * b2;  acc[2][3] += a2 * b3;
                    acc[3][0] += a3 * b0;  acc[3][1] += a3 * b1;  acc[3][2] += a3 * b2;  acc[3][3] += a3 * b3;
                }

                barrier();
            }

            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    uint out_r = row_base + tx * 4u + i;
                    uint out_c = col_base + ty * 4u + j;
                    if (out_r < pc.M && out_c < pc.N)
                        c_data[out_r * pc.N + out_c] = acc[i][j];
                }
            }
        }
        """;

    /// <summary>
    /// <see cref="SgemmF16"/> with the weights left in GGUF block-quantized form (Q3_K / Q4_K,
    /// 256-element super-blocks, raw bytes bound as <c>uint[]</c>): the weight-tile load decodes each
    /// element straight into the FP32 LDS tile, so each weight is dequantized once per 128 activation
    /// rows and never exists as FP16/FP32 in device memory. Everything else -- 128x256 tile, 512
    /// threads, 8x8 accumulators, dispatch (ceil(M/128), ceil(N/256)) -- is the earlier fp32 one; see SgemmTileBody for the picture models' kernel.
    /// Decoders follow ggml's <c>dequantize_row_q3_K</c>/<c>dequantize_row_q4_K</c>.
    /// Requires K % 256 == 0. Push constants { M, N, K, aOffset }. Bindings: 0=A fp32, 1=B raw, 2=C fp32.
    /// </summary>
    private const string SgemmQHead = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 16, local_size_y = 32, local_size_z = 1) in;

        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;

        layout(binding = 0) readonly  buffer BufA { float a_data[]; };
        layout(binding = 1) readonly  buffer BufB { uint  b_u32[]; };
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };
        layout(binding = 0) readonly  buffer BufAVec { vec4 a_vec4[]; };

        shared vec4 tileA4[32][32];
        shared vec4 tileB4[32][64];

        uint rb(uint off) { return (b_u32[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu; }
        float rh(uint off) { return unpackHalf2x16(rb(off) | (rb(off + 1u) << 8)).x; }
        // 4 bytes at an arbitrary (possibly unaligned: Q3_K blocks are 110 bytes) offset.
        uint rw(uint off)
        {
            uint lo = b_u32[off >> 2];
            uint sh = (off & 3u) * 8u;
            return sh == 0u ? lo : (lo >> sh) | (b_u32[(off >> 2) + 1u] << (32u - sh));
        }

        """;

    private const string SgemmQ4KDecode = """
        #define QBLOCK_BYTES 144u
        // Q4_K: half d, half dmin, uint8 scales[12], uint8 qs[128].
        float dq(uint row, uint k) {
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint c = j >> 6;
            bool hi = (j & 63u) >= 32u;
            uint is_ = 2u * c + (hi ? 1u : 0u);
            uint s = base + 4u;
            uint sc, m;
            if (is_ < 4u) { sc = rb(s + is_) & 63u; m = rb(s + is_ + 4u) & 63u; }
            else {
                sc = (rb(s + is_ + 4u) & 0xFu) | ((rb(s + is_ - 4u) >> 6) << 4);
                m  = (rb(s + is_ + 4u) >> 4)   | ((rb(s + is_) >> 6) << 4);
            }
            uint q = rb(base + 16u + c * 32u + (j & 31u));
            uint nib = hi ? (q >> 4) : (q & 0xFu);
            return rh(base) * float(sc) * float(nib) - rh(base + 2u) * float(m);
        }

        // 4 consecutive elements k..k+3 (k % 4 == 0): always in one 32-element sub-block, so the
        // scale/min and d/dmin are decoded once and the 4 quant bytes come from one 32-bit read.
        vec4 dq4(uint row, uint k) {
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint c = j >> 6;
            bool hi = (j & 63u) >= 32u;
            uint is_ = 2u * c + (hi ? 1u : 0u);
            uint s = base + 4u;
            uint sc, m;
            if (is_ < 4u) { sc = rb(s + is_) & 63u; m = rb(s + is_ + 4u) & 63u; }
            else {
                sc = (rb(s + is_ + 4u) & 0xFu) | ((rb(s + is_ - 4u) >> 6) << 4);
                m  = (rb(s + is_ + 4u) >> 4)   | ((rb(s + is_) >> 6) << 4);
            }
            vec2 dd = unpackHalf2x16(rw(base));
            float d1 = dd.x * float(sc), m1 = dd.y * float(m);
            uint q = rw(base + 16u + c * 32u + (j & 31u));
            uvec4 b = uvec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24);
            uvec4 nib = hi ? (b >> 4) : (b & 0xFu);
            return d1 * vec4(nib) - m1;
        }

        // 16 consecutive elements k..k+15 (k % 16 == 0): half of one 32-element sub-block, so one
        // scale/min decode serves all 16 (the tile load uses 2 threads per 32-wide row slice).
        void dq16(uint row, uint k, out vec4 v[4]) {
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint c = j >> 6;
            bool hi = (j & 63u) >= 32u;
            uint is_ = 2u * c + (hi ? 1u : 0u);
            uint s = base + 4u;
            uint sc, m;
            if (is_ < 4u) { sc = rb(s + is_) & 63u; m = rb(s + is_ + 4u) & 63u; }
            else {
                sc = (rb(s + is_ + 4u) & 0xFu) | ((rb(s + is_ - 4u) >> 6) << 4);
                m  = (rb(s + is_ + 4u) >> 4)   | ((rb(s + is_) >> 6) << 4);
            }
            vec2 dd = unpackHalf2x16(rw(base));
            float d1 = dd.x * float(sc), m1 = dd.y * float(m);
            uint qo = base + 16u + c * 32u + (j & 31u);
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint q = rw(qo + 4u * i);
                uvec4 b = uvec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24);
                v[i] = d1 * vec4(hi ? (b >> 4) : (b & 0xFu)) - m1;
            }
        }

        // Even K-step (low nibbles of a 64-element chunk) also decodes the high nibbles of the same
        // 32 quant bytes into `stash`; the following odd step stores them with no memory read.
        void kscale(uint s, uint is_, out uint sc, out uint m) {
            if (is_ < 4u) { sc = rb(s + is_) & 63u; m = rb(s + is_ + 4u) & 63u; }
            else {
                sc = (rb(s + is_ + 4u) & 0xFu) | ((rb(s + is_ - 4u) >> 6) << 4);
                m  = (rb(s + is_ + 4u) >> 4)   | ((rb(s + is_) >> 6) << 4);
            }
        }
        void dq16s(uint row, uint k, out vec4 v[4], inout vec4 stash[4], bool odd) {
            if (odd) { v = stash; return; }
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint c = j >> 6;
            uint sc0, m0, sc1, m1s;
            kscale(base + 4u, 2u * c, sc0, m0);
            kscale(base + 4u, 2u * c + 1u, sc1, m1s);
            vec2 dd = unpackHalf2x16(rw(base));
            float dlo = dd.x * float(sc0), mlo = dd.y * float(m0);
            float dhi = dd.x * float(sc1), mhi = dd.y * float(m1s);
            uint qo = base + 16u + c * 32u + (j & 31u);
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint q = rw(qo + 4u * i);
                uvec4 b = uvec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24);
                v[i] = dlo * vec4(b & 0xFu) - mlo;
                stash[i] = dhi * vec4(b >> 4) - mhi;
            }
        }

        """;

    private const string SgemmQ5KDecode = """
        #define QBLOCK_BYTES 176u
        // Q5_K: half d, half dmin, uint8 scales[12] (Q4_K packing), uint8 qh[32], uint8 qs[128].
        // Element j: 4-bit nibble as Q4_K, plus 16 * bit (2c + hi) of qh[j % 32].
        void q5params(uint row, uint k, out uint base, out uint c, out bool hi, out float d1, out float m1) {
            base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            c = j >> 6;
            hi = (j & 63u) >= 32u;
            uint is_ = 2u * c + (hi ? 1u : 0u);
            uint s = base + 4u;
            uint sc, m;
            if (is_ < 4u) { sc = rb(s + is_) & 63u; m = rb(s + is_ + 4u) & 63u; }
            else {
                sc = (rb(s + is_ + 4u) & 0xFu) | ((rb(s + is_ - 4u) >> 6) << 4);
                m  = (rb(s + is_ + 4u) >> 4)   | ((rb(s + is_) >> 6) << 4);
            }
            vec2 dd = unpackHalf2x16(rw(base));
            d1 = dd.x * float(sc);
            m1 = dd.y * float(m);
        }
        float dq(uint row, uint k) {
            uint base, c; bool hi; float d1, m1;
            q5params(row, k, base, c, hi, d1, m1);
            uint l = k & 31u;
            uint q = rb(base + 48u + c * 32u + l);
            uint nib = hi ? (q >> 4) : (q & 0xFu);
            uint h = (rb(base + 16u + l) >> (2u * c + (hi ? 1u : 0u))) & 1u;
            return d1 * float(nib + 16u * h) - m1;
        }
        vec4 dq4(uint row, uint k) {
            uint base, c; bool hi; float d1, m1;
            q5params(row, k, base, c, hi, d1, m1);
            uint l = k & 31u;
            uint q = rw(base + 48u + c * 32u + l);
            uint hb = rw(base + 16u + l);
            uvec4 b = uvec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24);
            uvec4 nib = hi ? (b >> 4) : (b & 0xFu);
            uint sh = 2u * c + (hi ? 1u : 0u);
            uvec4 h = (uvec4(hb, hb >> 8, hb >> 16, hb >> 24) >> sh) & 1u;
            return d1 * vec4(nib + 16u * h) - m1;
        }
        void dq16(uint row, uint k, out vec4 v[4]) {
            uint base, c; bool hi; float d1, m1;
            q5params(row, k, base, c, hi, d1, m1);
            uint l = k & 31u;
            uint sh = 2u * c + (hi ? 1u : 0u);
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint q = rw(base + 48u + c * 32u + l + 4u * i);
                uint hb = rw(base + 16u + l + 4u * i);
                uvec4 b = uvec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24);
                uvec4 nib = hi ? (b >> 4) : (b & 0xFu);
                uvec4 h = (uvec4(hb, hb >> 8, hb >> 16, hb >> 24) >> sh) & 1u;
                v[i] = d1 * vec4(nib + 16u * h) - m1;
            }
        }

        void kscale5(uint s, uint is_, out uint sc, out uint m) {
            if (is_ < 4u) { sc = rb(s + is_) & 63u; m = rb(s + is_ + 4u) & 63u; }
            else {
                sc = (rb(s + is_ + 4u) & 0xFu) | ((rb(s + is_ - 4u) >> 6) << 4);
                m  = (rb(s + is_ + 4u) >> 4)   | ((rb(s + is_) >> 6) << 4);
            }
        }
        void dq16s(uint row, uint k, out vec4 v[4], inout vec4 stash[4], bool odd) {
            if (odd) { v = stash; return; }
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint c = j >> 6;
            uint l = j & 31u;
            uint sc0, m0, sc1, m1s;
            kscale5(base + 4u, 2u * c, sc0, m0);
            kscale5(base + 4u, 2u * c + 1u, sc1, m1s);
            vec2 dd = unpackHalf2x16(rw(base));
            float dlo = dd.x * float(sc0), mlo = dd.y * float(m0);
            float dhi = dd.x * float(sc1), mhi = dd.y * float(m1s);
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint q = rw(base + 48u + c * 32u + l + 4u * i);
                uint hb = rw(base + 16u + l + 4u * i);
                uvec4 b = uvec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24);
                uvec4 h = uvec4(hb, hb >> 8, hb >> 16, hb >> 24) >> (2u * c);
                v[i] = dlo * vec4((b & 0xFu) + 16u * (h & 1u)) - mlo;
                stash[i] = dhi * vec4((b >> 4) + 16u * ((h >> 1) & 1u)) - mhi;
            }
        }

        """;

    private const string SgemmQ6KDecode = """
        // Q6_K (210 bytes / 256 elements): uint8 ql[128] (low 4 bits), uint8 qh[64] (high 2 bits), int8 scales[16], half d at byte 208.
        // Element e = 128 n + 32 g + l (n = half 0..1, g = group 0..3, l = 0..31): q = ((g < 2 ? ql[64 n + l + 32 (g & 1)] & 0xF
        // : ql[64 n + l + 32 (g & 1)] >> 4) | (((qh[32 n + l] >> 2 g) & 3) << 4)) - 32; value = d * scales[8 n + l / 16 + 2 g] * q
        // (ggml's dequantize_row_q6_K). 16 consecutive elements starting at k % 16 == 0 share one (n, g) and one scale.
        void q6params(uint row, uint k, out uint low, out uint high, out uint g, out float d) {
            uint base = (row * (pc.K >> 8) + (k >> 8)) * 210u;
            uint n = (k & 255u) >> 7, l = k & 31u;
            g = (k >> 5) & 3u;
            low = base + 64u * n + l + 32u * (g & 1u);
            high = base + 128u + 32u * n + l;
            d = rh(base + 208u) * float(int(rb(base + 192u + 8u * n + (l >> 4) + 2u * g) << 24) >> 24);
        }
        vec4 q6vec(uint low, uint high, uint g, float d) {
            uint q = ((rw(low) >> (g < 2u ? 0u : 4u)) & 0x0F0F0F0Fu) | (((rw(high) >> (2u * g)) & 0x03030303u) << 4);
            return d * (vec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24) - 32.0);
        }
        vec4 dq4(uint row, uint k) {
            uint low, high, g; float d;
            q6params(row, k, low, high, g, d);
            return q6vec(low, high, g, d);
        }
        void dq16(uint row, uint k, out vec4 v[4]) {
            uint low, high, g; float d;
            q6params(row, k, low, high, g, d);
            [[unroll]] for (uint i = 0u; i < 4u; i++) v[i] = q6vec(low + 4u * i, high + 4u * i, g, d);
        }
        // Same contract as the Q4_K/Q5_K decoders' stash variant; Q6_K just decodes directly every call.
        void dq16s(uint row, uint k, out vec4 v[4], inout vec4 stash[4], bool odd) { dq16(row, k, v); }

        """;

    private const string SgemmQ80Decode = """
        // Q8_0: 34 bytes per 32 elements: half d, int8 qs[32]; value = d * q (ggml's dequantize_row_q8_0).
        uint q80base(uint row, uint k) { return (row * (pc.K >> 5) + (k >> 5)) * 34u; }
        vec4 q80vec(uint off, float d) { uint q = rw(off); return d * vec4(ivec4(int(q << 24), int(q << 16), int(q << 8), int(q)) >> 24); }
        vec4 dq4(uint row, uint k) {
            uint base = q80base(row, k);
            return q80vec(base + 2u + (k & 31u), rh(base));
        }
        void dq16(uint row, uint k, out vec4 v[4]) {
            uint base = q80base(row, k);
            float d = rh(base);
            [[unroll]] for (uint i = 0u; i < 4u; i++) v[i] = q80vec(base + 2u + (k & 31u) + 4u * i, d);
        }
        void dq16s(uint row, uint k, out vec4 v[4], inout vec4 stash[4], bool odd) { dq16(row, k, v); }

        """;

    private const string SgemmQ40Decode = """
        // Q4_0: 18 bytes per 32 elements: half d, uint8 qs[16]. Element j < 16 is the low 4 bits of qs[j], element j + 16 the high 4;
        // value = d * (q - 8) (ggml's dequantize_row_q4_0).
        uint q40base(uint row, uint k) { return (row * (pc.K >> 5) + (k >> 5)) * 18u; }
        vec4 q40vec(uint q, bool hi, float d) {
            uvec4 b = uvec4(q & 0xFFu, (q >> 8) & 0xFFu, (q >> 16) & 0xFFu, q >> 24);
            return d * (vec4(hi ? (b >> 4) : (b & 0xFu)) - 8.0);
        }
        vec4 dq4(uint row, uint k) {
            uint base = q40base(row, k);
            return q40vec(rw(base + 2u + (k & 15u)), (k & 16u) != 0u, unpackHalf2x16(rw(base)).x);
        }
        void dq16(uint row, uint k, out vec4 v[4]) {
            uint base = q40base(row, k);
            float d = unpackHalf2x16(rw(base)).x;
            [[unroll]] for (uint i = 0u; i < 4u; i++) v[i] = q40vec(rw(base + 2u + 4u * i), (k & 16u) != 0u, d);
        }
        void dq16s(uint row, uint k, out vec4 v[4], inout vec4 stash[4], bool odd) { dq16(row, k, v); }

        """;

    private const string SgemmQ3KDecode = """
        #define QBLOCK_BYTES 110u
        // Q3_K: uint8 hmask[32], uint8 qs[64], uint8 scales[12] (16 packed 6-bit), half d.
        float dq(uint row, uint k) {
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint n = j >> 7;
            uint r = j & 127u;
            uint jj = r >> 5;
            uint l32 = r & 31u;
            uint is_ = n * 8u + jj * 2u + (l32 >= 16u ? 1u : 0u);
            uint i4 = is_ & 3u, grp = is_ >> 2;
            uint low = (rb(base + 96u + i4 + 4u * (grp & 1u)) >> ((grp >> 1) * 4u)) & 0xFu;
            uint high = (rb(base + 104u + i4) >> (2u * grp)) & 3u;
            int sc = int(low | (high << 4)) - 32;
            uint q2 = (rb(base + 32u + n * 32u + l32) >> (2u * jj)) & 3u;
            bool hbit = ((rb(base + l32) >> (n * 4u + jj)) & 1u) != 0u;
            return rh(base + 108u) * float(sc) * float(int(q2) - (hbit ? 0 : 4));
        }

        // 4 consecutive elements k..k+3 (k % 4 == 0): same 16-element scale group, same shift and
        // high-bit, so the scale is decoded once and qs/hmask each come from one 32-bit read.
        vec4 dq4(uint row, uint k) {
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint n = j >> 7;
            uint r = j & 127u;
            uint jj = r >> 5;
            uint l32 = r & 31u;
            uint is_ = n * 8u + jj * 2u + (l32 >= 16u ? 1u : 0u);
            uint i4 = is_ & 3u, grp = is_ >> 2;
            uint low = (rb(base + 96u + i4 + 4u * (grp & 1u)) >> ((grp >> 1) * 4u)) & 0xFu;
            uint high = (rb(base + 104u + i4) >> (2u * grp)) & 3u;
            float dl = rh(base + 108u) * float(int(low | (high << 4)) - 32);
            uint q = rw(base + 32u + n * 32u + l32);
            uint h = rw(base + l32);
            uint sh = 2u * jj, hb = n * 4u + jj;
            ivec4 q2 = ivec4((uvec4(q, q >> 8, q >> 16, q >> 24) >> sh) & 3u);
            ivec4 hv = ivec4((uvec4(h, h >> 8, h >> 16, h >> 24) >> hb) & 1u);
            return dl * vec4(q2 - (1 - hv) * 4);
        }

        // 16 consecutive elements k..k+15 (k % 16 == 0): exactly one 16-element scale group.
        void dq16(uint row, uint k, out vec4 v[4]) {
            uint base = row * ((pc.K >> 8) * QBLOCK_BYTES) + (k >> 8) * QBLOCK_BYTES;
            uint j = k & 255u;
            uint n = j >> 7;
            uint r = j & 127u;
            uint jj = r >> 5;
            uint l32 = r & 31u;
            uint is_ = n * 8u + jj * 2u + (l32 >= 16u ? 1u : 0u);
            uint i4 = is_ & 3u, grp = is_ >> 2;
            uint low = (rb(base + 96u + i4 + 4u * (grp & 1u)) >> ((grp >> 1) * 4u)) & 0xFu;
            uint high = (rb(base + 104u + i4) >> (2u * grp)) & 3u;
            float dl = rh(base + 108u) * float(int(low | (high << 4)) - 32);
            uint sh = 2u * jj, hb = n * 4u + jj;
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint q = rw(base + 32u + n * 32u + l32 + 4u * i);
                uint h = rw(base + l32 + 4u * i);
                ivec4 q2 = ivec4((uvec4(q, q >> 8, q >> 16, q >> 24) >> sh) & 3u);
                ivec4 hv = ivec4((uvec4(h, h >> 8, h >> 16, h >> 24) >> hb) & 1u);
                v[i] = dl * vec4(q2 - (1 - hv) * 4);
            }
        }

        void dq16s(uint row, uint k, out vec4 v[4], inout vec4 stash[4], bool odd) { dq16(row, k, v); }

        """;

    private const string SgemmQBody = """
        void main() {
            uint tx = gl_LocalInvocationID.x;
            uint ty = gl_LocalInvocationID.y;
            uint tid = ty * 16u + tx;
            uint row_base = gl_WorkGroupID.x * 128u;
            uint col_base = gl_WorkGroupID.y * 256u;

            float acc[8][8];
            [[unroll]] for (uint i = 0u; i < 8u; i++)
                [[unroll]] for (uint j = 0u; j < 8u; j++)
                    acc[i][j] = 0.0;

            uint numTiles = pc.K / 32u;
            vec4 stash[4];
            bool vecOk = (pc.aOffset & 3u) == 0u;

            for (uint t = 0u; t < numTiles; t++) {
                uint k_base = t * 32u;
                [[unroll]] for (uint p = 0u; p < 2u; p++) {
                    uint idx = tid + p * 512u;
                    uint r = idx >> 3;
                    uint c4 = (idx & 7u) << 2;
                    uint gm = row_base + r;
                    uint gk = k_base + c4;
                    vec4 v = gm < pc.M ? loadA(gm, gk, vecOk) : vec4(0.0);
                    tileA4[c4 + 0u][r >> 2u][r & 3u] = v.x;
                    tileA4[c4 + 1u][r >> 2u][r & 3u] = v.y;
                    tileA4[c4 + 2u][r >> 2u][r & 3u] = v.z;
                    tileA4[c4 + 3u][r >> 2u][r & 3u] = v.w;
                }
                {
                    // 256 rows x 2 halves = 512 threads: each decodes 16 consecutive weights of one
                    // row with a single scale decode (was 8 threads x 4 elements, each re-decoding
                    // the same scale).
                    uint r = tid >> 1;
                    uint half16 = (tid & 1u) * 16u;
                    uint gn = col_base + r;
                    vec4 v[4];
                    if (gn < pc.N) dq16s(gn, k_base + half16, v, stash, (t & 1u) == 1u);
                    else { v[0] = vec4(0.0); v[1] = vec4(0.0); v[2] = vec4(0.0); v[3] = vec4(0.0); }
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        uint kc = half16 + i * 4u;
                        tileB4[kc + 0u][r >> 2u][r & 3u] = v[i].x;
                        tileB4[kc + 1u][r >> 2u][r & 3u] = v[i].y;
                        tileB4[kc + 2u][r >> 2u][r & 3u] = v[i].z;
                        tileB4[kc + 3u][r >> 2u][r & 3u] = v[i].w;
                    }
                }
                barrier();

                [[dont_unroll]] for (uint k0 = 0u; k0 < 32u; k0 += 8u)
                [[unroll]] for (uint kk = 0u; kk < 8u; kk++) {
                    uint k = k0 + kk;
                    vec4 a0 = tileA4[k][tx * 2u + 0u];
                    vec4 a1 = tileA4[k][tx * 2u + 1u];
                    vec4 b0 = tileB4[k][ty * 2u + 0u];
                    vec4 b1 = tileB4[k][ty * 2u + 1u];
                    float av[8] = float[8](a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
                    float bw[8] = float[8](b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w);
                    [[unroll]] for (uint i = 0u; i < 8u; i++)
                        [[unroll]] for (uint j = 0u; j < 8u; j++)
                            acc[i][j] += av[i] * bw[j];
                }
                barrier();
            }

            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                uint out_r = row_base + tx * 8u + i;
                if (out_r >= pc.M) continue;
                [[unroll]] for (uint j = 0u; j < 8u; j++) {
                    uint out_c = col_base + ty * 8u + j;
                    if (out_c < pc.N)
                        c_data[out_r * pc.N + out_c] = acc[i][j];
                }
            }
        }
        """;

    // Activation-row loaders for the tiled bodies: plain A[M,K], or the SiLU-gated A[M,2K] (silu(A[:, :K]) * A[:, K:]). Zero past K.
    private const string SgemmQLoadPlain = """
        float a1(uint o, uint k) { return k < pc.K ? a_data[o] : 0.0; }
        vec4 loadA(uint gm, uint gk, bool vecOk) {
            uint o = gm * pc.K + gk + pc.aOffset;
            if (vecOk && gk + 4u <= pc.K) return a_vec4[o >> 2];
            return vec4(a1(o, gk), a1(o + 1u, gk + 1u), a1(o + 2u, gk + 2u), a1(o + 3u, gk + 3u));
        }

        """;

    private const string SgemmQLoadSiluGate = """
        float a1(uint o, uint k) { return k < pc.K ? a_data[o] : 0.0; }
        vec4 loadA(uint gm, uint gk, bool vecOk) {
            uint o = gm * pc.K * 2u + gk + pc.aOffset;
            vec4 g, v;
            if (vecOk && gk + 4u <= pc.K) { g = a_vec4[o >> 2]; v = a_vec4[(o + pc.K) >> 2]; }
            else {
                g = vec4(a1(o, gk), a1(o + 1u, gk + 1u), a1(o + 2u, gk + 2u), a1(o + 3u, gk + 3u));
                o += pc.K;
                v = vec4(a1(o, gk), a1(o + 1u, gk + 1u), a1(o + 2u, gk + 2u), a1(o + 3u, gk + 3u));
            }
            return g / (vec4(1.0) + exp(-g)) * v;
        }

        """;

    internal const string SgemmQ4K = SgemmQHead + SgemmQ4KDecode + SgemmQLoadPlain + SgemmQBody;
    internal const string SgemmQ40 = SgemmQHead + SgemmQ40Decode + SgemmQLoadPlain + SgemmQBody;
    internal const string SgemmSiluGateQ40 = SgemmQHead + SgemmQ40Decode + SgemmQLoadSiluGate + SgemmQBody;
    internal const string SgemmQ3K = SgemmQHead + SgemmQ3KDecode + SgemmQLoadPlain + SgemmQBody;
    internal const string SgemmSiluGateQ4K = SgemmQHead + SgemmQ4KDecode + SgemmQLoadSiluGate + SgemmQBody;
    internal const string SgemmSiluGateQ3K = SgemmQHead + SgemmQ3KDecode + SgemmQLoadSiluGate + SgemmQBody;
    internal const string SgemmQ5K = SgemmQHead + SgemmQ5KDecode + SgemmQLoadPlain + SgemmQBody;
    internal const string SgemmSiluGateQ5K = SgemmQHead + SgemmQ5KDecode + SgemmQLoadSiluGate + SgemmQBody;
    internal const string SgemmSiluGateQ6K = SgemmQHead + SgemmQ6KDecode + SgemmQLoadSiluGate + SgemmQBody;
    internal const string SgemmSiluGateQ80 = SgemmQHead + SgemmQ80Decode + SgemmQLoadSiluGate + SgemmQBody;
    // Small-M quantized GEMM (M up to a few dozen rows, e.g. a text stream of 5-12 tokens next to a 1024-token image
    // stream). Same decode and K loop as SgemmQ*, but the workgroup tile is
    // 16 activation rows x 64 weight rows (8x16 = 128 threads, a 2x4 register tile per thread) instead of 128 x 256 (512 threads, 8x8), so a 12-row product
    // no longer pays for a 128-row tile. Dispatch (ceil(M/16), ceil(N/64)); push constants and bindings are unchanged.
    private const string SgemmQSmallHead = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 8, local_size_y = 16, local_size_z = 1) in;

        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;

        layout(binding = 0) readonly  buffer BufA { float a_data[]; };
        layout(binding = 1) readonly  buffer BufB { uint  b_u32[]; };
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };
        layout(binding = 0) readonly  buffer BufAVec { vec4 a_vec4[]; };

        shared vec4 tileA4[32][4];
        shared vec4 tileB4[32][16];

        uint rb(uint off) { return (b_u32[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu; }
        float rh(uint off) { return unpackHalf2x16(rb(off) | (rb(off + 1u) << 8)).x; }
        // 4 bytes at an arbitrary (possibly unaligned: Q3_K blocks are 110 bytes) offset.
        uint rw(uint off)
        {
            uint lo = b_u32[off >> 2];
            uint sh = (off & 3u) * 8u;
            return sh == 0u ? lo : (lo >> sh) | (b_u32[(off >> 2) + 1u] << (32u - sh));
        }

        """;

    private const string SgemmQSmallBody = """
        void main() {
            uint tx = gl_LocalInvocationID.x;   // 0..7: pair of activation rows
            uint ty = gl_LocalInvocationID.y;   // 0..15: group of 4 weight rows
            uint tid = ty * 8u + tx;            // 0..127
            uint row_base = gl_WorkGroupID.x * 16u;
            uint col_base = gl_WorkGroupID.y * 64u;

            float acc[2][4];
            [[unroll]] for (uint i = 0u; i < 2u; i++)
                [[unroll]] for (uint j = 0u; j < 4u; j++)
                    acc[i][j] = 0.0;

            uint numTiles = pc.K / 32u;
            vec4 stash[4];
            bool vecOk = (pc.aOffset & 3u) == 0u;

            for (uint t = 0u; t < numTiles; t++) {
                uint k_base = t * 32u;
                {
                    // 16 activation rows x 32 K = 128 vec4: one per thread.
                    uint r = tid >> 3;
                    uint c4 = (tid & 7u) << 2;
                    uint gm = row_base + r;
                    uint gk = k_base + c4;
                    vec4 v = gm < pc.M ? loadA(gm, gk, vecOk) : vec4(0.0);
                    tileA4[c4 + 0u][r >> 2u][r & 3u] = v.x;
                    tileA4[c4 + 1u][r >> 2u][r & 3u] = v.y;
                    tileA4[c4 + 2u][r >> 2u][r & 3u] = v.z;
                    tileA4[c4 + 3u][r >> 2u][r & 3u] = v.w;
                }
                {
                    // 64 weight rows x 2 halves = 128 threads, each decoding 16 consecutive weights of one row
                    // with a single scale decode (same as the large kernel).
                    uint r = tid >> 1;
                    uint half16 = (tid & 1u) * 16u;
                    uint gn = col_base + r;
                    vec4 v[4];
                    if (gn < pc.N) dq16s(gn, k_base + half16, v, stash, (t & 1u) == 1u);
                    else { v[0] = vec4(0.0); v[1] = vec4(0.0); v[2] = vec4(0.0); v[3] = vec4(0.0); }
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        uint kc = half16 + i * 4u;
                        tileB4[kc + 0u][r >> 2u][r & 3u] = v[i].x;
                        tileB4[kc + 1u][r >> 2u][r & 3u] = v[i].y;
                        tileB4[kc + 2u][r >> 2u][r & 3u] = v[i].z;
                        tileB4[kc + 3u][r >> 2u][r & 3u] = v[i].w;
                    }
                }
                barrier();

                [[dont_unroll]] for (uint k0 = 0u; k0 < 32u; k0 += 8u)
                [[unroll]] for (uint kk = 0u; kk < 8u; kk++) {
                    uint k = k0 + kk;
                    vec4 a4 = tileA4[k][tx >> 1u];                 // rows 4*(tx>>1) .. +3
                    float a0 = (tx & 1u) == 0u ? a4.x : a4.z;      // row 2*tx
                    float a1 = (tx & 1u) == 0u ? a4.y : a4.w;      // row 2*tx + 1
                    vec4 b = tileB4[k][ty];                        // weight rows 4*ty .. +3
                    acc[0][0] += a0 * b.x; acc[0][1] += a0 * b.y; acc[0][2] += a0 * b.z; acc[0][3] += a0 * b.w;
                    acc[1][0] += a1 * b.x; acc[1][1] += a1 * b.y; acc[1][2] += a1 * b.z; acc[1][3] += a1 * b.w;
                }
                barrier();
            }

            [[unroll]] for (uint i = 0u; i < 2u; i++) {
                uint out_r = row_base + tx * 2u + i;
                if (out_r >= pc.M) continue;
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    uint out_c = col_base + ty * 4u + j;
                    if (out_c < pc.N)
                        c_data[out_r * pc.N + out_c] = acc[i][j];
                }
            }
        }
        """;

    internal const string SgemmQ40Small = SgemmQSmallHead + SgemmQ40Decode + SgemmQLoadPlain + SgemmQSmallBody;
    internal const string SgemmQ3KSmall = SgemmQSmallHead + SgemmQ3KDecode + SgemmQLoadPlain + SgemmQSmallBody;
    internal const string SgemmQ4KSmall = SgemmQSmallHead + SgemmQ4KDecode + SgemmQLoadPlain + SgemmQSmallBody;
    internal const string SgemmQ5KSmall = SgemmQSmallHead + SgemmQ5KDecode + SgemmQLoadPlain + SgemmQSmallBody;
    internal const string SgemmQ6K = SgemmQHead + SgemmQ6KDecode + SgemmQLoadPlain + SgemmQBody;
    internal const string SgemmQ6KSmall = SgemmQSmallHead + SgemmQ6KDecode + SgemmQLoadPlain + SgemmQSmallBody;
    internal const string SgemmQ80 = SgemmQHead + SgemmQ80Decode + SgemmQLoadPlain + SgemmQBody;
    internal const string SgemmQ80Small = SgemmQSmallHead + SgemmQ80Decode + SgemmQLoadPlain + SgemmQSmallBody;

    // One tiled GEMM for the picture, video and audio networks: C[M,N] = A[M,K] x B[N,K]^T, A and C fp32, B in any stored form.
    // A shader is <precision> + SgemmTileHead + <weight decoder> + <activation loader> + SgemmTileBody.
    //  - 64x128 output tiles, 256 invocations, 4x8 outputs each: 288 rows cost 5 tiles of 64 instead of 3 of 128, and shared memory is
    //    12 KB in half precision (the earlier 128x256 kernels used 48 KB, over the 32 KB some drivers report as their limit).
    //  - Half precision: tiles and products are fp16 (two products per lane where the hardware packs them); each 32-weight step is summed
    //    in fp16 and added to an fp32 total, which keeps the rounding error near 1e-3 of the output instead of 1e-2 for an fp16 total.
    // Radeon 5700G against the 128x256 fp32 kernels (2026-12-23): 288x3840x10240 Q4_0 27.1 -> 18.6 ms, Q4_K 26.8 -> 20.8, Q3_K
    // 31.4 -> 22.8; fp16 4096x640x640 4.8 -> 3.0, 1024x1280x5120 17.3 -> 12.1; bf16 1536x2560x2560 23.2 -> 18.8; fp8
    // 1088x3072x12288 93.4 -> 75.9.
    // In fp32 this tile shape is no faster than SgemmQBody, which therefore stays for language models (SgemmQuant) and for
    // block-quantized weights on devices without shaderFloat16.
    // Range: Z-Image's gated MLP reaches activations of 2.7e5 and outputs of 1e6, past fp16's 65504 (its picture came out black), so
    // activations are stored divided by 128, which leaves room for 8.4e6 in each 32-weight sum (stable-diffusion.cpp divides by 128
    // for the same reason). Relative error with fp32 as the reference: under 1e-3 on Z-Image's own MLP products (input rms 0.05 to
    // 1500), 1.4e-3 at input rms 0.1, 1.2e-2 at 0.01; products of smaller activations fall into fp16's subnormal range.
    private const string SgemmTileHalf = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : enable
        #define TILE4 f16vec4
        #define ACTIVATION(v) f16vec4(clamp((v) * (1.0 / 128.0), -65504.0, 65504.0))
        #define TOTAL(v) (vec4(v) * 128.0)
        // fp16: fma is one instruction where `+= a * b` is two on AMD's driver (437 -> 384 ms on a Radeon 5700G); fp32 keeps the plain sum.
        #define MULADD(a, b, c) fma(f16vec4(a), b, c)

        """;

    private const string SgemmTileFull = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #define TILE4 vec4
        #define ACTIVATION(v) (v)
        #define TOTAL(v) (v)
        #define MULADD(a, b, c) ((a) * (b) + (c))

        """;

    private const string SgemmTileHead = """
        layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;

        layout(binding = 0) readonly  buffer BufA { float a_data[]; };
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };
        layout(binding = 0) readonly  buffer BufAVec { vec4 a_vec4[]; };

        shared TILE4 tileA4[32][16];
        shared TILE4 tileB4[32][32];

        """;

    private const string SgemmTileWords = """
        layout(binding = 1) readonly  buffer BufB { uint  b_u32[]; };

        """;

    private const string SgemmTileBlocks = SgemmTileWords + """
        uint rb(uint off) { return (b_u32[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu; }
        float rh(uint off) { return unpackHalf2x16(rb(off) | (rb(off + 1u) << 8)).x; }
        // 4 bytes at an arbitrary (possibly unaligned: Q3_K blocks are 110 bytes) offset.
        uint rw(uint off)
        {
            uint lo = b_u32[off >> 2];
            uint sh = (off & 3u) * 8u;
            return sh == 0u ? lo : (lo >> sh) | (b_u32[(off >> 2) + 1u] << (32u - sh));
        }

        """;

    // Unblocked weights: weight1 reads one element, weight4 four aligned ones. K may be any length.
    private const string SgemmTileF16 = """
        layout(binding = 1) readonly  buffer BufB { float16_t b_data[]; };
        layout(binding = 1) readonly  buffer BufBVec { f16vec4 b_vec4[]; };
        float weight1(uint e) { return float(b_data[e]); }
        vec4 weight4(uint e4) { return vec4(b_vec4[e4]); }

        """ + SgemmTileRows;

    // Raw bf16 (safetensors bytes as they are): the high half of the fp32 bits, two per word.
    private const string SgemmTileBf16 = SgemmTileWords + """
        float weight1(uint e) { uint w = b_u32[e >> 1]; return uintBitsToFloat((e & 1u) != 0u ? (w & 0xFFFF0000u) : (w << 16)); }
        vec4 weight4(uint e4) {
            uvec2 w = uvec2(b_u32[e4 * 2u], b_u32[e4 * 2u + 1u]);
            return uintBitsToFloat(uvec4(w.x << 16, w.x & 0xFFFF0000u, w.y << 16, w.y & 0xFFFF0000u));
        }

        """ + SgemmTileRows;

    // Raw fp8 E4M3 (bias 7, no inf; 0x7F/0xFF = NaN), four per word. Matches the CPU safetensors decode: e == 0 -> m * 2^-9, else
    // (1 + m/8) * 2^(e-7).
    private const string SgemmTileFp8 = SgemmTileWords + """
        float fp8ToF32(uint b) {
            uint e = (b >> 3) & 15u, m = b & 7u;
            float v = (e == 0u) ? float(m) * (1.0 / 512.0) : uintBitsToFloat(((e + 120u) << 23) | (m << 20));
            if ((b & 0x7Fu) == 0x7Fu) v = uintBitsToFloat(0x7FC00000u);
            return (b & 0x80u) != 0u ? -v : v;
        }
        float weight1(uint e) { return fp8ToF32((b_u32[e >> 2] >> ((e & 3u) * 8u)) & 0xFFu); }
        vec4 weight4(uint e4) {
            uint w = b_u32[e4];
            return vec4(fp8ToF32(w & 0xFFu), fp8ToF32((w >> 8) & 0xFFu), fp8ToF32((w >> 16) & 0xFFu), fp8ToF32(w >> 24));
        }

        """ + SgemmTileRows;

    private const string SgemmTileRows = """
        void dq16s(uint row, uint k, out vec4 v[4], inout vec4 stash[4], bool odd) {
            uint b = row * pc.K + k;
            bool whole = (pc.K & 3u) == 0u && k + 16u <= pc.K;
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                if (whole) v[i] = weight4((b >> 2) + i);
                else [[unroll]] for (uint j = 0u; j < 4u; j++) v[i][j] = k + 4u * i + j < pc.K ? weight1(b + 4u * i + j) : 0.0;
            }
        }

        """;

    private const string SgemmTileBody = """
        void main() {
            uint tx = gl_LocalInvocationID.x;   // 0..15: group of 4 activation rows
            uint ty = gl_LocalInvocationID.y;   // 0..15: group of 8 weight rows
            uint tid = ty * 16u + tx;
            uint row_base = gl_WorkGroupID.x * 64u;
            uint col_base = gl_WorkGroupID.y * 128u;

            vec4 acc[4][2];
            [[unroll]] for (uint i = 0u; i < 4u; i++) { acc[i][0] = vec4(0.0); acc[i][1] = vec4(0.0); }

            uint numTiles = (pc.K + 31u) / 32u;
            vec4 stash[4];
            bool vecOk = ((pc.K | pc.aOffset) & 3u) == 0u;

            for (uint t = 0u; t < numTiles; t++) {
                uint k_base = t * 32u;
                // 64 activation rows x 32 K = 512 vec4: two per thread.
                [[unroll]] for (uint p = 0u; p < 2u; p++) {
                    uint idx = tid + p * 256u;
                    uint r = idx >> 3;
                    uint c4 = (idx & 7u) << 2;
                    uint gm = row_base + r;
                    TILE4 v = gm < pc.M ? ACTIVATION(loadA(gm, k_base + c4, vecOk)) : TILE4(0.0);
                    tileA4[c4 + 0u][r >> 2u][r & 3u] = v.x;
                    tileA4[c4 + 1u][r >> 2u][r & 3u] = v.y;
                    tileA4[c4 + 2u][r >> 2u][r & 3u] = v.z;
                    tileA4[c4 + 3u][r >> 2u][r & 3u] = v.w;
                }
                {
                    // 128 weight rows x 2 halves: each thread decodes 16 consecutive weights of one row with a single scale decode.
                    uint r = tid >> 1;
                    uint half16 = (tid & 1u) * 16u;
                    uint gn = col_base + r;
                    vec4 v[4];
                    if (gn < pc.N) dq16s(gn, k_base + half16, v, stash, (t & 1u) == 1u);
                    else { v[0] = vec4(0.0); v[1] = vec4(0.0); v[2] = vec4(0.0); v[3] = vec4(0.0); }
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        uint kc = half16 + i * 4u;
                        TILE4 w = TILE4(v[i]);
                        tileB4[kc + 0u][r >> 2u][r & 3u] = w.x;
                        tileB4[kc + 1u][r >> 2u][r & 3u] = w.y;
                        tileB4[kc + 2u][r >> 2u][r & 3u] = w.z;
                        tileB4[kc + 3u][r >> 2u][r & 3u] = w.w;
                    }
                }
                barrier();

                TILE4 h[4][2];
                [[unroll]] for (uint i = 0u; i < 4u; i++) { h[i][0] = TILE4(0.0); h[i][1] = TILE4(0.0); }
                [[dont_unroll]] for (uint k0 = 0u; k0 < 32u; k0 += 8u)
                [[unroll]] for (uint kk = 0u; kk < 8u; kk++) {
                    TILE4 a = tileA4[k0 + kk][tx];
                    TILE4 b0 = tileB4[k0 + kk][ty * 2u];
                    TILE4 b1 = tileB4[k0 + kk][ty * 2u + 1u];
                    [[unroll]] for (uint i = 0u; i < 4u; i++) { h[i][0] = MULADD(a[i], b0, h[i][0]); h[i][1] = MULADD(a[i], b1, h[i][1]); }
                }
                [[unroll]] for (uint i = 0u; i < 4u; i++) { acc[i][0] += TOTAL(h[i][0]); acc[i][1] += TOTAL(h[i][1]); }
                barrier();
            }

            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint out_r = row_base + tx * 4u + i;
                if (out_r >= pc.M) continue;
                [[unroll]] for (uint j = 0u; j < 8u; j++) {
                    uint out_c = col_base + ty * 8u + j;
                    if (out_c < pc.N) c_data[out_r * pc.N + out_c] = acc[i][j >> 2][j & 3u];
                }
            }
        }
        """;

    internal const string SgemmQ40Half = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ40Decode + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmQ3KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ3KDecode + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmQ4KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ4KDecode + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmQ5KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ5KDecode + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmQ6KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ6KDecode + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmQ80Half = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ80Decode + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmF16 = SgemmTileHalf + SgemmTileHead + SgemmTileF16 + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmSiluGateQ40Half = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ40Decode + SgemmQLoadSiluGate + SgemmTileBody;
    internal const string SgemmSiluGateQ3KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ3KDecode + SgemmQLoadSiluGate + SgemmTileBody;
    internal const string SgemmSiluGateQ4KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ4KDecode + SgemmQLoadSiluGate + SgemmTileBody;
    internal const string SgemmSiluGateQ5KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ5KDecode + SgemmQLoadSiluGate + SgemmTileBody;
    internal const string SgemmSiluGateQ6KHalf = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ6KDecode + SgemmQLoadSiluGate + SgemmTileBody;
    internal const string SgemmSiluGateQ80Half = SgemmTileHalf + SgemmTileHead + SgemmTileBlocks + SgemmQ80Decode + SgemmQLoadSiluGate + SgemmTileBody;
    internal const string SgemmSiluGateF16 = SgemmTileHalf + SgemmTileHead + SgemmTileF16 + SgemmQLoadSiluGate + SgemmTileBody;
    // Packed weights [N, K] to half precision, once per product, for SgemmF16 and SgemmSiluGateF16: the kernels above decode them again for every
    // 64 activation rows. The 64 threads write a block's 256 weights side by side, up to eight blocks of one row. Dispatch (ceil(K / 2048), N).
    private const string UnpackHalfHead = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : enable
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;
        layout(binding = 0) writeonly buffer BufOut { f16vec4 o_vec4[]; };

        """ + SgemmTileBlocks;

    private const string UnpackHalfBody = """
        void main() {
            uint row = gl_WorkGroupID.y, first = gl_WorkGroupID.x * 2048u + gl_LocalInvocationID.x * 4u;
            for (uint k = first; k < min(first + 2048u, pc.K); k += 256u) {
                // Scalar conversions: written straight to a buffer, f16vec4(vec4) rounds towards zero on the Radeon 5700G (as in HalfInputs).
                vec4 v = dq4(row, k);
                o_vec4[(row * pc.K + k) >> 2] = f16vec4(float16_t(v.x), float16_t(v.y), float16_t(v.z), float16_t(v.w));
            }
        }
        """;

    internal const string UnpackHalfQ3K = UnpackHalfHead + SgemmQ3KDecode + UnpackHalfBody;
    internal const string UnpackHalfQ5K = UnpackHalfHead + SgemmQ5KDecode + UnpackHalfBody;
    internal const string UnpackHalfQ6K = UnpackHalfHead + SgemmQ6KDecode + UnpackHalfBody;
    internal const string UnpackHalfQ80 = UnpackHalfHead + SgemmQ80Decode + UnpackHalfBody;
    internal const string SgemmBf16W = SgemmTileHalf + SgemmTileHead + SgemmTileBf16 + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmSiluGateBf16W = SgemmTileHalf + SgemmTileHead + SgemmTileBf16 + SgemmQLoadSiluGate + SgemmTileBody;
    internal const string SgemmBf16WFull = SgemmTileFull + SgemmTileHead + SgemmTileBf16 + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmFp8W = SgemmTileHalf + SgemmTileHead + SgemmTileFp8 + SgemmQLoadPlain + SgemmTileBody;
    internal const string SgemmFp8WFull = SgemmTileFull + SgemmTileHead + SgemmTileFp8 + SgemmQLoadPlain + SgemmTileBody;

    // The tiled product in half precision with the next step's data asked for before this step's sums, which then cover the wait: in SgemmTileBody the
    // threads waited for memory a third of the time. Inputs come from HalfInputs, so a row is read in half the bytes; K is a multiple of 32. Tiles are
    // 64 x 128 outputs, and four row tiles by four column tiles run next to each other, so that neighbours share what the device has just read.
    // Dispatch (ceil(N / 128), ceil(M / 64)). Radeon 5700G, 1052 rows, Q4_K, against SgemmTileBody (2026-12-24): [32768 x 6144] 438 -> 229 ms,
    // [6144 x 16384] 221 -> 107, [6144 x 6144] 75 -> 48, [1536 x 6144] 18 -> 11.
    private const string SgemmAheadHead = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : enable
        layout(local_size_x = 16, local_size_y = 16) in;
        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;
        layout(binding = 0) readonly  buffer BufA { f16vec4 a_data[]; };
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };
        shared f16vec4 tileA4[32][16];
        shared f16vec4 tileB4[32][32];

        """;

    // Each thread reads 16 weights of one row per step: fetchWeights asks for them, unpackWeights uses them.
    private const string SgemmAheadF16Weights = """
        layout(binding = 1) readonly buffer BufB { f16vec4 b_data[]; };
        f16vec4 fetched[4];
        void fetchWeights(uint row, uint k) { uint at = (row * pc.K + k) >> 2; [[unroll]] for (uint i = 0u; i < 4u; i++) fetched[i] = b_data[at + i]; }
        void unpackWeights(uint k, out f16vec4 v[4]) { v = fetched; }

        """;

    // A Q4_K block is nine times 16 bytes: d, dmin and the packed scales, then for every 64 weights 32 bytes with the first 32 in the low nibbles.
    private const string SgemmAheadQ4KWeights = """
        layout(binding = 1) readonly buffer BufB { uvec4 b_data[]; };
        uvec4 fetchedHead, fetchedNibbles;
        void fetchWeights(uint row, uint k) {
            uint block = (row * (pc.K >> 8) + (k >> 8)) * 9u, j = k & 255u;
            fetchedHead = b_data[block];
            fetchedNibbles = b_data[block + 1u + (j >> 6) * 2u + ((j >> 4) & 1u)];
        }
        void unpackWeights(uint k, out f16vec4 v[4]) {
            uint part = (k & 255u) >> 5, shift = (part & 3u) * 8u;
            uvec3 s = (fetchedHead.yzw >> shift) & 255u;
            uint scale = part < 4u ? s.x & 63u : (s.z & 15u) | ((s.x >> 6) << 4);
            uint low   = part < 4u ? s.y & 63u : (s.z >> 4)  | ((s.y >> 6) << 4);
            vec2 d = unpackHalf2x16(fetchedHead.x) * vec2(scale, low);
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint q = (fetchedNibbles[i] >> ((part & 1u) * 4u)) & 0x0F0F0F0Fu;
                v[i] = f16vec4(d.x * vec4(q & 255u, (q >> 8) & 255u, (q >> 16) & 255u, q >> 24) - d.y);
            }
        }

        """;

    // A Q4_0 block is 18 bytes for the 32 weights of one step: d, then 16 bytes with the first 16 weights in the low halves. It starts at an even byte of
    // some 16 and always ends within the next 16.
    private const string SgemmAheadQ40Weights = """
        layout(binding = 1) readonly buffer BufB { uvec4 b_data[]; };
        uvec4 fetchedFirst, fetchedNext;
        uint fetchedAt;
        void fetchWeights(uint row, uint k) {
            uint at = (row * (pc.K >> 5) + (k >> 5)) * 18u;
            fetchedAt = at & 15u;
            fetchedFirst = b_data[at >> 4];
            fetchedNext = b_data[(at >> 4) + 1u];
        }
        void unpackWeights(uint k, out f16vec4 v[4]) {
            // The block's words to the front: by two, then by one, then by half a word.
            uvec4 a = fetchedFirst, b = fetchedNext;
            if ((fetchedAt & 8u) != 0u) { a = uvec4(a.zw, b.xy); b.xy = b.zw; }
            if ((fetchedAt & 4u) != 0u) { a = uvec4(a.yzw, b.x); b.x = b.y; }
            bool odd = (fetchedAt & 2u) != 0u;
            float d = unpackHalf2x16(odd ? a.x >> 16 : a.x).x;
            uvec4 next = uvec4(a.yzw, b.x), q = odd ? next : (a >> 16) | (next << 16);
            q = (q >> ((gl_LocalInvocationIndex & 1u) * 4u)) & 0x0F0F0F0Fu;
            [[unroll]] for (uint i = 0u; i < 4u; i++)
                v[i] = f16vec4(d * (vec4(q[i] & 255u, (q[i] >> 8) & 255u, (q[i] >> 16) & 255u, q[i] >> 24) - 8.0));
        }

        """;

    private const string SgemmAheadBodyStart = """
        // Per step a thread reads 8 activations of one row and 16 weights of one row, and puts them into the tiles once the sums are done.
        f16vec4 a0, a1;
        void fetch(uint aRow, uint bRow, uint t) {
            uint tid = gl_LocalInvocationIndex, at = (aRow * pc.K + t * 32u + (tid & 3u) * 8u) >> 2;
            a0 = a_data[at];
            a1 = a_data[at + 1u];
            fetchWeights(bRow, t * 32u + (tid & 1u) * 16u);
        }
        void store(bool aIn, bool bIn, uint t) {
            uint tid = gl_LocalInvocationIndex, r = tid >> 2, k = (tid & 3u) * 8u;
            f16vec4 v0 = aIn ? a0 : f16vec4(0.0), v1 = aIn ? a1 : f16vec4(0.0), w[4];
            [[unroll]] for (uint i = 0u; i < 4u; i++) { tileA4[k + i][r >> 2][r & 3u] = v0[i]; tileA4[k + 4u + i][r >> 2][r & 3u] = v1[i]; }
            unpackWeights(t * 32u, w);
            r = tid >> 1;
            k = (tid & 1u) * 16u;
            [[unroll]] for (uint i = 0u; i < 16u; i++) tileB4[k + i][r >> 2][r & 3u] = bIn ? w[i >> 2][i & 3u] : float16_t(0.0);
        }

        void main() {
            uint tx = gl_LocalInvocationID.x;   // 0..15: group of 4 activation rows
            uint ty = gl_LocalInvocationID.y;   // 0..15: group of 8 weight rows
        """;

    private const string SgemmAheadStrip4 = """
            // Strips of four row tiles; within a strip, column by column.
            uint at = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x, stripSize = gl_NumWorkGroups.x * 4u;
            uint strip = at / stripSize, inStrip = at % stripSize, high = min(4u, gl_NumWorkGroups.y - strip * 4u);
            uint row_base = (strip * 4u + inStrip % high) * 64u, col_base = (inStrip / high) * 128u;
        """;

    private const string SgemmAheadStrip32 = """
            // Wider strips let neighboring workgroups reuse more of Krea-2's packed weights.
            uint at = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x, stripSize = gl_NumWorkGroups.x * 32u;
            uint strip = at / stripSize, inStrip = at % stripSize, high = min(32u, gl_NumWorkGroups.y - strip * 32u);
            uint row_base = (strip * 32u + inStrip % high) * 64u, col_base = (inStrip / high) * 128u;
        """;

    private const string SgemmAheadBodyEnd = """
            // Rows past the end read the last one and count as 0.
            uint aRow = row_base + (gl_LocalInvocationIndex >> 2), bRow = col_base + (gl_LocalInvocationIndex >> 1);
            bool aIn = aRow < pc.M, bIn = bRow < pc.N;
            aRow = min(aRow, pc.M - 1u);
            bRow = min(bRow, pc.N - 1u);

            vec4 acc[4][2];
            [[unroll]] for (uint i = 0u; i < 4u; i++) { acc[i][0] = vec4(0.0); acc[i][1] = vec4(0.0); }

            uint last = (pc.K >> 5) - 1u;
            fetch(aRow, bRow, 0u);
            store(aIn, bIn, 0u);
            barrier();
            for (uint t = 0u; t <= last; t++) {
                uint next = min(t + 1u, last);
                fetch(aRow, bRow, next);
                f16vec4 h[4][2];
                [[unroll]] for (uint i = 0u; i < 4u; i++) { h[i][0] = f16vec4(0.0); h[i][1] = f16vec4(0.0); }
                [[unroll]] for (uint k = 0u; k < 32u; k++) {
                    f16vec4 a = tileA4[k][tx], b0 = tileB4[k][ty * 2u], b1 = tileB4[k][ty * 2u + 1u];
                    [[unroll]] for (uint i = 0u; i < 4u; i++) { h[i][0] = fma(f16vec4(a[i]), b0, h[i][0]); h[i][1] = fma(f16vec4(a[i]), b1, h[i][1]); }
                }
                [[unroll]] for (uint i = 0u; i < 4u; i++) { acc[i][0] += vec4(h[i][0]); acc[i][1] += vec4(h[i][1]); }
                barrier();
                store(aIn, bIn, next);
                barrier();
            }

            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint out_r = row_base + tx * 4u + i;
                if (out_r >= pc.M) continue;
                [[unroll]] for (uint j = 0u; j < 8u; j++) {
                    uint out_c = col_base + ty * 8u + j;
                    if (out_c < pc.N) c_data[out_r * pc.N + out_c] = acc[i][j >> 2][j & 3u] * 128.0;
                }
            }
        }
        """;

    private const string SgemmAheadBody = SgemmAheadBodyStart + "\n" + SgemmAheadStrip4 + "\n" + SgemmAheadBodyEnd;
    internal const string SgemmAheadF16 = SgemmAheadHead + SgemmAheadF16Weights + SgemmAheadBody;
    internal const string SgemmAheadQ4K = SgemmAheadHead + SgemmAheadQ4KWeights + SgemmAheadBody;
    internal const string SgemmAheadQ40 = SgemmAheadHead + SgemmAheadQ40Weights + SgemmAheadBody;
    internal const string SgemmAheadQ4KRadeon = SgemmAheadHead + SgemmAheadQ4KWeights + SgemmAheadBodyStart + "\n" + SgemmAheadStrip32 + "\n" + SgemmAheadBodyEnd;

    // The inputs of the kernels above: fp32 [M, K] to half precision divided by 128 (see SgemmTileHalf), from aOffset on (a multiple of 4). With the gate,
    // rows of 2 K become silu(first half) * second half. Four values per invocation; dispatched by DispatchPerElement.
    private const string HalfInputsHead = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : enable
        layout(local_size_x = 256) in;
        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;
        layout(binding = 0) readonly  buffer InputBuf { vec4 inData[]; };
        layout(binding = 1) writeonly buffer OutputBuf { f16vec4 outData[]; };

        """;

    private const string HalfInputsBody = """
        void main() {
            uint x = gl_GlobalInvocationID.x, row = gl_WorkGroupID.z * 32768u + gl_WorkGroupID.y, n = pc.K >> 2;
            if (x >= n || row >= pc.M) return;
            // Scalar conversions: the vector form f16vec4(vec4) was 0.03% low in the products on the Radeon 5700G (bias test, 2026-12-24).
            vec4 v = clamp(load(row, x, n) * (1.0 / 128.0), -65504.0, 65504.0);
            outData[row * n + x] = f16vec4(float16_t(v.x), float16_t(v.y), float16_t(v.z), float16_t(v.w));
        }
        """;

    internal const string HalfInputs = HalfInputsHead + "vec4 load(uint row, uint x, uint n) { return inData[(pc.aOffset >> 2) + row * n + x]; }\n" + HalfInputsBody;
    internal const string HalfInputsSiluGate = HalfInputsHead + """
        vec4 load(uint row, uint x, uint n) {
            uint at = (pc.aOffset >> 2) + row * n * 2u + x;
            vec4 gate = inData[at];
            return gate / (1.0 + exp(-gate)) * inData[at + n];
        }

        """ + HalfInputsBody;
    internal const string HalfInputsSigmoidGate = HalfInputsHead + """
        layout(binding = 2) readonly buffer GateBuf { vec4 gateData[]; };
        vec4 load(uint row, uint x, uint n) { return inData[row * n + x] * (1.0 / (1.0 + exp(-gateData[row * n + x]))); }

        """ + HalfInputsBody;

    // ScaleGateAdd, AdaLNModulate with an RMS norm and HalfInputs in one pass over the rows, with the same order of additions, so the same numbers:
    // 4.9 -> 3.1 ms for 1052 rows of 6144 on a Radeon 5700G. One workgroup per row (y counts blocks of 32768 rows); dim and offsets are multiples of 4.
    internal const string AddNormHalf = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : enable
        layout(local_size_x = 64) in;

        layout(binding = 0) buffer XBuf { vec4 xData[]; };
        layout(binding = 1) readonly buffer ChangeBuf { vec4 changeData[]; };
        layout(binding = 2) readonly buffer ModBuf { vec4 modData[]; };
        layout(binding = 3) writeonly buffer OutputBuf { f16vec4 outData[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint dim;
            float eps;
            uint gateOffset;
            uint shiftOffset;
            uint scaleOffset;
        };

        shared vec4 sums[64];

        void main() {
            uint tid = gl_LocalInvocationID.x, row = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x;
            if (row >= rows) return;
            uint wide = dim >> 2, off = row * wide;
            vec4 sq = vec4(0.0);
            for (uint i = tid; i < wide; i += 64u) {
                vec4 v = xData[off + i] + changeData[off + i] * modData[(gateOffset >> 2) + i];
                xData[off + i] = v;
                sq += v * v;
            }
            sums[tid] = sq;
            barrier();
            [[unroll]] for (uint s = 32u; s > 0u; s >>= 1u) {
                if (tid < s) sums[tid] += sums[tid + s];
                barrier();
            }
            vec2 p = sums[0].xy + sums[0].zw;
            float invStd = inversesqrt((p.x + p.y) / float(dim) + eps);
            for (uint i = tid; i < wide; i += 64u) {
                vec4 v = (xData[off + i] * invStd) * (1.0 + modData[(scaleOffset >> 2) + i]) + modData[(shiftOffset >> 2) + i];
                v = clamp(v * (1.0 / 128.0), -65504.0, 65504.0);
                outData[off + i] = f16vec4(float16_t(v.x), float16_t(v.y), float16_t(v.z), float16_t(v.w));
            }
        }
        """;


    /// <summary>
    /// M == 1 companion to SgemmQ3K/SgemmQ4K (a 128-row tile wastes 127/128 of its work on a single
    /// activation row, e.g. AdaLN modulation). 256 threads = 8 output rows x 32 lanes; each lane
    /// dots 4 decoded weights at a time against the activation, then a shared-memory reduction.
    /// Same push constants/bindings as SgemmQ*. Requires K % 256 == 0 and aOffset % 4 == 0.
    /// Dispatch: ceil(N / 8).
    /// </summary>
    private const string MatVecQHead = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;
        layout(binding = 0) readonly  buffer BufAVec { vec4 a_vec4[]; };
        layout(binding = 1) readonly  buffer BufB { uint  b_u32[]; };
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };
        shared float red[256];

        uint rb(uint off) { return (b_u32[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu; }
        float rh(uint off) { return unpackHalf2x16(rb(off) | (rb(off + 1u) << 8)).x; }
        uint rw(uint off)
        {
            uint lo = b_u32[off >> 2];
            uint sh = (off & 3u) * 8u;
            return sh == 0u ? lo : (lo >> sh) | (b_u32[(off >> 2) + 1u] << (32u - sh));
        }

        """;

    private const string MatVecQBody = """
        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint lane = tid & 31u;
            uint row = gl_WorkGroupID.x * 8u + (tid >> 5);
            float sum = 0.0;
            if (row < pc.N) {
                for (uint k = lane * 4u; k < pc.K; k += 128u)
                    sum += dot(dq4(row, k), a_vec4[(k + pc.aOffset) >> 2]);
            }
            red[tid] = sum;
            barrier();
            for (uint s = 16u; s > 0u; s >>= 1) {
                if (lane < s) red[tid] += red[tid + s];
                barrier();
            }
            if (lane == 0u && row < pc.N) c_data[row] = red[tid];
        }
        """;

    internal const string MatVecDqQ4K = MatVecQHead + SgemmQ4KDecode + MatVecQBody;
    internal const string MatVecDqQ40 = MatVecQHead + SgemmQ40Decode + MatVecQBody;
    internal const string MatVecDqQ3K = MatVecQHead + SgemmQ3KDecode + MatVecQBody;
    internal const string MatVecDqQ5K = MatVecQHead + SgemmQ5KDecode + MatVecQBody;
    internal const string MatVecDqQ6K = MatVecQHead + SgemmQ6KDecode + MatVecQBody;
    internal const string MatVecDqQ80 = MatVecQHead + SgemmQ80Decode + MatVecQBody;



    /// <summary>
    /// Tiled int8-weight × fp16-activation SGEMM: C[M,N] = A[M,K] × (scale * B)[N,K]^T
    /// A is fp16 activations, B is int8 weights (per-row quantized with fp16 scales).
    /// Accumulation is done in fp32.
    ///
    /// Requires: VK_KHR_shader_float16_int8 + VK_KHR_16bit_storage + VK_KHR_8bit_storage
    ///
    /// Push constants: { uint M, uint N, uint K }.
    /// Bindings: 0=A (fp16 activations [M,K]), 1=B (int8 weights [N,K]),
    ///           2=scale (fp16 per-row scales [N]), 3=C (fp16 output [M,N]).
    /// Dispatch: (ceil(M/16), ceil(N/16), 1) with local_size=(16,16,1).
    /// </summary>
    internal const string SgemmInt8Fp16 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int8    : require
        #extension GL_EXT_shader_16bit_storage : require
        #extension GL_EXT_shader_8bit_storage  : require

        layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

        layout(push_constant) uniform PC {
            uint M;
            uint N;
            uint K;
        } pc;

        layout(binding = 0) readonly  buffer BufA  { float16_t a_data[]; };
        layout(binding = 1) readonly  buffer BufB  { int8_t    b_data[]; };
        layout(binding = 2) readonly  buffer BufS  { float16_t b_scale[]; };
        layout(binding = 3) writeonly buffer BufC  { float16_t c_data[]; };

        shared float16_t tileA[16][17];
        shared int8_t    tileB[16][17];

        void main() {
            uint row = gl_WorkGroupID.x * 16u + gl_LocalInvocationID.x;
            uint col = gl_WorkGroupID.y * 16u + gl_LocalInvocationID.y;

            float acc = 0.0;
            uint numTiles = (pc.K + 15u) / 16u;

            for (uint t = 0u; t < numTiles; t++) {
                uint aCol = t * 16u + gl_LocalInvocationID.y;
                uint bCol = t * 16u + gl_LocalInvocationID.x;

                tileA[gl_LocalInvocationID.x][gl_LocalInvocationID.y] =
                    (row < pc.M && aCol < pc.K) ? a_data[row * pc.K + aCol] : float16_t(0.0);

                tileB[gl_LocalInvocationID.y][gl_LocalInvocationID.x] =
                    (col < pc.N && bCol < pc.K) ? b_data[col * pc.K + bCol] : int8_t(0);

                barrier();

                for (uint k = 0u; k < 16u; k++)
                    acc += float(tileA[gl_LocalInvocationID.x][k]) *
                           float(tileB[gl_LocalInvocationID.y][k]);

                barrier();
            }

            if (row < pc.M && col < pc.N) {
                float scale = float(b_scale[col]);
                c_data[row * pc.N + col] = float16_t(acc * scale);
            }
        }
        """;

    /// <summary>
    /// Tiled bf16 SGEMM: C[M,N] = A[M,K] × B[N,K]^T
    /// All inputs and output are bfloat16_t. Accumulation in fp32.
    /// Requires: VK_KHR_shader_bfloat16 + VK_KHR_16bit_storage
    /// Push constants: { uint M, uint N, uint K }.
    /// Bindings: 0=A (readonly bf16), 1=B (readonly bf16), 2=C (writeonly bf16).
    /// </summary>
    internal const string SgemmBf16 = """
        #version 450
        #extension GL_KHR_shader_bfloat16 : require
        #extension GL_EXT_shader_16bit_storage : require

        layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;
        layout(binding = 0) readonly  buffer BufA { bfloat16_t a_data[]; };
        layout(binding = 1) readonly  buffer BufB { bfloat16_t b_data[]; };
        layout(binding = 2) writeonly buffer BufC { bfloat16_t c_data[]; };
        // fp32 shared tiles to avoid driver issues with bf16 shared memory;
        // global loads/stores remain bf16 so VRAM bandwidth is fully saved.
        shared float tileA[16][17];
        shared float tileB[16][17];
        void main() {
            uint row = gl_WorkGroupID.x * 16u + gl_LocalInvocationID.x;
            uint col = gl_WorkGroupID.y * 16u + gl_LocalInvocationID.y;
            float acc = 0.0;
            uint numTiles = (pc.K + 15u) / 16u;
            for (uint t = 0u; t < numTiles; t++) {
                uint aCol = t * 16u + gl_LocalInvocationID.y;
                uint bCol = t * 16u + gl_LocalInvocationID.x;
                tileA[gl_LocalInvocationID.x][gl_LocalInvocationID.y] =
                    (row < pc.M && aCol < pc.K) ? float(a_data[row * pc.K + aCol + pc.aOffset]) : 0.0;
                tileB[gl_LocalInvocationID.y][gl_LocalInvocationID.x] =
                    (col < pc.N && bCol < pc.K) ? float(b_data[col * pc.K + bCol]) : 0.0;
                barrier();
                for (uint k = 0u; k < 16u; k++)
                    acc += tileA[gl_LocalInvocationID.x][k] * tileB[gl_LocalInvocationID.y][k];
                barrier();
            }
            if (row < pc.M && col < pc.N)
                c_data[row * pc.N + col] = bfloat16_t(acc);
        }
        """;

    /// <summary>
    /// Tiled fp8 × fp16 SGEMM: C[M,N] = A[M,K] × B[N,K]^T
    /// A is fp16 activations, B is fp8 E4M3 weights, C is fp16 output.
    /// Requires: VK_EXT_shader_float8 + VK_KHR_shader_float16_int8 + VK_KHR_16bit_storage
    /// Push constants: { uint M, uint N, uint K }.
    /// Bindings: 0=A (fp16), 1=B (fp8 e4m3), 2=C (fp16).
    /// </summary>
    internal const string SgemmFp8 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float8_e4m3 : require

        layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint M; uint N; uint K; uint aOffset; } pc;
        layout(binding = 0) readonly  buffer BufA { float8_e4m3_t a_data[]; };
        layout(binding = 1) readonly  buffer BufB { float8_e4m3_t b_data[]; };
        layout(binding = 2) writeonly buffer BufC { float c_data[]; };
        // fp32 shared tiles: avoids driver issues with fp16/fp8 shared memory
        shared float tileA[16][17];
        shared float tileB[16][17];
        void main() {
            uint row = gl_WorkGroupID.x * 16u + gl_LocalInvocationID.x;
            uint col = gl_WorkGroupID.y * 16u + gl_LocalInvocationID.y;
            float acc = 0.0;
            uint numTiles = (pc.K + 15u) / 16u;
            for (uint t = 0u; t < numTiles; t++) {
                uint aCol = t * 16u + gl_LocalInvocationID.y;
                uint bCol = t * 16u + gl_LocalInvocationID.x;
                tileA[gl_LocalInvocationID.x][gl_LocalInvocationID.y] =
                    (row < pc.M && aCol < pc.K) ? float(a_data[row * pc.K + aCol + pc.aOffset]) : 0.0;
                tileB[gl_LocalInvocationID.y][gl_LocalInvocationID.x] =
                    (col < pc.N && bCol < pc.K) ? float(b_data[col * pc.K + bCol]) : 0.0;
                barrier();
                for (uint k = 0u; k < 16u; k++)
                    acc += tileA[gl_LocalInvocationID.x][k] * tileB[gl_LocalInvocationID.y][k];
                barrier();
            }
            if (row < pc.M && col < pc.N)
                c_data[row * pc.N + col] = acc;
        }
        """;

    /// <summary>
    /// GPU-side Q5_K_M dequantization: one workgroup per block, 256 threads per workgroup.
    /// Q5_K block layout (176 bytes / 256 elements):
    ///   [0:2]   FP16 d (super-block scale)
    ///   [2:4]   FP16 dmin
    ///   [4:16]  12 bytes packed 6-bit scales/mins
    ///   [16:48] 32 bytes qh (1 high bit per element)
    ///   [48:176] 128 bytes ql (4-bit nibbles, 2 per byte)
    /// Requires: VK_KHR_shader_float16_int8 + VK_KHR_16bit_storage
    /// Push constants: { uint numBlocks }.
    /// Bindings: 0=src (raw uint32 array), 1=dst (fp16 array).
    /// Dispatch: (numBlocks, 1, 1).
    /// </summary>
    internal const string DequantQ5KM = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint numBlocks; } pc;
        layout(binding = 0) readonly  buffer SrcBuf { uint src[]; };
        layout(binding = 1) writeonly buffer DstBuf { float16_t dst[]; };

        uint byteAt(uint bi) { return (src[bi >> 2u] >> ((bi & 3u) << 3u)) & 0xFFu; }

        void getScaleMinK4(uint j, uint scBase, out uint sc, out uint mn) {
            if (j < 4u) { sc = byteAt(scBase + j) & 63u; mn = byteAt(scBase + j + 4u) & 63u; }
            else {
                sc = (byteAt(scBase + j + 4u) & 0xFu) | ((byteAt(scBase + j - 4u) >> 6u) << 4u);
                mn = (byteAt(scBase + j + 4u) >> 4u)  | ((byteAt(scBase + j)       >> 6u) << 4u);
            }
        }

        void main() {
            uint blockIdx = gl_WorkGroupID.x;
            if (blockIdx >= pc.numBlocks) return;

            uint elem  = gl_LocalInvocationID.x;
            uint bBase = blockIdx * 176u;

            uint dBits    = byteAt(bBase + 0u) | (byteAt(bBase + 1u) << 8u);
            uint dminBits = byteAt(bBase + 2u) | (byteAt(bBase + 3u) << 8u);
            float d    = unpackHalf2x16(dBits).x;
            float dmin = unpackHalf2x16(dminBits).x;

            uint scBase = bBase + 4u;
            uint qhBase = bBase + 16u;
            uint qlBase = bBase + 48u;

            uint grp   = elem / 64u;
            uint loc   = elem % 64u;
            uint lo_hi = loc  / 32u;
            uint l     = loc  % 32u;

            uint scaleIdx = grp * 2u + lo_hi;
            uint sc, mn;
            getScaleMinK4(scaleIdx, scBase, sc, mn);
            float df  = d    * float(sc);
            float dmf = dmin * float(mn);

            uint u      = 1u << (grp * 2u + lo_hi);
            uint hBit   = ((byteAt(qhBase + l) & u) != 0u) ? 16u : 0u;
            uint qlByte = byteAt(qlBase + grp * 32u + l);
            uint q5     = (lo_hi == 0u ? (qlByte & 0xFu) : (qlByte >> 4u)) + hBit;

            dst[blockIdx * 256u + elem] = float16_t(df * float(q5) - dmf);
        }
        """;

    /// <summary>
    /// GPU-side Q4_K_M dequantization: one workgroup per block, 256 threads per workgroup.
    /// Q4_K block layout (144 bytes / 256 elements):
    ///   [0:2]   FP16 d
    ///   [2:4]   FP16 dmin
    ///   [4:16]  12 bytes packed 6-bit scales/mins
    ///   [16:144] 128 bytes ql (4-bit nibbles, 2 per byte)
    /// Requires: VK_KHR_shader_float16_int8 + VK_KHR_16bit_storage
    /// Push constants: { uint numBlocks }.
    /// Bindings: 0=src (raw uint32 array), 1=dst (fp16 array).
    /// Dispatch: (numBlocks, 1, 1).
    /// </summary>
    internal const string DequantQ4KM = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
        layout(push_constant) uniform PC { uint numBlocks; } pc;
        layout(binding = 0) readonly  buffer SrcBuf { uint src[]; };
        layout(binding = 1) writeonly buffer DstBuf { float16_t dst[]; };

        uint byteAt(uint bi) { return (src[bi >> 2u] >> ((bi & 3u) << 3u)) & 0xFFu; }

        void getScaleMinK4(uint j, uint scBase, out uint sc, out uint mn) {
            if (j < 4u) { sc = byteAt(scBase + j) & 63u; mn = byteAt(scBase + j + 4u) & 63u; }
            else {
                sc = (byteAt(scBase + j + 4u) & 0xFu) | ((byteAt(scBase + j - 4u) >> 6u) << 4u);
                mn = (byteAt(scBase + j + 4u) >> 4u)  | ((byteAt(scBase + j)       >> 6u) << 4u);
            }
        }

        void main() {
            uint blockIdx = gl_WorkGroupID.x;
            if (blockIdx >= pc.numBlocks) return;

            uint elem  = gl_LocalInvocationID.x;
            uint bBase = blockIdx * 144u;

            uint dBits    = byteAt(bBase + 0u) | (byteAt(bBase + 1u) << 8u);
            uint dminBits = byteAt(bBase + 2u) | (byteAt(bBase + 3u) << 8u);
            float d    = unpackHalf2x16(dBits).x;
            float dmin = unpackHalf2x16(dminBits).x;

            uint scBase = bBase + 4u;
            uint qlBase = bBase + 16u;

            uint grp   = elem / 64u;
            uint loc   = elem % 64u;
            uint lo_hi = loc  / 32u;
            uint l     = loc  % 32u;

            uint scaleIdx = grp * 2u + lo_hi;
            uint sc, mn;
            getScaleMinK4(scaleIdx, scBase, sc, mn);
            float df  = d    * float(sc);
            float dmf = dmin * float(mn);

            uint qlByte = byteAt(qlBase + grp * 32u + l);
            uint q4     = (lo_hi == 0u) ? (qlByte & 0xFu) : (qlByte >> 4u);

            dst[blockIdx * 256u + elem] = float16_t(df * float(q4) - dmf);
        }
        """;

    // ── Image upscaler ops (RRDBNet) ──────────────────────────────────────

    /// <summary>
    /// 2D convolution: output[outCh, H, W] = conv(input[inCh, H, W], weight[outCh, inCh, k, k]) + bias[outCh]
    /// stride=1, configurable padding (default same).
    /// Each thread computes one output element (oc, oh, ow).
    /// Push constants: { inCh, outCh, height, width, ksize, padding }.
    /// Bindings: 0=input, 1=weight, 2=bias, 3=output.
    /// Dispatch: ceil(outCh * H * W / 256).
    /// </summary>
    /// <summary>
    /// Conv2d shader using a 2D workgroup dispatch: X=outCh, Y=ceil(H*W/256).
    /// All 256 threads in a workgroup share the same output channel, so they
    /// cooperatively load that channel's weight vector into shared memory once —
    /// reducing weight reads from global memory by 256×.
    ///
    /// Dispatch: (outCh, ceil(H*W / 256), 1) — matches VulkanBackend.Conv2d.
    /// Push constants unchanged: { inCh, outCh, height, width, ksize, padding }.
    ///
    /// Channel-tiled (2026-09-11): the shared weight buffer is a fixed 2048 floats, sized for
    /// RRDBNet's own convs (max 192 inCh × 3×3 = 1728). A larger caller (e.g. SDXL/SD VAE decode's
    /// up-to-512-channel 3×3 convs = 4608 floats) would silently overflow that fixed buffer with
    /// the original single-shot load -- there was no bounds check on either side. Generalized to
    /// loop over channel tiles of size floor(2048/(ksize*ksize)), accumulating partial sums across
    /// tiles instead of assuming the whole per-channel weight vector fits in one shot. For inCh
    /// small enough to fit one tile (every existing RRDBNet call site) this runs the exact same
    /// single-iteration path as before -- verified byte-for-byte equivalent behavior, not just
    /// "should still work."
    /// </summary>
    internal const string Conv2d = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Input  { float input_data[];  };
        layout(binding = 1) readonly  buffer Weight { float weight_data[]; };
        layout(binding = 2) readonly  buffer Bias   { float bias_data[];   };
        layout(binding = 3) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint inCh;
            uint outCh;
            uint height;
            uint width;
            uint ksize;
            uint padding;
        };

        // Shared memory for one channel-tile's worth of weights (see the tiling comment above).
        shared float sWeights[2048];

        void main() {
            uint oc      = gl_WorkGroupID.x;           // output channel index (always < outCh --
                                                        // dispatch X == outCh exactly)
            uint tileIdx = gl_WorkGroupID.y;           // spatial tile within channel
            uint lid     = gl_LocalInvocationID.x;     // thread within tile (0..255)

            uint hw  = height * width;
            uint pos = tileIdx * 256u + lid;           // output pixel index
            bool isActive = pos < hw;

            uint oh = pos / width;
            uint ow = pos % width;

            uint kk = ksize * ksize;
            uint tileChannels = 2048u / kk;            // input channels per weight tile
            uint wBase = oc * inCh * kk;

            float acc = isActive ? bias_data[oc] : 0.0;

            for (uint icTile = 0u; icTile < inCh; icTile += tileChannels) {
                uint tileSize = min(tileChannels, inCh - icTile);
                uint tileLen  = tileSize * kk;

                // Cooperatively load this tile's weights. ALL threads participate regardless of
                // `isActive` -- matches the original single-shot load's behavior of loading before
                // any bounds check, needed so every thread in the workgroup helps populate shared
                // memory even if its own output pixel is out of range.
                for (uint i = lid; i < tileLen; i += 256u)
                    sWeights[i] = weight_data[wBase + icTile * kk + i];

                barrier();
                memoryBarrierShared();

                if (isActive) {
                    for (uint icLocal = 0u; icLocal < tileSize; icLocal++) {
                        uint ic = icTile + icLocal;
                        uint iBase   = ic * hw;
                        uint wIcBase = icLocal * kk;
                        for (uint kh = 0u; kh < ksize; kh++) {
                            for (uint kw = 0u; kw < ksize; kw++) {
                                int ih = int(oh + kh) - int(padding);
                                int iw = int(ow + kw) - int(padding);
                                if (uint(ih) < height && uint(iw) < width)
                                    acc += input_data[iBase + uint(ih) * width + uint(iw)]
                                         * sWeights[wIcBase + kh * ksize + kw];
                            }
                        }
                    }
                }

                // Ensure every thread is done reading this tile's weights before the next
                // iteration overwrites shared memory with the next tile.
                barrier();
                memoryBarrierShared();
            }

            if (isActive)
                output_data[oc * hw + pos] = acc;
        }
        """;

    /// <summary>
    /// "Implicit GEMM" 2D convolution: same tiled 16x16 shared-memory GEMM structure as
    /// <see cref="SgemmF32"/>, but the A operand (the im2col matrix) is computed on the fly from
    /// the real input tensor inside the kernel instead of read from a pre-materialized buffer.
    ///
    /// Added 2026-09-11 after two prior attempts both proved wrong in isolation for SDXL/SD VAE
    /// decode's larger convs (measured, not assumed -- see PerformanceLeague.md):
    /// - CPU im2col + Sgemm (the existing VaeDecoder/SdxlUNet Conv path): real GEMM efficiency,
    ///   but a real CPU-side gather/transpose cost, and a materialized-buffer Upload/Download
    ///   round-trip per chunk.
    /// - The naive Conv2d shader above (one thread per output pixel, scalar accumulation): zero
    ///   CPU-side work or extra round-trip, but a ~20% REGRESSION vs Sgemm on ResBlock's 256-512
    ///   channel convs -- a naive accumulation loop doesn't scale the way a tiled/blocked GEMM does.
    /// This combines both wins: GEMM-style tiled computation (same shared-memory blocking pattern
    /// that makes Sgemm fast) with zero CPU-side im2col/transpose and zero extra buffer round-trip
    /// (reads the real [inCh,H,W] input tensor directly, writes bias-fused NCHW output directly).
    ///
    /// input [inCh, H, W], weight [outCh, inCh*ksize*ksize] (flat [outC,inC,kH,kW] layout, same
    /// convention as every other conv weight in this codebase), bias [outCh]
    /// → output [outCh, H, W]. stride=1, configurable padding (default same).
    ///
    /// 32x32 tiled GEMM with 64 threads (8x8) computing 4x4 outputs per thread.
    /// Cooperative loading of tileA[32][17] (im2col on the fly) and tileB[32][17] (weights).
    ///
    /// Push constants: { inCh, outCh, inHeight, inWidth, ksize, padding, stride, outHeight, outWidth }.
    /// Bindings: 0=input, 1=weight, 2=bias, 3=output.
    /// Dispatch: (ceil(outHeight*outWidth/32), ceil(outCh/32), 1) with local_size=(8,8,1).
    /// </summary>
    internal const string Conv2dImplicitGemm = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

        layout(push_constant) uniform Params {
            uint inCh;
            uint outCh;
            uint inHeight;
            uint inWidth;
            uint ksize;
            uint padding;
            uint stride;
            uint outHeight;
            uint outWidth;
        };

        layout(binding = 0) readonly  buffer Input  { float input_data[];  };
        layout(binding = 1) readonly  buffer Weight { float weight_data[]; };
        layout(binding = 2) readonly  buffer Bias   { float bias_data[];   };
        layout(binding = 3) writeonly buffer Output { float output_data[]; };

        shared float tileA[32][17]; // 32 pixels x 16 K, +1 col avoids bank conflicts
        shared float tileB[32][17]; // 32 channels x 16 K, +1 col avoids bank conflicts

        void main() {
            uint in_hw  = inHeight * inWidth;
            uint out_hw = outHeight * outWidth;
            uint M  = out_hw;         // rows = output pixels
            uint N  = outCh;          // cols = output channels
            uint kk = ksize * ksize;
            uint K  = inCh * kk;

            uint tx = gl_LocalInvocationID.x;
            uint ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;

            uint row_base = gl_WorkGroupID.x * 32u;
            uint col_base = gl_WorkGroupID.y * 32u;

            uint r = tid >> 1;             // row in tile (0..31)
            uint c_base = (tid & 1u) * 8u; // col in tile: 0 or 8

            uint gm = row_base + r;
            uint gn = col_base + r;

            uint oh = gm / outWidth;
            uint ow = gm % outWidth;

            bool valid_row = gm < M;
            bool valid_col = gn < N;

            float acc[4][4];
            [[unroll]] for (uint i = 0u; i < 4u; i++)
                [[unroll]] for (uint j = 0u; j < 4u; j++)
                    acc[i][j] = 0.0;

            uint numTiles = (K + 15u) / 16u;

            for (uint t = 0u; t < numTiles; t++) {
                uint k_base = t * 16u;

                uint gk0 = k_base + c_base;
                uint ic0 = (ksize == 3u && stride == 1u && padding == 1u) ? (gk0 / 9u) : 0u;
                uint kOff0 = (ksize == 3u && stride == 1u && padding == 1u) ? (gk0 - ic0 * 9u) : 0u;

                // Load tileA [32, 16] - im2col on the fly
                [[unroll]] for (uint p = 0u; p < 8u; p++) {
                    uint c = c_base + p;
                    uint gk = gk0 + p;
                    float aVal = 0.0;
                    if (valid_row && gk < K) {
                        if (ksize == 1u && stride == 1u && padding == 0u) {
                            aVal = input_data[gk * in_hw + gm];
                        } else if (ksize == 3u && stride == 1u && padding == 1u) {
                            uint kOff = kOff0 + p;
                            uint ic = ic0;
                            if (kOff >= 9u) { kOff -= 9u; ic++; }
                            uint kh = (kOff >= 6u) ? 2u : ((kOff >= 3u) ? 1u : 0u);
                            uint kw = kOff - kh * 3u;
                            int ih = int(oh + kh) - 1;
                            int iw = int(ow + kw) - 1;
                            if (uint(ih) < inHeight && uint(iw) < inWidth)
                                aVal = input_data[ic * in_hw + uint(ih) * inWidth + uint(iw)];
                        } else {
                            uint ic   = gk / kk;
                            uint kOff = gk % kk;
                            uint kh   = kOff / ksize;
                            uint kw   = kOff % ksize;
                            int ih = int(oh * stride + kh) - int(padding);
                            int iw = int(ow * stride + kw) - int(padding);
                            if (uint(ih) < inHeight && uint(iw) < inWidth)
                                aVal = input_data[ic * in_hw + uint(ih) * inWidth + uint(iw)];
                        }
                    }
                    tileA[r][c] = aVal;
                }

                // Load tileB [32, 16] - weights
                [[unroll]] for (uint p = 0u; p < 8u; p++) {
                    uint c = c_base + p;
                    uint gk = k_base + c;
                    tileB[r][c] = (valid_col && gk < K) ? weight_data[gn * K + gk] : 0.0;
                }

                barrier();

                [[unroll]] for (uint k = 0u; k < 16u; k++) {
                    float a0 = tileA[tx * 4u + 0u][k];
                    float a1 = tileA[tx * 4u + 1u][k];
                    float a2 = tileA[tx * 4u + 2u][k];
                    float a3 = tileA[tx * 4u + 3u][k];

                    float b0 = tileB[ty * 4u + 0u][k];
                    float b1 = tileB[ty * 4u + 1u][k];
                    float b2 = tileB[ty * 4u + 2u][k];
                    float b3 = tileB[ty * 4u + 3u][k];

                    acc[0][0] += a0 * b0;  acc[0][1] += a0 * b1;  acc[0][2] += a0 * b2;  acc[0][3] += a0 * b3;
                    acc[1][0] += a1 * b0;  acc[1][1] += a1 * b1;  acc[1][2] += a1 * b2;  acc[1][3] += a1 * b3;
                    acc[2][0] += a2 * b0;  acc[2][1] += a2 * b1;  acc[2][2] += a2 * b2;  acc[2][3] += a2 * b3;
                    acc[3][0] += a3 * b0;  acc[3][1] += a3 * b1;  acc[3][2] += a3 * b2;  acc[3][3] += a3 * b3;
                }

                barrier();
            }

            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                uint out_c = col_base + ty * 4u + j;
                if (out_c < N) {
                    float bVal = bias_data[out_c];
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        uint out_r = row_base + tx * 4u + i;
                        if (out_r < M) {
                            output_data[out_c * out_hw + out_r] = acc[i][j] + bVal;
                        }
                    }
                }
            }
        }
    """;

    /// <summary>
    /// 2D convolution via tiled implicit-GEMM with Float16 weights and vectorized f16vec4 loads.
    /// Input: [inCh, H, W] (Float32).
    /// Weight: [outCh, inCh, ksize, ksize] (Float16).
    /// Bias: [outCh] (Float32).
    /// Output: [outCh, outH, outW] (Float32).
    /// Dispatch: (ceil(outHeight*outWidth/32), ceil(outCh/32), 1) with local_size=(8,8,1).
    /// </summary>
    internal const string Conv2dImplicitGemmF16 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

        layout(push_constant) uniform Params {
            uint inCh;
            uint outCh;
            uint inHeight;
            uint inWidth;
            uint ksize;
            uint padding;
            uint stride;
            uint outHeight;
            uint outWidth;
        };

        layout(binding = 0) readonly  buffer Input    { float     input_data[];  };
        layout(binding = 1) readonly  buffer Weight   { float16_t weight_data[]; };
        layout(binding = 1) readonly  buffer WeightV4 { f16vec4   weight_vec4[]; };
        layout(binding = 2) readonly  buffer Bias     { float     bias_data[];   };
        layout(binding = 3) writeonly buffer Output   { float     output_data[]; };

        shared float tileA[32][17]; // 32 pixels x 16 K, +1 col avoids bank conflicts
        shared float tileB[32][17]; // 32 channels x 16 K, +1 col avoids bank conflicts

        void main() {
            uint in_hw  = inHeight * inWidth;
            uint out_hw = outHeight * outWidth;
            uint M  = out_hw;         // rows = output pixels
            uint N  = outCh;          // cols = output channels
            uint kk = ksize * ksize;
            uint K  = inCh * kk;

            uint tx = gl_LocalInvocationID.x;
            uint ty = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;

            uint row_base = gl_WorkGroupID.x * 32u;
            uint col_base = gl_WorkGroupID.y * 32u;

            uint r = tid >> 1;             // row in tile (0..31)
            uint c_base = (tid & 1u) * 8u; // col in tile: 0 or 8

            uint gm = row_base + r;
            uint gn = col_base + r;

            uint oh = gm / outWidth;
            uint ow = gm % outWidth;

            bool valid_row = gm < M;
            bool valid_col = gn < N;

            float acc[4][4];
            [[unroll]] for (uint i = 0u; i < 4u; i++)
                [[unroll]] for (uint j = 0u; j < 4u; j++)
                    acc[i][j] = 0.0;

            uint numTiles = (K + 15u) / 16u;
            bool k_is_vec4_aligned = ((K & 3u) == 0u);

            for (uint t = 0u; t < numTiles; t++) {
                uint k_base = t * 16u;

                uint gk0 = k_base + c_base;
                uint ic0 = (ksize == 3u && stride == 1u && padding == 1u) ? (gk0 / 9u) : 0u;
                uint kOff0 = (ksize == 3u && stride == 1u && padding == 1u) ? (gk0 - ic0 * 9u) : 0u;

                // Load tileA [32, 16] - im2col on the fly
                [[unroll]] for (uint p = 0u; p < 8u; p++) {
                    uint c = c_base + p;
                    uint gk = gk0 + p;
                    float aVal = 0.0;
                    if (valid_row && gk < K) {
                        if (ksize == 1u && stride == 1u && padding == 0u) {
                            aVal = input_data[gk * in_hw + gm];
                        } else if (ksize == 3u && stride == 1u && padding == 1u) {
                            uint kOff = kOff0 + p;
                            uint ic = ic0;
                            if (kOff >= 9u) { kOff -= 9u; ic++; }
                            uint kh = (kOff >= 6u) ? 2u : ((kOff >= 3u) ? 1u : 0u);
                            uint kw = kOff - kh * 3u;
                            int ih = int(oh + kh) - 1;
                            int iw = int(ow + kw) - 1;
                            if (uint(ih) < inHeight && uint(iw) < inWidth)
                                aVal = input_data[ic * in_hw + uint(ih) * inWidth + uint(iw)];
                        } else {
                            uint ic   = gk / kk;
                            uint kOff = gk % kk;
                            uint kh   = kOff / ksize;
                            uint kw   = kOff % ksize;
                            int ih = int(oh * stride + kh) - int(padding);
                            int iw = int(ow * stride + kw) - int(padding);
                            if (uint(ih) < inHeight && uint(iw) < inWidth)
                                aVal = input_data[ic * in_hw + uint(ih) * inWidth + uint(iw)];
                        }
                    }
                    tileA[r][c] = aVal;
                }

                // Load tileB [32, 16] - weights (Float16, vectorized f16vec4 loads)
                if (valid_col && (k_base + c_base + 7u < K) && k_is_vec4_aligned) {
                    uint base_vec = (gn * K + k_base + c_base) >> 2;
                    f16vec4 v0 = weight_vec4[base_vec];
                    f16vec4 v1 = weight_vec4[base_vec + 1u];
                    tileB[r][c_base + 0u] = float(v0.x);
                    tileB[r][c_base + 1u] = float(v0.y);
                    tileB[r][c_base + 2u] = float(v0.z);
                    tileB[r][c_base + 3u] = float(v0.w);
                    tileB[r][c_base + 4u] = float(v1.x);
                    tileB[r][c_base + 5u] = float(v1.y);
                    tileB[r][c_base + 6u] = float(v1.z);
                    tileB[r][c_base + 7u] = float(v1.w);
                } else {
                    [[unroll]] for (uint p = 0u; p < 8u; p++) {
                        uint c = c_base + p;
                        uint gk = k_base + c;
                        tileB[r][c] = (valid_col && gk < K) ? float(weight_data[gn * K + gk]) : 0.0;
                    }
                }

                barrier();

                [[unroll]] for (uint k = 0u; k < 16u; k++) {
                    float a0 = tileA[tx * 4u + 0u][k];
                    float a1 = tileA[tx * 4u + 1u][k];
                    float a2 = tileA[tx * 4u + 2u][k];
                    float a3 = tileA[tx * 4u + 3u][k];

                    float b0 = tileB[ty * 4u + 0u][k];
                    float b1 = tileB[ty * 4u + 1u][k];
                    float b2 = tileB[ty * 4u + 2u][k];
                    float b3 = tileB[ty * 4u + 3u][k];

                    acc[0][0] += a0 * b0;  acc[0][1] += a0 * b1;  acc[0][2] += a0 * b2;  acc[0][3] += a0 * b3;
                    acc[1][0] += a1 * b0;  acc[1][1] += a1 * b1;  acc[1][2] += a1 * b2;  acc[1][3] += a1 * b3;
                    acc[2][0] += a2 * b0;  acc[2][1] += a2 * b1;  acc[2][2] += a2 * b2;  acc[2][3] += a2 * b3;
                    acc[3][0] += a3 * b0;  acc[3][1] += a3 * b1;  acc[3][2] += a3 * b2;  acc[3][3] += a3 * b3;
                }

                barrier();
            }

            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                uint out_c = col_base + ty * 4u + j;
                if (out_c < N) {
                    float bVal = bias_data[out_c];
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        uint out_r = row_base + tx * 4u + i;
                        if (out_r < M) {
                            output_data[out_c * out_hw + out_r] = acc[i][j] + bVal;
                        }
                    }
                }
            }
        }
        """;

    // The input of Conv3x3Ahead, or some of its channels: fp32 [channel][pixel] to [64 pixels][four channels][pixel]. Neighbours then lie together; in the original, the channels of one
    // pixel are a power of two apart, and pictures of 256 pixels and more ran at half the speed. Dispatch (ceil(inCh / 16), ceil(pixels / 64)).
    internal const string PackPixels = """
        #version 450
        layout(local_size_x = 256) in;
        layout(push_constant) uniform PC { uint inCh; uint allCh; uint firstCh; uint pixels; } pc;   // allCh: channels of the whole output; firstCh: where these begin
        layout(binding = 0) readonly  buffer InBuf  { float in_data[]; };
        layout(binding = 1) writeonly buffer OutBuf { vec4 packed_data[]; };
        void main() {
            uint pixels = pc.pixels, tile = gl_WorkGroupID.y, group = gl_WorkGroupID.x * 4u + (gl_LocalInvocationID.x >> 6), p = gl_LocalInvocationID.x & 63u;
            uint at = tile * 64u + p;
            if (at >= pixels || group >= pc.inCh / 4u) return;
            uint c = group * 4u;
            packed_data[(tile * (pc.allCh / 4u) + pc.firstCh / 4u + group) * 64u + p] = vec4(in_data[c * pixels + at], in_data[(c + 1u) * pixels + at], in_data[(c + 2u) * pixels + at], in_data[(c + 3u) * pixels + at]);
        }
        """;

    // The weights of Conv3x3Ahead: half precision [output][input][9] to [128 outputs][four inputs][input * 9 + place][four outputs], so that threads store whole
    // vectors instead of single numbers (1.4 to 1.6 times as fast). Dispatch (ceil(inCh * 9 / 8), ceil(outCh / 128)).
    internal const string TurnWeights3x3 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require
        layout(local_size_x = 256) in;
        layout(push_constant) uniform PC { uint inCh; uint outCh; uint height; uint width; } pc;
        layout(binding = 0) readonly  buffer InBuf  { float16_t w_data[]; };
        layout(binding = 1) writeonly buffer OutBuf { f16vec4 packed_data[]; };
        void main() {
            uint groups = pc.inCh / 4u, i = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x, k = i / 32u, n = gl_WorkGroupID.y * 128u + (i & 31u) * 4u;
            if (k >= groups * 36u) return;
            f16vec4 v = f16vec4(0.0);
            for (uint j = 0u; j < 4u; j++) if (n + j < pc.outCh) v[j] = w_data[(n + j) * pc.inCh * 9u + k];
            packed_data[(gl_WorkGroupID.y * groups * 36u + k) * 32u + (i & 31u)] = v;
        }
        """;

    /// <summary>
    /// 3x3 convolution, stride 1, padding 1, over the output of <see cref="PackPixels"/> and <see cref="TurnWeights3x3"/>. 256 threads own 64 pixels by 128 output
    /// channels, 4 by 8 each, and take four input channels per step; the next ones are asked for while the sums run, as in SgemmAheadBody. inCh must be a multiple of 4.
    /// Pixels and sums are fp32, and the results are the same numbers as Conv2dImplicitGemmF16B64's. In half precision it was 1.5 times as fast again (1.6 instead of 2.4 s
    /// for a 512x512 picture's convolutions, 4.1 s before), but moved 3% of an SDXL picture's values by one step of 255 and a few by up to 4.6 (2026-12-24).
    /// Radeon 5700G, with both packings, against Conv2dImplicitGemmF16B64: 512 to 512 channels at 64x64 30 -> 19 ms, at 256x256 496 -> 285; 256 to 256 at 512x512
    /// 565 -> 291; 1280 to 1280 at 16x16 15 -> 13. Dispatch (ceil(outCh / 128), ceil(pixels / 64)).
    /// </summary>
    internal const string Conv3x3Ahead = "#version 450\n" + Conv3x3AheadBody;

    /// <summary>
    /// <see cref="Conv3x3Ahead"/> with the 36 products of a step added up in half precision and the steps in fp32: 1.3 to 1.4 times as fast on a Radeon 5700G (three pictures of 256 to 256
    /// channels at 176x320 175 -> 135 ms, 1024 to 1024 at 88x160 208 -> 149), and results about 1e-3 of their size off. Sums kept in half precision throughout are no
    /// faster and seven times as far off. Wan 2.2's converter on a photograph: 0.05 of 255 off as a rule, 0.7 at most (2026-12-27). For values up to some thousands: a step's sum must stay below 65504.
    /// </summary>
    internal const string Conv3x3AheadHalf = "#version 450\n#define HALF_STEPS\n" + Conv3x3AheadBody;

    private const string Conv3x3AheadBody = """
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require
        layout(local_size_x = 16, local_size_y = 16) in;
        layout(push_constant) uniform PC { uint inCh; uint outCh; uint height; uint width; } pc;
        layout(binding = 0) readonly  buffer InBuf     { vec4 in_data[]; };      // from PackPixels
        layout(binding = 1) readonly  buffer WeightBuf { f16vec4 w_data[]; };   // from TurnWeights3x3
        layout(binding = 2) readonly  buffer BiasBuf   { float bias_data[]; };
        layout(binding = 3) writeonly buffer OutBuf    { float out_data[]; };
        // The sums in half precision need an explicit fma: written as + and *, the Radeon's driver does not put two of them into one instruction, and nothing is won.
        #ifdef HALF_STEPS
        #define NUMBER4 f16vec4
        #define ADD_PRODUCT(sum, x, y) sum = fma(f16vec4(x), y, sum)
        #else
        #define NUMBER4 vec4
        #define ADD_PRODUCT(sum, x, y) sum += x * y
        #endif
        shared NUMBER4 tileA[36][16];   // [input channel of four * 9 + place in the 3x3][group of 4 pixels]
        shared f16vec4 tileB[36][32];   // the same weights, [..][group of 4 output channels]
        void main() {
            uint tid = gl_LocalInvocationIndex, tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;   // 4 pixels, 8 output channels
            int pixels = int(pc.height * pc.width), width = int(pc.width);
            uint groups = pc.inCh / 4u;
            // Strips of four tiles of pixels; within a strip, one block of output channels after the other, as in SgemmAheadBody.
            uint at = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x, stripSize = gl_NumWorkGroups.x * 4u;
            uint strip = at / stripSize, inStrip = at % stripSize, high = min(4u, gl_NumWorkGroups.y - strip * 4u);
            int pixelBase = int((strip * 4u + inStrip % high) * 64u); uint outBase = (inStrip / high) * 128u;

            // Of the three rows of 66 pixels around the tile a thread reads one pixel, four channels at once. It counts for up to three output pixels: as their left, middle or right one.
            uint row = tid / 66u; int col = int(tid % 66u);
            int from = pixelBase + (int(row) - 1) * width + col - 1;
            bool isPixel = row < 3u && from >= 0 && from < pixels;
            uint inAt = isPixel ? (uint(from) >> 6) * groups * 64u + (uint(from) & 63u) : 0u;
            bool counts[3];
            [[unroll]] for (int dx = 0; dx < 3; dx++) {
                int o = col - dx, place = pixelBase + o, x = place % width + dx - 1;
                counts[dx] = isPixel && o >= 0 && o < 64 && place < pixels && x >= 0 && x < width;
            }
            uint wAt = (inStrip / high) * groups * 1152u + tid;
            vec4 a; f16vec4 w[5];
            #define FETCH(g) { a = in_data[inAt + (g) * 64u]; [[unroll]] for (uint i = 0u; i < 4u; i++) w[i] = w_data[wAt + (g) * 1152u + i * 256u]; if (tid < 128u) w[4] = w_data[wAt + (g) * 1152u + 1024u]; }
            #define STORE { NUMBER4 n = NUMBER4(a); \
                [[unroll]] for (int dx = 0; dx < 3; dx++) if (counts[dx]) { uint o = uint(col - dx); [[unroll]] for (uint c = 0u; c < 4u; c++) tileA[c * 9u + row * 3u + uint(dx)][o >> 2][o & 3u] = n[c]; } \
                [[unroll]] for (uint i = 0u; i < 4u; i++) tileB[i * 8u + (tid >> 5)][tid & 31u] = w[i]; \
                if (tid < 128u) tileB[32u + (tid >> 5)][tid & 31u] = w[4]; }

            vec4 acc[4][2];
            [[unroll]] for (uint i = 0u; i < 4u; i++) { acc[i][0] = vec4(0.0); acc[i][1] = vec4(0.0); }
            // Places outside the picture are never written after this.
            [[unroll]] for (uint i = tid; i < 576u; i += 256u) tileA[i >> 4][i & 15u] = NUMBER4(0.0);
            FETCH(0u)
            barrier();
            STORE
            barrier();
            for (uint t = 0u; t < groups; t++) {
                uint next = min(t + 1u, groups - 1u);
                FETCH(next)
                #ifdef HALF_STEPS
                f16vec4 sum[4][2];
                [[unroll]] for (uint i = 0u; i < 4u; i++) { sum[i][0] = f16vec4(0.0); sum[i][1] = f16vec4(0.0); }
                #else
                #define sum acc
                #endif
                [[unroll]] for (uint k = 0u; k < 36u; k++) {
                    NUMBER4 p = tileA[k][tx], b0 = NUMBER4(tileB[k][ty * 2u]), b1 = NUMBER4(tileB[k][ty * 2u + 1u]);
                    [[unroll]] for (uint i = 0u; i < 4u; i++) { ADD_PRODUCT(sum[i][0], p[i], b0); ADD_PRODUCT(sum[i][1], p[i], b1); }
                }
                #ifdef HALF_STEPS
                [[unroll]] for (uint i = 0u; i < 4u; i++) { acc[i][0] += vec4(sum[i][0]); acc[i][1] += vec4(sum[i][1]); }
                #endif
                barrier();
                STORE
                barrier();
            }
            [[unroll]] for (uint j = 0u; j < 8u; j++) {
                uint c = outBase + ty * 8u + j;
                if (c >= pc.outCh) continue;
                float bias = bias_data[c];
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    int o = pixelBase + int(tx * 4u + i);
                    if (o < pixels) out_data[c * uint(pixels) + uint(o)] = acc[i][j >> 2][j & 3u] + bias;
                }
            }
        }
        """;

    /// <summary>
    /// 2D convolution via implicit-GEMM with a 64x64 output tile and 8x8 accumulators per thread (weights Float16,
    /// f16vec4 loads, input Float32). Same math and output layout as Conv2dImplicitGemmF16. Experiment 2026-11-30.
    /// </summary>
    internal const string Conv2dImplicitGemmF16B64 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require
        #extension GL_EXT_control_flow_attributes : enable

        // 64x64 output tile, 8x8 accumulators per thread (64 threads). Weights are read as f16vec4, so the
        // dispatcher only selects this kernel when inCh*ksize*ksize is a multiple of 4.
        layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

        layout(push_constant) uniform Params {
            uint inCh;
            uint outCh;
            uint inHeight;
            uint inWidth;
            uint ksize;
            uint padding;
            uint stride;
            uint outHeight;
            uint outWidth;
        };

        layout(binding = 0) readonly  buffer Input    { float     input_data[];  };
        layout(binding = 1) readonly  buffer WeightV4 { f16vec4   weight_vec4[]; };
        layout(binding = 2) readonly  buffer Bias     { float     bias_data[];   };
        layout(binding = 3) writeonly buffer Output   { float     output_data[]; };

        shared float tileA[64][17];
        shared float tileB[64][17];

        float weightAt(uint idx) {
            f16vec4 v = weight_vec4[idx >> 2];
            uint c = idx & 3u;
            return float(c == 0u ? v.x : (c == 1u ? v.y : (c == 2u ? v.z : v.w)));
        }

        void main() {
            uint in_hw  = inHeight * inWidth;
            uint out_hw = outHeight * outWidth;
            uint M  = out_hw;
            uint N  = outCh;
            uint kk = ksize * ksize;
            uint K  = inCh * kk;

            uint tx  = gl_LocalInvocationID.x;
            uint ty  = gl_LocalInvocationID.y;
            uint tid = ty * 8u + tx;

            uint row_base = gl_WorkGroupID.x * 64u;
            uint col_base = gl_WorkGroupID.y * 64u;

            uint gm = row_base + tid;   // this thread loads output pixel row tid
            uint gn = col_base + tid;   // and output channel (weight row) tid
            bool valid_row = gm < M;
            bool valid_col = gn < N;
            uint oh = valid_row ? gm / outWidth : 0u;
            uint ow = valid_row ? gm % outWidth : 0u;

            float acc[8][8];
            [[unroll]] for (uint i = 0u; i < 8u; i++)
                [[unroll]] for (uint j = 0u; j < 8u; j++)
                    acc[i][j] = 0.0;

            uint numTiles = (K + 15u) / 16u;
            for (uint t = 0u; t < numTiles; t++) {
                uint k_base = t * 16u;

                // A: this thread's pixel row, 16 consecutive K values (im2col on the fly).
                [[unroll]] for (uint p = 0u; p < 16u; p++) {
                    uint gk = k_base + p;
                    float aVal = 0.0;
                    if (valid_row && gk < K) {
                        if (ksize == 1u && stride == 1u && padding == 0u) {
                            aVal = input_data[gk * in_hw + gm];
                        } else if (ksize == 3u && stride == 1u && padding == 1u) {
                            uint ic = gk / 9u;
                            uint kOff = gk - ic * 9u;
                            uint kh = kOff / 3u;
                            uint kw = kOff - kh * 3u;
                            int ih = int(oh + kh) - 1;
                            int iw = int(ow + kw) - 1;
                            if (uint(ih) < inHeight && uint(iw) < inWidth)
                                aVal = input_data[ic * in_hw + uint(ih) * inWidth + uint(iw)];
                        } else {
                            uint ic   = gk / kk;
                            uint kOff = gk % kk;
                            uint kh   = kOff / ksize;
                            uint kw   = kOff % ksize;
                            int ih = int(oh * stride + kh) - int(padding);
                            int iw = int(ow * stride + kw) - int(padding);
                            if (uint(ih) < inHeight && uint(iw) < inWidth)
                                aVal = input_data[ic * in_hw + uint(ih) * inWidth + uint(iw)];
                        }
                    }
                    tileA[tid][p] = aVal;
                }

                // B: this thread's output channel, 16 consecutive K weights.
                if (valid_col && (k_base + 16u <= K)) {
                    uint base_vec = (gn * K + k_base) >> 2;
                    [[unroll]] for (uint q = 0u; q < 4u; q++) {
                        f16vec4 v = weight_vec4[base_vec + q];
                        tileB[tid][q * 4u + 0u] = float(v.x);
                        tileB[tid][q * 4u + 1u] = float(v.y);
                        tileB[tid][q * 4u + 2u] = float(v.z);
                        tileB[tid][q * 4u + 3u] = float(v.w);
                    }
                } else {
                    [[unroll]] for (uint p = 0u; p < 16u; p++) {
                        uint gk = k_base + p;
                        tileB[tid][p] = (valid_col && gk < K) ? weightAt(gn * K + gk) : 0.0;
                    }
                }

                barrier();

                [[unroll]] for (uint k = 0u; k < 16u; k++) {
                    float a[8];
                    float b[8];
                    [[unroll]] for (uint i = 0u; i < 8u; i++) a[i] = tileA[tx * 8u + i][k];
                    [[unroll]] for (uint j = 0u; j < 8u; j++) b[j] = tileB[ty * 8u + j][k];
                    [[unroll]] for (uint i = 0u; i < 8u; i++)
                        [[unroll]] for (uint j = 0u; j < 8u; j++)
                            acc[i][j] += a[i] * b[j];
                }

                barrier();
            }

            [[unroll]] for (uint j = 0u; j < 8u; j++) {
                uint out_c = col_base + ty * 8u + j;
                if (out_c < N) {
                    float bVal = bias_data[out_c];
                    [[unroll]] for (uint i = 0u; i < 8u; i++) {
                        uint out_r = row_base + tx * 8u + i;
                        if (out_r < M) {
                            output_data[out_c * out_hw + out_r] = acc[i][j] + bVal;
                        }
                    }
                }
            }
        }
        """;

    /// <summary>
    /// Fused GroupNorm + SiLU for [C,H,W] tensors (32 groups by convention -- matches this
    /// codebase's VAE/UNet usage everywhere). One workgroup per group; two passes over that
    /// group's `chansPerGroup*H*W` elements (grid-stride reduction for mean/variance, then a
    /// normalize+affine+SiLU pass), with a standard shared-memory tree reduction in between.
    ///
    /// Added 2026-09-11 as part of the "full GPU residency" ResBlock rewrite: GroupNorm/SiLU
    /// previously ran on the CPU float[] already in hand from the prior conv's Download() --
    /// adding a GPU version with its OWN Upload/Download would have been a pure regression (two
    /// new round-trips replacing zero). This shader only pays off chained with GPU-resident
    /// conv outputs (Conv2dImplicitGemm's output Tensor feeds directly into this, whose output
    /// Tensor feeds directly into the next conv), never downloading to CPU until a real block
    /// boundary is reached.
    ///
    /// input [C, H, W], weight [C], bias [C] → output [C, H, W] (SiLU-activated).
    /// Push constants: { c, hw, groups, eps }.
    /// Bindings: 0=input, 1=weight, 2=bias, 3=output.
    /// Dispatch: (groups, 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string GroupNormSilu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint c;
            uint hw;
            uint groups;
            float eps;
        };

        layout(binding = 0) readonly  buffer Input  { float x[];      };
        layout(binding = 1) readonly  buffer Weight { float weight[]; };
        layout(binding = 2) readonly  buffer Bias   { float bias[];   };
        layout(binding = 3) writeonly buffer Output { float y[];      };

        shared float sSum[256];
        shared float sSumSq[256];
        shared float sMean;
        shared float sInvStd;

        void main() {
            uint g   = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            uint chansPerGroup = c / groups;
            uint groupElems = chansPerGroup * hw;
            uint groupBase  = g * groupElems; // channels are outermost in [C,H,W] -- a group's
                                               // channels are contiguous in the flat array.

            // Pass 1: grid-stride reduction for sum and sum-of-squares.
            float sum = 0.0, sumSq = 0.0;
            for (uint i = tid; i < groupElems; i += 256u) {
                float v = x[groupBase + i];
                sum   += v;
                sumSq += v * v;
            }
            sSum[tid]   = sum;
            sSumSq[tid] = sumSq;
            barrier();
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    sSum[tid]   += sSum[tid + stride];
                    sSumSq[tid] += sSumSq[tid + stride];
                }
                barrier();
            }
            if (tid == 0u) {
                float mean = sSum[0] / float(groupElems);
                float var  = sSumSq[0] / float(groupElems) - mean * mean;
                sMean   = mean;
                sInvStd = 1.0 / sqrt(max(var, 0.0) + eps);
            }
            barrier();

            float mean   = sMean;
            float invStd = sInvStd;

            // Pass 2: normalize + affine + SiLU.
            for (uint i = tid; i < groupElems; i += 256u) {
                uint chLocal = i / hw;
                uint ch = g * chansPerGroup + chLocal;
                float v = (x[groupBase + i] - mean) * invStd * weight[ch] + bias[ch];
                y[groupBase + i] = v / (1.0 + exp(-v));
            }
        }
        """;

    /// <summary>
    /// Plain GroupNorm (NO activation fused in) for [C,H,W] tensors, 32 groups -- added
    /// 2026-09-12 (docs/067 Stage 3a) for `SpatialTransformer`'s pre-`proj_in` norm, which the
    /// real model applies with no SiLU (unlike ResBlock's norms, where `GroupNormSilu` above is
    /// correct). Identical reduction structure to `GroupNormSilu`, just without the sigmoid pass.
    /// input [C, H, W], weight [C], bias [C] -> output [C, H, W].
    /// Push constants: { c, hw, groups, eps }.
    /// Bindings: 0=input, 1=weight, 2=bias, 3=output.
    /// Dispatch: (groups, 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string GroupNormGpu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint c;
            uint hw;
            uint groups;
            float eps;
        };

        layout(binding = 0) readonly  buffer Input  { float x[];      };
        layout(binding = 1) readonly  buffer Weight { float weight[]; };
        layout(binding = 2) readonly  buffer Bias   { float bias[];   };
        layout(binding = 3) writeonly buffer Output { float y[];      };

        shared float sSum[256];
        shared float sSumSq[256];
        shared float sMean;
        shared float sInvStd;

        void main() {
            uint g   = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            uint chansPerGroup = c / groups;
            uint groupElems = chansPerGroup * hw;
            uint groupBase  = g * groupElems;

            float sum = 0.0, sumSq = 0.0;
            for (uint i = tid; i < groupElems; i += 256u) {
                float v = x[groupBase + i];
                sum   += v;
                sumSq += v * v;
            }
            sSum[tid]   = sum;
            sSumSq[tid] = sumSq;
            barrier();
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    sSum[tid]   += sSum[tid + stride];
                    sSumSq[tid] += sSumSq[tid + stride];
                }
                barrier();
            }
            if (tid == 0u) {
                float mean = sSum[0] / float(groupElems);
                float var  = sSumSq[0] / float(groupElems) - mean * mean;
                sMean   = mean;
                sInvStd = 1.0 / sqrt(max(var, 0.0) + eps);
            }
            barrier();

            float mean   = sMean;
            float invStd = sInvStd;
            for (uint i = tid; i < groupElems; i += 256u) {
                uint chLocal = i / hw;
                uint ch = g * chansPerGroup + chLocal;
                y[groupBase + i] = (x[groupBase + i] - mean) * invStd * weight[ch] + bias[ch];
            }
        }
        """;

    /// <summary>
    /// In-place per-channel scalar broadcast-add: x[c,h,w] += bias[c] for every spatial position.
    /// Added 2026-09-12 for the SDXL UNet GPU-residency rewrite (docs/067) -- ResBlock's timestep-
    /// embedding injection (`emb_layers.1`'s projected [outC] vector added identically across every
    /// spatial position of the [outC,H,W] conv output) has no existing GPU primitive to reuse: it
    /// isn't a same-shape elementwise add (`AddInPlace` needs matching shapes), and it isn't
    /// GroupNorm/SiLU. A genuinely new, minimal op, not a premature fusion -- there is nothing to
    /// fuse into.
    /// input/output [C, H, W] (in-place), bias [C].
    /// Push constants: { c, hw }.
    /// Bindings: 0=data (in/out), 1=bias.
    /// Dispatch: (ceil(c*hw/256), 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string AddChannelBroadcast = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint c;
            uint hw;
        };

        layout(binding = 0) buffer Data { float data[]; };
        layout(binding = 1) readonly buffer Bias { float bias[]; };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = c * hw;
            if (idx >= total) return;
            uint ch = idx / hw;
            data[idx] += bias[ch];
        }
        """;

    /// <summary>
    /// In-place row broadcast-add: x[row,d] += bias[d] for every row -- the standard Linear-layer
    /// bias, added 2026-09-12 for the SDXL UNet GPU-residency rewrite (docs/067). Distinct from
    /// <see cref="AddChannelBroadcast"/> above: that one repeats a per-CHANNEL scalar across a
    /// contiguous spatial block ([C,H,W] layout); this one repeats a full [D]-length vector
    /// identically across N rows ([N,D] layout, the shape every `Lin()`/GEMM output actually has).
    /// The two are transposed with respect to which axis is broadcast and which varies fastest --
    /// not interchangeable.
    /// input/output [N, D] (in-place), bias [D].
    /// Push constants: { n, d }.
    /// Bindings: 0=data (in/out), 1=bias.
    /// Dispatch: (ceil(n*d/256), 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string AddRowBroadcast = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint n;
            uint d;
        };

        layout(binding = 0) buffer Data { float data[]; };
        layout(binding = 1) readonly buffer Bias { float bias[]; };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = n * d;
            if (idx >= total) return;
            uint col = idx % d;
            data[idx] += bias[col];
        }
        """;

    /// <summary>
    /// LayerNorm over the last axis of a [N, C] tensor (one workgroup per row), with per-channel
    /// affine weight/bias -- added 2026-09-12 (docs/067 Stage 3a) so SpatialTransformer's
    /// per-block pre-attention/pre-FFN norms can run GPU-resident instead of downloading to CPU
    /// for `DiffusionOps.LayerNorm`. Same reduction structure as `GroupNormSilu` above, one row
    /// instead of one GroupNorm group, no activation fused in (norm output feeds a Linear
    /// projection next, not an activation).
    /// input [N, C], weight [C], bias [C] -> output [N, C].
    /// Push constants: { n, c, eps }.
    /// Bindings: 0=input, 1=weight, 2=bias, 3=output.
    /// Dispatch: (n, 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string LayerNormGpu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint n;
            uint c;
            float eps;
        };

        layout(binding = 0) readonly  buffer Input  { float x[];      };
        layout(binding = 1) readonly  buffer Weight { float weight[]; };
        layout(binding = 2) readonly  buffer Bias   { float bias[];   };
        layout(binding = 3) writeonly buffer Output { float y[];      };

        shared float sSum[256];
        shared float sSumSq[256];
        shared float sMean;
        shared float sInvStd;

        void main() {
            uint row = gl_WorkGroupID.x;
            uint tid = gl_LocalInvocationID.x;
            uint rowBase = row * c;

            float sum = 0.0, sumSq = 0.0;
            for (uint i = tid; i < c; i += 256u) {
                float v = x[rowBase + i];
                sum   += v;
                sumSq += v * v;
            }
            sSum[tid]   = sum;
            sSumSq[tid] = sumSq;
            barrier();
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    sSum[tid]   += sSum[tid + stride];
                    sSumSq[tid] += sSumSq[tid + stride];
                }
                barrier();
            }
            if (tid == 0u) {
                float mean = sSum[0] / float(c);
                float var  = sSumSq[0] / float(c) - mean * mean;
                sMean   = mean;
                sInvStd = 1.0 / sqrt(max(var, 0.0) + eps);
            }
            barrier();

            float mean   = sMean;
            float invStd = sInvStd;
            for (uint i = tid; i < c; i += 256u) {
                y[rowBase + i] = (x[rowBase + i] - mean) * invStd * weight[i] + bias[i];
            }
        }
        """;

    /// <summary>
    /// GEGLU gate: input [N, 2*D] (val half followed by gate half, matching this codebase's
    /// `ff.net.0.proj` weight layout) -> output [N, D] = val * gelu_tanh(gate). Added 2026-09-12
    /// (docs/067 Stage 3a) as the GPU-resident counterpart of `SpatialTransformer`'s CPU
    /// `Parallel.For` GEGLU gating loop -- same tanh-approximate GELU formula.
    /// Push constants: { n, d }.
    /// Bindings: 0=input [N,2D], 1=output [N,D].
    /// Dispatch: (ceil(n*d/256), 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string GeGlu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint n;
            uint d;
        };

        layout(binding = 0) readonly  buffer Input  { float x[]; };
        layout(binding = 1) writeonly buffer Output { float y[]; };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = n * d;
            if (idx >= total) return;
            uint row = idx / d;
            uint col = idx % d;
            uint base2 = row * (2u * d);
            float val  = x[base2 + col];
            float gate = x[base2 + d + col];
            float arg  = 0.79788456 * (gate + 0.044715 * gate * gate * gate);
            float th   = (arg > 10.0) ? 1.0 : ((arg < -10.0) ? -1.0 : tanh(arg));
            float geluGate = 0.5 * gate * (1.0 + th);
            y[idx] = val * geluGate;
        }
        """;

    /// <summary>
    /// Permute [C, H, W] -> [H*W, C] (channels-first to sequence-first), the layout conversion
    /// SpatialTransformer needs before its Linear projections operate on per-token rows. Added
    /// 2026-09-12 (docs/067 Stage 1/3a) as a genuine GPU kernel instead of silently reintroducing
    /// this as a CPU round-trip once the surrounding chain is resident -- see docs/067's "GPU
    /// layout/reshape operations are part of residency, not an optimisation afterthought" note.
    /// Push constants: { c, hw }.
    /// Bindings: 0=input [C,HW], 1=output [HW,C].
    /// Dispatch: (ceil(c*hw/256), 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string PermuteChwToHwc = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint c;
            uint hw;
        };

        layout(binding = 0) readonly  buffer Input  { float x[]; };
        layout(binding = 1) writeonly buffer Output { float y[]; };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = c * hw;
            if (idx >= total) return;
            uint ch = idx / hw;
            uint s  = idx % hw;
            y[s * c + ch] = x[idx];
        }
        """;

    /// <summary>Inverse of <see cref="PermuteChwToHwc"/>: [H*W, C] -> [C, H, W].
    /// Push constants: { c, hw }. Bindings: 0=input [HW,C], 1=output [C,HW].
    /// Dispatch: (ceil(c*hw/256), 1, 1) with local_size=(256,1,1).</summary>
    internal const string PermuteHwcToChw = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint c;
            uint hw;
        };

        layout(binding = 0) readonly  buffer Input  { float x[]; };
        layout(binding = 1) writeonly buffer Output { float y[]; };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = c * hw;
            if (idx >= total) return;
            uint ch = idx / hw;
            uint s  = idx % hw;
            y[idx] = x[s * c + ch];
        }
        """;

    /// <summary>
    /// Multi-head scaled-dot-product attention (bidirectional, no causal mask, no KV cache) for
    /// vision-transformer-shaped self/cross attention -- added 2026-09-11 for SdxlUNet2D
    /// ConditionModel's SpatialTransformer, whose Q/K/V come from a diffusion UNet's spatial
    /// tokens (self-attn, up to hw=4096 query/key positions) or a fixed 77-token text context
    /// (cross-attn), NOT the causal/KV-cached shape this codebase's existing `Attention`/
    /// `AttentionBatched` LLM-decode shaders assume -- those don't apply here.
    ///
    /// One thread per (query position, head) pair; each thread runs the WHOLE attention row
    /// on its own via online (numerically-stable, single-pass) softmax -- the standard
    /// flash-attention-style running max/sum/accumulator rescaling trick, not a two-pass
    /// materialize-then-normalize approach. No shared memory, no barriers: correctness is easier
    /// to verify in isolation than a tiled/blocked kernel, at some bandwidth cost (each thread
    /// re-reads K/V from global memory independently rather than caching tiles) -- deliberately
    /// the simpler, lower-risk design for a first real GPU attention kernel in this codebase.
    ///
    /// Math matches DiffusionOps.MultiHeadAttention exactly: scale = 1/sqrt(headDim), numerically
    /// stable softmax (running max), no additive bias, no mask.
    ///
    /// input layout: Q [qSeq, numHeads*headDim], K/V [kvSeq, numHeads*headDim] (heads interleaved
    /// contiguously within each token's row -- token i head h dim d is at
    /// row*numHeads*headDim + h*headDim + d). Output same layout as Q.
    ///
    /// headDim is capped at 128 by the shader's fixed-size local accumulator array (GLSL has no
    /// dynamically-sized local arrays) -- every real caller in this codebase uses headDim=64.
    ///
    /// Push constants: { qSeq, kvSeq, numHeads, headDim }.
    /// Bindings: 0=Q, 1=K, 2=V, 3=Output.
    /// Dispatch: (ceil(qSeq*numHeads/256), 1, 1) with local_size=(256,1,1).
    /// </summary>
    internal const string MultiHeadAttention = """
        #version 450
        layout(local_size_x = 256) in;

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            uint headDim;
        };

        layout(binding = 0) readonly  buffer QBuf { float q_data[]; };
        layout(binding = 1) readonly  buffer KBuf { float k_data[]; };
        layout(binding = 2) readonly  buffer VBuf { float v_data[]; };
        layout(binding = 3) writeonly buffer OBuf { float o_data[]; };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint totalWork = qSeq * numHeads;
            if (idx >= totalWork) return;

            uint i = idx / numHeads;
            uint h = idx % numHeads;
            uint dim = numHeads * headDim;

            float scale = inversesqrt(float(headDim));
            uint qBase = i * dim + h * headDim;

            float m = -3.402823e38;
            float l = 0.0;
            float acc[256];
            for (uint d = 0u; d < headDim; d++) acc[d] = 0.0;

            for (uint j = 0u; j < kvSeq; j++) {
                uint kBase = j * dim + h * headDim;
                float dot = 0.0;
                for (uint d = 0u; d < headDim; d++)
                    dot += q_data[qBase + d] * k_data[kBase + d];
                float score = dot * scale;

                float mNew = max(m, score);
                float correction = exp(m - mNew);
                float p = exp(score - mNew);
                l = l * correction + p;

                uint vBase = j * dim + h * headDim;
                for (uint d = 0u; d < headDim; d++)
                    acc[d] = acc[d] * correction + p * v_data[vBase + d];

                m = mNew;
            }

            uint oBase = i * dim + h * headDim;
            for (uint d = 0u; d < headDim; d++)
                o_data[oBase + d] = acc[d] / l;
        }
        """;

    /// <summary>
    /// Vectorized tiled ("flash-attention"-style) variant of MultiHeadAttention for HEAD_DIM=64 (SDXL, SD 1.5).
    /// Uses workgroup LDS tiling over Q (BR=32), K/V (BC=16) with 128 threads (2 wavefronts).
    /// Vectorized vec4 128-bit loads, direct in-register dot products, and coalesced LDS accesses.
    ///
    /// input layout: Q [qSeq, numHeads*headDim], K/V [kvSeq, numHeads*headDim] (heads interleaved
    /// per token, matching MultiHeadAttention above). Output same layout as Q.
    ///
    /// Push constants: { qSeq, kvSeq, numHeads, scale }.
    /// Bindings: 0=Q, 1=K, 2=V, 3=Output.
    /// Dispatch: (ceil(qSeq/32), 1, numHeads) with local_size=(128,1,1).
    /// </summary>
    internal const string MultiHeadAttentionTiled = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define HEAD_DIM   64
        #define BR         32
        #define BC         16
        #define WG_SIZE    128

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4 o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared vec4 q_tile[BR * 16];
        shared vec4 k_tile[BC * 16];
        shared vec4 v_tile[BC * 16];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint qr = tid >> 2;
            const uint sub = tid & 3u;
            const uint kc = sub * 4u;
            const uint q_row = gl_WorkGroupID.x * BR + qr;

            const uint h = gl_WorkGroupID.z;
            const uint headVecOff = (h * HEAD_DIM) >> 2;
            const uint dimVec = (p.numHeads * HEAD_DIM) >> 2;

            [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                uint idx = tid + p_load * 128u;
                uint r = idx >> 4;
                uint d = idx & 15u;
                uint globalQ = gl_WorkGroupID.x * BR + r;
                if (globalQ < p.qSeq) {
                    q_tile[idx] = q_vec[globalQ * dimVec + headVecOff + d];
                } else {
                    q_tile[idx] = vec4(0.0);
                }
            }

            if (tid < BR) {
                row_m[tid] = NEG_INF;
                row_l[tid] = 0.0;
                row_alpha[tid] = 0.0;
            }
            barrier();

            vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                [[unroll]] for (uint p_load = 0u; p_load < 2u; ++p_load) {
                    uint idx = tid + p_load * 128u;
                    uint r = idx >> 4;
                    uint d = idx & 15u;
                    uint globalK = tile_base + r;
                    if (globalK < p.kvSeq) {
                        k_tile[idx] = k_vec[globalK * dimVec + headVecOff + d];
                        v_tile[idx] = v_vec[globalK * dimVec + headVecOff + d];
                    } else {
                        k_tile[idx] = vec4(0.0);
                        v_tile[idx] = vec4(0.0);
                    }
                }
                barrier();

                if (q_valid) {
                    uint q_base = qr * 16u;
                    float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    [[unroll]] for (uint d = 0u; d < 16u; ++d) {
                        vec4 q_val = q_tile[q_base + d];
                        s0 += dot(q_val, k_tile[(kc + 0u) * 16u + d]);
                        s1 += dot(q_val, k_tile[(kc + 1u) * 16u + d]);
                        s2 += dot(q_val, k_tile[(kc + 2u) * 16u + d]);
                        s3 += dot(q_val, k_tile[(kc + 3u) * 16u + d]);
                    }

                    s0 = (tile_base + kc + 0u < p.kvSeq) ? s0 * p.scale : NEG_INF;
                    s1 = (tile_base + kc + 1u < p.kvSeq) ? s1 * p.scale : NEG_INF;
                    s2 = (tile_base + kc + 2u < p.kvSeq) ? s2 * p.scale : NEG_INF;
                    s3 = (tile_base + kc + 3u < p.kvSeq) ? s3 * p.scale : NEG_INF;

                    score_tile[qr * BC + kc + 0u] = s0;
                    score_tile[qr * BC + kc + 1u] = s1;
                    score_tile[qr * BC + kc + 2u] = s2;
                    score_tile[qr * BC + kc + 3u] = s3;
                }
                barrier();

                if (tid < BR && (gl_WorkGroupID.x * BR + tid < p.qSeq)) {
                    float m_old = row_m[tid];
                    float l_old = row_l[tid];

                    float tile_max = NEG_INF;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        tile_max = max(tile_max, score_tile[tid * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[tid] = alpha;

                    float tile_sum = 0.0;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = (score_tile[tid * BC + k] > NEG_INF * 0.5) ? exp(score_tile[tid * BC + k] - m_new) : 0.0;
                        score_tile[tid * BC + k] = prob;
                        tile_sum += prob;
                    }

                    row_l[tid] = l_old * alpha + tile_sum;
                    row_m[tid] = m_new;
                }
                barrier();

                if (q_valid) {
                    float alpha = row_alpha[qr];
                    acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;

                    uint d_chunk = sub * 4u;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = score_tile[qr * BC + k];
                        uint v_base = k * 16u + d_chunk;
                        acc0 += prob * v_tile[v_base + 0u];
                        acc1 += prob * v_tile[v_base + 1u];
                        acc2 += prob * v_tile[v_base + 2u];
                        acc3 += prob * v_tile[v_base + 3u];
                    }
                }
                barrier();
            }

            if (q_valid) {
                float l = row_l[qr];
                float invL = (l > 0.0) ? (1.0 / l) : 0.0;
                uint outBase = q_row * dimVec + headVecOff + sub * 4u;
                o_vec[outBase + 0u] = acc0 * invL;
                o_vec[outBase + 1u] = acc1 * invL;
                o_vec[outBase + 2u] = acc2 * invL;
                o_vec[outBase + 3u] = acc3 * invL;
            }
        }
        """;

    /// <summary>
    /// Vectorized FP16 tiled variant of MultiHeadAttention for HEAD_DIM=64 (SDXL).
    /// Uses workgroup LDS tiling over Q (BR=32), K/V (BC=16) with 128 threads (2 wavefronts).
    /// Loads Q, K, V as f16vec4 (half-precision DRAM bandwidth halving), computes in FP32 registers.
    /// Writes output as vec4 (Float32).
    ///
    /// Push constants: { qSeq, kvSeq, numHeads, scale }.
    /// Bindings: 0=Q (FP16), 1=K (FP16), 2=V (FP16), 3=Output (FP32).
    /// Dispatch: (ceil(qSeq/32), 1, numHeads) with local_size=(128,1,1).
    /// </summary>
    internal const string MultiHeadAttentionTiled64_FP16 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require
        #extension GL_EXT_control_flow_attributes : enable

        #define HEAD_DIM   64
        #define BR         32
        #define BC         16
        #define WG_SIZE    128

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { f16vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { f16vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { f16vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4    o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
            float values;   // what the stored values were divided by
        } p;

        shared f16vec4 q_tile[BR * 16];
        shared f16vec4 k_tile[BC * 16];
        shared f16vec4 v_tile[BC * 16];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint qr = tid >> 2;
            const uint sub = tid & 3u;
            const uint kc = sub * 4u;
            const uint q_row = gl_WorkGroupID.x * BR + qr;

            const uint h = gl_WorkGroupID.z;
            const uint headVecOff = (h * HEAD_DIM) >> 2;
            const uint dimVec = (p.numHeads * HEAD_DIM) >> 2;

            [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                uint idx = tid + p_load * 128u;
                uint r = idx >> 4;
                uint d = idx & 15u;
                uint globalQ = gl_WorkGroupID.x * BR + r;
                if (globalQ < p.qSeq) {
                    q_tile[idx] = q_vec[globalQ * dimVec + headVecOff + d];
                } else {
                    q_tile[idx] = f16vec4(0.0);
                }
            }

            if (tid < BR) {
                row_m[tid] = NEG_INF;
                row_l[tid] = 0.0;
                row_alpha[tid] = 0.0;
            }
            barrier();

            vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                [[unroll]] for (uint p_load = 0u; p_load < 2u; ++p_load) {
                    uint idx = tid + p_load * 128u;
                    uint r = idx >> 4;
                    uint d = idx & 15u;
                    uint globalK = tile_base + r;
                    if (globalK < p.kvSeq) {
                        k_tile[idx] = k_vec[globalK * dimVec + headVecOff + d];
                        v_tile[idx] = v_vec[globalK * dimVec + headVecOff + d];
                    } else {
                        k_tile[idx] = f16vec4(0.0);
                        v_tile[idx] = f16vec4(0.0);
                    }
                }
                barrier();

                if (q_valid) {
                    uint q_base = qr * 16u;
                    float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    [[unroll]] for (uint d = 0u; d < 16u; ++d) {
                        vec4 q_val = vec4(q_tile[q_base + d]);
                        s0 += dot(q_val, vec4(k_tile[(kc + 0u) * 16u + d]));
                        s1 += dot(q_val, vec4(k_tile[(kc + 1u) * 16u + d]));
                        s2 += dot(q_val, vec4(k_tile[(kc + 2u) * 16u + d]));
                        s3 += dot(q_val, vec4(k_tile[(kc + 3u) * 16u + d]));
                    }

                    s0 = (tile_base + kc + 0u < p.kvSeq) ? s0 * p.scale : NEG_INF;
                    s1 = (tile_base + kc + 1u < p.kvSeq) ? s1 * p.scale : NEG_INF;
                    s2 = (tile_base + kc + 2u < p.kvSeq) ? s2 * p.scale : NEG_INF;
                    s3 = (tile_base + kc + 3u < p.kvSeq) ? s3 * p.scale : NEG_INF;

                    score_tile[qr * BC + kc + 0u] = s0;
                    score_tile[qr * BC + kc + 1u] = s1;
                    score_tile[qr * BC + kc + 2u] = s2;
                    score_tile[qr * BC + kc + 3u] = s3;
                }
                barrier();

                if (tid < BR && (gl_WorkGroupID.x * BR + tid < p.qSeq)) {
                    float m_old = row_m[tid];
                    float l_old = row_l[tid];

                    float tile_max = NEG_INF;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        tile_max = max(tile_max, score_tile[tid * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[tid] = alpha;

                    float tile_sum = 0.0;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = (score_tile[tid * BC + k] > NEG_INF * 0.5) ? exp(score_tile[tid * BC + k] - m_new) : 0.0;
                        score_tile[tid * BC + k] = prob;
                        tile_sum += prob;
                    }

                    row_l[tid] = l_old * alpha + tile_sum;
                    row_m[tid] = m_new;
                }
                barrier();

                if (q_valid) {
                    float alpha = row_alpha[qr];
                    acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;

                    uint d_chunk = sub * 4u;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = score_tile[qr * BC + k];
                        uint v_base = k * 16u + d_chunk;
                        acc0 += prob * vec4(v_tile[v_base + 0u]);
                        acc1 += prob * vec4(v_tile[v_base + 1u]);
                        acc2 += prob * vec4(v_tile[v_base + 2u]);
                        acc3 += prob * vec4(v_tile[v_base + 3u]);
                    }
                }
                barrier();
            }

            if (q_valid) {
                float l = row_l[qr];
                float invL = (l > 0.0) ? (p.values / l) : 0.0;
                uint outBase = q_row * dimVec + headVecOff + sub * 4u;
                o_vec[outBase + 0u] = acc0 * invL;
                o_vec[outBase + 1u] = acc1 * invL;
                o_vec[outBase + 2u] = acc2 * invL;
                o_vec[outBase + 3u] = acc3 * invL;
            }
        }
        """;

    /// <summary>
    /// Head-dim-64 tiled attention, FP16 Q/K/V storage, with 32-key tiles (BC=32). Each thread scores 8 keys of its row, and the
    /// softmax runs over the 4 threads of each row through shared partial maxima and sums. Four barriers per 32 keys (the
    /// 16-key kernel above needs three per 16). Same bindings, push constants and dispatch as MultiHeadAttentionTiled64_FP16.
    /// Selected with STINGRAY_MHA64_VARIANT=bc32 for A/B measurement.
    /// </summary>
    internal const string MultiHeadAttentionTiled64_FP16_BC32 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require
        #extension GL_EXT_control_flow_attributes : enable

        #define HEAD_DIM   64
        #define BR         32
        #define BC         32

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { f16vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { f16vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { f16vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4    o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
            float values;   // what the stored values were divided by
        } p;

        shared f16vec4 q_tile[BR * 16];
        shared f16vec4 k_tile[BC * 16];
        shared f16vec4 v_tile[BC * 16];
        shared float score_tile[BR * BC];
        shared float part_max[BR * 4];
        shared float part_sum[BR * 4];
        shared float row_m[BR];
        shared float row_l[BR];

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint qr = tid >> 2;
            const uint sub = tid & 3u;
            const uint kc = sub * 8u;
            const uint q_row = gl_WorkGroupID.x * BR + qr;

            const uint h = gl_WorkGroupID.z;
            const uint headVecOff = (h * HEAD_DIM) >> 2;
            const uint dimVec = (p.numHeads * HEAD_DIM) >> 2;

            [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                uint idx = tid + p_load * 128u;
                uint r = idx >> 4;
                uint d = idx & 15u;
                uint globalQ = gl_WorkGroupID.x * BR + r;
                if (globalQ < p.qSeq) {
                    q_tile[idx] = q_vec[globalQ * dimVec + headVecOff + d];
                } else {
                    q_tile[idx] = f16vec4(0.0);
                }
            }

            if (tid < BR) {
                row_m[tid] = NEG_INF;
                row_l[tid] = 0.0;
            }
            barrier();

            vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // 1. K and V tile: BC * 16 vec4 each, 4 loads per thread.
                [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                    uint idx = tid + p_load * 128u;
                    uint r = idx >> 4;
                    uint d = idx & 15u;
                    uint globalK = tile_base + r;
                    if (globalK < p.kvSeq) {
                        k_tile[idx] = k_vec[globalK * dimVec + headVecOff + d];
                        v_tile[idx] = v_vec[globalK * dimVec + headVecOff + d];
                    } else {
                        k_tile[idx] = f16vec4(0.0);
                        v_tile[idx] = f16vec4(0.0);
                    }
                }
                barrier(); // [1]

                // 2. Scores for this thread's 8 keys of row qr; local maximum for the row.
                float s[8];
                [[unroll]] for (uint i = 0u; i < 8u; ++i) s[i] = 0.0;
                if (q_valid) {
                    [[unroll]] for (uint d = 0u; d < 16u; ++d) {
                        vec4 q_val = vec4(q_tile[qr * 16u + d]);
                        [[unroll]] for (uint i = 0u; i < 8u; ++i) {
                            s[i] += dot(q_val, vec4(k_tile[(kc + i) * 16u + d]));
                        }
                    }
                }
                float lmax = NEG_INF;
                [[unroll]] for (uint i = 0u; i < 8u; ++i) {
                    float sc = (tile_base + kc + i < p.kvSeq) ? s[i] * p.scale : NEG_INF;
                    score_tile[qr * BC + kc + i] = sc;
                    lmax = max(lmax, sc);
                }
                part_max[qr * 4u + sub] = lmax;
                barrier(); // [2]

                // 3. Row maximum over the 4 partials; probabilities for own 8 keys; partial sums.
                float m_old = row_m[qr];
                float tile_max = max(max(part_max[qr * 4u + 0u], part_max[qr * 4u + 1u]),
                                     max(part_max[qr * 4u + 2u], part_max[qr * 4u + 3u]));
                float m_new = max(m_old, tile_max);
                float alpha = exp(m_old - m_new);
                float ls = 0.0;
                [[unroll]] for (uint i = 0u; i < 8u; ++i) {
                    float sc = score_tile[qr * BC + kc + i];
                    float prob = (sc > NEG_INF * 0.5) ? exp(sc - m_new) : 0.0;
                    score_tile[qr * BC + kc + i] = prob;
                    ls += prob;
                }
                part_sum[qr * 4u + sub] = ls;
                barrier(); // [3]

                // 4. One thread per row updates the running max and sum; every thread accumulates P * V for its 4 vec4 outputs.
                if (sub == 0u && q_valid) {
                    float l_sum = part_sum[qr * 4u + 0u] + part_sum[qr * 4u + 1u]
                                + part_sum[qr * 4u + 2u] + part_sum[qr * 4u + 3u];
                    row_l[qr] = row_l[qr] * alpha + l_sum;
                    row_m[qr] = m_new;
                }
                if (q_valid) {
                    acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
                    uint d_chunk = sub * 4u;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = score_tile[qr * BC + k];
                        uint v_base = k * 16u + d_chunk;
                        acc0 += prob * vec4(v_tile[v_base + 0u]);
                        acc1 += prob * vec4(v_tile[v_base + 1u]);
                        acc2 += prob * vec4(v_tile[v_base + 2u]);
                        acc3 += prob * vec4(v_tile[v_base + 3u]);
                    }
                }
                barrier(); // [4]
            }

            if (q_valid) {
                float l = row_l[qr];
                float invL = (l > 0.0) ? (p.values / l) : 0.0;
                uint outBase = q_row * dimVec + headVecOff + sub * 4u;
                o_vec[outBase + 0u] = acc0 * invL;
                o_vec[outBase + 1u] = acc1 * invL;
                o_vec[outBase + 2u] = acc2 * invL;
                o_vec[outBase + 3u] = acc3 * invL;
            }
        }
        """;

    /// <summary>
    /// Vectorized cast from Float32 to Float16 (vec4 -> f16vec4).
    /// One workgroup of 256 threads converts 1024 floats (256 vec4s) in one pass.
    /// </summary>
    internal const string CastF32ToF16 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require

        layout(local_size_x = 256) in;

        layout(push_constant) uniform CastParams {
            uint count; // total float elements / 4 (i.e. vec4 count)
            float factor;
        };

        layout(std430, binding = 0) readonly  buffer Src { vec4    src[]; };
        layout(std430, binding = 1) writeonly buffer Dst { f16vec4 dst[]; };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx < count) {
                vec4 v = clamp(src[idx] * factor, -65504.0, 65504.0);
                dst[idx] = f16vec4(float16_t(v.x), float16_t(v.y), float16_t(v.z), float16_t(v.w));   // one by one, as in HalfInputs
            }
        }
        """;

    /// <summary>
    /// Tiled ("flash-attention"-style) variant of MultiHeadAttention for HEAD_DIM=128 (FLUX.1).
    /// Uses workgroup LDS tiling over Q (BR=32), K/V (BC=16) with 128 threads (2 wavefronts).
    /// Vectorized vec4 128-bit loads, direct in-register dot products, and coalesced LDS accesses.
    /// </summary>
    internal const string MultiHeadAttentionTiled128 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define HEAD_DIM   128
        #define BR         32
        #define BC         16
        #define WG_SIZE    128

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4 o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared vec4 q_tile[BR * 32];
        shared vec4 k_tile[BC * 32];
        shared vec4 v_tile[BC * 32];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex; // 0..127
            const uint qr = tid >> 2;                 // 0..31 (32 query rows, 4 threads per row)
            const uint sub = tid & 3u;                // 0..3
            const uint kc = sub * 4u;                 // 0, 4, 8, 12 (4 keys per thread)
            const uint q_row = gl_WorkGroupID.x * BR + qr;

            const uint h = gl_WorkGroupID.z;
            const uint headVecOff = (h * HEAD_DIM) >> 2;
            const uint dimVec = (p.numHeads * HEAD_DIM) >> 2;

            // Load Q tile [32, 32 vec4s] = 1024 vec4s across 128 threads (8 vec4s / thread)
            [[unroll]] for (uint p_load = 0u; p_load < 8u; ++p_load) {
                uint idx = tid + p_load * 128u;
                uint r = idx >> 5;
                uint d = idx & 31u;
                uint globalQ = gl_WorkGroupID.x * BR + r;
                if (globalQ < p.qSeq) {
                    q_tile[idx] = q_vec[globalQ * dimVec + headVecOff + d];
                } else {
                    q_tile[idx] = vec4(0.0);
                }
            }

            if (tid < BR) {
                row_m[tid] = NEG_INF;
                row_l[tid] = 0.0;
                row_alpha[tid] = 0.0;
            }
            barrier();

            vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
            vec4 acc4 = vec4(0.0), acc5 = vec4(0.0), acc6 = vec4(0.0), acc7 = vec4(0.0);
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Load K and V tiles [16, 32 vec4s] = 512 vec4s across 128 threads (4 vec4s / thread)
                [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                    uint idx = tid + p_load * 128u;
                    uint r = idx >> 5;
                    uint d = idx & 31u;
                    uint globalK = tile_base + r;
                    if (globalK < p.kvSeq) {
                        k_tile[idx] = k_vec[globalK * dimVec + headVecOff + d];
                        v_tile[idx] = v_vec[globalK * dimVec + headVecOff + d];
                    } else {
                        k_tile[idx] = vec4(0.0);
                        v_tile[idx] = vec4(0.0);
                    }
                }
                barrier();

                // 1. Compute Q * K dot products: thread computes 4 keys
                if (q_valid) {
                    uint q_base = qr * 32u;
                    float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    [[unroll]] for (uint d = 0u; d < 32u; ++d) {
                        vec4 q_val = q_tile[q_base + d];
                        s0 += dot(q_val, k_tile[(kc + 0u) * 32u + d]);
                        s1 += dot(q_val, k_tile[(kc + 1u) * 32u + d]);
                        s2 += dot(q_val, k_tile[(kc + 2u) * 32u + d]);
                        s3 += dot(q_val, k_tile[(kc + 3u) * 32u + d]);
                    }

                    s0 = (tile_base + kc + 0u < p.kvSeq) ? s0 * p.scale : NEG_INF;
                    s1 = (tile_base + kc + 1u < p.kvSeq) ? s1 * p.scale : NEG_INF;
                    s2 = (tile_base + kc + 2u < p.kvSeq) ? s2 * p.scale : NEG_INF;
                    s3 = (tile_base + kc + 3u < p.kvSeq) ? s3 * p.scale : NEG_INF;

                    score_tile[qr * BC + kc + 0u] = s0;
                    score_tile[qr * BC + kc + 1u] = s1;
                    score_tile[qr * BC + kc + 2u] = s2;
                    score_tile[qr * BC + kc + 3u] = s3;
                }
                barrier();

                // 2. Softmax update: 32 threads (tid 0..31) each handle 1 query row
                if (tid < BR && (gl_WorkGroupID.x * BR + tid < p.qSeq)) {
                    float m_old = row_m[tid];
                    float l_old = row_l[tid];

                    float tile_max = NEG_INF;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        tile_max = max(tile_max, score_tile[tid * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[tid] = alpha;

                    float tile_sum = 0.0;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = (score_tile[tid * BC + k] > NEG_INF * 0.5) ? exp(score_tile[tid * BC + k] - m_new) : 0.0;
                        score_tile[tid * BC + k] = prob;
                        tile_sum += prob;
                    }

                    row_l[tid] = l_old * alpha + tile_sum;
                    row_m[tid] = m_new;
                }
                barrier();

                // 3. Accumulate P * V: each thread (qr, sub) accumulates 8 vec4s
                if (q_valid) {
                    float alpha = row_alpha[qr];
                    acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
                    acc4 *= alpha; acc5 *= alpha; acc6 *= alpha; acc7 *= alpha;

                    uint d_chunk = sub * 8u; // 0, 8, 16, 24
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = score_tile[qr * BC + k];
                        uint v_base = k * 32u + d_chunk;
                        acc0 += prob * v_tile[v_base + 0u];
                        acc1 += prob * v_tile[v_base + 1u];
                        acc2 += prob * v_tile[v_base + 2u];
                        acc3 += prob * v_tile[v_base + 3u];
                        acc4 += prob * v_tile[v_base + 4u];
                        acc5 += prob * v_tile[v_base + 5u];
                        acc6 += prob * v_tile[v_base + 6u];
                        acc7 += prob * v_tile[v_base + 7u];
                    }
                }
                barrier();
            }

            // Write output
            if (q_valid) {
                float l = row_l[qr];
                float invL = (l > 0.0) ? (1.0 / l) : 0.0;
                uint outBase = q_row * dimVec + headVecOff + sub * 8u;
                o_vec[outBase + 0u] = acc0 * invL;
                o_vec[outBase + 1u] = acc1 * invL;
                o_vec[outBase + 2u] = acc2 * invL;
                o_vec[outBase + 3u] = acc3 * invL;
                o_vec[outBase + 4u] = acc4 * invL;
                o_vec[outBase + 5u] = acc5 * invL;
                o_vec[outBase + 6u] = acc6 * invL;
                o_vec[outBase + 7u] = acc7 * invL;
            }
        }
        """;

    /// <summary>
    /// Register-tiled flash attention for HEAD_DIM=128 (FLUX.1/FLUX.2/Qwen Image/SD3.5/Z-Image).
    /// 256 threads own a 64-query x 64-key score tile, 4x4 per thread, so QK^T and P.V run as
    /// small GEMMs out of LDS (one vec4 Q + one vec4 K read per 16 FMAs; one P + two V reads per
    /// 32 FMAs) instead of MultiHeadAttentionTiled128's per-row dot products and serial softmax.
    /// The online-softmax row max/sum reduce over the 16 threads sharing a row group with
    /// subgroup shuffles (needs subgroup size >= 16), so the softmax needs no LDS or barrier.
    /// LDS: 16 KB P tile + 16 KB buffer reused for the Q/K d-chunks and the V key-chunks.
    /// Dispatch ((qSeq + 63) / 64, 1, numHeads); same bindings/push constants as the old kernel, and one more of each: with onlyFlagged = 1 it does
    /// only the tiles that <see cref="AttentionAhead128"/> flagged as too much for half precision.
    /// </summary>
    internal const string FlashAttention128 = "#version 450\n#define DIM 128u\n" + FlashAttention;

    /// <summary><see cref="FlashAttention128"/> for heads of 64 values.</summary>
    internal const string FlashAttention64 = "#version 450\n#define DIM 64u\n" + FlashAttention;

    /// <summary><see cref="FlashAttention128"/> for heads of 256 values.</summary>
    internal const string FlashAttention256 = "#version 450\n#define DIM 256u\n" + FlashAttention;

    // Stable Diffusion 1.5's heads of 40, 80 and 160 values, filled up with zeros to the next size. The same numbers as MultiHeadAttentionTiled40Br32Sm, 80 and 160 (within 1e-6) in less
    // time, Radeon 5700G, 8 heads (2026-12-31): 4096 rows of 40 values 96.5 -> 48.6 ms, 1024 of 80 20.2 -> 6.9, 256 of 160 4.9 -> 1.8. In half precision, like the other sizes, it would be
    // 38, 5.0 and 1.3 ms and 4e-4 to 7e-4 off: not worth it here.
    internal const string FlashAttention40 = "#version 450\n#define DIM 64u\n#define WIDTH 40u\n" + FlashAttention;
    internal const string FlashAttention80 = "#version 450\n#define DIM 128u\n#define WIDTH 80u\n" + FlashAttention;
    internal const string FlashAttention160 = "#version 450\n#define DIM 256u\n#define WIDTH 160u\n" + FlashAttention;

    private const string FlashAttention = """
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #ifndef WIDTH
        #define WIDTH DIM   // values that a head really has; the rest of DIM counts as 0
        #endif
        #define BR 64
        #define BC 64
        const uint VECS = DIM / 4u, KEYS = 1024u / VECS;   // vec4 per head and row; rows of values that fit into buf
        const uint GIVEN = WIDTH / 4u;                     // vec4 per head and row in the buffers
        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4 o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
            uint onlyFlagged;
            uint share;        // query heads for each head of keys and values
        } p;

        layout(std430, binding = 4) readonly buffer Flags { uint flagged[]; };   // [head][tile of AttentionAhead]

        // p_lds[key * 16 + rowGroup] = P for rows rowGroup*4..+3 at that key.
        shared vec4 p_lds[BC * 16];
        // Phase S: [0,512) = Q d-chunk as [d][rowGroup], [512,1024) = K d-chunk as [d][keyGroup].
        // Phase PV: V key-chunk as [key (KEYS)][dimVec (VECS)].
        shared vec4 buf[1024];

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

        float groupMax(float x) {
            x = max(x, subgroupShuffleXor(x, 1u));
            x = max(x, subgroupShuffleXor(x, 2u));
            x = max(x, subgroupShuffleXor(x, 4u));
            x = max(x, subgroupShuffleXor(x, 8u));
            return x;
        }

        float groupSum(float x) {
            x += subgroupShuffleXor(x, 1u);
            x += subgroupShuffleXor(x, 2u);
            x += subgroupShuffleXor(x, 4u);
            x += subgroupShuffleXor(x, 8u);
            return x;
        }

        void main() {
            if (p.onlyFlagged == 1u) {
                // Tiles of that kernel are 64 queries, or 32 where a head has 256 values.
                const uint each = max(DIM / 128u, 1u), tiles = (p.qSeq + 64u / each - 1u) / (64u / each), first = gl_WorkGroupID.x * each, at = gl_WorkGroupID.z * tiles;
                if (flagged[at + first] == 0u && (each == 1u || flagged[at + min(first + 1u, tiles - 1u)] == 0u)) return;
            }
            const uint tid = gl_LocalInvocationIndex;
            const uint tx = tid & 15u;   // key group (scores) / dim group (output)
            const uint ty = tid >> 4;    // row group: rows ty*4..ty*4+3
            const uint qBase = gl_WorkGroupID.x * BR;
            const uint headVecOff = gl_WorkGroupID.z * GIVEN;
            const uint dimVec = p.numHeads * GIVEN;
            const uint kvVecOff = gl_WorkGroupID.z / p.share * GIVEN, kvDimVec = p.numHeads / p.share * GIVEN;

            // Load helpers: 64 rows x 8 vec4 (one 32-float d-chunk) = 512 vec4, 2 per thread.
            const uint ldRow0 = tid >> 3, ldRow1 = ldRow0 + 32u, ldC = tid & 7u;

            vec4 acc[4][DIM / 64u];
            float m[4], l[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) { [[unroll]] for (uint a = 0u; a < DIM / 64u; ++a) acc[i][a] = vec4(0.0); m[i] = NEG_INF; l[i] = 0.0; }

            for (uint kvBase = 0u; kvBase < p.kvSeq; kvBase += BC) {
                // ---- S = Q K^T over d-chunks of 32 ----
                vec4 s[4];
                [[unroll]] for (uint i = 0u; i < 4u; ++i) s[i] = vec4(0.0);
                [[unroll]] for (uint dc = 0u; dc < DIM / 32u; ++dc) {
                    uint gq0 = qBase + ldRow0, gq1 = qBase + ldRow1;
                    uint gk0 = kvBase + ldRow0, gk1 = kvBase + ldRow1;
                    uint col = headVecOff + dc * 8u + ldC, kvCol = kvVecOff + dc * 8u + ldC;
                    bool given = DIM == WIDTH || dc * 8u + ldC < GIVEN;
                    vec4 q0 = given && gq0 < p.qSeq  ? q_vec[gq0 * dimVec + col] : vec4(0.0);
                    vec4 q1 = given && gq1 < p.qSeq  ? q_vec[gq1 * dimVec + col] : vec4(0.0);
                    vec4 k0 = given && gk0 < p.kvSeq ? k_vec[gk0 * kvDimVec + kvCol] : vec4(0.0);
                    vec4 k1 = given && gk1 < p.kvSeq ? k_vec[gk1 * kvDimVec + kvCol] : vec4(0.0);
                    barrier(); // previous users of buf are done
                    uint d0 = ldC * 4u;
                    [[unroll]] for (uint c = 0u; c < 4u; ++c) {
                        buf[(d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = q0[c];
                        buf[(d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = q1[c];
                        buf[512u + (d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = k0[c];
                        buf[512u + (d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = k1[c];
                    }
                    barrier();
                    [[unroll]] for (uint d = 0u; d < 32u; ++d) {
                        vec4 qv = buf[d * 16u + ty];
                        vec4 kv = buf[512u + d * 16u + tx];
                        s[0] += qv.x * kv; s[1] += qv.y * kv; s[2] += qv.z * kv; s[3] += qv.w * kv;
                    }
                }

                // ---- online softmax (rows ty*4+i, keys tx*4+j) ----
                // Boolean mix is an exact select; the float form may lower to a + t*(b-a), which
                // cancels catastrophically against NEG_INF and destroys every score.
                uvec4 keyIdx = uvec4(kvBase + tx * 4u) + uvec4(0u, 1u, 2u, 3u);
                bvec4 keyOk = lessThan(keyIdx, uvec4(p.kvSeq));
                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    vec4 si = mix(vec4(NEG_INF), s[i] * p.scale, keyOk);
                    float mNew = max(m[i], groupMax(max(max(si.x, si.y), max(si.z, si.w))));
                    float alpha = exp(m[i] - mNew);
                    vec4 pi = mix(vec4(0.0), exp(si - mNew), keyOk);
                    l[i] = l[i] * alpha + groupSum(pi.x + pi.y + pi.z + pi.w);
                    m[i] = mNew;
                    [[unroll]] for (uint a = 0u; a < DIM / 64u; ++a) acc[i][a] *= alpha;
                    s[i] = pi;
                }
                [[unroll]] for (uint j = 0u; j < 4u; ++j)
                    p_lds[(tx * 4u + j) * 16u + ty] = vec4(s[0][j], s[1][j], s[2][j], s[3][j]);

                // ---- O += P V over key-chunks ----
                [[unroll]] for (uint kc = 0u; kc < 64u / KEYS; ++kc) {
                    // KEYS x VECS = 1024 vec4, 4 per thread.
                    vec4 vv[4];
                    [[unroll]] for (uint r = 0u; r < 4u; ++r) {
                        uint idx = tid + r * 256u;
                        uint gk = kvBase + kc * KEYS + idx / VECS;
                        vv[r] = gk < p.kvSeq && (DIM == WIDTH || idx % VECS < GIVEN) ? v_vec[gk * kvDimVec + kvVecOff + idx % VECS] : vec4(0.0);
                    }
                    barrier(); // S-phase / previous chunk reads of buf done; p_lds writes visible
                    [[unroll]] for (uint r = 0u; r < 4u; ++r) buf[tid + r * 256u] = vv[r];
                    barrier();
                    [[unroll]] for (uint k = 0u; k < KEYS; ++k) {
                        vec4 pv = p_lds[(kc * KEYS + k) * 16u + ty];
                        [[unroll]] for (uint a = 0u; a < DIM / 64u; ++a) {
                            vec4 value = buf[k * VECS + a * 16u + tx];
                            [[unroll]] for (uint i = 0u; i < 4u; ++i) acc[i][a] += pv[i] * value;
                        }
                    }
                }
            }

            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                uint row = qBase + ty * 4u + i;
                if (row < p.qSeq) {
                    float invL = l[i] > 0.0 ? 1.0 / l[i] : 0.0;
                    uint o = row * dimVec + headVecOff;
                    [[unroll]] for (uint a = 0u; a < DIM / 64u; ++a) if (DIM == WIDTH || a * 16u + tx < GIVEN) o_vec[o + a * 16u + tx] = acc[i][a] * invL;
                }
            }
        }
        """;

    // One of the queries, keys or values for AttentionAhead128: fp32 [rows, heads * 128] to half precision [heads][rows][128], times a factor (the score's
    // scale, for the queries). Eight rows of one head per group, which also writes the square of the longest one's length. Dispatch (ceil(rows / 8), heads).
    internal const string PackHeads128 = "#version 450\n#define DIM 128u\n" + PackHeads;

    // The same for heads of 64 values, sixteen rows per group.
    internal const string PackHeads64 = "#version 450\n#define DIM 64u\n" + PackHeads;

    // The same for heads of 256 values, four rows per group.
    internal const string PackHeads256 = "#version 450\n#define DIM 256u\n" + PackHeads;

    private const string PackHeads = """
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : enable
        layout(local_size_x = 256) in;
        layout(push_constant) uniform PC { uint rows; uint heads; float factor; } pc;
        layout(binding = 0) readonly  buffer InBuf { vec4 inData[]; };
        layout(binding = 1) writeonly buffer OutBuf { f16vec4 outData[]; };
        layout(binding = 2) writeonly buffer LengthBuf { float longest[]; };   // [head][group of rows], squared
        const uint VECS = DIM / 4u, ROWS = 256u / VECS;
        shared float squares[256];
        void main() {
            uint tid = gl_LocalInvocationID.x, row = gl_WorkGroupID.x * ROWS + tid / VECS, d = tid % VECS, head = gl_WorkGroupID.y;
            vec4 v = vec4(0.0);
            if (row < pc.rows) {
                v = clamp(inData[(row * pc.heads + head) * VECS + d] * pc.factor, -65504.0, 65504.0);
                outData[(head * pc.rows + row) * VECS + d] = f16vec4(float16_t(v.x), float16_t(v.y), float16_t(v.z), float16_t(v.w));   // one by one, as in HalfInputs
            }
            squares[tid] = dot(v, v);
            barrier();
            if (d == 0u) {
                float sum = 0.0;
                for (uint i = 0u; i < VECS; i++) sum += squares[tid + i];
                squares[tid] = sum;
            }
            barrier();
            if (tid == 0u) {
                float most = 0.0;
                for (uint i = 0u; i < 256u; i += VECS) most = max(most, squares[i]);
                longest[head * gl_NumWorkGroups.x + gl_WorkGroupID.x] = most;
            }
        }
        """;

    /// <summary>
    /// Attention for heads of 128 values in half precision, over the output of <see cref="PackHeads128"/>. As in <see cref="FlashAttention128"/>, 256 threads own
    /// 64 queries by 64 keys, 4 x 4 each, with an online softmax. What is new: the 64 queries stay in shared memory for the whole run instead of being read
    /// again for every 64 keys, and the next keys and values are asked for while the sums before them run (right after a barrier: the wait is lost if one follows).
    /// Totals and outputs are fp32. Half-precision sums are short, 8 products for a score and 2 for an output: with 32 the relative error was 7.2e-4 instead of
    /// 3.0e-4, no faster, and FLUX.2 Klein drifted twice as far from the processor. Needs subgroups of at least 16 and 32 KB of shared memory.
    /// A tile whose scores could pass 100 (length of its longest query times that of the longest key) is flagged and left to FlashAttention128: half precision
    /// tells numbers above 128 apart in steps of 0.125 and more, and Krea-2's first layer has scores up to 31,589. So is one whose values could pass 524,032
    /// (Mage-Flow's reach 1e5): they are stored divided by 16.
    /// Radeon 5700G, 24 heads, against FlashAttention128, with the packing (2026-12-24): 1054 rows 26 -> 17 ms, 2078 rows 95 -> 57, 4126 rows 522 -> 229.
    /// Dispatch (ceil(qRows / 64), heads).
    /// </summary>
    internal const string AttentionAhead128 = "#version 450\n#define DIM 128u\n" + AttentionAhead;

    /// <summary>
    /// <see cref="AttentionAhead128"/> for heads of 256 values, over the output of <see cref="PackHeads256"/>: a tile has 32 queries, whose values fill the same shared memory,
    /// and two groups of threads each take the scores over one half of a head, which are then added. Needs subgroups of at least 32. Dispatch (ceil(qRows / 32), heads).
    /// </summary>
    internal const string AttentionAhead256 = "#version 450\n#define DIM 256u\n" + AttentionAhead;

    /// <summary>
    /// <see cref="AttentionAhead128"/> for heads of 64 values (SDXL, Stable Diffusion 3.5 Medium), over the output of <see cref="PackHeads64"/>: a tile has 64 queries, all
    /// values of 64 keys fill the shared memory at once, and a thread owns four outputs of each of its queries. Sums and softmax are fp32 (WIDE_SUMS): as exact as the kernel it
    /// replaces (relative error 3.8e-4 both; with the short half-precision sums of the wider heads 7.6e-4). Radeon 5700G, against MultiHeadAttentionTiled64_FP16, with the packing
    /// (2026-12-31): 4096 rows of 10 heads 149 -> 57 ms, 1024 rows of 20 heads 19.6 -> 8.1. Dispatch (ceil(qRows / 64), heads).
    /// </summary>
    internal const string AttentionAhead64 = "#version 450\n#define DIM 64u\n#define WIDE_SUMS\n" + AttentionAhead;

    private const string AttentionAhead = """
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : enable
        #extension GL_KHR_shader_subgroup_basic : require
        #extension GL_KHR_shader_subgroup_shuffle : require
        layout(local_size_x = 256) in;
        layout(push_constant) uniform PC { uint qRows; uint kRows; uint heads; uint share; } pc;   // share: query heads for each head of keys and values
        layout(binding = 0) readonly  buffer QBuf { f16vec4 q_data[]; };
        layout(binding = 1) readonly  buffer KBuf { f16vec4 k_data[]; };
        layout(binding = 2) readonly  buffer VBuf { f16vec4 v_data[]; };
        layout(binding = 3) writeonly buffer OBuf { vec4 o_data[]; };
        layout(binding = 4) readonly  buffer QLengthBuf { float qLongest[]; };   // from PackHeads
        layout(binding = 5) readonly  buffer KLengthBuf { float kLongest[]; };
        layout(binding = 6) writeonly buffer FlagBuf { uint flagged[]; };        // [head][tile]
        layout(binding = 7) readonly  buffer VLengthBuf { float vLongest[]; };
        // A row has VECS vec4. A tile has QUERIES queries and 64 keys, which come into stage in PHASES parts: SPAN values of every key for each half of a head,
        // or all values of KEYS keys.
        const uint VECS = DIM / 4u, HALVES = max(DIM / 128u, 1u), QUERIES = 64u / HALVES, SPAN = 64u / HALVES, KEYS = 1024u / VECS, PHASES = 64u / KEYS;
        const uint OUTS = min(VECS / 16u, 2u);   // vec4 of an output that a thread owns
        #ifdef WIDE_SUMS
        #define SUM4 vec4
        #define SUM4_OF(a, b, c, d) vec4(a, b, c, d)
        #else
        #define SUM4 f16vec4
        #define SUM4_OF(a, b, c, d) f16vec4(float16_t(a), float16_t(b), float16_t(c), float16_t(d))
        #endif
        shared f16vec4 qTile[DIM][QUERIES / 4u];   // [value][group of 4 queries]
        shared SUM4 pTile[64][QUERIES / 4u];       // softmax: [key][group of 4 queries]
        shared f16vec4 stage[1024];                // keys as [value (64)][group of 4 keys], or values as [key (KEYS)][VECS]
        const float NONE = -3.402823466e+38;
        const float VALUES = 16.0;       // the values come divided by this

        // Over the 16 threads that share their queries.
        vec4 maxOf(vec4 x) {
            x = max(x, subgroupShuffleXor(x, 1u));
            x = max(x, subgroupShuffleXor(x, 2u));
            x = max(x, subgroupShuffleXor(x, 4u));
            return max(x, subgroupShuffleXor(x, 8u));
        }
        vec4 sumOf(vec4 x) {
            x += subgroupShuffleXor(x, 1u);
            x += subgroupShuffleXor(x, 2u);
            x += subgroupShuffleXor(x, 4u);
            return x + subgroupShuffleXor(x, 8u);
        }

        // Of a tile of 64 rows a thread fetches row r, in steps of 32 values, two neighbouring vec4 each: the keys' in the order in which stage takes them.
        f16vec4 kNext[VECS / 4u], vNext[VECS / 4u];
        uint tid, r, part;
        uint rowAt(uint head, uint tile) { return (head * pc.kRows + min(tile * 64u + r, pc.kRows - 1u)) * VECS + part * 2u; }
        uint stepOf(uint phase, uint half_) { return HALVES == 1u ? phase * 2u + half_ : half_ * 4u + phase; }
        void fetchKeys(uint head, uint tile) {
            uint at = rowAt(head, tile);
            [[unroll]] for (uint s = 0u; s < VECS / 8u; s++) {
                uint from = at + stepOf(s >> 1, s & 1u) * 8u;
                kNext[s * 2u] = k_data[from];
                kNext[s * 2u + 1u] = k_data[from + 1u];
            }
        }
        void fetchValues(uint head, uint tile) {
            uint at = rowAt(head, tile);
            [[unroll]] for (uint s = 0u; s < VECS / 8u; s++) { vNext[s * 2u] = v_data[at + s * 8u]; vNext[s * 2u + 1u] = v_data[at + s * 8u + 1u]; }
        }

        void main() {
            tid = gl_LocalInvocationIndex;
            r = tid >> 2;
            part = tid & 3u;
            uint tx = tid & 15u;                  // group of 4 keys, for the scores
            uint side = (tid >> 4) % HALVES;      // half of the head, for the scores
            uint out_ = tid % (16u * HALVES);     // group of 4 OUTS values, for the outputs
            uint ty = tid / (16u * HALVES);       // group of 4 queries
            uint head = gl_WorkGroupID.y, kvHead = head / pc.share, qBase = gl_WorkGroupID.x * QUERIES, last = (pc.kRows - 1u) >> 6;

            // Too large for half precision? The longest of all threads go through shared memory, which has no room left but in stage.
            const uint EACH = 256u / VECS;   // rows of which PackHeads gives the longest
            uint qGroups = (pc.qRows + EACH - 1u) / EACH, kGroups = (pc.kRows + EACH - 1u) / EACH;
            float qMost = qLongest[head * qGroups + min(gl_WorkGroupID.x * (QUERIES / EACH) + tid % (QUERIES / EACH), qGroups - 1u)], kMost = 0.0, vMost = 0.0;
            for (uint i = tid; i < kGroups; i += 256u) { kMost = max(kMost, kLongest[kvHead * kGroups + i]); vMost = max(vMost, vLongest[kvHead * kGroups + i]); }
            vec4 lengths = min(sqrt(maxOf(vec4(qMost, kMost, vMost, 0.0))), 65504.0);
            if (tx == 0u) stage[tid >> 4] = f16vec4(lengths);
            barrier();
            lengths = vec4(0.0);
            [[unroll]] for (uint i = 0u; i < 16u; i++) lengths = max(lengths, vec4(stage[i]));
            bool tooLarge = lengths.x * lengths.y > 100.0 || max(lengths.x, lengths.y) >= 65504.0 || lengths.z > 32752.0;   // two values are added in half precision
            barrier();
            if (tid == 0u) flagged[head * gl_NumWorkGroups.x + gl_WorkGroupID.x] = tooLarge ? 1u : 0u;
            if (tooLarge) return;

            // Rows past the end count as 0; for keys the softmax leaves them out.
            uint qRow = tid / (4u * HALVES), qPart = tid % (4u * HALVES);
            bool isRow = qBase + qRow < pc.qRows;
            uint qAt = (head * pc.qRows + min(qBase + qRow, pc.qRows - 1u)) * VECS;
            [[unroll]] for (uint s = 0u; s < VECS / (8u * HALVES); s++) [[unroll]] for (uint e = 0u; e < 2u; e++) {
                uint d = s * 8u * HALVES + qPart * 2u + e;
                f16vec4 v = isRow ? q_data[qAt + d] : f16vec4(0.0);
                [[unroll]] for (uint c = 0u; c < 4u; c++) qTile[d * 4u + c][qRow >> 2][qRow & 3u] = v[c];
            }

            vec4 acc[4][OUTS], top = vec4(NONE), total = vec4(0.0);   // outputs so far; largest score and sum of exp(score - top) of each query
            [[unroll]] for (uint i = 0u; i < 4u; i++) [[unroll]] for (uint o = 0u; o < OUTS; o++) acc[i][o] = vec4(0.0);
            fetchKeys(kvHead, 0u);
            barrier();
            for (uint t = 0u; t <= last; t++) {
                // Scores, 64 values at a time.
                vec4 score[4];
                [[unroll]] for (uint i = 0u; i < 4u; i++) score[i] = vec4(0.0);
                [[unroll]] for (uint hf = 0u; hf < PHASES; hf++) {
                    [[unroll]] for (uint s = 0u; s < 2u; s++) [[unroll]] for (uint e = 0u; e < 2u; e++) {
                        f16vec4 v = kNext[(hf * 2u + s) * 2u + e];
                        [[unroll]] for (uint c = 0u; c < 4u; c++) stage[(s * 32u + (part * 2u + e) * 4u + c) * 16u + (r >> 2)][r & 3u] = v[c];
                    }
                    barrier();
                    if (hf == PHASES - 1u) fetchValues(kvHead, t);
                    [[unroll]] for (uint run = 0u; run < SPAN; run += 8u) {
                        SUM4 h[4];
                        [[unroll]] for (uint i = 0u; i < 4u; i++) h[i] = SUM4(0.0);
                        [[unroll]] for (uint d = run; d < run + 8u; d++) {
                            SUM4 q = SUM4(qTile[side * 128u + hf * SPAN + d][ty]), k = SUM4(stage[(side * 32u + d) * 16u + tx]);
                            [[unroll]] for (uint i = 0u; i < 4u; i++) h[i] = fma(SUM4(q[i]), k, h[i]);
                        }
                        [[unroll]] for (uint i = 0u; i < 4u; i++) score[i] += vec4(h[i]);
                    }
                    barrier();
                }

                if (HALVES == 2u) [[unroll]] for (uint i = 0u; i < 4u; i++) score[i] += subgroupShuffleXor(score[i], 16u);

                // Softmax over the keys so far. The boolean mix is an exact select: see FlashAttention128.
                bvec4 isKey = lessThan(uvec4(t * 64u + tx * 4u) + uvec4(0u, 1u, 2u, 3u), uvec4(pc.kRows));
                vec4 most, sums;
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    score[i] = mix(vec4(NONE), score[i], isKey);
                    most[i] = max(max(score[i].x, score[i].y), max(score[i].z, score[i].w));
                }
                vec4 newTop = max(top, maxOf(most)), older = exp(top - newTop);
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    score[i] = mix(vec4(0.0), exp(score[i] - newTop[i]), isKey);
                    sums[i] = score[i].x + score[i].y + score[i].z + score[i].w;
                    [[unroll]] for (uint o = 0u; o < OUTS; o++) acc[i][o] *= older[i];
                }
                total = total * older + sumOf(sums);
                top = newTop;
                [[unroll]] for (uint j = 0u; j < 4u; j++) if (HALVES == 1u || (j >> 1) == side)
                    pTile[tx * 4u + j][ty] = SUM4_OF(score[0][j], score[1][j], score[2][j], score[3][j]);

                // Outputs, KEYS of the 64 keys at a time.
                [[unroll]] for (uint hf = 0u; hf < PHASES; hf++) {
                    if (r / KEYS == hf) [[unroll]] for (uint s = 0u; s < VECS / 8u; s++) {
                        uint at = (r % KEYS) * VECS + s * 8u + part * 2u;
                        stage[at] = vNext[s * 2u];
                        stage[at + 1u] = vNext[s * 2u + 1u];
                    }
                    barrier();
                    if (hf == PHASES - 1u) fetchKeys(kvHead, min(t + 1u, last));
                    [[unroll]] for (uint run = 0u; run < KEYS; run += 2u) {
                        SUM4 h[4][OUTS];
                        [[unroll]] for (uint i = 0u; i < 4u; i++) [[unroll]] for (uint o = 0u; o < OUTS; o++) h[i][o] = SUM4(0.0);
                        [[unroll]] for (uint k = run; k < run + 2u; k++) {
                            SUM4 p = pTile[hf * KEYS + k][ty], v[OUTS];
                            [[unroll]] for (uint o = 0u; o < OUTS; o++) v[o] = SUM4(stage[k * VECS + out_ * OUTS + o]);
                            [[unroll]] for (uint i = 0u; i < 4u; i++) [[unroll]] for (uint o = 0u; o < OUTS; o++) h[i][o] = fma(SUM4(p[i]), v[o], h[i][o]);
                        }
                        [[unroll]] for (uint i = 0u; i < 4u; i++) [[unroll]] for (uint o = 0u; o < OUTS; o++) acc[i][o] += vec4(h[i][o]);
                    }
                    barrier();
                }
            }

            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                uint row = qBase + ty * 4u + i, at = (row * pc.heads + head) * VECS + out_ * OUTS;
                if (row >= pc.qRows) continue;
                [[unroll]] for (uint o = 0u; o < OUTS; o++) o_data[at + o] = acc[i][o] * (VALUES / total[i]);
            }
        }
        """;

    /// <summary>
    /// Causal, GQA-aware prefill attention for HEAD_DIM=128 and fp32 KV (derived from <see cref="FlashAttention128"/>): 256 threads own a
    /// 64-query x 64-key tile, 4x4 per thread. Queries sit at absolute positions basePos + row and attend [0, basePos + row]; K/V are the
    /// [maxSeq][numKvHeads*128] caches (head h reads KV head h / (numHeads / numKvHeads)). Whole prefill chunks run in one dispatch
    /// ((qSeq + 63) / 64, 1, numHeads) instead of 16-query slices that each re-read the K/V cache. Needs subgroup size >= 16.
    /// </summary>
    internal const string FlashPrefillGqa128 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #define BR 64
        #define BC 64
        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4 o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
            uint numKvHeads;
            uint basePos;
        } p;

        // p_lds[key * 16 + rowGroup] = P for rows rowGroup*4..+3 at that key.
        shared vec4 p_lds[BC * 16];
        // Phase S: [0,512) = Q d-chunk as [d][rowGroup], [512,1024) = K d-chunk as [d][keyGroup].
        // Phase PV: V key-chunk as [key(32)][dimVec(32)].
        shared vec4 buf[1024];

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

        float groupMax(float x) {
            x = max(x, subgroupShuffleXor(x, 1u));
            x = max(x, subgroupShuffleXor(x, 2u));
            x = max(x, subgroupShuffleXor(x, 4u));
            x = max(x, subgroupShuffleXor(x, 8u));
            return x;
        }

        float groupSum(float x) {
            x += subgroupShuffleXor(x, 1u);
            x += subgroupShuffleXor(x, 2u);
            x += subgroupShuffleXor(x, 4u);
            x += subgroupShuffleXor(x, 8u);
            return x;
        }

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint tx = tid & 15u;   // key group (scores) / dim group (output)
            const uint ty = tid >> 4;    // row group: rows ty*4..ty*4+3
            const uint qBase = gl_WorkGroupID.x * BR;
            const uint headVecOff = gl_WorkGroupID.z * 32u;
            const uint dimVec = p.numHeads * 32u;
            const uint kvDimVec = p.numKvHeads * 32u;
            const uint kvHeadOff = (gl_WorkGroupID.z / (p.numHeads / p.numKvHeads)) * 32u;
            const uint kvEnd = min(p.kvSeq, p.basePos + min(qBase + BR, p.qSeq));

            // Load helpers: 64 rows x 8 vec4 (one 32-float d-chunk) = 512 vec4, 2 per thread.
            const uint ldRow0 = tid >> 3, ldRow1 = ldRow0 + 32u, ldC = tid & 7u;

            vec4 acc0[4], acc1[4];
            float m[4], l[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) { acc0[i] = vec4(0.0); acc1[i] = vec4(0.0); m[i] = NEG_INF; l[i] = 0.0; }

            for (uint kvBase = 0u; kvBase < kvEnd; kvBase += BC) {
                // ---- S = Q K^T over 4 d-chunks of 32 ----
                vec4 s[4];
                [[unroll]] for (uint i = 0u; i < 4u; ++i) s[i] = vec4(0.0);
                [[unroll]] for (uint dc = 0u; dc < 4u; ++dc) {
                    uint gq0 = qBase + ldRow0, gq1 = qBase + ldRow1;
                    uint gk0 = kvBase + ldRow0, gk1 = kvBase + ldRow1;
                    uint col = headVecOff + dc * 8u + ldC;
                    vec4 q0 = gq0 < p.qSeq  ? q_vec[gq0 * dimVec + col] : vec4(0.0);
                    vec4 q1 = gq1 < p.qSeq  ? q_vec[gq1 * dimVec + col] : vec4(0.0);
                    vec4 k0 = gk0 < p.kvSeq ? k_vec[gk0 * kvDimVec + kvHeadOff + dc * 8u + ldC] : vec4(0.0);
                    vec4 k1 = gk1 < p.kvSeq ? k_vec[gk1 * kvDimVec + kvHeadOff + dc * 8u + ldC] : vec4(0.0);
                    barrier(); // previous users of buf are done
                    uint d0 = ldC * 4u;
                    [[unroll]] for (uint c = 0u; c < 4u; ++c) {
                        buf[(d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = q0[c];
                        buf[(d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = q1[c];
                        buf[512u + (d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = k0[c];
                        buf[512u + (d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = k1[c];
                    }
                    barrier();
                    [[unroll]] for (uint d = 0u; d < 32u; ++d) {
                        vec4 qv = buf[d * 16u + ty];
                        vec4 kv = buf[512u + d * 16u + tx];
                        s[0] += qv.x * kv; s[1] += qv.y * kv; s[2] += qv.z * kv; s[3] += qv.w * kv;
                    }
                }

                // ---- online softmax (rows ty*4+i, keys tx*4+j) ----
                // Boolean mix is an exact select; the float form may lower to a + t*(b-a), which
                // cancels catastrophically against NEG_INF and destroys every score.
                uvec4 keyIdx = uvec4(kvBase + tx * 4u) + uvec4(0u, 1u, 2u, 3u);

                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    // causal: this row (query) sits at absolute position basePos + row
                    bvec4 keyOk = lessThan(keyIdx, uvec4(min(p.kvSeq, p.basePos + qBase + ty * 4u + i + 1u)));
                    vec4 si = mix(vec4(NEG_INF), s[i] * p.scale, keyOk);
                    float mNew = max(m[i], groupMax(max(max(si.x, si.y), max(si.z, si.w))));
                    float alpha = exp(m[i] - mNew);
                    vec4 pi = mix(vec4(0.0), exp(si - mNew), keyOk);
                    l[i] = l[i] * alpha + groupSum(pi.x + pi.y + pi.z + pi.w);
                    m[i] = mNew;
                    acc0[i] *= alpha; acc1[i] *= alpha;
                    s[i] = pi;
                }
                [[unroll]] for (uint j = 0u; j < 4u; ++j)
                    p_lds[(tx * 4u + j) * 16u + ty] = vec4(s[0][j], s[1][j], s[2][j], s[3][j]);

                // ---- O += P V over 2 key-chunks of 32 ----
                [[unroll]] for (uint kc = 0u; kc < 2u; ++kc) {
                    // 32 keys x 32 vec4 = 1024 vec4, 4 per thread.
                    vec4 vv[4];
                    [[unroll]] for (uint r = 0u; r < 4u; ++r) {
                        uint idx = tid + r * 256u;
                        uint gk = kvBase + kc * 32u + (idx >> 5);
                        vv[r] = gk < p.kvSeq ? v_vec[gk * kvDimVec + kvHeadOff + (idx & 31u)] : vec4(0.0);
                    }
                    barrier(); // S-phase / previous chunk reads of buf done; p_lds writes visible
                    [[unroll]] for (uint r = 0u; r < 4u; ++r) buf[tid + r * 256u] = vv[r];
                    barrier();
                    [[unroll]] for (uint k = 0u; k < 32u; ++k) {
                        vec4 pv = p_lds[(kc * 32u + k) * 16u + ty];
                        vec4 v0 = buf[k * 32u + tx];
                        vec4 v1 = buf[k * 32u + 16u + tx];
                        acc0[0] += pv.x * v0; acc1[0] += pv.x * v1;
                        acc0[1] += pv.y * v0; acc1[1] += pv.y * v1;
                        acc0[2] += pv.z * v0; acc1[2] += pv.z * v1;
                        acc0[3] += pv.w * v0; acc1[3] += pv.w * v1;
                    }
                }
            }

            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                uint row = qBase + ty * 4u + i;
                if (row < p.qSeq) {
                    float invL = l[i] > 0.0 ? 1.0 / l[i] : 0.0;
                    uint o = row * dimVec + headVecOff;
                    o_vec[o + tx] = acc0[i] * invL;
                    o_vec[o + 16u + tx] = acc1[i] * invL;
                }
            }
        }
        """;

    /// <summary>Head-dim-64 variant of <see cref="FlashPrefillGqa128"/> (two 32-wide d-chunks, one 64-wide output vec4 per thread).</summary>
    internal const string FlashPrefillGqa64 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #define BR 64
        #define BC 64
        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4 o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
            uint numKvHeads;
            uint basePos;
        } p;

        // p_lds[key * 16 + rowGroup] = P for rows rowGroup*4..+3 at that key.
        shared vec4 p_lds[BC * 16];
        // Phase S: [0,512) = Q d-chunk as [d][rowGroup], [512,1024) = K d-chunk as [d][keyGroup].
        // Phase PV: V key-chunk as [key(32)][dimVec(32)].
        shared vec4 buf[1024];

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

        float groupMax(float x) {
            x = max(x, subgroupShuffleXor(x, 1u));
            x = max(x, subgroupShuffleXor(x, 2u));
            x = max(x, subgroupShuffleXor(x, 4u));
            x = max(x, subgroupShuffleXor(x, 8u));
            return x;
        }

        float groupSum(float x) {
            x += subgroupShuffleXor(x, 1u);
            x += subgroupShuffleXor(x, 2u);
            x += subgroupShuffleXor(x, 4u);
            x += subgroupShuffleXor(x, 8u);
            return x;
        }

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint tx = tid & 15u;   // key group (scores) / dim group (output)
            const uint ty = tid >> 4;    // row group: rows ty*4..ty*4+3
            const uint qBase = gl_WorkGroupID.x * BR;
            const uint headVecOff = gl_WorkGroupID.z * 16u;
            const uint dimVec = p.numHeads * 16u;
            const uint kvDimVec = p.numKvHeads * 16u;
            const uint kvHeadOff = (gl_WorkGroupID.z / (p.numHeads / p.numKvHeads)) * 16u;
            const uint kvEnd = min(p.kvSeq, p.basePos + min(qBase + BR, p.qSeq));

            // Load helpers: 64 rows x 8 vec4 (one 32-float d-chunk) = 512 vec4, 2 per thread.
            const uint ldRow0 = tid >> 3, ldRow1 = ldRow0 + 32u, ldC = tid & 7u;

            vec4 acc0[4], acc1[4];
            float m[4], l[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) { acc0[i] = vec4(0.0); acc1[i] = vec4(0.0); m[i] = NEG_INF; l[i] = 0.0; }

            for (uint kvBase = 0u; kvBase < kvEnd; kvBase += BC) {
                // ---- S = Q K^T over 4 d-chunks of 32 ----
                vec4 s[4];
                [[unroll]] for (uint i = 0u; i < 4u; ++i) s[i] = vec4(0.0);
                [[unroll]] for (uint dc = 0u; dc < 2u; ++dc) {
                    uint gq0 = qBase + ldRow0, gq1 = qBase + ldRow1;
                    uint gk0 = kvBase + ldRow0, gk1 = kvBase + ldRow1;
                    uint col = headVecOff + dc * 8u + ldC;
                    vec4 q0 = gq0 < p.qSeq  ? q_vec[gq0 * dimVec + col] : vec4(0.0);
                    vec4 q1 = gq1 < p.qSeq  ? q_vec[gq1 * dimVec + col] : vec4(0.0);
                    vec4 k0 = gk0 < p.kvSeq ? k_vec[gk0 * kvDimVec + kvHeadOff + dc * 8u + ldC] : vec4(0.0);
                    vec4 k1 = gk1 < p.kvSeq ? k_vec[gk1 * kvDimVec + kvHeadOff + dc * 8u + ldC] : vec4(0.0);
                    barrier(); // previous users of buf are done
                    uint d0 = ldC * 4u;
                    [[unroll]] for (uint c = 0u; c < 4u; ++c) {
                        buf[(d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = q0[c];
                        buf[(d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = q1[c];
                        buf[512u + (d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = k0[c];
                        buf[512u + (d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = k1[c];
                    }
                    barrier();
                    [[unroll]] for (uint d = 0u; d < 32u; ++d) {
                        vec4 qv = buf[d * 16u + ty];
                        vec4 kv = buf[512u + d * 16u + tx];
                        s[0] += qv.x * kv; s[1] += qv.y * kv; s[2] += qv.z * kv; s[3] += qv.w * kv;
                    }
                }

                // ---- online softmax (rows ty*4+i, keys tx*4+j) ----
                // Boolean mix is an exact select; the float form may lower to a + t*(b-a), which
                // cancels catastrophically against NEG_INF and destroys every score.
                uvec4 keyIdx = uvec4(kvBase + tx * 4u) + uvec4(0u, 1u, 2u, 3u);

                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    // causal: this row (query) sits at absolute position basePos + row
                    bvec4 keyOk = lessThan(keyIdx, uvec4(min(p.kvSeq, p.basePos + qBase + ty * 4u + i + 1u)));
                    vec4 si = mix(vec4(NEG_INF), s[i] * p.scale, keyOk);
                    float mNew = max(m[i], groupMax(max(max(si.x, si.y), max(si.z, si.w))));
                    float alpha = exp(m[i] - mNew);
                    vec4 pi = mix(vec4(0.0), exp(si - mNew), keyOk);
                    l[i] = l[i] * alpha + groupSum(pi.x + pi.y + pi.z + pi.w);
                    m[i] = mNew;
                    acc0[i] *= alpha; acc1[i] *= alpha;
                    s[i] = pi;
                }
                [[unroll]] for (uint j = 0u; j < 4u; ++j)
                    p_lds[(tx * 4u + j) * 16u + ty] = vec4(s[0][j], s[1][j], s[2][j], s[3][j]);

                // ---- O += P V over 2 key-chunks of 32 ----
                [[unroll]] for (uint kc = 0u; kc < 2u; ++kc) {
                    // 32 keys x 32 vec4 = 1024 vec4, 4 per thread.
                    vec4 vv[4];
                    [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                        uint idx = tid + r * 256u;
                        uint gk = kvBase + kc * 32u + (idx >> 4);
                        vv[r] = gk < p.kvSeq ? v_vec[gk * kvDimVec + kvHeadOff + (idx & 15u)] : vec4(0.0);
                    }
                    barrier(); // S-phase / previous chunk reads of buf done; p_lds writes visible
                    [[unroll]] for (uint r = 0u; r < 2u; ++r) buf[tid + r * 256u] = vv[r];
                    barrier();
                    [[unroll]] for (uint k = 0u; k < 32u; ++k) {
                        vec4 pv = p_lds[(kc * 32u + k) * 16u + ty];
                        vec4 v0 = buf[k * 16u + tx];
                        acc0[0] += pv.x * v0;
                        acc0[1] += pv.y * v0;
                        acc0[2] += pv.z * v0;
                        acc0[3] += pv.w * v0;
                    }
                }
            }

            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                uint row = qBase + ty * 4u + i;
                if (row < p.qSeq) {
                    float invL = l[i] > 0.0 ? 1.0 / l[i] : 0.0;
                    uint o = row * dimVec + headVecOff;
                    o_vec[o + tx] = acc0[i] * invL;
                }
            }
        }
        """;

    /// <summary>Head-dim-256 variant of <see cref="FlashPrefillGqa128"/> (eight 32-wide d-chunks, four output vec4 per thread, 16-key V chunks to keep LDS at 32 KB).</summary>
    internal const string FlashPrefillGqa256 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #define BR 64
        #define BC 64
        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4 o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
            uint numKvHeads;
            uint basePos;
        } p;

        // p_lds[key * 16 + rowGroup] = P for rows rowGroup*4..+3 at that key.
        shared vec4 p_lds[BC * 16];
        // Phase S: [0,512) = Q d-chunk as [d][rowGroup], [512,1024) = K d-chunk as [d][keyGroup].
        // Phase PV: V key-chunk as [key(32)][dimVec(32)].
        shared vec4 buf[1024];

        layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

        float groupMax(float x) {
            x = max(x, subgroupShuffleXor(x, 1u));
            x = max(x, subgroupShuffleXor(x, 2u));
            x = max(x, subgroupShuffleXor(x, 4u));
            x = max(x, subgroupShuffleXor(x, 8u));
            return x;
        }

        float groupSum(float x) {
            x += subgroupShuffleXor(x, 1u);
            x += subgroupShuffleXor(x, 2u);
            x += subgroupShuffleXor(x, 4u);
            x += subgroupShuffleXor(x, 8u);
            return x;
        }

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint tx = tid & 15u;   // key group (scores) / dim group (output)
            const uint ty = tid >> 4;    // row group: rows ty*4..ty*4+3
            const uint qBase = gl_WorkGroupID.x * BR;
            const uint headVecOff = gl_WorkGroupID.z * 64u;
            const uint dimVec = p.numHeads * 64u;
            const uint kvDimVec = p.numKvHeads * 64u;
            const uint kvHeadOff = (gl_WorkGroupID.z / (p.numHeads / p.numKvHeads)) * 64u;
            const uint kvEnd = min(p.kvSeq, p.basePos + min(qBase + BR, p.qSeq));

            // Load helpers: 64 rows x 8 vec4 (one 32-float d-chunk) = 512 vec4, 2 per thread.
            const uint ldRow0 = tid >> 3, ldRow1 = ldRow0 + 32u, ldC = tid & 7u;

            vec4 acc0[4], acc1[4], acc2[4], acc3[4];
            float m[4], l[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) { acc0[i] = vec4(0.0); acc1[i] = vec4(0.0); acc2[i] = vec4(0.0); acc3[i] = vec4(0.0); m[i] = NEG_INF; l[i] = 0.0; }

            for (uint kvBase = 0u; kvBase < kvEnd; kvBase += BC) {
                // ---- S = Q K^T over 4 d-chunks of 32 ----
                vec4 s[4];
                [[unroll]] for (uint i = 0u; i < 4u; ++i) s[i] = vec4(0.0);
                [[unroll]] for (uint dc = 0u; dc < 8u; ++dc) {
                    uint gq0 = qBase + ldRow0, gq1 = qBase + ldRow1;
                    uint gk0 = kvBase + ldRow0, gk1 = kvBase + ldRow1;
                    uint col = headVecOff + dc * 8u + ldC;
                    vec4 q0 = gq0 < p.qSeq  ? q_vec[gq0 * dimVec + col] : vec4(0.0);
                    vec4 q1 = gq1 < p.qSeq  ? q_vec[gq1 * dimVec + col] : vec4(0.0);
                    vec4 k0 = gk0 < p.kvSeq ? k_vec[gk0 * kvDimVec + kvHeadOff + dc * 8u + ldC] : vec4(0.0);
                    vec4 k1 = gk1 < p.kvSeq ? k_vec[gk1 * kvDimVec + kvHeadOff + dc * 8u + ldC] : vec4(0.0);
                    barrier(); // previous users of buf are done
                    uint d0 = ldC * 4u;
                    [[unroll]] for (uint c = 0u; c < 4u; ++c) {
                        buf[(d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = q0[c];
                        buf[(d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = q1[c];
                        buf[512u + (d0 + c) * 16u + (ldRow0 >> 2)][ldRow0 & 3u] = k0[c];
                        buf[512u + (d0 + c) * 16u + (ldRow1 >> 2)][ldRow1 & 3u] = k1[c];
                    }
                    barrier();
                    [[unroll]] for (uint d = 0u; d < 32u; ++d) {
                        vec4 qv = buf[d * 16u + ty];
                        vec4 kv = buf[512u + d * 16u + tx];
                        s[0] += qv.x * kv; s[1] += qv.y * kv; s[2] += qv.z * kv; s[3] += qv.w * kv;
                    }
                }

                // ---- online softmax (rows ty*4+i, keys tx*4+j) ----
                // Boolean mix is an exact select; the float form may lower to a + t*(b-a), which
                // cancels catastrophically against NEG_INF and destroys every score.
                uvec4 keyIdx = uvec4(kvBase + tx * 4u) + uvec4(0u, 1u, 2u, 3u);

                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    // causal: this row (query) sits at absolute position basePos + row
                    bvec4 keyOk = lessThan(keyIdx, uvec4(min(p.kvSeq, p.basePos + qBase + ty * 4u + i + 1u)));
                    vec4 si = mix(vec4(NEG_INF), s[i] * p.scale, keyOk);
                    float mNew = max(m[i], groupMax(max(max(si.x, si.y), max(si.z, si.w))));
                    float alpha = exp(m[i] - mNew);
                    vec4 pi = mix(vec4(0.0), exp(si - mNew), keyOk);
                    l[i] = l[i] * alpha + groupSum(pi.x + pi.y + pi.z + pi.w);
                    m[i] = mNew;
                    acc0[i] *= alpha; acc1[i] *= alpha; acc2[i] *= alpha; acc3[i] *= alpha;
                    s[i] = pi;
                }
                [[unroll]] for (uint j = 0u; j < 4u; ++j)
                    p_lds[(tx * 4u + j) * 16u + ty] = vec4(s[0][j], s[1][j], s[2][j], s[3][j]);


                // ---- O += P V over 4 key-chunks of 16 (16 keys x 64 vec4 = 1024 vec4, 4 per thread) ----
                [[unroll]] for (uint kc = 0u; kc < 4u; ++kc) {
                    vec4 vv[4];
                    [[unroll]] for (uint r = 0u; r < 4u; ++r) {
                        uint idx = tid + r * 256u;
                        uint gk = kvBase + kc * 16u + (idx >> 6);
                        vv[r] = gk < p.kvSeq ? v_vec[gk * kvDimVec + kvHeadOff + (idx & 63u)] : vec4(0.0);
                    }
                    barrier(); // S-phase / previous chunk reads of buf done; p_lds writes visible
                    [[unroll]] for (uint r = 0u; r < 4u; ++r) buf[tid + r * 256u] = vv[r];
                    barrier();
                    [[unroll]] for (uint k = 0u; k < 16u; ++k) {
                        vec4 pv = p_lds[(kc * 16u + k) * 16u + ty];
                        vec4 v0 = buf[k * 64u + tx];
                        vec4 v1 = buf[k * 64u + 16u + tx];
                        vec4 v2 = buf[k * 64u + 32u + tx];
                        vec4 v3 = buf[k * 64u + 48u + tx];
                        acc0[0] += pv.x * v0; acc1[0] += pv.x * v1; acc2[0] += pv.x * v2; acc3[0] += pv.x * v3;
                        acc0[1] += pv.y * v0; acc1[1] += pv.y * v1; acc2[1] += pv.y * v2; acc3[1] += pv.y * v3;
                        acc0[2] += pv.z * v0; acc1[2] += pv.z * v1; acc2[2] += pv.z * v2; acc3[2] += pv.z * v3;
                        acc0[3] += pv.w * v0; acc1[3] += pv.w * v1; acc2[3] += pv.w * v2; acc3[3] += pv.w * v3;
                    }
                }
            }

            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                uint row = qBase + ty * 4u + i;
                if (row < p.qSeq) {
                    float invL = l[i] > 0.0 ? 1.0 / l[i] : 0.0;
                    uint o = row * dimVec + headVecOff;
                    o_vec[o + tx] = acc0[i] * invL;
                    o_vec[o + 16u + tx] = acc1[i] * invL;
                    o_vec[o + 32u + tx] = acc2[i] * invL;
                    o_vec[o + 48u + tx] = acc3[i] * invL;
                }
            }
        }
        """;

    /// <summary>
    /// Tiled ("flash-attention"-style) variant of MultiHeadAttention for HEAD_DIM=40 (SD 1.5 Level 0).
    /// </summary>
    internal const string MultiHeadAttentionTiled40 = """
        #version 450
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #define HEAD_DIM   40
        #define BR         16
        #define BC         32
        #define WG_SIZE    128
        #define D_SPLIT    8
        #define D_PER_LANE 5

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QBuffer { float q_data[]; };
        layout(std430, binding = 1) readonly  buffer KBuffer { float k_data[]; };
        layout(std430, binding = 2) readonly  buffer VBuffer { float v_data[]; };
        layout(std430, binding = 3) writeonly buffer OBuffer { float o_data[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared float q_tile[BR * HEAD_DIM];
        shared float k_tile[BC * HEAD_DIM];
        shared float v_tile[BC * HEAD_DIM];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint row_in_tile = tid / D_SPLIT;
            const uint lane_in_row = tid % D_SPLIT;
            const uint q_row = gl_WorkGroupID.x * BR + row_in_tile;

            const uint h = gl_WorkGroupID.z;
            const uint dim = p.numHeads * HEAD_DIM;
            const uint headOff = h * HEAD_DIM;

            // Stage Q tile into LDS: BR*HEAD_DIM = 640 floats, 128 threads -> 5 each.
            for (uint i = tid; i < BR * HEAD_DIM; i += WG_SIZE) {
                uint r = i / HEAD_DIM;
                uint d = i % HEAD_DIM;
                uint globalQRow = gl_WorkGroupID.x * BR + r;
                q_tile[i] = (globalQRow < p.qSeq) ? q_data[globalQRow * dim + headOff + d] : 0.0;
            }

            if (lane_in_row == 0u) {
                row_m[row_in_tile] = NEG_INF;
                row_l[row_in_tile] = 0.0;
                row_alpha[row_in_tile] = 0.0;
            }
            barrier();

            float accum0 = 0.0, accum1 = 0.0, accum2 = 0.0, accum3 = 0.0, accum4 = 0.0;
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Stage K/V tile: BC*HEAD_DIM = 1280 floats each, 128 threads -> 10 each.
                for (uint i = tid; i < BC * HEAD_DIM; i += WG_SIZE) {
                    uint krow = i / HEAD_DIM;
                    uint d = i % HEAD_DIM;
                    uint globalK = tile_base + krow;
                    if (globalK < p.kvSeq) {
                        k_tile[i] = k_data[globalK * dim + headOff + d];
                        v_tile[i] = v_data[globalK * dim + headOff + d];
                    } else {
                        k_tile[i] = 0.0;
                        v_tile[i] = 0.0;
                    }
                }
                barrier();

                if (q_valid) {
                    uint qBaseLocal = row_in_tile * HEAD_DIM;
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float partial = q_tile[qBaseLocal + d0] * k_tile[k * HEAD_DIM + d0]
                                       + q_tile[qBaseLocal + d1] * k_tile[k * HEAD_DIM + d1]
                                       + q_tile[qBaseLocal + d2] * k_tile[k * HEAD_DIM + d2]
                                       + q_tile[qBaseLocal + d3] * k_tile[k * HEAD_DIM + d3]
                                       + q_tile[qBaseLocal + d4] * k_tile[k * HEAD_DIM + d4];

                        partial += subgroupShuffleXor(partial, 4u);
                        partial += subgroupShuffleXor(partial, 2u);
                        partial += subgroupShuffleXor(partial, 1u);

                        float score = partial * p.scale;
                        if (globalK >= p.kvSeq) score = NEG_INF;
                        if (lane_in_row == 0u) score_tile[row_in_tile * BC + k] = score;
                    }
                }
                barrier();

                if (lane_in_row == 0u && q_valid) {
                    float m_old = row_m[row_in_tile];
                    float l_old = row_l[row_in_tile];

                    float tile_max = NEG_INF;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq)
                            tile_max = max(tile_max, score_tile[row_in_tile * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[row_in_tile] = alpha;

                    float tile_sum = 0.0;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float prob = 0.0;
                        if (globalK < p.kvSeq) {
                            float score = score_tile[row_in_tile * BC + k];
                            prob = exp(score - m_new);
                            tile_sum += prob;
                        }
                        score_tile[row_in_tile * BC + k] = prob;
                    }

                    row_l[row_in_tile] = l_old * alpha + tile_sum;
                    row_m[row_in_tile] = m_new;
                }
                barrier();

                if (q_valid) {
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;
                    float alpha = row_alpha[row_in_tile];

                    accum0 *= alpha; accum1 *= alpha; accum2 *= alpha; accum3 *= alpha; accum4 *= alpha;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq) {
                            float prob = score_tile[row_in_tile * BC + k];
                            uint vbase = k * HEAD_DIM;
                            accum0 += prob * v_tile[vbase + d0];
                            accum1 += prob * v_tile[vbase + d1];
                            accum2 += prob * v_tile[vbase + d2];
                            accum3 += prob * v_tile[vbase + d3];
                            accum4 += prob * v_tile[vbase + d4];
                        }
                    }
                }
                barrier();
            }

            if (q_valid) {
                float l = row_l[row_in_tile];
                uint outBase = q_row * dim + headOff;
                uint d0 = lane_in_row * D_PER_LANE;
                uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                if (p.kvSeq > 0u && l > 0.0) {
                    float invL = 1.0 / l;
                    o_data[outBase + d0] = accum0 * invL;
                    o_data[outBase + d1] = accum1 * invL;
                    o_data[outBase + d2] = accum2 * invL;
                    o_data[outBase + d3] = accum3 * invL;
                    o_data[outBase + d4] = accum4 * invL;
                } else {
                    o_data[outBase + d0] = 0.0;
                    o_data[outBase + d1] = 0.0;
                    o_data[outBase + d2] = 0.0;
                    o_data[outBase + d3] = 0.0;
                    o_data[outBase + d4] = 0.0;
                }
            }
        }
        """;

    /// <summary>
    /// HEAD_DIM=40 tiled attention with 32 query rows per workgroup (256 threads), otherwise identical
    /// to MultiHeadAttentionTiled40 (16 rows, 128 threads). Halves the K/V re-reads per query row.
    /// </summary>
    internal const string MultiHeadAttentionTiled40Br32 = """
        #version 450
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #define HEAD_DIM   40
        #define BR         32
        #define BC         32
        #define WG_SIZE    256
        #define D_SPLIT    8
        #define D_PER_LANE 5

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QBuffer { float q_data[]; };
        layout(std430, binding = 1) readonly  buffer KBuffer { float k_data[]; };
        layout(std430, binding = 2) readonly  buffer VBuffer { float v_data[]; };
        layout(std430, binding = 3) writeonly buffer OBuffer { float o_data[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared float q_tile[BR * HEAD_DIM];
        shared float k_tile[BC * HEAD_DIM];
        shared float v_tile[BC * HEAD_DIM];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint row_in_tile = tid / D_SPLIT;
            const uint lane_in_row = tid % D_SPLIT;
            const uint q_row = gl_WorkGroupID.x * BR + row_in_tile;

            const uint h = gl_WorkGroupID.z;
            const uint dim = p.numHeads * HEAD_DIM;
            const uint headOff = h * HEAD_DIM;

            // Stage Q tile into LDS: BR*HEAD_DIM = 1280 floats, 256 threads -> 5 each.
            for (uint i = tid; i < BR * HEAD_DIM; i += WG_SIZE) {
                uint r = i / HEAD_DIM;
                uint d = i % HEAD_DIM;
                uint globalQRow = gl_WorkGroupID.x * BR + r;
                q_tile[i] = (globalQRow < p.qSeq) ? q_data[globalQRow * dim + headOff + d] : 0.0;
            }

            if (lane_in_row == 0u) {
                row_m[row_in_tile] = NEG_INF;
                row_l[row_in_tile] = 0.0;
                row_alpha[row_in_tile] = 0.0;
            }
            barrier();

            float accum0 = 0.0, accum1 = 0.0, accum2 = 0.0, accum3 = 0.0, accum4 = 0.0;
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Stage K/V tile: BC*HEAD_DIM = 1280 floats each, 256 threads -> 5 each.
                for (uint i = tid; i < BC * HEAD_DIM; i += WG_SIZE) {
                    uint krow = i / HEAD_DIM;
                    uint d = i % HEAD_DIM;
                    uint globalK = tile_base + krow;
                    if (globalK < p.kvSeq) {
                        k_tile[i] = k_data[globalK * dim + headOff + d];
                        v_tile[i] = v_data[globalK * dim + headOff + d];
                    } else {
                        k_tile[i] = 0.0;
                        v_tile[i] = 0.0;
                    }
                }
                barrier();

                if (q_valid) {
                    uint qBaseLocal = row_in_tile * HEAD_DIM;
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float partial = q_tile[qBaseLocal + d0] * k_tile[k * HEAD_DIM + d0]
                                       + q_tile[qBaseLocal + d1] * k_tile[k * HEAD_DIM + d1]
                                       + q_tile[qBaseLocal + d2] * k_tile[k * HEAD_DIM + d2]
                                       + q_tile[qBaseLocal + d3] * k_tile[k * HEAD_DIM + d3]
                                       + q_tile[qBaseLocal + d4] * k_tile[k * HEAD_DIM + d4];

                        partial += subgroupShuffleXor(partial, 4u);
                        partial += subgroupShuffleXor(partial, 2u);
                        partial += subgroupShuffleXor(partial, 1u);

                        float score = partial * p.scale;
                        if (globalK >= p.kvSeq) score = NEG_INF;
                        if (lane_in_row == 0u) score_tile[row_in_tile * BC + k] = score;
                    }
                }
                barrier();

                if (lane_in_row == 0u && q_valid) {
                    float m_old = row_m[row_in_tile];
                    float l_old = row_l[row_in_tile];

                    float tile_max = NEG_INF;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq)
                            tile_max = max(tile_max, score_tile[row_in_tile * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[row_in_tile] = alpha;

                    float tile_sum = 0.0;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float prob = 0.0;
                        if (globalK < p.kvSeq) {
                            float score = score_tile[row_in_tile * BC + k];
                            prob = exp(score - m_new);
                            tile_sum += prob;
                        }
                        score_tile[row_in_tile * BC + k] = prob;
                    }

                    row_l[row_in_tile] = l_old * alpha + tile_sum;
                    row_m[row_in_tile] = m_new;
                }
                barrier();

                if (q_valid) {
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;
                    float alpha = row_alpha[row_in_tile];

                    accum0 *= alpha; accum1 *= alpha; accum2 *= alpha; accum3 *= alpha; accum4 *= alpha;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq) {
                            float prob = score_tile[row_in_tile * BC + k];
                            uint vbase = k * HEAD_DIM;
                            accum0 += prob * v_tile[vbase + d0];
                            accum1 += prob * v_tile[vbase + d1];
                            accum2 += prob * v_tile[vbase + d2];
                            accum3 += prob * v_tile[vbase + d3];
                            accum4 += prob * v_tile[vbase + d4];
                        }
                    }
                }
                barrier();
            }

            if (q_valid) {
                float l = row_l[row_in_tile];
                uint outBase = q_row * dim + headOff;
                uint d0 = lane_in_row * D_PER_LANE;
                uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                if (p.kvSeq > 0u && l > 0.0) {
                    float invL = 1.0 / l;
                    o_data[outBase + d0] = accum0 * invL;
                    o_data[outBase + d1] = accum1 * invL;
                    o_data[outBase + d2] = accum2 * invL;
                    o_data[outBase + d3] = accum3 * invL;
                    o_data[outBase + d4] = accum4 * invL;
                } else {
                    o_data[outBase + d0] = 0.0;
                    o_data[outBase + d1] = 0.0;
                    o_data[outBase + d2] = 0.0;
                    o_data[outBase + d3] = 0.0;
                    o_data[outBase + d4] = 0.0;
                }
            }
        }
        """;

    /// <summary>
    /// HEAD_DIM=40, 32 query rows per workgroup, softmax parallelised over the 8 lanes of each row
    /// (4 keys per lane, shuffle-reduced max and sum). Same math as MultiHeadAttentionTiled40Br32.
    /// </summary>
    internal const string MultiHeadAttentionTiled40Br32Sm = """
        #version 450
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require
        #extension GL_EXT_control_flow_attributes : enable

        #define HEAD_DIM   40
        #define BR         32
        #define BC         32
        #define WG_SIZE    256
        #define D_SPLIT    8
        #define D_PER_LANE 5

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QBuffer { float q_data[]; };
        layout(std430, binding = 1) readonly  buffer KBuffer { float k_data[]; };
        layout(std430, binding = 2) readonly  buffer VBuffer { float v_data[]; };
        layout(std430, binding = 3) writeonly buffer OBuffer { float o_data[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared float q_tile[BR * HEAD_DIM];
        shared float k_tile[BC * HEAD_DIM];
        shared float v_tile[BC * HEAD_DIM];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint row_in_tile = tid / D_SPLIT;
            const uint lane_in_row = tid % D_SPLIT;
            const uint q_row = gl_WorkGroupID.x * BR + row_in_tile;

            const uint h = gl_WorkGroupID.z;
            const uint dim = p.numHeads * HEAD_DIM;
            const uint headOff = h * HEAD_DIM;

            // Stage Q tile into LDS: BR*HEAD_DIM = 1280 floats, 256 threads -> 5 each.
            for (uint i = tid; i < BR * HEAD_DIM; i += WG_SIZE) {
                uint r = i / HEAD_DIM;
                uint d = i % HEAD_DIM;
                uint globalQRow = gl_WorkGroupID.x * BR + r;
                q_tile[i] = (globalQRow < p.qSeq) ? q_data[globalQRow * dim + headOff + d] : 0.0;
            }

            if (lane_in_row == 0u) {
                row_m[row_in_tile] = NEG_INF;
                row_l[row_in_tile] = 0.0;
                row_alpha[row_in_tile] = 0.0;
            }
            barrier();

            float accum0 = 0.0, accum1 = 0.0, accum2 = 0.0, accum3 = 0.0, accum4 = 0.0;
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Stage K/V tile: BC*HEAD_DIM = 1280 floats each, 256 threads -> 5 each. Softmax runs on all 8 lanes per row.
                for (uint i = tid; i < BC * HEAD_DIM; i += WG_SIZE) {
                    uint krow = i / HEAD_DIM;
                    uint d = i % HEAD_DIM;
                    uint globalK = tile_base + krow;
                    if (globalK < p.kvSeq) {
                        k_tile[i] = k_data[globalK * dim + headOff + d];
                        v_tile[i] = v_data[globalK * dim + headOff + d];
                    } else {
                        k_tile[i] = 0.0;
                        v_tile[i] = 0.0;
                    }
                }
                barrier();

                if (q_valid) {
                    uint qBaseLocal = row_in_tile * HEAD_DIM;
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;
                    // This thread's five query values are constant over the key loop: keep them in registers.
                    float qr0 = q_tile[qBaseLocal + d0], qr1 = q_tile[qBaseLocal + d1], qr2 = q_tile[qBaseLocal + d2];
                    float qr3 = q_tile[qBaseLocal + d3], qr4 = q_tile[qBaseLocal + d4];

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        uint kb = k * HEAD_DIM;
                        float partial = qr0 * k_tile[kb + d0] + qr1 * k_tile[kb + d1] + qr2 * k_tile[kb + d2]
                                       + qr3 * k_tile[kb + d3] + qr4 * k_tile[kb + d4];

                        partial += subgroupShuffleXor(partial, 4u);
                        partial += subgroupShuffleXor(partial, 2u);
                        partial += subgroupShuffleXor(partial, 1u);

                        float score = partial * p.scale;
                        if (globalK >= p.kvSeq) score = NEG_INF;
                        if (lane_in_row == 0u) score_tile[row_in_tile * BC + k] = score;
                    }
                }
                barrier();

                if (q_valid) {
                    float m_old = row_m[row_in_tile];
                    float l_old = row_l[row_in_tile];
                    // Parallel softmax: the 8 lanes of this row each own 4 keys of the 32-key tile.
                    // m_old is read before the first shuffle, so lane 0's later write cannot race it.
                    uint kb = lane_in_row * 4u;
                    float sc[4];
                    float lmax = NEG_INF;
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        uint kk = kb + j;
                        float sv = score_tile[row_in_tile * BC + kk];
                        if (tile_base + kk >= p.kvSeq) sv = NEG_INF;
                        sc[j] = sv;
                        lmax = max(lmax, sv);
                    }
                    lmax = max(lmax, subgroupShuffleXor(lmax, 4u));
                    lmax = max(lmax, subgroupShuffleXor(lmax, 2u));
                    lmax = max(lmax, subgroupShuffleXor(lmax, 1u));
                    float m_new = max(m_old, lmax);
                    float alpha = exp(m_old - m_new);
                    float lsum = 0.0;
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        uint kk = kb + j;
                        float pr = 0.0;
                        if (tile_base + kk < p.kvSeq) pr = exp(sc[j] - m_new);
                        score_tile[row_in_tile * BC + kk] = pr;
                        lsum += pr;
                    }
                    lsum += subgroupShuffleXor(lsum, 4u);
                    lsum += subgroupShuffleXor(lsum, 2u);
                    lsum += subgroupShuffleXor(lsum, 1u);
                    if (lane_in_row == 0u) {
                        row_alpha[row_in_tile] = alpha;
                        row_l[row_in_tile] = l_old * alpha + lsum;
                        row_m[row_in_tile] = m_new;
                    }
                }
                if (q_valid) {
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;
                    float alpha = row_alpha[row_in_tile];

                    accum0 *= alpha; accum1 *= alpha; accum2 *= alpha; accum3 *= alpha; accum4 *= alpha;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq) {
                            float prob = score_tile[row_in_tile * BC + k];
                            uint vbase = k * HEAD_DIM;
                            accum0 += prob * v_tile[vbase + d0];
                            accum1 += prob * v_tile[vbase + d1];
                            accum2 += prob * v_tile[vbase + d2];
                            accum3 += prob * v_tile[vbase + d3];
                            accum4 += prob * v_tile[vbase + d4];
                        }
                    }
                }
                barrier();
            }

            if (q_valid) {
                float l = row_l[row_in_tile];
                uint outBase = q_row * dim + headOff;
                uint d0 = lane_in_row * D_PER_LANE;
                uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                if (p.kvSeq > 0u && l > 0.0) {
                    float invL = 1.0 / l;
                    o_data[outBase + d0] = accum0 * invL;
                    o_data[outBase + d1] = accum1 * invL;
                    o_data[outBase + d2] = accum2 * invL;
                    o_data[outBase + d3] = accum3 * invL;
                    o_data[outBase + d4] = accum4 * invL;
                } else {
                    o_data[outBase + d0] = 0.0;
                    o_data[outBase + d1] = 0.0;
                    o_data[outBase + d2] = 0.0;
                    o_data[outBase + d3] = 0.0;
                    o_data[outBase + d4] = 0.0;
                }
            }
        }
        """;

    /// <summary>
    /// Tiled ("flash-attention"-style) variant of MultiHeadAttention for HEAD_DIM=80 (SD 1.5 Level 1).
    /// </summary>
    internal const string MultiHeadAttentionTiled80 = """
        #version 450
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #define HEAD_DIM   80
        #define BR         16
        #define BC         16
        #define WG_SIZE    256
        #define D_SPLIT    16
        #define D_PER_LANE 5

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QBuffer { float q_data[]; };
        layout(std430, binding = 1) readonly  buffer KBuffer { float k_data[]; };
        layout(std430, binding = 2) readonly  buffer VBuffer { float v_data[]; };
        layout(std430, binding = 3) writeonly buffer OBuffer { float o_data[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared float q_tile[BR * HEAD_DIM];
        shared float k_tile[BC * HEAD_DIM];
        shared float v_tile[BC * HEAD_DIM];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint row_in_tile = tid / D_SPLIT;
            const uint lane_in_row = tid % D_SPLIT;
            const uint q_row = gl_WorkGroupID.x * BR + row_in_tile;

            const uint h = gl_WorkGroupID.z;
            const uint dim = p.numHeads * HEAD_DIM;
            const uint headOff = h * HEAD_DIM;

            // Stage Q tile into LDS: BR*HEAD_DIM = 1280 floats, 256 threads -> 5 each.
            for (uint i = tid; i < BR * HEAD_DIM; i += WG_SIZE) {
                uint r = i / HEAD_DIM;
                uint d = i % HEAD_DIM;
                uint globalQRow = gl_WorkGroupID.x * BR + r;
                q_tile[i] = (globalQRow < p.qSeq) ? q_data[globalQRow * dim + headOff + d] : 0.0;
            }

            if (lane_in_row == 0u) {
                row_m[row_in_tile] = NEG_INF;
                row_l[row_in_tile] = 0.0;
                row_alpha[row_in_tile] = 0.0;
            }
            barrier();

            float accum0 = 0.0, accum1 = 0.0, accum2 = 0.0, accum3 = 0.0, accum4 = 0.0;
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Stage K/V tile: BC*HEAD_DIM = 1280 floats each, 256 threads -> 5 each.
                for (uint i = tid; i < BC * HEAD_DIM; i += WG_SIZE) {
                    uint krow = i / HEAD_DIM;
                    uint d = i % HEAD_DIM;
                    uint globalK = tile_base + krow;
                    if (globalK < p.kvSeq) {
                        k_tile[i] = k_data[globalK * dim + headOff + d];
                        v_tile[i] = v_data[globalK * dim + headOff + d];
                    } else {
                        k_tile[i] = 0.0;
                        v_tile[i] = 0.0;
                    }
                }
                barrier();

                if (q_valid) {
                    uint qBaseLocal = row_in_tile * HEAD_DIM;
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float partial = q_tile[qBaseLocal + d0] * k_tile[k * HEAD_DIM + d0]
                                       + q_tile[qBaseLocal + d1] * k_tile[k * HEAD_DIM + d1]
                                       + q_tile[qBaseLocal + d2] * k_tile[k * HEAD_DIM + d2]
                                       + q_tile[qBaseLocal + d3] * k_tile[k * HEAD_DIM + d3]
                                       + q_tile[qBaseLocal + d4] * k_tile[k * HEAD_DIM + d4];

                        partial += subgroupShuffleXor(partial, 8u);
                        partial += subgroupShuffleXor(partial, 4u);
                        partial += subgroupShuffleXor(partial, 2u);
                        partial += subgroupShuffleXor(partial, 1u);

                        float score = partial * p.scale;
                        if (globalK >= p.kvSeq) score = NEG_INF;
                        if (lane_in_row == 0u) score_tile[row_in_tile * BC + k] = score;
                    }
                }
                barrier();

                if (lane_in_row == 0u && q_valid) {
                    float m_old = row_m[row_in_tile];
                    float l_old = row_l[row_in_tile];

                    float tile_max = NEG_INF;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq)
                            tile_max = max(tile_max, score_tile[row_in_tile * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[row_in_tile] = alpha;

                    float tile_sum = 0.0;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float prob = 0.0;
                        if (globalK < p.kvSeq) {
                            float score = score_tile[row_in_tile * BC + k];
                            prob = exp(score - m_new);
                            tile_sum += prob;
                        }
                        score_tile[row_in_tile * BC + k] = prob;
                    }

                    row_l[row_in_tile] = l_old * alpha + tile_sum;
                    row_m[row_in_tile] = m_new;
                }
                barrier();

                if (q_valid) {
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;
                    float alpha = row_alpha[row_in_tile];

                    accum0 *= alpha; accum1 *= alpha; accum2 *= alpha; accum3 *= alpha; accum4 *= alpha;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq) {
                            float prob = score_tile[row_in_tile * BC + k];
                            uint vbase = k * HEAD_DIM;
                            accum0 += prob * v_tile[vbase + d0];
                            accum1 += prob * v_tile[vbase + d1];
                            accum2 += prob * v_tile[vbase + d2];
                            accum3 += prob * v_tile[vbase + d3];
                            accum4 += prob * v_tile[vbase + d4];
                        }
                    }
                }
                barrier();
            }

            if (q_valid) {
                float l = row_l[row_in_tile];
                uint outBase = q_row * dim + headOff;
                uint d0 = lane_in_row * D_PER_LANE;
                uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                if (p.kvSeq > 0u && l > 0.0) {
                    float invL = 1.0 / l;
                    o_data[outBase + d0] = accum0 * invL;
                    o_data[outBase + d1] = accum1 * invL;
                    o_data[outBase + d2] = accum2 * invL;
                    o_data[outBase + d3] = accum3 * invL;
                    o_data[outBase + d4] = accum4 * invL;
                } else {
                    o_data[outBase + d0] = 0.0;
                    o_data[outBase + d1] = 0.0;
                    o_data[outBase + d2] = 0.0;
                    o_data[outBase + d3] = 0.0;
                    o_data[outBase + d4] = 0.0;
                }
            }
        }
        """;

    /// <summary>
    /// Tiled ("flash-attention"-style) variant of MultiHeadAttention for HEAD_DIM=160 (SD 1.5 Level 2 &amp; Mid).
    /// </summary>
    internal const string MultiHeadAttentionTiled160 = """
        #version 450
        #extension GL_KHR_shader_subgroup_basic   : require
        #extension GL_KHR_shader_subgroup_shuffle : require

        #define HEAD_DIM   160
        #define BR         8
        #define BC         16
        #define WG_SIZE    256
        #define D_SPLIT    32
        #define D_PER_LANE 5

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QBuffer { float q_data[]; };
        layout(std430, binding = 1) readonly  buffer KBuffer { float k_data[]; };
        layout(std430, binding = 2) readonly  buffer VBuffer { float v_data[]; };
        layout(std430, binding = 3) writeonly buffer OBuffer { float o_data[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared float q_tile[BR * HEAD_DIM];
        shared float k_tile[BC * HEAD_DIM];
        shared float v_tile[BC * HEAD_DIM];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex;
            const uint row_in_tile = tid / D_SPLIT;
            const uint lane_in_row = tid % D_SPLIT;
            const uint q_row = gl_WorkGroupID.x * BR + row_in_tile;

            const uint h = gl_WorkGroupID.z;
            const uint dim = p.numHeads * HEAD_DIM;
            const uint headOff = h * HEAD_DIM;

            // Stage Q tile into LDS: BR*HEAD_DIM = 1280 floats, 256 threads -> 5 each.
            for (uint i = tid; i < BR * HEAD_DIM; i += WG_SIZE) {
                uint r = i / HEAD_DIM;
                uint d = i % HEAD_DIM;
                uint globalQRow = gl_WorkGroupID.x * BR + r;
                q_tile[i] = (globalQRow < p.qSeq) ? q_data[globalQRow * dim + headOff + d] : 0.0;
            }

            if (lane_in_row == 0u) {
                row_m[row_in_tile] = NEG_INF;
                row_l[row_in_tile] = 0.0;
                row_alpha[row_in_tile] = 0.0;
            }
            barrier();

            float accum0 = 0.0, accum1 = 0.0, accum2 = 0.0, accum3 = 0.0, accum4 = 0.0;
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Stage K/V tile: BC*HEAD_DIM = 2560 floats each, 256 threads -> 10 each.
                for (uint i = tid; i < BC * HEAD_DIM; i += WG_SIZE) {
                    uint krow = i / HEAD_DIM;
                    uint d = i % HEAD_DIM;
                    uint globalK = tile_base + krow;
                    if (globalK < p.kvSeq) {
                        k_tile[i] = k_data[globalK * dim + headOff + d];
                        v_tile[i] = v_data[globalK * dim + headOff + d];
                    } else {
                        k_tile[i] = 0.0;
                        v_tile[i] = 0.0;
                    }
                }
                barrier();

                if (q_valid) {
                    uint qBaseLocal = row_in_tile * HEAD_DIM;
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float partial = q_tile[qBaseLocal + d0] * k_tile[k * HEAD_DIM + d0]
                                       + q_tile[qBaseLocal + d1] * k_tile[k * HEAD_DIM + d1]
                                       + q_tile[qBaseLocal + d2] * k_tile[k * HEAD_DIM + d2]
                                       + q_tile[qBaseLocal + d3] * k_tile[k * HEAD_DIM + d3]
                                       + q_tile[qBaseLocal + d4] * k_tile[k * HEAD_DIM + d4];

                        partial += subgroupShuffleXor(partial, 16u);
                        partial += subgroupShuffleXor(partial, 8u);
                        partial += subgroupShuffleXor(partial, 4u);
                        partial += subgroupShuffleXor(partial, 2u);
                        partial += subgroupShuffleXor(partial, 1u);

                        float score = partial * p.scale;
                        if (globalK >= p.kvSeq) score = NEG_INF;
                        if (lane_in_row == 0u) score_tile[row_in_tile * BC + k] = score;
                    }
                }
                barrier();

                if (lane_in_row == 0u && q_valid) {
                    float m_old = row_m[row_in_tile];
                    float l_old = row_l[row_in_tile];

                    float tile_max = NEG_INF;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq)
                            tile_max = max(tile_max, score_tile[row_in_tile * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[row_in_tile] = alpha;

                    float tile_sum = 0.0;
                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        float prob = 0.0;
                        if (globalK < p.kvSeq) {
                            float score = score_tile[row_in_tile * BC + k];
                            prob = exp(score - m_new);
                            tile_sum += prob;
                        }
                        score_tile[row_in_tile * BC + k] = prob;
                    }

                    row_l[row_in_tile] = l_old * alpha + tile_sum;
                    row_m[row_in_tile] = m_new;
                }
                barrier();

                if (q_valid) {
                    uint d0 = lane_in_row * D_PER_LANE;
                    uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;
                    float alpha = row_alpha[row_in_tile];

                    accum0 *= alpha; accum1 *= alpha; accum2 *= alpha; accum3 *= alpha; accum4 *= alpha;

                    for (uint k = 0u; k < BC; ++k) {
                        uint globalK = tile_base + k;
                        if (globalK < p.kvSeq) {
                            float prob = score_tile[row_in_tile * BC + k];
                            uint vbase = k * HEAD_DIM;
                            accum0 += prob * v_tile[vbase + d0];
                            accum1 += prob * v_tile[vbase + d1];
                            accum2 += prob * v_tile[vbase + d2];
                            accum3 += prob * v_tile[vbase + d3];
                            accum4 += prob * v_tile[vbase + d4];
                        }
                    }
                }
                barrier();
            }

            if (q_valid) {
                float l = row_l[row_in_tile];
                uint outBase = q_row * dim + headOff;
                uint d0 = lane_in_row * D_PER_LANE;
                uint d1 = d0 + 1u, d2 = d0 + 2u, d3 = d0 + 3u, d4 = d0 + 4u;

                if (p.kvSeq > 0u && l > 0.0) {
                    float invL = 1.0 / l;
                    o_data[outBase + d0] = accum0 * invL;
                    o_data[outBase + d1] = accum1 * invL;
                    o_data[outBase + d2] = accum2 * invL;
                    o_data[outBase + d3] = accum3 * invL;
                    o_data[outBase + d4] = accum4 * invL;
                } else {
                    o_data[outBase + d0] = 0.0;
                    o_data[outBase + d1] = 0.0;
                    o_data[outBase + d2] = 0.0;
                    o_data[outBase + d3] = 0.0;
                    o_data[outBase + d4] = 0.0;
                }
            }
        }
        """;

    /// <summary>
    /// T5-XXL multi-head self-attention with additive relative position bias (HEAD_DIM=64).
    /// scores[h, i, j] = dot(q, k) * scale + rel_bias[h, i, j]
    /// Q, K, V are [seq, numHeads * 64] (row-major per token).
    /// RelBias is [numHeads, qSeq, kvSeq].
    /// Push constants: { qSeq, kvSeq, numHeads, scale }.
    /// Bindings: 0=Q, 1=K, 2=V, 3=RelBias, 4=Output.
    /// </summary>
    internal const string T5MultiHeadAttentionRelBias = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        #define HEAD_DIM   64
        #define BR         16
        #define BC         16
        #define WG_SIZE    64

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { vec4 v_vec[]; };
        layout(std430, binding = 3) readonly  buffer BiasBuffer { float rel_bias[]; };
        layout(std430, binding = 4) writeonly buffer OVec { vec4 o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared vec4 q_tile[BR * 16];
        shared vec4 k_tile[BC * 16];
        shared vec4 v_tile[BC * 16];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex; // 0..63
            const uint qr = tid >> 2;                 // 0..15 (16 query rows, 4 threads per row)
            const uint sub = tid & 3u;                // 0..3
            const uint kc = sub * 4u;                 // 0, 4, 8, 12 (4 keys per thread)
            const uint q_row = gl_WorkGroupID.x * BR + qr;

            const uint h = gl_WorkGroupID.z;
            const uint headVecOff = (h * HEAD_DIM) >> 2;
            const uint dimVec = (p.numHeads * HEAD_DIM) >> 2;

            // Load Q tile [16, 16 vec4s] = 256 vec4s across 64 threads (4 vec4s / thread)
            [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                uint idx = tid + p_load * 64u;
                uint r = idx >> 4;
                uint d = idx & 15u;
                uint globalQ = gl_WorkGroupID.x * BR + r;
                if (globalQ < p.qSeq) {
                    q_tile[idx] = q_vec[globalQ * dimVec + headVecOff + d];
                } else {
                    q_tile[idx] = vec4(0.0);
                }
            }

            if (tid < BR) {
                row_m[tid] = NEG_INF;
                row_l[tid] = 0.0;
                row_alpha[tid] = 0.0;
            }
            barrier();

            vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Load K and V tiles [16, 16 vec4s] = 256 vec4s across 64 threads (4 vec4s / thread)
                [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                    uint idx = tid + p_load * 64u;
                    uint r = idx >> 4;
                    uint d = idx & 15u;
                    uint globalK = tile_base + r;
                    if (globalK < p.kvSeq) {
                        k_tile[idx] = k_vec[globalK * dimVec + headVecOff + d];
                        v_tile[idx] = v_vec[globalK * dimVec + headVecOff + d];
                    } else {
                        k_tile[idx] = vec4(0.0);
                        v_tile[idx] = vec4(0.0);
                    }
                }
                barrier();

                // 1. Compute Q * K dot products + Add relative position bias
                if (q_valid) {
                    uint q_base = qr * 16u;
                    float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    [[unroll]] for (uint d = 0u; d < 16u; ++d) {
                        vec4 q_val = q_tile[q_base + d];
                        s0 += dot(q_val, k_tile[(kc + 0u) * 16u + d]);
                        s1 += dot(q_val, k_tile[(kc + 1u) * 16u + d]);
                        s2 += dot(q_val, k_tile[(kc + 2u) * 16u + d]);
                        s3 += dot(q_val, k_tile[(kc + 3u) * 16u + d]);
                    }

                    uint bias_base = (h * p.qSeq + q_row) * p.kvSeq + tile_base + kc;
                    s0 = (tile_base + kc + 0u < p.kvSeq) ? (s0 * p.scale + rel_bias[bias_base + 0u]) : NEG_INF;
                    s1 = (tile_base + kc + 1u < p.kvSeq) ? (s1 * p.scale + rel_bias[bias_base + 1u]) : NEG_INF;
                    s2 = (tile_base + kc + 2u < p.kvSeq) ? (s2 * p.scale + rel_bias[bias_base + 2u]) : NEG_INF;
                    s3 = (tile_base + kc + 3u < p.kvSeq) ? (s3 * p.scale + rel_bias[bias_base + 3u]) : NEG_INF;

                    score_tile[qr * BC + kc + 0u] = s0;
                    score_tile[qr * BC + kc + 1u] = s1;
                    score_tile[qr * BC + kc + 2u] = s2;
                    score_tile[qr * BC + kc + 3u] = s3;
                }
                barrier();

                // 2. Softmax update: 16 threads (tid 0..15) each handle 1 query row
                if (tid < BR && (gl_WorkGroupID.x * BR + tid < p.qSeq)) {
                    float m_old = row_m[tid];
                    float l_old = row_l[tid];

                    float tile_max = NEG_INF;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        tile_max = max(tile_max, score_tile[tid * BC + k]);
                    }

                    float m_new = max(m_old, tile_max);
                    float alpha = exp(m_old - m_new);
                    row_alpha[tid] = alpha;

                    float tile_sum = 0.0;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = (score_tile[tid * BC + k] > NEG_INF * 0.5) ? exp(score_tile[tid * BC + k] - m_new) : 0.0;
                        score_tile[tid * BC + k] = prob;
                        tile_sum += prob;
                    }

                    row_l[tid] = l_old * alpha + tile_sum;
                    row_m[tid] = m_new;
                }
                barrier();

                // 3. Accumulate P * V: each thread (qr, sub) accumulates 4 vec4s (16 floats)
                if (q_valid) {
                    float alpha = row_alpha[qr];
                    acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;

                    uint d_chunk = sub * 4u; // 0, 4, 8, 12
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = score_tile[qr * BC + k];
                        uint v_base = k * 16u + d_chunk;
                        acc0 += prob * v_tile[v_base + 0u];
                        acc1 += prob * v_tile[v_base + 1u];
                        acc2 += prob * v_tile[v_base + 2u];
                        acc3 += prob * v_tile[v_base + 3u];
                    }
                }
                barrier();
            }

            // Write output
            if (q_valid) {
                float l = row_l[qr];
                float invL = (l > 0.0) ? (1.0 / l) : 0.0;
                uint outBase = q_row * dimVec + headVecOff + sub * 4u;
                o_vec[outBase + 0u] = acc0 * invL;
                o_vec[outBase + 1u] = acc1 * invL;
                o_vec[outBase + 2u] = acc2 * invL;
                o_vec[outBase + 3u] = acc3 * invL;
            }
        }
        """;

    /// <summary>
    /// LeakyReLU in-place: data[i] = data[i] >= 0 ? data[i] : negSlope * data[i]
    /// Push constants: { n, negSlope }.
    /// Bindings: 0=data (in/out).
    /// </summary>
    internal const string LeakyRelu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint  n;
            float negSlope;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            float x = data[i];
            data[i] = x >= 0.0 ? x : negSlope * x;
        }
        """;

    /// <summary>
    /// Clamp in-place: data[i] = clamp(data[i], minVal, maxVal)
    /// Push constants: { n, minVal, maxVal }.
    /// Bindings: 0=data (in/out).
    /// </summary>
    internal const string ClampInPlace = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint  n;
            float minVal;
            float maxVal;
        };

        void main() {
            uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (i >= n) return;
            data[i] = clamp(data[i], minVal, maxVal);
        }
        """;

    /// <summary>
    /// Channel concatenation: output[(aCh+bCh), hw] from a[aCh, hw] and b[bCh, hw].
    /// Push constants: { aCh, bCh, hw }.
    /// Bindings: 0=a, 1=b, 2=output.
    /// Dispatch: ceil((aCh+bCh)*hw / 256).
    /// </summary>
    internal const string CatChannels = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer A      { float a_data[];      };
        layout(binding = 1) readonly  buffer B      { float b_data[];      };
        layout(binding = 2) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint aCh;
            uint bCh;
            uint hw;
        };

        void main() {
            uint idx   = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint outCh = aCh + bCh;
            if (idx >= outCh * hw) return;

            uint c   = idx / hw;
            uint pos = idx % hw;
            output_data[idx] = (c < aCh)
                ? a_data[c * hw + pos]
                : b_data[(c - aCh) * hw + pos];
        }
        """;

    /// <summary>
    /// Pixel shuffle: [inCh, H, W] → [inCh/r², H*r, W*r]  (r = upscale)
    /// Push constants: { inCh, h, w, upscale }.
    /// Bindings: 0=input, 1=output.
    /// Dispatch: ceil(outCh*outH*outW / 256).
    /// </summary>
    internal const string PixelShuffle = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Input  { float input_data[];  };
        layout(binding = 1) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint inCh;
            uint h;
            uint w;
            uint upscale;
        };

        void main() {
            uint r2    = upscale * upscale;
            uint outCh = inCh / r2;
            uint outH  = h * upscale;
            uint outW  = w * upscale;

            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= outCh * outH * outW) return;

            uint outHW = outH * outW;
            uint oc    = idx / outHW;
            uint pos   = idx % outHW;
            uint oh    = pos / outW;
            uint ow    = pos % outW;

            uint ih = oh / upscale;
            uint iw = ow / upscale;
            uint rh = oh % upscale;
            uint rw = ow % upscale;

            // Input channel: oc * r² + rh * upscale + rw
            uint ic = oc * r2 + rh * upscale + rw;
            output_data[idx] = input_data[ic * h * w + ih * w + iw];
        }
        """;

    /// <summary>
    /// Pixel unshuffle (inverse): [inCh, H*r, W*r] → [inCh*r², H, W]  (r = downscale)
    /// Push constants: { inCh, h (output), w (output), downscale }.
    /// Bindings: 0=input, 1=output.
    /// Dispatch: ceil(inCh*r²*h*w / 256).
    /// </summary>
    internal const string PixelUnshuffle = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Input  { float input_data[];  };
        layout(binding = 1) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint inCh;
            uint h;         // output height = inputH / downscale
            uint w;         // output width  = inputW / downscale
            uint downscale;
        };

        void main() {
            uint d2    = downscale * downscale;
            uint outCh = inCh * d2;
            uint inH   = h * downscale;
            uint inW   = w * downscale;

            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= outCh * h * w) return;

            uint hw  = h * w;
            uint oc  = idx / hw;
            uint pos = idx % hw;
            uint oh  = pos / w;
            uint ow  = pos % w;

            uint ic  = oc / d2;
            uint rem = oc % d2;
            uint rh  = rem / downscale;
            uint rw  = rem % downscale;

            uint ih = oh * downscale + rh;
            uint iw = ow * downscale + rw;
            output_data[idx] = input_data[ic * inH * inW + ih * inW + iw];
        }
        """;

    /// <summary>
    /// The norm of the Wan family's picture converters: each place of a picture [c, hw] over its c channels, times gamma [c], with SiLU if asked.
    /// Push constants: { c, hw, eps, silu }. Bindings: 0=input, 1=gamma, 2=output (may be the input). Dispatch: ceil(hw / 256).
    /// Neighbouring threads take neighbouring places, so that every read is one stretch of a channel.
    /// </summary>
    internal const string ChannelRmsNorm = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Input  { float x[]; };
        layout(binding = 1) readonly buffer Gamma { float gamma[]; };
        layout(binding = 2) buffer Output { float y[]; };

        layout(push_constant) uniform Params {
            uint c;
            uint hw;
            float eps;
            uint silu;
        };

        void main() {
            uint place = gl_GlobalInvocationID.x;
            if (place >= hw) return;
            float sum = 0.0;
            for (uint i = 0u; i < c; i++) {
                float v = x[i * hw + place];
                sum += v * v;
            }
            float inv = inversesqrt(sum / float(c) + eps);
            for (uint i = 0u; i < c; i++) {
                float v = x[i * hw + place] * inv * gamma[i];
                y[i * hw + place] = silu != 0u ? v / (1.0 + exp(-v)) : v;
            }
        }
        """;

    /// <summary>
    /// The weightless shortcut of the Qwen-Image 2.1 converter's up stages: [inCh, h, w] added to [outCh, 2h, 2w].
    /// Push constants: { inCh, outCh, frames, h, w }. Bindings: 0=input, 1=picture. Dispatch: ceil(4hw / 256) x outCh.
    /// </summary>
    internal const string AddUpsampledShortcut = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Input { float x[]; };
        layout(binding = 1) buffer Picture { float y[]; };

        layout(push_constant) uniform Params {
            uint inCh;
            uint outCh;
            uint frames;
            uint h;
            uint w;
        };

        void main() {
            uint place = gl_GlobalInvocationID.x, o = gl_WorkGroupID.y;
            if (place >= 4u * h * w) return;
            uint row = place / (2u * w), col = place % (2u * w);
            uint repeats = outCh * frames * 4u / inCh;
            uint source = (o * frames * 4u + (frames - 1u) * 4u + (row & 1u) * 2u + (col & 1u)) / repeats;
            y[o * 4u * h * w + place] += x[(source * h + row / 2u) * w + col / 2u];
        }
        """;

    /// <summary>
    /// x += sin(alpha x)² / beta over a picture [c, h, w], with an alpha and an inverse beta for each column.
    /// Push constants: { hw, w }. Bindings: 0=picture, 1=alpha, 2=inverse beta. Dispatch: ceil(hw / 256) x c.
    /// </summary>
    internal const string Snake = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Picture { float x[]; };
        layout(binding = 1) readonly buffer Alpha { float alpha[]; };
        layout(binding = 2) readonly buffer InverseBeta { float inverse_beta[]; };

        layout(push_constant) uniform Params {
            uint hw;
            uint w;
        };

        void main() {
            uint place = gl_GlobalInvocationID.x;
            if (place >= hw) return;
            uint at = gl_WorkGroupID.y * hw + place, col = place % w;
            float wave = sin(x[at] * alpha[col]);
            x[at] += wave * wave * inverse_beta[col];
        }
        """;

    /// <summary>
    /// [c * down * across, h, w] as [c, h * down, w * across], plus a shortcut [c, h, w] whose places are repeated.
    /// Push constants: { h, w, down, across }. Bindings: 0=input, 1=shortcut, 2=output. Dispatch: ceil(h * down * w * across / 256) x c.
    /// </summary>
    internal const string Widen = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Input { float x[]; };
        layout(binding = 1) readonly buffer Shortcut { float shortcut[]; };
        layout(binding = 2) writeonly buffer Output { float y[]; };

        layout(push_constant) uniform Params {
            uint h;
            uint w;
            uint down;
            uint across;
        };

        void main() {
            uint place = gl_GlobalInvocationID.x, c = gl_WorkGroupID.y, wide = w * across;
            if (place >= h * down * wide) return;
            uint row = place / wide, col = place % wide;
            uint from = (row / down) * w + col / across;
            uint channel = (c * down + row % down) * across + col % across;
            y[c * h * down * wide + place] = x[channel * h * w + from] + shortcut[c * h * w + from];
        }
        """;

    /// <summary>
    /// Nearest-neighbour 2× upsample: [ch, H, W] → [ch, 2H, 2W]
    /// Push constants: { ch, h, w }.
    /// Bindings: 0=input, 1=output.
    /// Dispatch: ceil(ch*2H*2W / 256).
    /// </summary>
    internal const string Upsample2xNearest = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Input  { float input_data[];  };
        layout(binding = 1) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint ch;
            uint h;
            uint w;
        };

        void main() {
            uint idx   = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint outHW = 4u * h * w;   // (2h)*(2w)
            if (idx >= ch * outHW) return;

            uint c   = idx / outHW;
            uint pos = idx % outHW;
            uint oh  = pos / (2u * w);
            uint ow  = pos % (2u * w);

            output_data[idx] = input_data[c * h * w + (oh / 2u) * w + (ow / 2u)];
        }
        """;

    /// <summary>
    /// Flash-decoding split-KV partial attention (issue #312) — the Vulkan mirror of the CUDA
    /// <c>llm_attention_splitkv</c> kernel. The single-workgroup <see cref="Attention"/> shader
    /// launches only <c>num_heads</c> workgroups and serially scans the whole KV range, which
    /// collapses decode throughput at very long context (the two earlier single-workgroup
    /// online-softmax attempts regressed for exactly this reason). This kernel splits each head's
    /// causal sequence <c>[0, seq_len)</c> into fixed <c>CHUNK</c>-sized slices and dispatches a
    /// 2D grid of <c>num_heads × n_splits</c> workgroups, so the KV read parallelizes across the
    /// GPU. Each workgroup emits the UN-normalized online-softmax partial for its slice; the
    /// companion <see cref="AttentionSplitKvCombine"/> LSE-merges the per-head partials.
    ///
    /// fp32 K/V (the bf16/q8_0 caches use <see cref="AttentionSplitKvPartialBf16"/> /
    /// <see cref="AttentionSplitKvPartialQ8"/>, which differ only in the K/V read — issue #332).
    /// Scalar (no subgroup ops) — uses plain shared-memory tree reductions, so #318's
    /// subgroup-size pin is irrelevant here.
    ///
    /// Workgroup (h = gl_WorkGroupID.x, s = gl_WorkGroupID.y) handles slice
    /// <c>[s*CHUNK, min((s+1)*CHUNK, seq_len))</c>. Out-of-range splits (s*CHUNK ≥ seq_len, from
    /// the caller's n_splits = ceil(seq_len/CHUNK)) write (m=−inf, l=0) and return so the combine
    /// scale exp(m−gmax)=0 skips them. GQA: kv_head = h / (num_heads/num_kv_heads).
    ///
    /// Push constants: { uint num_heads, uint num_kv_heads, uint head_dim, uint seq_len, uint n_splits, uint window }.
    /// Bindings: 0=Q[num_heads*head_dim], 1=K_cache[seq_len*kv_dim], 2=V_cache[seq_len*kv_dim],
    ///           3=partial_o[num_heads*n_splits*head_dim], 4=partial_meta[num_heads*n_splits*2].
    /// </summary>
    internal const string AttentionSplitKvPartial = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q          { float q_data[]; };
        layout(binding = 1) readonly buffer KCache     { float k_cache[]; };
        layout(binding = 2) readonly buffer VCache     { float v_cache[]; };
        layout(binding = 3) buffer PartialO            { float partial_o[]; };
        layout(binding = 4) buffer PartialMeta         { float partial_meta[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint n_splits;
            uint window;        // SWA: attend only [start_seq, seq_len); 0 = full attention
        };

        const uint CHUNK = 256u;
        shared float sk_scores[256];   // per-slice scores (≤ CHUNK)
        shared float sdata[256];       // reduction scratch

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint h = gl_WorkGroupID.x;   // query head
            uint s = gl_WorkGroupID.y;   // KV split
            if (h >= num_heads || s >= n_splits) return;

            uint meta_off = (h * n_splits + s) * 2u;
            // SWA bound — mirrors the fp32 Attention shader (CPU ForwardPass.Attention).
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;
            uint t0 = s * CHUNK;
            uint t1 = t0 + CHUNK; if (t1 > seq_len) t1 = seq_len;
            // Empty for this split: out-of-range (t0 >= seq_len, fixed n_splits) OR entirely below
            // the sliding window (t1 <= start_seq). Mark empty and bail so the combine skips it
            // (scale = exp(−inf − gmax) = 0) and never reads a stale numerator.
            if (t0 >= seq_len || t1 <= start_seq) {
                if (tid == 0u) { partial_meta[meta_off] = -1.0/0.0; partial_meta[meta_off + 1u] = 0.0; }
                return;
            }
            // Clamp the slice's start to the window so positions < start_seq never contribute.
            if (t0 < start_seq) t0 = start_seq;
            uint n = t1 - t0;   // 1 ≤ n ≤ CHUNK

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim  = num_kv_heads * head_dim;
            float scale  = inversesqrt(float(head_dim));
            uint q_off   = h * head_dim;
            uint kv_base = t0 * kv_dim + kv_head * head_dim;   // first row of this (clamped) slice for this kv head

            // ─── Phase 1: scores for the slice → shared (indexed t − t0) ───
            for (uint t = tid; t < n; t += 256u) {
                float dot = 0.0;
                uint k_off = kv_base + t * kv_dim;
                for (uint d = 0u; d < head_dim; d++)
                    dot += q_data[q_off + d] * k_cache[k_off + d];
                sk_scores[t] = dot * scale;
            }
            barrier();

            // ─── Phase 2: local max over the slice ───
            float local_max = -1.0/0.0;
            for (uint t = tid; t < n; t += 256u) local_max = max(local_max, sk_scores[t]);
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) sdata[tid] = max(sdata[tid], sdata[tid + r]);
                barrier();
            }
            float m_i = sdata[0];
            barrier();

            // exp(score − m_i) in place + local denom.
            float local_sum = 0.0;
            for (uint t = tid; t < n; t += 256u) {
                float e = exp(sk_scores[t] - m_i);
                sk_scores[t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) sdata[tid] += sdata[tid + r];
                barrier();
            }
            float l_i = sdata[0];
            barrier();

            if (tid == 0u) { partial_meta[meta_off] = m_i; partial_meta[meta_off + 1u] = l_i; }

            // ─── Phase 3: UN-normalized weighted-V numerator for this slice ───
            uint o_off = (h * n_splits + s) * head_dim;
            for (uint d = tid; d < head_dim; d += 256u) {
                float acc = 0.0;
                for (uint t = 0u; t < n; t++) {
                    uint v_off = kv_base + t * kv_dim;   // same hoisted base as Phase 1
                    acc += sk_scores[t] * v_cache[v_off + d];
                }
                partial_o[o_off + d] = acc;
            }
        }
        """;

    /// <summary>
    /// Split-KV decode attention partial pass for fp32 KV caches that serves a whole GQA group per workgroup. Replaces the one-key-per-thread
    /// <see cref="AttentionSplitKvPartial"/> (uncoalesced K reads with lanes <c>kv_dim</c> floats apart, a value phase using only
    /// <c>head_dim</c> of 256 threads walking every position serially, and a separate workgroup per query head re-reading the same K/V).
    /// One workgroup per (KV head, group chunk, split); it handles up to 4 of the <c>Gt = num_heads / num_kv_heads</c> (1 to 8) query heads that share that KV head (ceil(Gt/4) workgroups per KV head).
    /// QK phase: <c>head_dim/16</c> lanes per key read contiguous vec4s, dot against the group's Q held in registers, partial dots reduced through
    /// shared memory. Softmax: max and sum for all G heads reduced together over the slice. Value phase: <c>head_dim/4</c> lanes across the head
    /// dimension (vec4, coalesced) times interleaved key groups, per-head accumulators, shared-memory reduction over the key groups.
    /// Same push constants, partial layout (<c>[head][split][head_dim]</c>, meta <c>[head][split][2]</c>) and combine pass as the original.
    /// Requires head_dim 64, 128 or 256 and Gt in 1..8. Dispatch (num_kv_heads * ceil(Gt/4), n_splits).
    /// </summary>
    internal const string AttentionSplitKvPartialGqa = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q4         { vec4 q4[]; };
        layout(binding = 1) readonly buffer KCache4    { vec4 k4[]; };
        layout(binding = 2) readonly buffer VCache4    { vec4 v4[]; };
        layout(binding = 3) buffer PartialO            { float partial_o[]; };
        layout(binding = 4) buffer PartialMeta         { float partial_meta[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint n_splits;
            uint window;
        };

        const uint CHUNK = 256u;
        const uint MAXG = 4u;
        shared float sk[MAXG][CHUNK];          // scores, then probabilities, for the slice (indexed t - t0)
        shared float sh_dp[256 * MAXG];        // per-lane partial dots
        shared float sred[MAXG][CHUNK];        // softmax reductions
        shared float red_o[4096];              // value-phase reduction over key groups: [kg][g][head_dim]

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint Gt = num_heads / num_kv_heads;                  // query heads per KV head (1..8); groups above 4 are served by ceil(Gt/4) workgroups per KV head
            uint nchunks = (Gt + 3u) / 4u;
            uint kvh = gl_WorkGroupID.x / nchunks;
            uint gchunk = gl_WorkGroupID.x % nchunks;
            uint s = gl_WorkGroupID.y;
            if (kvh >= num_kv_heads || s >= n_splits) return;

            uint G = min(4u, Gt - gchunk * 4u);                 // query heads this workgroup serves
            uint h0 = kvh * Gt + gchunk * 4u;
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;
            uint t0 = s * CHUNK;
            uint t1 = t0 + CHUNK; if (t1 > seq_len) t1 = seq_len;
            if (t0 >= seq_len || t1 <= start_seq) {
                if (tid < G) { uint mo = ((h0 + tid) * n_splits + s) * 2u; partial_meta[mo] = -1.0 / 0.0; partial_meta[mo + 1u] = 0.0; }
                return;
            }
            if (t0 < start_seq) t0 = start_seq;
            uint n = t1 - t0;

            uint kv_dim = num_kv_heads * head_dim;
            uint rs4 = kv_dim >> 2;                       // row stride in vec4
            uint hv = head_dim >> 2;                      // vec4 per head row (32 or 16)
            uint kv_base4 = (t0 * kv_dim + kvh * head_dim) >> 2;
            float scale = inversesqrt(float(head_dim));

            // Phase 1: scores
            uint LPK = hv >> 2;                           // lanes per key (8 or 4); each lane covers 4 vec4 = 16 dims
            uint lane = tid % LPK;
            uint kslot = tid / LPK;
            uint KPP = 256u / LPK;                        // keys per pass
            vec4 qv[MAXG][4];
            [[unroll]] for (uint g = 0u; g < MAXG; g++)
                [[unroll]] for (uint i = 0u; i < 4u; i++)
                    qv[g][i] = g < G ? q4[(((h0 + g) * head_dim) >> 2) + lane + LPK * i] : vec4(0.0);
            for (uint kb = 0u; kb < n; kb += KPP) {
                uint t = kb + kslot;
                float dp[MAXG];
                [[unroll]] for (uint g = 0u; g < MAXG; g++) dp[g] = 0.0;
                if (t < n) {
                    uint row4 = kv_base4 + t * rs4;
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        vec4 kk = k4[row4 + lane + LPK * i];
                        [[unroll]] for (uint g = 0u; g < MAXG; g++) dp[g] += dot(qv[g][i], kk);
                    }
                }
                [[unroll]] for (uint g = 0u; g < MAXG; g++) sh_dp[tid * MAXG + g] = dp[g];
                barrier();
                if (tid < KPP * G) {
                    uint ks = tid / G;
                    uint g = tid % G;
                    float sum = 0.0;
                    for (uint l = 0u; l < LPK; l++) sum += sh_dp[(ks * LPK + l) * MAXG + g];
                    if (kb + ks < n) sk[g][kb + ks] = sum * scale;
                }
                barrier();
            }

            // Phase 2: softmax statistics for all group heads together (n <= 256: one key per thread)
            float v[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                v[g] = (g < G && tid < n) ? sk[g][tid] : -1.0 / 0.0;
                sred[g][tid] = v[g];
            }
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) {
                    [[unroll]] for (uint g = 0u; g < MAXG; g++) sred[g][tid] = max(sred[g][tid], sred[g][tid + r]);
                }
                barrier();
            }
            float m[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) m[g] = sred[g][0];
            barrier();
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                float e = (g < G && tid < n) ? exp(v[g] - m[g]) : 0.0;
                sk[g][tid] = e;
                sred[g][tid] = e;
            }
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) {
                    [[unroll]] for (uint g = 0u; g < MAXG; g++) sred[g][tid] += sred[g][tid + r];
                }
                barrier();
            }
            if (tid < G) {
                uint mo = ((h0 + tid) * n_splits + s) * 2u;
                float mm = m[0], ll = sred[0][0];
                if (tid == 1u) { mm = m[1]; ll = sred[1][0]; }
                if (tid == 2u) { mm = m[2]; ll = sred[2][0]; }
                if (tid == 3u) { mm = m[3]; ll = sred[3][0]; }
                partial_meta[mo] = mm;
                partial_meta[mo + 1u] = ll;
            }

            // Phase 3: un-normalised weighted V for each group head
            uint dv = tid % hv;                            // vec4 index within the head row
            uint kg = tid / hv;                            // key group
            uint KG = 256u / hv;
            vec4 acc[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) acc[g] = vec4(0.0);
            for (uint t = kg; t < n; t += KG) {
                vec4 vv = v4[kv_base4 + t * rs4 + dv];
                [[unroll]] for (uint g = 0u; g < MAXG; g++) acc[g] += sk[g][t] * vv;
            }
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                if (g < G) {
                    uint o = (kg * G + g) * head_dim + dv * 4u;
                    red_o[o] = acc[g].x; red_o[o + 1u] = acc[g].y; red_o[o + 2u] = acc[g].z; red_o[o + 3u] = acc[g].w;
                }
            }
            barrier();
            for (uint idx = tid; idx < G * head_dim; idx += 256u) {
                uint g = idx / head_dim;
                uint d = idx - g * head_dim;
                float sum = 0.0;
                for (uint k2 = 0u; k2 < KG; k2++) sum += red_o[(k2 * G + g) * head_dim + d];
                partial_o[((h0 + g) * n_splits + s) * head_dim + d] = sum;
            }
        }
        """;

    /// <summary>fp16-packed ("bf16" KV dtype) variant of <see cref="AttentionSplitKvPartialGqa"/>: identical algorithm, K/V read as packed fp16 pairs (two uints per vec4) and widened on load. Q stays fp32. Same dispatch, push constants, partial layout and combine pass.</summary>
    internal const string AttentionSplitKvPartialGqaBf16 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q4         { vec4 q4[]; };
        layout(binding = 1) readonly buffer KCache     { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache     { uint v_cache[]; };
        layout(binding = 3) buffer PartialO            { float partial_o[]; };
        layout(binding = 4) buffer PartialMeta         { float partial_meta[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint n_splits;
            uint window;
        };

        vec4 ldK(uint i4) { return vec4(unpackHalf2x16(k_cache[2u * i4]), unpackHalf2x16(k_cache[2u * i4 + 1u])); }
        vec4 ldV(uint i4) { return vec4(unpackHalf2x16(v_cache[2u * i4]), unpackHalf2x16(v_cache[2u * i4 + 1u])); }

        const uint CHUNK = 256u;
        const uint MAXG = 4u;
        shared float sk[MAXG][CHUNK];          // scores, then probabilities, for the slice (indexed t - t0)
        shared float sh_dp[256 * MAXG];        // per-lane partial dots
        shared float sred[MAXG][CHUNK];        // softmax reductions
        shared float red_o[4096];              // value-phase reduction over key groups: [kg][g][head_dim]

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint Gt = num_heads / num_kv_heads;                  // query heads per KV head (1..8); groups above 4 are served by ceil(Gt/4) workgroups per KV head
            uint nchunks = (Gt + 3u) / 4u;
            uint kvh = gl_WorkGroupID.x / nchunks;
            uint gchunk = gl_WorkGroupID.x % nchunks;
            uint s = gl_WorkGroupID.y;
            if (kvh >= num_kv_heads || s >= n_splits) return;

            uint G = min(4u, Gt - gchunk * 4u);                 // query heads this workgroup serves
            uint h0 = kvh * Gt + gchunk * 4u;
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;
            uint t0 = s * CHUNK;
            uint t1 = t0 + CHUNK; if (t1 > seq_len) t1 = seq_len;
            if (t0 >= seq_len || t1 <= start_seq) {
                if (tid < G) { uint mo = ((h0 + tid) * n_splits + s) * 2u; partial_meta[mo] = -1.0 / 0.0; partial_meta[mo + 1u] = 0.0; }
                return;
            }
            if (t0 < start_seq) t0 = start_seq;
            uint n = t1 - t0;

            uint kv_dim = num_kv_heads * head_dim;
            uint rs4 = kv_dim >> 2;                       // row stride in vec4
            uint hv = head_dim >> 2;                      // vec4 per head row (32 or 16)
            uint kv_base4 = (t0 * kv_dim + kvh * head_dim) >> 2;
            float scale = inversesqrt(float(head_dim));

            // Phase 1: scores
            uint LPK = hv >> 2;                           // lanes per key (8 or 4); each lane covers 4 vec4 = 16 dims
            uint lane = tid % LPK;
            uint kslot = tid / LPK;
            uint KPP = 256u / LPK;                        // keys per pass
            vec4 qv[MAXG][4];
            [[unroll]] for (uint g = 0u; g < MAXG; g++)
                [[unroll]] for (uint i = 0u; i < 4u; i++)
                    qv[g][i] = g < G ? q4[(((h0 + g) * head_dim) >> 2) + lane + LPK * i] : vec4(0.0);
            for (uint kb = 0u; kb < n; kb += KPP) {
                uint t = kb + kslot;
                float dp[MAXG];
                [[unroll]] for (uint g = 0u; g < MAXG; g++) dp[g] = 0.0;
                if (t < n) {
                    uint row4 = kv_base4 + t * rs4;
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        vec4 kk = ldK(row4 + lane + LPK * i);
                        [[unroll]] for (uint g = 0u; g < MAXG; g++) dp[g] += dot(qv[g][i], kk);
                    }
                }
                [[unroll]] for (uint g = 0u; g < MAXG; g++) sh_dp[tid * MAXG + g] = dp[g];
                barrier();
                if (tid < KPP * G) {
                    uint ks = tid / G;
                    uint g = tid % G;
                    float sum = 0.0;
                    for (uint l = 0u; l < LPK; l++) sum += sh_dp[(ks * LPK + l) * MAXG + g];
                    if (kb + ks < n) sk[g][kb + ks] = sum * scale;
                }
                barrier();
            }

            // Phase 2: softmax statistics for all group heads together (n <= 256: one key per thread)
            float v[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                v[g] = (g < G && tid < n) ? sk[g][tid] : -1.0 / 0.0;
                sred[g][tid] = v[g];
            }
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) {
                    [[unroll]] for (uint g = 0u; g < MAXG; g++) sred[g][tid] = max(sred[g][tid], sred[g][tid + r]);
                }
                barrier();
            }
            float m[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) m[g] = sred[g][0];
            barrier();
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                float e = (g < G && tid < n) ? exp(v[g] - m[g]) : 0.0;
                sk[g][tid] = e;
                sred[g][tid] = e;
            }
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) {
                    [[unroll]] for (uint g = 0u; g < MAXG; g++) sred[g][tid] += sred[g][tid + r];
                }
                barrier();
            }
            if (tid < G) {
                uint mo = ((h0 + tid) * n_splits + s) * 2u;
                float mm = m[0], ll = sred[0][0];
                if (tid == 1u) { mm = m[1]; ll = sred[1][0]; }
                if (tid == 2u) { mm = m[2]; ll = sred[2][0]; }
                if (tid == 3u) { mm = m[3]; ll = sred[3][0]; }
                partial_meta[mo] = mm;
                partial_meta[mo + 1u] = ll;
            }

            // Phase 3: un-normalised weighted V for each group head
            uint dv = tid % hv;                            // vec4 index within the head row
            uint kg = tid / hv;                            // key group
            uint KG = 256u / hv;
            vec4 acc[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) acc[g] = vec4(0.0);
            for (uint t = kg; t < n; t += KG) {
                vec4 vv = ldV(kv_base4 + t * rs4 + dv);
                [[unroll]] for (uint g = 0u; g < MAXG; g++) acc[g] += sk[g][t] * vv;
            }
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                if (g < G) {
                    uint o = (kg * G + g) * head_dim + dv * 4u;
                    red_o[o] = acc[g].x; red_o[o + 1u] = acc[g].y; red_o[o + 2u] = acc[g].z; red_o[o + 3u] = acc[g].w;
                }
            }
            barrier();
            for (uint idx = tid; idx < G * head_dim; idx += 256u) {
                uint g = idx / head_dim;
                uint d = idx - g * head_dim;
                float sum = 0.0;
                for (uint k2 = 0u; k2 < KG; k2++) sum += red_o[(k2 * G + g) * head_dim + d];
                partial_o[((h0 + g) * n_splits + s) * head_dim + d] = sum;
            }
        }
        """;

    /// <summary>q8_0 KV variant of <see cref="AttentionSplitKvPartialGqa"/>: identical algorithm, K/V read as ggml block_q8_0 (34 bytes: fp16 scale + 32 int8) and dequantised per vec4 on load. Needs head_dim and kv_dim multiples of 32.</summary>
    internal const string AttentionSplitKvPartialGqaQ8 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q4         { vec4 q4[]; };
        layout(binding = 1) readonly buffer KCache     { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache     { uint v_cache[]; };
        layout(binding = 3) buffer PartialO            { float partial_o[]; };
        layout(binding = 4) buffer PartialMeta         { float partial_meta[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint n_splits;
            uint window;
        };


        vec4 ldK(uint i4) {
            uint e = i4 << 2;
            uint b0 = (e >> 5) * 34u;
            uint sw = k_cache[b0 >> 2];
            float dsc = unpackHalf2x16((sw >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
            uint b = b0 + 2u + (e & 31u);                 // even; the four int8 bytes may straddle two words
            uint w = k_cache[b >> 2];
            if ((b & 3u) != 0u) w = (w >> 16) | (k_cache[(b >> 2) + 1u] << 16);
            return dsc * vec4(float(bitfieldExtract(int(w), 0, 8)), float(bitfieldExtract(int(w), 8, 8)),
                              float(bitfieldExtract(int(w), 16, 8)), float(bitfieldExtract(int(w), 24, 8)));
        }

        vec4 ldV(uint i4) {
            uint e = i4 << 2;
            uint b0 = (e >> 5) * 34u;
            uint sw = v_cache[b0 >> 2];
            float dsc = unpackHalf2x16((sw >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
            uint b = b0 + 2u + (e & 31u);                 // even; the four int8 bytes may straddle two words
            uint w = v_cache[b >> 2];
            if ((b & 3u) != 0u) w = (w >> 16) | (v_cache[(b >> 2) + 1u] << 16);
            return dsc * vec4(float(bitfieldExtract(int(w), 0, 8)), float(bitfieldExtract(int(w), 8, 8)),
                              float(bitfieldExtract(int(w), 16, 8)), float(bitfieldExtract(int(w), 24, 8)));
        }

        const uint CHUNK = 256u;
        const uint MAXG = 4u;
        shared float sk[MAXG][CHUNK];          // scores, then probabilities, for the slice (indexed t - t0)
        shared float sh_dp[256 * MAXG];        // per-lane partial dots
        shared float sred[MAXG][CHUNK];        // softmax reductions
        shared float red_o[4096];              // value-phase reduction over key groups: [kg][g][head_dim]

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint Gt = num_heads / num_kv_heads;                  // query heads per KV head (1..8); groups above 4 are served by ceil(Gt/4) workgroups per KV head
            uint nchunks = (Gt + 3u) / 4u;
            uint kvh = gl_WorkGroupID.x / nchunks;
            uint gchunk = gl_WorkGroupID.x % nchunks;
            uint s = gl_WorkGroupID.y;
            if (kvh >= num_kv_heads || s >= n_splits) return;

            uint G = min(4u, Gt - gchunk * 4u);                 // query heads this workgroup serves
            uint h0 = kvh * Gt + gchunk * 4u;
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;
            uint t0 = s * CHUNK;
            uint t1 = t0 + CHUNK; if (t1 > seq_len) t1 = seq_len;
            if (t0 >= seq_len || t1 <= start_seq) {
                if (tid < G) { uint mo = ((h0 + tid) * n_splits + s) * 2u; partial_meta[mo] = -1.0 / 0.0; partial_meta[mo + 1u] = 0.0; }
                return;
            }
            if (t0 < start_seq) t0 = start_seq;
            uint n = t1 - t0;

            uint kv_dim = num_kv_heads * head_dim;
            uint rs4 = kv_dim >> 2;                       // row stride in vec4
            uint hv = head_dim >> 2;                      // vec4 per head row (32 or 16)
            uint kv_base4 = (t0 * kv_dim + kvh * head_dim) >> 2;
            float scale = inversesqrt(float(head_dim));

            // Phase 1: scores
            uint LPK = hv >> 2;                           // lanes per key (8 or 4); each lane covers 4 vec4 = 16 dims
            uint lane = tid % LPK;
            uint kslot = tid / LPK;
            uint KPP = 256u / LPK;                        // keys per pass
            vec4 qv[MAXG][4];
            [[unroll]] for (uint g = 0u; g < MAXG; g++)
                [[unroll]] for (uint i = 0u; i < 4u; i++)
                    qv[g][i] = g < G ? q4[(((h0 + g) * head_dim) >> 2) + lane + LPK * i] : vec4(0.0);
            for (uint kb = 0u; kb < n; kb += KPP) {
                uint t = kb + kslot;
                float dp[MAXG];
                [[unroll]] for (uint g = 0u; g < MAXG; g++) dp[g] = 0.0;
                if (t < n) {
                    uint row4 = kv_base4 + t * rs4;
                    [[unroll]] for (uint i = 0u; i < 4u; i++) {
                        vec4 kk = ldK(row4 + lane + LPK * i);
                        [[unroll]] for (uint g = 0u; g < MAXG; g++) dp[g] += dot(qv[g][i], kk);
                    }
                }
                [[unroll]] for (uint g = 0u; g < MAXG; g++) sh_dp[tid * MAXG + g] = dp[g];
                barrier();
                if (tid < KPP * G) {
                    uint ks = tid / G;
                    uint g = tid % G;
                    float sum = 0.0;
                    for (uint l = 0u; l < LPK; l++) sum += sh_dp[(ks * LPK + l) * MAXG + g];
                    if (kb + ks < n) sk[g][kb + ks] = sum * scale;
                }
                barrier();
            }

            // Phase 2: softmax statistics for all group heads together (n <= 256: one key per thread)
            float v[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                v[g] = (g < G && tid < n) ? sk[g][tid] : -1.0 / 0.0;
                sred[g][tid] = v[g];
            }
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) {
                    [[unroll]] for (uint g = 0u; g < MAXG; g++) sred[g][tid] = max(sred[g][tid], sred[g][tid + r]);
                }
                barrier();
            }
            float m[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) m[g] = sred[g][0];
            barrier();
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                float e = (g < G && tid < n) ? exp(v[g] - m[g]) : 0.0;
                sk[g][tid] = e;
                sred[g][tid] = e;
            }
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) {
                    [[unroll]] for (uint g = 0u; g < MAXG; g++) sred[g][tid] += sred[g][tid + r];
                }
                barrier();
            }
            if (tid < G) {
                uint mo = ((h0 + tid) * n_splits + s) * 2u;
                float mm = m[0], ll = sred[0][0];
                if (tid == 1u) { mm = m[1]; ll = sred[1][0]; }
                if (tid == 2u) { mm = m[2]; ll = sred[2][0]; }
                if (tid == 3u) { mm = m[3]; ll = sred[3][0]; }
                partial_meta[mo] = mm;
                partial_meta[mo + 1u] = ll;
            }

            // Phase 3: un-normalised weighted V for each group head
            uint dv = tid % hv;                            // vec4 index within the head row
            uint kg = tid / hv;                            // key group
            uint KG = 256u / hv;
            vec4 acc[MAXG];
            [[unroll]] for (uint g = 0u; g < MAXG; g++) acc[g] = vec4(0.0);
            for (uint t = kg; t < n; t += KG) {
                vec4 vv = ldV(kv_base4 + t * rs4 + dv);
                [[unroll]] for (uint g = 0u; g < MAXG; g++) acc[g] += sk[g][t] * vv;
            }
            [[unroll]] for (uint g = 0u; g < MAXG; g++) {
                if (g < G) {
                    uint o = (kg * G + g) * head_dim + dv * 4u;
                    red_o[o] = acc[g].x; red_o[o + 1u] = acc[g].y; red_o[o + 2u] = acc[g].z; red_o[o + 3u] = acc[g].w;
                }
            }
            barrier();
            for (uint idx = tid; idx < G * head_dim; idx += 256u) {
                uint g = idx / head_dim;
                uint d = idx - g * head_dim;
                float sum = 0.0;
                for (uint k2 = 0u; k2 < KG; k2++) sum += red_o[(k2 * G + g) * head_dim + d];
                partial_o[((h0 + g) * n_splits + s) * head_dim + d] = sum;
            }
        }
        """;

    /// <summary>
    /// Flash-decoding combine (issue #312) — the Vulkan mirror of the CUDA
    /// <c>llm_attention_combine</c> kernel. One workgroup per query head; LSE-merges the
    /// <c>n_splits</c> per-slice partials emitted by <see cref="AttentionSplitKvPartial"/> into
    /// the final attention output with the standard online-softmax rescale:
    ///   <c>m = max_s m_s ; l = Σ_s exp(m_s−m)·l_s ; out[d] = (Σ_s exp(m_s−m)·Õ_s[d]) / l</c>.
    /// Exact modulo FP reduction order. Empty splits carry m_s=−inf → scale 0 → skipped.
    /// MAX_SPLITS bounds the per-head split count (ceil(131072/512)=256).
    ///
    /// Push constants: { uint num_heads, uint head_dim, uint n_splits }.
    /// Bindings: 0=partial_o[num_heads*n_splits*head_dim], 1=partial_meta[num_heads*n_splits*2],
    ///           2=output[num_heads*head_dim].
    /// </summary>
    internal const string AttentionSplitKvCombine = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer PartialO    { float partial_o[]; };
        layout(binding = 1) readonly buffer PartialMeta { float partial_meta[]; };
        layout(binding = 2) buffer Out                  { float out_data[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            uint n_splits;
        };

        const uint MAX_SPLITS = 256u;
        shared float sh_scale[256];   // per-split rescale exp(m_s − gmax)
        shared float red[256];        // reduction scratch
        shared float sh_gmax;
        shared float sh_denom;

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint h = gl_WorkGroupID.x;
            if (h >= num_heads) return;
            uint base = h * n_splits;

            // Global max over the splits' local maxima.
            float lmax = -1.0/0.0;
            for (uint s = tid; s < n_splits; s += 256u)
                lmax = max(lmax, partial_meta[(base + s) * 2u]);
            red[tid] = lmax;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) red[tid] = max(red[tid], red[tid + r]);
                barrier();
            }
            if (tid == 0u) sh_gmax = red[0];
            barrier();
            float gmax = sh_gmax;

            // Per-split rescale factor exp(m_s − gmax) + global denom Σ exp(m_s−gmax)·l_s.
            float ldenom = 0.0;
            for (uint s = tid; s < n_splits; s += 256u) {
                float m = partial_meta[(base + s) * 2u];
                float l = partial_meta[(base + s) * 2u + 1u];
                float sc = exp(m - gmax);
                sh_scale[s] = sc;
                ldenom += sc * l;
            }
            red[tid] = ldenom;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) red[tid] += red[tid + r];
                barrier();
            }
            if (tid == 0u) sh_denom = red[0];
            barrier();
            float inv = 1.0 / sh_denom;

            // Weighted sum of the per-split numerators across head_dim.
            uint po_base  = base * head_dim;     // first split's row for this head
            uint out_base = h * head_dim;
            for (uint d = tid; d < head_dim; d += 256u) {
                float acc = 0.0;
                for (uint s = 0u; s < n_splits; s++) {
                    float sc = sh_scale[s];
                    if (sc != 0.0) acc += sc * partial_o[po_base + s * head_dim + d];
                }
                out_data[out_base + d] = acc * inv;
            }
        }
        """;

    /// <summary><see cref="AttentionSplitKvCombine"/> with gpt-oss attention sinks: binding 3 = sinks[num_heads], one learned logit per query head that joins the softmax max and denominator but has no value row.</summary>
    internal const string AttentionSplitKvCombineSinks = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer PartialO    { float partial_o[]; };
        layout(binding = 1) readonly buffer PartialMeta { float partial_meta[]; };
        layout(binding = 2) buffer Out                  { float out_data[]; };
        layout(binding = 3) readonly buffer Sinks       { float sinks[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint head_dim;
            uint n_splits;
        };

        const uint MAX_SPLITS = 256u;
        shared float sh_scale[256];   // per-split rescale exp(m_s − gmax)
        shared float red[256];        // reduction scratch
        shared float sh_gmax;
        shared float sh_denom;

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint h = gl_WorkGroupID.x;
            if (h >= num_heads) return;
            uint base = h * n_splits;

            // Global max over the splits' local maxima.
            float lmax = -1.0/0.0;
            for (uint s = tid; s < n_splits; s += 256u)
                lmax = max(lmax, partial_meta[(base + s) * 2u]);
            red[tid] = lmax;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) red[tid] = max(red[tid], red[tid + r]);
                barrier();
            }
            if (tid == 0u) sh_gmax = red[0];
            barrier();
            float gmax = max(sh_gmax, sinks[h]);   // the sink logit joins the softmax max

            // Per-split rescale factor exp(m_s − gmax) + global denom Σ exp(m_s−gmax)·l_s.
            float ldenom = 0.0;
            for (uint s = tid; s < n_splits; s += 256u) {
                float m = partial_meta[(base + s) * 2u];
                float l = partial_meta[(base + s) * 2u + 1u];
                float sc = exp(m - gmax);
                sh_scale[s] = sc;
                ldenom += sc * l;
            }
            red[tid] = ldenom;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) red[tid] += red[tid + r];
                barrier();
            }
            if (tid == 0u) sh_denom = red[0] + exp(sinks[h] - gmax);   // ...and the denominator, with no value row
            barrier();
            float inv = 1.0 / sh_denom;

            // Weighted sum of the per-split numerators across head_dim.
            uint po_base  = base * head_dim;     // first split's row for this head
            uint out_base = h * head_dim;
            for (uint d = tid; d < head_dim; d += 256u) {
                float acc = 0.0;
                for (uint s = 0u; s < n_splits; s++) {
                    float sc = sh_scale[s];
                    if (sc != 0.0) acc += sc * partial_o[po_base + s * head_dim + d];
                }
                out_data[out_base + d] = acc * inv;
            }
        }
        """;

    /// <summary>
    /// bf16 (issue #332) variant of <see cref="AttentionSplitKvPartial"/>: control flow is
    /// IDENTICAL to the fp32 partial; the ONLY difference is that the K/V cache buffers
    /// (bindings 1, 2) hold IEEE fp16 packed two-per-uint and are read via
    /// <c>unpackHalf2x16</c> (same idiom as <see cref="AttentionBf16"/>). The element addressing
    /// (<c>kv_base + t*kv_dim + d</c>) is identical to fp32; per element <c>e</c> the packed word
    /// is <c>e&gt;&gt;1</c> and the component is <c>e&amp;1</c> (head_dim/kv_dim are even — see the
    /// GpuForwardPass guard). All scores / softmax / value accumulation stay fp32; only the
    /// stored K/V mantissa is narrowed. The companion (dtype-agnostic, reads the fp32 partial
    /// buffers) <see cref="AttentionSplitKvCombine"/> is reused unchanged.
    ///
    /// Push constants: { uint num_heads, uint num_kv_heads, uint head_dim, uint seq_len, uint n_splits, uint window }.
    /// Bindings: 0=Q[num_heads*head_dim] (float), 1=K_cache (uint, fp16-packed),
    ///           2=V_cache (uint, fp16-packed), 3=partial_o[num_heads*n_splits*head_dim] (float),
    ///           4=partial_meta[num_heads*n_splits*2] (float).
    /// </summary>
    internal const string AttentionSplitKvPartialBf16 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q          { float q_data[]; };
        layout(binding = 1) readonly buffer KCache     { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache     { uint v_cache[]; };
        layout(binding = 3) buffer PartialO            { float partial_o[]; };
        layout(binding = 4) buffer PartialMeta         { float partial_meta[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint n_splits;
            uint window;        // SWA: attend only [start_seq, seq_len); 0 = full attention
        };

        const uint CHUNK = 256u;
        shared float sk_scores[256];   // per-slice scores (≤ CHUNK)
        shared float sdata[256];       // reduction scratch

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint h = gl_WorkGroupID.x;   // query head
            uint s = gl_WorkGroupID.y;   // KV split
            if (h >= num_heads || s >= n_splits) return;

            uint meta_off = (h * n_splits + s) * 2u;
            // SWA bound — mirrors the fp32 split-KV partial.
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;
            uint t0 = s * CHUNK;
            uint t1 = t0 + CHUNK; if (t1 > seq_len) t1 = seq_len;
            // Empty for this split: out-of-range (t0 >= seq_len) OR entirely below the sliding
            // window (t1 <= start_seq). Mark empty and bail so the combine skips it
            // (scale = exp(−inf − gmax) = 0) and never reads a stale numerator.
            if (t0 >= seq_len || t1 <= start_seq) {
                if (tid == 0u) { partial_meta[meta_off] = -1.0/0.0; partial_meta[meta_off + 1u] = 0.0; }
                return;
            }
            // Clamp the slice's start to the window so positions < start_seq never contribute.
            if (t0 < start_seq) t0 = start_seq;
            uint n = t1 - t0;   // 1 ≤ n ≤ CHUNK

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim  = num_kv_heads * head_dim;
            float scale  = inversesqrt(float(head_dim));
            uint q_off   = h * head_dim;
            uint kv_base = t0 * kv_dim + kv_head * head_dim;   // first row of this (clamped) slice for this kv head

            // ─── Phase 1: scores for the slice → shared (indexed t − t0) ───
            // Read each packed fp16 word once (two K elements at a time). kv_base + t*kv_dim is
            // even (head_dim is even — see the GpuForwardPass guard) so >>1 is the exact word base
            // and consecutive d,d+1 are the two halves of word k_off_half+dh — mirrors AttentionBf16.
            for (uint t = tid; t < n; t += 256u) {
                float dot = 0.0;
                uint k_off_half = (kv_base + t * kv_dim) >> 1;
                for (uint dh = 0u; dh < (head_dim >> 1); dh++) {
                    uint d = dh << 1;
                    vec2 kv = unpackHalf2x16(k_cache[k_off_half + dh]);
                    dot += q_data[q_off + d] * kv.x + q_data[q_off + d + 1u] * kv.y;
                }
                sk_scores[t] = dot * scale;
            }
            barrier();

            // ─── Phase 2: local max over the slice ───
            float local_max = -1.0/0.0;
            for (uint t = tid; t < n; t += 256u) local_max = max(local_max, sk_scores[t]);
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) sdata[tid] = max(sdata[tid], sdata[tid + r]);
                barrier();
            }
            float m_i = sdata[0];
            barrier();

            // exp(score − m_i) in place + local denom.
            float local_sum = 0.0;
            for (uint t = tid; t < n; t += 256u) {
                float e = exp(sk_scores[t] - m_i);
                sk_scores[t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) sdata[tid] += sdata[tid + r];
                barrier();
            }
            float l_i = sdata[0];
            barrier();

            if (tid == 0u) { partial_meta[meta_off] = m_i; partial_meta[meta_off + 1u] = l_i; }

            // ─── Phase 3: UN-normalized weighted-V numerator for this slice ───
            // Each thread owns ONE output dim d. Hoist the per-d word/component selection out of the
            // t-loop and walk the V row word base incrementally (kv_base>>1 is this slice's t=0 word
            // base; head_dim is even) — mirrors AttentionBf16's Phase 3.
            uint o_off = (h * n_splits + s) * head_dim;
            for (uint d = tid; d < head_dim; d += 256u) {
                uint d_half = d >> 1;
                uint component = d & 1u;
                uint v_off_half = (kv_base >> 1) + d_half;
                uint kv_dim_half = kv_dim >> 1;
                float acc = 0.0;
                for (uint t = 0u; t < n; t++) {
                    float vv = unpackHalf2x16(v_cache[v_off_half])[component];
                    acc += sk_scores[t] * vv;
                    v_off_half += kv_dim_half;
                }
                partial_o[o_off + d] = acc;
            }
        }
        """;

    /// <summary>
    /// q8_0 (issue #332) variant of <see cref="AttentionSplitKvPartial"/>: control flow is
    /// IDENTICAL to the fp32 partial; the ONLY difference is that the K/V cache buffers
    /// (bindings 1, 2) hold ggml <c>block_q8_0</c> (34 bytes/block = fp16 scale + 32 int8) and
    /// every element read becomes a byte-gather + dequant <c>value = fp16(d) * int8</c> — the
    /// same <c>loadK</c>/<c>loadV</c> idiom as <see cref="AttentionQ8_0"/>. Element addressing
    /// (<c>kv_base + t*kv_dim + d</c>) is identical to fp32; per absolute element <c>e</c>:
    /// <c>blk=e&gt;&gt;5</c>, <c>lane=e&amp;31</c>, <c>b0=blk*34</c>. kv_dim%32==0 (enforced in
    /// GpuForwardPass), so a KV row's blocks never straddle a row. All scores / softmax / value
    /// accumulation stay fp32; only the stored K/V is narrowed. The companion
    /// <see cref="AttentionSplitKvCombine"/> (reads the fp32 partial buffers) is reused unchanged.
    ///
    /// Push constants: { uint num_heads, uint num_kv_heads, uint head_dim, uint seq_len, uint n_splits, uint window }.
    /// Bindings: 0=Q[num_heads*head_dim] (float), 1=K_cache (uint, block_q8_0),
    ///           2=V_cache (uint, block_q8_0), 3=partial_o[num_heads*n_splits*head_dim] (float),
    ///           4=partial_meta[num_heads*n_splits*2] (float).
    /// </summary>
    internal const string AttentionSplitKvPartialQ8 = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable

        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Q          { float q_data[]; };
        layout(binding = 1) readonly buffer KCache     { uint k_cache[]; };
        layout(binding = 2) readonly buffer VCache     { uint v_cache[]; };
        layout(binding = 3) buffer PartialO            { float partial_o[]; };
        layout(binding = 4) buffer PartialMeta         { float partial_meta[]; };

        layout(push_constant) uniform Params {
            uint num_heads;
            uint num_kv_heads;
            uint head_dim;
            uint seq_len;
            uint n_splits;
            uint window;        // SWA: attend only [start_seq, seq_len); 0 = full attention
        };

        const uint CHUNK = 256u;
        shared float sk_scores[256];   // per-slice scores (≤ CHUNK)
        shared float sdata[256];       // reduction scratch

        // Sign-extend a single int8 byte in one bitfieldExtract (no ternary branch).
        int gInt8K(uint b) { return bitfieldExtract(int(k_cache[b >> 2]), int((b & 3u) * 8u), 8); }
        int gInt8V(uint b) { return bitfieldExtract(int(v_cache[b >> 2]), int((b & 3u) * 8u), 8); }

        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint h = gl_WorkGroupID.x;   // query head
            uint s = gl_WorkGroupID.y;   // KV split
            if (h >= num_heads || s >= n_splits) return;

            uint meta_off = (h * n_splits + s) * 2u;
            // SWA bound — mirrors the fp32 split-KV partial.
            uint start_seq = (window != 0u && window < seq_len) ? (seq_len - window) : 0u;
            uint t0 = s * CHUNK;
            uint t1 = t0 + CHUNK; if (t1 > seq_len) t1 = seq_len;
            // Empty for this split: out-of-range (t0 >= seq_len) OR entirely below the sliding
            // window (t1 <= start_seq). Mark empty and bail so the combine skips it
            // (scale = exp(−inf − gmax) = 0) and never reads a stale numerator.
            if (t0 >= seq_len || t1 <= start_seq) {
                if (tid == 0u) { partial_meta[meta_off] = -1.0/0.0; partial_meta[meta_off + 1u] = 0.0; }
                return;
            }
            // Clamp the slice's start to the window so positions < start_seq never contribute.
            // kv_base stays a multiple of 32 (kv_dim & head_dim are multiples of 32), so the
            // block addressing (kv_base >> 5) is still exact after the clamp.
            if (t0 < start_seq) t0 = start_seq;
            uint n = t1 - t0;   // 1 ≤ n ≤ CHUNK

            uint kv_head = h / (num_heads / num_kv_heads);
            uint kv_dim  = num_kv_heads * head_dim;
            float scale  = inversesqrt(float(head_dim));
            uint q_off   = h * head_dim;
            uint kv_base = t0 * kv_dim + kv_head * head_dim;   // first row of this (clamped) slice for this kv head

            // ─── Phase 1: scores for the slice → shared (indexed t − t0) ───
            // Load each block's fp16 scale ONCE per 32-element block (head_dim & kv_dim are
            // multiples of 32 — enforced in GpuForwardPass), then dequant the 32 int8 lanes with it.
            // Mirrors AttentionQ8_0's read pattern; scale-once instead of per-element loadK.
            for (uint t = tid; t < n; t += 256u) {
                float dot = 0.0;
                uint k_off = kv_base + t * kv_dim;
                uint blk_start = k_off >> 5;
                for (uint blk = 0u; blk < (head_dim >> 5); blk++) {
                    uint b0 = (blk_start + blk) * 34u;
                    // b0 = blk*34 is even, so the two scale bytes [b0, b0+1] live in the same word.
                    uint w = k_cache[b0 >> 2];
                    float dsc = unpackHalf2x16((w >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
                    uint q_blk_off = q_off + blk * 32u;
                    for (uint lane = 0u; lane < 32u; lane++) {
                        dot += q_data[q_blk_off + lane] * (dsc * float(gInt8K(b0 + 2u + lane)));
                    }
                }
                sk_scores[t] = dot * scale;
            }
            barrier();

            // ─── Phase 2: local max over the slice ───
            float local_max = -1.0/0.0;
            for (uint t = tid; t < n; t += 256u) local_max = max(local_max, sk_scores[t]);
            sdata[tid] = local_max;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) sdata[tid] = max(sdata[tid], sdata[tid + r]);
                barrier();
            }
            float m_i = sdata[0];
            barrier();

            // exp(score − m_i) in place + local denom.
            float local_sum = 0.0;
            for (uint t = tid; t < n; t += 256u) {
                float e = exp(sk_scores[t] - m_i);
                sk_scores[t] = e;
                local_sum += e;
            }
            sdata[tid] = local_sum;
            barrier();
            [[unroll]] for (uint r = 128u; r > 0u; r >>= 1) {
                if (tid < r) sdata[tid] += sdata[tid + r];
                barrier();
            }
            float l_i = sdata[0];
            barrier();

            if (tid == 0u) { partial_meta[meta_off] = m_i; partial_meta[meta_off + 1u] = l_i; }

            // ─── Phase 3: UN-normalized weighted-V numerator for this slice ───
            // Each thread owns ONE output dim d. Hoist the block index to a linear recurrence over t
            // (base_blk = this slice's t=0 block for dim d; stride_blk = kv_dim in blocks) so the
            // per-block scale is read once per t — mirrors AttentionQ8_0's Phase 3.
            uint o_off = (h * n_splits + s) * head_dim;
            for (uint d = tid; d < head_dim; d += 256u) {
                uint d_blk = d >> 5;
                uint lane = d & 31u;
                uint base_blk = (kv_base >> 5) + d_blk;
                uint stride_blk = kv_dim >> 5;
                float acc = 0.0;
                for (uint t = 0u; t < n; t++) {
                    uint b0 = (base_blk + t * stride_blk) * 34u;
                    uint w = v_cache[b0 >> 2];
                    float dsc = unpackHalf2x16((w >> ((b0 & 3u) * 8u)) & 0xFFFFu).x;
                    float vv = dsc * float(gInt8V(b0 + 2u + lane));
                    acc += sk_scores[t] * vv;
                }
                partial_o[o_off + d] = acc;
            }
        }
        """;

    internal const string VisionPixelShuffle2x2 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Input  { float input_data[];  };
        layout(binding = 1) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint gridY;
            uint gridX;
            uint inDim;
        };

        void main() {
            uint outY = gridY / 2u;
            uint outX = gridX / 2u;
            uint totalTokens = outY * outX;

            uint tokenIdx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (tokenIdx >= totalTokens) return;

            uint ty = tokenIdx / outX;
            uint tx = tokenIdx % outX;
            uint py0 = ty * 2u;
            uint px0 = tx * 2u;
            uint outDim = inDim * 4u;

            uint p00 = (py0 * gridX + px0) * inDim;
            uint p01 = (py0 * gridX + px0 + 1u) * inDim;
            uint p10 = ((py0 + 1u) * gridX + px0) * inDim;
            uint p11 = ((py0 + 1u) * gridX + px0 + 1u) * inDim;
            uint dstOff = tokenIdx * outDim;

            for (uint c = 0u; c < inDim; c++) {
                output_data[dstOff + c]              = input_data[p00 + c];
                output_data[dstOff + inDim + c]      = input_data[p01 + c];
                output_data[dstOff + inDim * 2u + c] = input_data[p10 + c];
                output_data[dstOff + inDim * 3u + c] = input_data[p11 + c];
            }
        }
        """;

    internal const string VisionMRoPE = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer QBuffer { float q_data[]; };
        layout(binding = 1) buffer KBuffer { float k_data[]; };

        layout(push_constant) uniform Params {
            uint patchesX;
            uint patchesY;
            uint qHeads;
            uint kvHeads;
            uint headDim;
            float theta;
        };

        void main() {
            uint tokenIdx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint totalTokens = patchesX * patchesY;
            if (tokenIdx >= totalTokens) return;

            uint py = tokenIdx / patchesX;
            uint px = tokenIdx % patchesX;
            uint mropeHalf = headDim / 4u;

            for (uint h = 0u; h < qHeads; h++) {
                uint headOff = (tokenIdx * qHeads + h) * headDim;
                for (uint d = 0u; d < mropeHalf; d++) {
                    float freqX = pow(theta, -2.0 * float(d) / float(headDim));
                    float cosX = cos(float(px) * freqX);
                    float sinX = sin(float(px) * freqX);

                    float q0 = q_data[headOff + d];
                    float q1 = q_data[headOff + d + mropeHalf];
                    q_data[headOff + d]             = q0 * cosX - q1 * sinX;
                    q_data[headOff + d + mropeHalf] = q0 * sinX + q1 * cosX;

                    uint ySecOff = headOff + 2u * mropeHalf;
                    float freqY = pow(theta, -2.0 * float(d) / float(headDim));
                    float cosY = cos(float(py) * freqY);
                    float sinY = sin(float(py) * freqY);

                    float qY0 = q_data[ySecOff + d];
                    float qY1 = q_data[ySecOff + d + mropeHalf];
                    q_data[ySecOff + d]             = qY0 * cosY - qY1 * sinY;
                    q_data[ySecOff + d + mropeHalf] = qY0 * sinY + qY1 * cosY;
                }
            }

            for (uint h = 0u; h < kvHeads; h++) {
                uint headOff = (tokenIdx * kvHeads + h) * headDim;
                for (uint d = 0u; d < mropeHalf; d++) {
                    float freqX = pow(theta, -2.0 * float(d) / float(headDim));
                    float cosX = cos(float(px) * freqX);
                    float sinX = sin(float(px) * freqX);

                    float k0 = k_data[headOff + d];
                    float k1 = k_data[headOff + d + mropeHalf];
                    k_data[headOff + d]             = k0 * cosX - k1 * sinX;
                    k_data[headOff + d + mropeHalf] = k0 * sinX + k1 * cosX;

                    uint ySecOff = headOff + 2u * mropeHalf;
                    float freqY = pow(theta, -2.0 * float(d) / float(headDim));
                    float cosY = cos(float(py) * freqY);
                    float sinY = sin(float(py) * freqY);

                    float kY0 = k_data[ySecOff + d];
                    float kY1 = k_data[ySecOff + d + mropeHalf];
                    k_data[ySecOff + d]             = kY0 * cosY - kY1 * sinY;
                    k_data[ySecOff + d + mropeHalf] = kY0 * sinY + kY1 * cosY;
                }
            }
        }
        """;

    internal const string VisionContinuous2DRoPE = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer QBuffer { float q_data[]; };
        layout(binding = 1) buffer KBuffer { float k_data[]; };

        layout(push_constant) uniform Params {
            uint patchesX;
            uint patchesY;
            uint heads;
            uint headDim;
            float theta;
        };

        void main() {
            uint tokenIdx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint totalTokens = patchesX * patchesY;
            if (tokenIdx >= totalTokens) return;

            uint py = tokenIdx / patchesX;
            uint px = tokenIdx % patchesX;
            uint halfDim = headDim / 2u;
            uint quarterDim = halfDim / 2u;

            for (uint h = 0u; h < heads; h++) {
                uint headOff = (tokenIdx * heads + h) * headDim;

                for (uint d = 0u; d < quarterDim; d++) {
                    float freq = pow(theta, -(2.0 * float(d)) / float(halfDim));
                    float cosX = cos(float(px) * freq);
                    float sinX = sin(float(px) * freq);

                    uint i0 = headOff + d * 2u;
                    uint i1 = headOff + d * 2u + 1u;

                    float q0 = q_data[i0], q1 = q_data[i1];
                    q_data[i0] = q0 * cosX - q1 * sinX;
                    q_data[i1] = q0 * sinX + q1 * cosX;

                    float k0 = k_data[i0], k1 = k_data[i1];
                    k_data[i0] = k0 * cosX - k1 * sinX;
                    k_data[i1] = k0 * sinX + k1 * cosX;
                }

                for (uint d = 0u; d < quarterDim; d++) {
                    float freq = pow(theta, -(2.0 * float(d)) / float(halfDim));
                    float cosY = cos(float(py) * freq);
                    float sinY = sin(float(py) * freq);

                    uint i0 = headOff + halfDim + d * 2u;
                    uint i1 = headOff + halfDim + d * 2u + 1u;

                    float q0 = q_data[i0], q1 = q_data[i1];
                    q_data[i0] = q0 * cosY - q1 * sinY;
                    q_data[i1] = q0 * sinY + q1 * cosY;

                    float k0 = k_data[i0], k1 = k_data[i1];
                    k_data[i0] = k0 * cosY - k1 * sinY;
                    k_data[i1] = k0 * sinY + k1 * cosY;
                }
            }
        }
        """;

    internal const string VisionLayerNorm = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Input  { float input_data[];  };
        layout(binding = 1) readonly  buffer Weight { float weight_data[]; };
        layout(binding = 2) readonly  buffer Bias   { float bias_data[];   };
        layout(binding = 3) writeonly buffer Output { float output_data[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint embd;
            float eps;
            uint hasBias;
        };

        void main() {
            uint t = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (t >= nTokens) return;

            uint off = t * embd;
            float sum = 0.0;
            for (uint i = 0u; i < embd; i++) sum += input_data[off + i];
            float mean = sum / float(embd);

            float sumSq = 0.0;
            for (uint i = 0u; i < embd; i++) {
                float diff = input_data[off + i] - mean;
                sumSq += diff * diff;
            }
            float invStd = inversesqrt(sumSq / float(embd) + eps);

            for (uint i = 0u; i < embd; i++) {
                float normalized = (input_data[off + i] - mean) * invStd;
                float w = weight_data[i];
                float b = (hasBias != 0u) ? bias_data[i] : 0.0;
                output_data[off + i] = normalized * w + b;
            }
        }
        """;

    /// <summary>Plain (non-gated) in-place SiLU: x = x * sigmoid(x). Added 2026-09-20 (docs/094
    /// Phase 1 perf pass) for SD3.5's t_embedder/y_embedder GPU-resident path -- distinct from
    /// <see cref="Shaders.SiluGateMul"/>, which is the SwiGLU-style gated variant used elsewhere
    /// and expects a `[nTokens, 2*mlpHidden]` gate+value input, not a plain elementwise buffer.</summary>
    internal const string VisionSilu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint n;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= n) return;
            float v = data[idx];
            data[idx] = v / (1.0 + exp(-v));
        }
        """;

    internal const string VisionGelu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint n;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= n) return;
            float v = data[idx];
            // Clamp before tanh: for |inner| > ~44 some Vulkan/driver tanh implementations
            // (exp(2x)-based) overflow exp(2x) to Inf and return Inf/Inf = NaN instead of
            // saturating to +-1 (found 2026-09-13 via FLUX MLP activations reaching |v|~17,
            // well past this vision-tuned shader's previously-exercised input range). tanh
            // is already numerically saturated to +-1 by |inner|=20, so this clamp is a
            // mathematical no-op everywhere except the driver's broken tail.
            float inner = clamp(0.79788456 * (v + 0.044715 * v * v * v), -20.0, 20.0);
            data[idx] = 0.5 * v * (1.0 + tanh(inner));
        }
        """;

    internal const string VisionQuickGelu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint n;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= n) return;
            float v = data[idx];
            data[idx] = v * (1.0 / (1.0 + exp(-1.702 * v)));
        }
        """;

    internal const string VisionSquaredRelu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { float data[]; };

        layout(push_constant) uniform Params {
            uint n;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= n) return;
            float v = data[idx];
            float r = max(0.0, v);
            data[idx] = r * r;
        }
        """;

    internal const string AdaLNModulate = """
        #version 450
        #extension GL_EXT_control_flow_attributes : enable
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer InputBuf { float inData[]; };
        layout(binding = 1) readonly buffer ShiftBuf { float shiftData[]; };
        layout(binding = 2) readonly buffer ScaleBuf { float scaleData[]; };
        layout(binding = 3) writeonly buffer OutputBuf { float outData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint dim;
            uint isRmsNorm;
            float eps;
            uint shiftOffset;
            uint scaleOffset;
            uint startToken;
        };

        shared vec2 sums[256];

        vec2 reduceSums(uint tid, vec2 mine) {
            sums[tid] = mine;
            barrier();
            [[unroll]] for (uint s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) sums[tid] += sums[tid + s];
                barrier();
            }
            return sums[0];
        }

        // One workgroup per row (y counts blocks of 32768 rows).
        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x;
            if (t >= nTokens) return;
            uint off = (startToken + t) * dim;
            float n = float(dim), mean = 0.0, correction = 0.0, variance;
            if (isRmsNorm != 0u) {
                float sq = 0.0;
                for (uint i = tid; i < dim; i += 256u) { float v = inData[off + i]; sq += v * v; }
                variance = reduceSums(tid, vec2(sq, 0.0)).x / n;
            } else {
                // Never E[x^2] - mean^2: residual streams reach 1e9 with a tiny relative variance, and that difference cancels
                // (docs/094 Phase 2 follow-up, QwenImageAdaLnPrecisionTests). Sum the deviations from a first mean, and use their own
                // mean to correct both the rounding error of that first mean and the variance.
                float sum = 0.0;
                for (uint i = tid; i < dim; i += 256u) sum += inData[off + i];
                mean = reduceSums(tid, vec2(sum, 0.0)).x / n;
                barrier();
                vec2 dev = vec2(0.0);
                for (uint i = tid; i < dim; i += 256u) { float d = inData[off + i] - mean; dev += vec2(d, d * d); }
                dev = reduceSums(tid, dev) / n;
                variance = max(dev.y - dev.x * dev.x, 0.0);
                correction = dev.x;
            }
            float invStd = inversesqrt(variance + eps);
            for (uint i = tid; i < dim; i += 256u) {
                float norm = ((inData[off + i] - mean) - correction) * invStd;
                outData[off + i] = norm * (1.0 + scaleData[scaleOffset + i]) + shiftData[shiftOffset + i];
            }
        }
        """;

    internal const string ScaleGateAdd = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer XBuf { float xData[]; };
        layout(binding = 1) readonly buffer ProjBuf { float projData[]; };
        layout(binding = 2) readonly buffer GateBuf { float gateData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint dim;
            uint gateOffset;
            uint startToken;
        };

        // One element per invocation: x = element, y (and z above 32768 rows) = row.
        void main() {
            uint i = gl_GlobalInvocationID.x;
            uint t = gl_WorkGroupID.z * 32768u + gl_WorkGroupID.y;
            if (i >= dim || t >= nTokens) return;
            uint at = (startToken + t) * dim + i;
            xData[at] += projData[at] * gateData[gateOffset + i];
        }
        """;

    private const string GateMulHead = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer InputBuf { float inData[]; };
        layout(binding = 1) writeonly buffer OutputBuf { float outData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint mlpHidden;
        };

        // One element per invocation: x = element, y (and z above 32768 rows) = row.
        void main() {
            uint i = gl_GlobalInvocationID.x;
            uint t = gl_WorkGroupID.z * 32768u + gl_WorkGroupID.y;
            if (i >= mlpHidden || t >= nTokens) return;
            uint inOff = t * mlpHidden * 2u + i;
        """;

    /// <summary>FLUX.2's SiLU-gated FFN activation (docs/091): input is a `[nTokens, 2*mlpHidden]`
    /// up-projection output; the FIRST half is the gate (SiLU'd), the SECOND half is the value --
    /// confirmed against `Flux2DiT.cs`'s own CPU `GatedFfn` reference (`u1=SiLU'd gate,
    /// u2=value, gated[c]=Silu(u1[c])*u2[c]`) and `examples/flux2/src/flux2/model.py`'s real
    /// `SiLUActivation`. Output is `[nTokens, mlpHidden]`.</summary>
    internal const string SiluGateMul = GateMulHead + """

            float gate = inData[inOff];
            outData[t * mlpHidden + i] = gate / (1.0 + exp(-gate)) * inData[inOff + mlpHidden];
        }
        """;

    /// <summary>MOSS-Image's SiTU: 25 tanh(v / 25) * 4 tanh(g / 4) * sigmoid(g), the value v in the first half, the gate g in the second. Far out, where GLSL's tanh may overflow, it is clamped.</summary>
    internal const string SituGateMul = GateMulHead + """

            float value = clamp(inData[inOff] / 25.0, -20.0, 20.0), gate = inData[inOff + mlpHidden];
            outData[t * mlpHidden + i] = 100.0 * tanh(value) * tanh(clamp(gate / 4.0, -20.0, 20.0)) / (1.0 + exp(-gate));
        }
        """;

    /// <summary>Rows picked out of a matrix by number (mode 0), put back (1) or added back (2), the last two times a factor: VulkanBackend.GatherRows and ScatterRows.</summary>
    internal const string MoveRows = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer InBuf { float inData[]; };
        layout(binding = 1) readonly buffer RowBuf { float rows[]; };
        layout(binding = 2) buffer OutBuf { float outData[]; };
        layout(push_constant) uniform Params { uint count; uint dim; uint start; uint mode; float factor; };

        // One element per invocation: x = element, y (and z above 32768 rows) = row.
        void main() {
            uint i = gl_GlobalInvocationID.x, r = gl_WorkGroupID.z * 32768u + gl_WorkGroupID.y;
            if (i >= dim || r >= count) return;
            uint there = uint(rows[r]) * dim + i, here = (start + r) * dim + i;
            if (mode == 0u) outData[here] = inData[there];
            else if (mode == 1u) outData[there] = inData[here] * factor;
            else outData[there] += inData[here] * factor;
        }
        """;

    internal const string HeadNormRope = """
        #version 450
        layout(local_size_x = 64) in;
        layout(binding = 0) buffer XBuf { float x[]; };
        layout(binding = 1) readonly buffer ScaleBuf { float scale[]; };
        layout(binding = 2) readonly buffer CosBuf { float cosData[]; };
        layout(binding = 3) readonly buffer SinBuf { float sinData[]; };
        layout(push_constant) uniform Params { uint tokens; uint heads; uint dim; float eps; };
        shared float sums[64];
        void main() {
            uint group = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
            if (group >= tokens * heads) return;
            uint tid = gl_LocalInvocationID.x, off = group * dim;
            float sum = 0.0;
            for (uint i = tid; i < dim; i += 64u) { float v = x[off+i]; sum += v*v; }
            sums[tid] = sum;
            barrier();
            for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                if (tid < stride) sums[tid] += sums[tid+stride];
                barrier();
            }
            float inv = inversesqrt(sums[0] / float(dim) + eps);
            for (uint pair = tid; pair < dim/2u; pair += 64u) {
                uint i = 2u*pair, freq = (group / heads)*(dim/2u)+pair;
                float a = (x[off+i]*inv)*scale[i], b = (x[off+i+1u]*inv)*scale[i+1u];
                float c = cosData[freq], s = sinData[freq];
                x[off+i] = a*c-b*s;
                x[off+i+1u] = a*s+b*c;
            }
        }
        """;

    internal const string QKNorm = """
        #version 450
        layout(local_size_x = 64) in;

        layout(binding = 0) buffer QBuf { float qData[]; };
        layout(binding = 1) buffer KBuf { float kData[]; };
        layout(binding = 2) readonly buffer QScaleBuf { float qScaleData[]; };
        layout(binding = 3) readonly buffer KScaleBuf { float kScaleData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint numHeads;
            uint headDim;
            float eps;
            uint startToken;
        };

        shared vec2 sums[64];

        // One workgroup per token and head; its threads take neighbouring values, so a read is one stretch of memory instead of 64 places headDim apart.
        void main() {
            uint idx = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
            if (idx >= nTokens * numHeads) return;
            uint tid = gl_LocalInvocationID.x, off = (startToken * numHeads + idx) * headDim;

            vec2 sum = vec2(0.0);
            for (uint i = tid; i < headDim; i += 64u) {
                vec2 v = vec2(qData[off + i], kData[off + i]);
                sum += v * v;
            }
            sums[tid] = sum;
            barrier();
            for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                if (tid < stride) sums[tid] += sums[tid + stride];
                barrier();
            }
            vec2 inv = inversesqrt(sums[0] / float(headDim) + eps);

            for (uint i = tid; i < headDim; i += 64u) {
                qData[off + i] = (qData[off + i] * inv.x) * qScaleData[i];
                kData[off + i] = (kData[off + i] * inv.y) * kScaleData[i];
            }
        }
        """;

    internal const string RoPE3D = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer QBuf { float qData[]; };
        layout(binding = 1) buffer KBuf { float kData[]; };

        layout(push_constant) uniform Params {
            uint numTokens;
            uint numHeads;
            uint headDim;
            uint tDim;
            uint hDim;
            uint wDim;
            float theta;
        };

        void main() {
            uint tokenIdx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (tokenIdx >= numTokens) return;

            uint hw = hDim * wDim;
            uint pt = tokenIdx / (hw > 0u ? hw : 1u);
            uint rem = tokenIdx % (hw > 0u ? hw : 1u);
            uint py = rem / (wDim > 0u ? wDim : 1u);
            uint px = rem % (wDim > 0u ? wDim : 1u);

            uint bandSize = headDim / 6u;

            for (uint h = 0u; h < numHeads; h++) {
                uint headOff = (tokenIdx * numHeads + h) * headDim;

                // Temporal
                for (uint d = 0u; d < bandSize; d++) {
                    float freqT = pow(theta, -2.0 * float(d) / float(bandSize * 2u));
                    float cosT = cos(float(pt) * freqT);
                    float sinT = sin(float(pt) * freqT);

                    uint i0 = headOff + d;
                    uint i1 = headOff + d + bandSize;
                    float q0 = qData[i0], q1 = qData[i1];
                    qData[i0] = q0 * cosT - q1 * sinT;
                    qData[i1] = q0 * sinT + q1 * cosT;

                    float k0 = kData[i0], k1 = kData[i1];
                    kData[i0] = k0 * cosT - k1 * sinT;
                    kData[i1] = k0 * sinT + k1 * cosT;
                }

                // Height/Y
                for (uint d = 0u; d < bandSize; d++) {
                    float freqY = pow(theta, -2.0 * float(d) / float(bandSize * 2u));
                    float cosY = cos(float(py) * freqY);
                    float sinY = sin(float(py) * freqY);

                    uint i0 = headOff + 2u * bandSize + d;
                    uint i1 = headOff + 3u * bandSize + d;
                    float q0 = qData[i0], q1 = qData[i1];
                    qData[i0] = q0 * cosY - q1 * sinY;
                    qData[i1] = q0 * sinY + q1 * cosY;

                    float k0 = kData[i0], k1 = kData[i1];
                    kData[i0] = k0 * cosY - k1 * sinY;
                    kData[i1] = k0 * sinY + k1 * cosY;
                }

                // Width/X
                for (uint d = 0u; d < bandSize; d++) {
                    float freqX = pow(theta, -2.0 * float(d) / float(bandSize * 2u));
                    float cosX = cos(float(px) * freqX);
                    float sinX = sin(float(px) * freqX);

                    uint i0 = headOff + 4u * bandSize + d;
                    uint i1 = headOff + 5u * bandSize + d;
                    float q0 = qData[i0], q1 = qData[i1];
                    qData[i0] = q0 * cosX - q1 * sinX;
                    qData[i1] = q0 * sinX + q1 * cosX;

                    float k0 = kData[i0], k1 = kData[i1];
                    kData[i0] = k0 * cosX - k1 * sinX;
                    kData[i1] = k0 * sinX + k1 * cosX;
                }
            }
        }
        """;

    /// <summary>
    /// FLUX 2D Rotary Position Embedding (GPT-NeoX interleaved pair rotation).
    /// Rotates Q and K adjacent pairs (x[2i], x[2i+1]) in-place using precomputed cos/sin tables.
    /// </summary>
    internal const string Flux2DRoPE = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer QBuf { float qData[]; };
        layout(binding = 1) buffer KBuf { float kData[]; };
        layout(binding = 2) readonly buffer CosBuf { float cosData[]; };
        layout(binding = 3) readonly buffer SinBuf { float sinData[]; };

        layout(push_constant) uniform Params {
            uint startToken;
            uint tokenCount;
            uint numHeads;
            uint headDim;
        };

        // One pair per thread, so neighbouring threads read neighbouring values.
        void main() {
            uint nPairs = headDim / 2u;
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= tokenCount * numHeads * nPairs) return;

            uint head = idx / nPairs, i = idx % nPairs;
            uint j = (startToken * numHeads + head) * headDim + i * 2u;
            uint freq = head / numHeads * nPairs + i;
            float c = cosData[freq], s = sinData[freq];
            float q0 = qData[j], q1 = qData[j + 1u];
            float k0 = kData[j], k1 = kData[j + 1u];
            qData[j]      = q0 * c - q1 * s;
            qData[j + 1u] = q0 * s + q1 * c;
            kData[j]      = k0 * c - k1 * s;
            kData[j + 1u] = k0 * s + k1 * c;
        }
        """;

    /// <summary>
    /// Fused QKV unpack + per-head QK-RMSNorm + RoPE for FLUX.2.
    /// Unpacks Q, K, V from fused Qkv [nTokens, 3*dim], applies per-head RMSNorm with learned scales,
    /// rotates Q and K with 2D/4D RoPE tables, and writes Q, K, V to [nSeq, dim] at dstTokenOffset.
    /// </summary>
    internal const string Flux2QkvNormRope = """
        #version 450
        layout(local_size_x = 64) in;

        layout(binding = 0) readonly buffer QkvBuf    { float qkvData[]; };
        layout(binding = 1) writeonly buffer QBuf     { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf     { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf     { float vData[]; };
        layout(binding = 4) readonly buffer CosBuf    { float cosData[]; };
        layout(binding = 5) readonly buffer SinBuf    { float sinData[]; };
        layout(binding = 6) readonly buffer QScaleBuf { float qScaleData[]; };
        layout(binding = 7) readonly buffer KScaleBuf { float kScaleData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint numHeads;
            uint headDim;
            uint dim;
            uint dstTokenOffset;
            float eps;
        };

        shared float s_sq_q[64];
        shared float s_sq_k[64];

        void main() {
            uint workgroupId = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
            if (workgroupId >= nTokens * numHeads) return;

            uint t = workgroupId / numHeads;
            uint h = workgroupId % numHeads;
            uint tid = gl_LocalInvocationID.x; // 0..63

            uint d0 = tid * 2u;
            uint d1 = d0 + 1u;
            uint hOff = h * headDim;

            // Source offsets in qkv [nTokens, 3 * dim]
            uint srcRow = t * (dim * 3u);
            uint srcOffQ = srcRow + hOff;
            uint srcOffK = srcRow + dim + hOff;
            uint srcOffV = srcRow + dim * 2u + hOff;

            // Dest offsets in [nSeq, dim]
            uint dstRow = (dstTokenOffset + t) * dim;
            uint dstOff = dstRow + hOff;

            // 1. Copy V directly to output
            vData[dstOff + d0] = qkvData[srcOffV + d0];
            vData[dstOff + d1] = qkvData[srcOffV + d1];

            // 2. Load Q and K, accumulate local squared sum
            float q0 = qkvData[srcOffQ + d0];
            float q1 = qkvData[srcOffQ + d1];
            float k0 = qkvData[srcOffK + d0];
            float k1 = qkvData[srcOffK + d1];

            s_sq_q[tid] = q0 * q0 + q1 * q1;
            s_sq_k[tid] = k0 * k0 + k1 * k1;
            barrier();

            // 3. Parallel reduction in LDS over 64 threads (headDim = 128)
            for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_sq_q[tid] += s_sq_q[tid + stride];
                    s_sq_k[tid] += s_sq_k[tid + stride];
                }
                barrier();
            }

            // 4. RMS normalizer
            float invStdQ = inversesqrt(s_sq_q[0] / float(headDim) + eps);
            float invStdK = inversesqrt(s_sq_k[0] / float(headDim) + eps);

            float gq0 = qScaleData[d0];
            float gq1 = qScaleData[d1];
            float gk0 = kScaleData[d0];
            float gk1 = kScaleData[d1];

            float q0n = q0 * invStdQ * gq0;
            float q1n = q1 * invStdQ * gq1;
            float k0n = k0 * invStdK * gk0;
            float k1n = k1 * invStdK * gk1;

            // 5. RoPE rotation using compact [nSeq, headDim/2] freq tables
            uint nPairs = headDim / 2u;
            uint freqOff = (dstTokenOffset + t) * nPairs + tid;
            float c = cosData[freqOff];
            float s = sinData[freqOff];

            qData[dstOff + d0] = q0n * c - q1n * s;
            qData[dstOff + d1] = q0n * s + q1n * c;
            kData[dstOff + d0] = k0n * c - k1n * s;
            kData[dstOff + d1] = k0n * s + k1n * c;
        }
        """;

    /// <summary>
    /// Fused QKV unpack + per-head QK-RMSNorm + RoPE for FLUX.2 SingleStreamBlock.
    /// Unpacks Q, K, V from fused Lin1 [nTokens, rowStride] where rowStride = 3*dim + 2*mlpHidden.
    /// Applies per-head RMSNorm with learned scales to Q and K,
    /// rotates Q and K with 4D compact RoPE tables, and writes Q, K, V to [nSeq, dim].
    /// </summary>
    internal const string Flux2SingleUnpackNormRope = """
        #version 450
        layout(local_size_x = 64) in;

        layout(binding = 0) readonly buffer Lin1Buf   { float lin1Data[]; };
        layout(binding = 1) writeonly buffer QBuf     { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf     { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf     { float vData[]; };
        layout(binding = 4) readonly buffer CosBuf    { float cosData[]; };
        layout(binding = 5) readonly buffer SinBuf    { float sinData[]; };
        layout(binding = 6) readonly buffer QScaleBuf { float qScaleData[]; };
        layout(binding = 7) readonly buffer KScaleBuf { float kScaleData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint numHeads;
            uint headDim;
            uint dim;
            uint rowStride;
            float eps;
        };

        shared float s_sq_q[64];
        shared float s_sq_k[64];

        void main() {
            uint workgroupId = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
            if (workgroupId >= nTokens * numHeads) return;

            uint t = workgroupId / numHeads;
            uint h = workgroupId % numHeads;
            uint tid = gl_LocalInvocationID.x; // 0..63

            uint d0 = tid * 2u;
            uint d1 = d0 + 1u;
            uint hOff = h * headDim;

            // Source offsets in lin1 [nTokens, rowStride]
            uint srcRow = t * rowStride;
            uint srcOffQ = srcRow + hOff;
            uint srcOffK = srcRow + dim + hOff;
            uint srcOffV = srcRow + dim * 2u + hOff;

            // Dest offsets in [nSeq, dim]
            uint dstRow = t * dim;
            uint dstOff = dstRow + hOff;

            // 1. Copy V directly to output
            vData[dstOff + d0] = lin1Data[srcOffV + d0];
            vData[dstOff + d1] = lin1Data[srcOffV + d1];

            // 2. Load Q and K, accumulate local squared sum
            float q0 = lin1Data[srcOffQ + d0];
            float q1 = lin1Data[srcOffQ + d1];
            float k0 = lin1Data[srcOffK + d0];
            float k1 = lin1Data[srcOffK + d1];

            s_sq_q[tid] = q0 * q0 + q1 * q1;
            s_sq_k[tid] = k0 * k0 + k1 * k1;
            barrier();

            // 3. Parallel reduction in LDS over 64 threads (headDim = 128)
            for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_sq_q[tid] += s_sq_q[tid + stride];
                    s_sq_k[tid] += s_sq_k[tid + stride];
                }
                barrier();
            }

            // 4. RMS normalizer
            float invStdQ = inversesqrt(s_sq_q[0] / float(headDim) + eps);
            float invStdK = inversesqrt(s_sq_k[0] / float(headDim) + eps);

            float gq0 = qScaleData[d0];
            float gq1 = qScaleData[d1];
            float gk0 = kScaleData[d0];
            float gk1 = kScaleData[d1];

            float q0n = q0 * invStdQ * gq0;
            float q1n = q1 * invStdQ * gq1;
            float k0n = k0 * invStdK * gk0;
            float k1n = k1 * invStdK * gk1;

            // 5. RoPE rotation using compact [nSeq, headDim/2] freq tables
            uint nPairs = headDim / 2u;
            uint freqOff = t * nPairs + tid;
            float c = cosData[freqOff];
            float s = sinData[freqOff];

            qData[dstOff + d0] = q0n * c - q1n * s;
            qData[dstOff + d1] = q0n * s + q1n * c;
            kData[dstOff + d0] = k0n * c - k1n * s;
            kData[dstOff + d1] = k0n * s + k1n * c;
        }
        """;

    /// <summary>
    /// What stands between FLUX.1's (and Chroma's) product and its attention, in one pass: bias, split into Q, K and V, RMS norm per head of Q and K, and rotation.
    /// The product's rows [nTokens, rowStride] begin with Q, K and V: rowStride is 3 * dim in a double block and 7 * dim in a single one, whose MLP follows.
    /// Row t goes to row dstTokenOffset + t.
    /// </summary>
    internal const string FluxQkvBiasNormRope = """
        #version 450
        layout(local_size_x = 64) in;

        layout(binding = 0) readonly buffer Lin1Buf   { float lin1Data[]; };
        layout(binding = 1) writeonly buffer QBuf     { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf     { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf     { float vData[]; };
        layout(binding = 4) readonly buffer CosBuf    { float cosData[]; };
        layout(binding = 5) readonly buffer SinBuf    { float sinData[]; };
        layout(binding = 6) readonly buffer QScaleBuf { float qScaleData[]; };
        layout(binding = 7) readonly buffer KScaleBuf { float kScaleData[]; };
        layout(binding = 8) readonly buffer BiasBuf   { float biasData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint numHeads;
            uint headDim;
            uint dim;
            uint rowStride;
            uint dstTokenOffset;
            float eps;
        };

        shared float s_sq_q[64];
        shared float s_sq_k[64];

        void main() {
            uint workgroupId = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
            if (workgroupId >= nTokens * numHeads) return;

            uint t = workgroupId / numHeads;
            uint h = workgroupId % numHeads;
            uint tid = gl_LocalInvocationID.x; // 0..63

            uint d0 = tid * 2u;
            uint d1 = d0 + 1u;
            uint hOff = h * headDim;

            // Source offsets in lin1 [nTokens, rowStride]
            uint srcRow = t * rowStride;
            uint srcOffQ = srcRow + hOff;
            uint srcOffK = srcRow + dim + hOff;
            uint srcOffV = srcRow + dim * 2u + hOff;

            // Dest offsets in [nSeq, dim]
            uint dstRow = (dstTokenOffset + t) * dim;
            uint dstOff = dstRow + hOff;

            // 1. V only gets its bias
            vData[dstOff + d0] = lin1Data[srcOffV + d0] + biasData[dim * 2u + hOff + d0];
            vData[dstOff + d1] = lin1Data[srcOffV + d1] + biasData[dim * 2u + hOff + d1];

            // 2. Load Q and K, accumulate local squared sum
            float q0 = lin1Data[srcOffQ + d0] + biasData[hOff + d0];
            float q1 = lin1Data[srcOffQ + d1] + biasData[hOff + d1];
            float k0 = lin1Data[srcOffK + d0] + biasData[dim + hOff + d0];
            float k1 = lin1Data[srcOffK + d1] + biasData[dim + hOff + d1];

            s_sq_q[tid] = q0 * q0 + q1 * q1;
            s_sq_k[tid] = k0 * k0 + k1 * k1;
            barrier();

            // 3. Parallel reduction in LDS over 64 threads (headDim = 128)
            for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_sq_q[tid] += s_sq_q[tid + stride];
                    s_sq_k[tid] += s_sq_k[tid + stride];
                }
                barrier();
            }

            // 4. RMS normalizer
            float invStdQ = inversesqrt(s_sq_q[0] / float(headDim) + eps);
            float invStdK = inversesqrt(s_sq_k[0] / float(headDim) + eps);

            float gq0 = qScaleData[d0];
            float gq1 = qScaleData[d1];
            float gk0 = kScaleData[d0];
            float gk1 = kScaleData[d1];

            float q0n = q0 * invStdQ * gq0;
            float q1n = q1 * invStdQ * gq1;
            float k0n = k0 * invStdK * gk0;
            float k1n = k1 * invStdK * gk1;

            // 5. RoPE rotation using compact [nSeq, headDim/2] freq tables
            uint nPairs = headDim / 2u;
            uint freqOff = (dstTokenOffset + t) * nPairs + tid;
            float c = cosData[freqOff];
            float s = sinData[freqOff];

            qData[dstOff + d0] = q0n * c - q1n * s;
            qData[dstOff + d1] = q0n * s + q1n * c;
            kData[dstOff + d0] = k0n * c - k1n * s;
            kData[dstOff + d1] = k0n * s + k1n * c;
        }
        """;

    /// <summary>
    /// The input of a FLUX.1 single block's second product [nSeq, dim + mlpHidden]: the attention's output, then the MLP's half of the first product
    /// [nSeq, 3 * dim + mlpHidden] with its bias and GELU (the clamp is <see cref="VisionGelu"/>'s).
    /// </summary>
    internal const string FluxSingleConcatBiasGelu = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer AttnBuf { vec4 attnVec[]; };
        layout(binding = 1) readonly buffer Lin1Buf { vec4 lin1Vec[]; };
        layout(binding = 2) readonly buffer BiasBuf { vec4 biasVec[]; };
        layout(binding = 3) writeonly buffer OutBuf { vec4 outVec[]; };

        layout(push_constant) uniform Params {
            uint nSeq;
            uint dim;
            uint mlpHidden;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint attn = dim >> 2, row = (dim + mlpHidden) >> 2;
            if (idx >= nSeq * row) return;

            uint t = idx / row, c = idx % row;
            if (c < attn) {
                outVec[idx] = attnVec[t * attn + c];
            } else {
                uint m = 2u * attn + c;   // after Q, K and V: 3 * attn + (c - attn)
                vec4 v = lin1Vec[t * (2u * attn + row) + m] + biasVec[m];
                vec4 inner = clamp(0.79788456 * (v + 0.044715 * v * v * v), vec4(-20.0), vec4(20.0));
                outVec[idx] = 0.5 * v * (1.0 + tanh(inner));
            }
        }
        """;

    /// <summary>A bias, then GELU, in place: x [n / dim, dim].</summary>
    internal const string BiasGeluInPlace = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer Data { vec4 data[]; };
        layout(binding = 1) readonly buffer BiasBuf { vec4 biasVec[]; };

        layout(push_constant) uniform Params {
            uint rows;
            uint dim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint row = dim >> 2;
            if (idx >= rows * row) return;
            vec4 v = data[idx] + biasVec[idx % row];
            vec4 inner = clamp(0.79788456 * (v + 0.044715 * v * v * v), vec4(-20.0), vec4(20.0));
            data[idx] = 0.5 * v * (1.0 + tanh(inner));
        }
        """;

    /// <summary>
    /// Fused attention-output concat + SiLU-gated MLP for FLUX.2 SingleStreamBlock.
    /// Takes AttnOut [nSeq, dim] and Lin1Out [nSeq, 3*dim + 2*mlpHidden].
    /// Reads AttnOut for the first `dim` elements of each token.
    /// Reads the MLP slice [3*dim .. 3*dim + 2*mlpHidden] from Lin1Out, computes silu(gate) * val
    /// on the fly, and packs the resulting `mlpHidden` floats immediately after AttnOut.
    /// Writes out contiguous Lin2In [nSeq, dim + mlpHidden].
    /// </summary>
    internal const string Flux2SingleConcatAttnMlp = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer AttnBuf { float attnData[]; };
        layout(binding = 1) readonly buffer Lin1Buf { float lin1Data[]; };
        layout(binding = 2) writeonly buffer OutBuf { float outData[]; };

        layout(binding = 0) readonly buffer AttnBufVec { vec4 attnVec[]; };
        layout(binding = 1) readonly buffer Lin1BufVec { vec4 lin1Vec[]; };
        layout(binding = 2) writeonly buffer OutBufVec { vec4 outVec[]; };

        layout(push_constant) uniform Params {
            uint nSeq;
            uint dim;
            uint mlpHidden;
            uint rowStride;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint outRowWidth = dim + mlpHidden;
            uint totalVec4 = (nSeq * outRowWidth) >> 2;
            if (idx >= totalVec4) return;

            uint rowVec4 = outRowWidth >> 2;
            uint t = idx / rowVec4;
            uint cVec4 = idx % rowVec4;
            uint c = cVec4 << 2;

            if (c < dim) {
                // Copy attention output
                uint attnIdx = (t * dim + c) >> 2;
                outVec[idx] = attnVec[attnIdx];
            } else {
                // Compute gated MLP activation
                uint m = c - dim;
                uint gateOffset = (t * rowStride + 3u * dim + m) >> 2;
                uint valOffset = (t * rowStride + 3u * dim + mlpHidden + m) >> 2;
                vec4 gate = lin1Vec[gateOffset];
                vec4 val = lin1Vec[valOffset];
                vec4 siluGate = gate / (vec4(1.0) + exp(-gate));
                outVec[idx] = siluGate * val;
            }
        }
        """;

    /// <summary>
    /// Unpack fused QKV [nTokens, 3*dim] into separate Q, K, V buffers [nSeq, dim] at dstTokenOffset.
    /// </summary>
    internal const string FluxUnpackQkv = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer QkvBuf { float qkvData[]; };
        layout(binding = 1) writeonly buffer QBuf   { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf   { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf   { float vData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint dim;
            uint dstTokenOffset;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = nTokens * dim;
            if (idx >= total) return;

            uint t = idx / dim;
            uint d = idx % dim;

            uint srcOff = t * (dim * 3u) + d;
            uint dstOff = (dstTokenOffset + t) * dim + d;

            qData[dstOff] = qkvData[srcOff];
            kData[dstOff] = qkvData[srcOff + dim];
            vData[dstOff] = qkvData[srcOff + dim * 2u];
        }
        """;

    /// <summary>
    /// Unpack fused 5-way differential QKV [nTokens, 5*dim] into separate Q, K, V, QDiff, KDiff buffers [nSeq, dim].
    /// </summary>
    internal const string DiffUnpack5 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer SrcBuf   { float srcData[]; };
        layout(binding = 1) writeonly buffer QBuf     { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf     { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf     { float vData[]; };
        layout(binding = 4) writeonly buffer QDDiffBuf { float qdData[]; };
        layout(binding = 5) writeonly buffer KDDiffBuf { float kdData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint dim;
            uint dstTokenOffset;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = nTokens * dim;
            if (idx >= total) return;

            uint t = idx / dim;
            uint d = idx % dim;

            uint srcOff = t * (dim * 5u) + d;
            uint dstOff = (dstTokenOffset + t) * dim + d;

            qData[dstOff] = srcData[srcOff];
            kData[dstOff] = srcData[srcOff + dim];
            vData[dstOff] = srcData[srcOff + dim * 2u];
            qdData[dstOff] = srcData[srcOff + dim * 3u];
            kdData[dstOff] = srcData[srcOff + dim * 4u];
        }
        """;

    /// <summary>
    /// Unpack fused 2-way differential Q [nTokens, 2*dim] into separate Q, QDiff buffers [nSeq, dim].
    /// </summary>
    internal const string DiffUnpack2 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer SrcBuf   { float srcData[]; };
        layout(binding = 1) writeonly buffer QBuf     { float qData[]; };
        layout(binding = 2) writeonly buffer QDDiffBuf { float qdData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint dim;
            uint dstTokenOffset;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = nTokens * dim;
            if (idx >= total) return;

            uint t = idx / dim;
            uint d = idx % dim;

            uint srcOff = t * (dim * 2u) + d;
            uint dstOff = (dstTokenOffset + t) * dim + d;

            qData[dstOff] = srcData[srcOff];
            qdData[dstOff] = srcData[srcOff + dim];
        }
        """;

    /// <summary>
    /// Unpack fused Linear1 [nSeq, 7*dim] into Q, K, V [nSeq, dim] and MLP [nSeq, 4*dim].
    /// </summary>
    internal const string FluxUnpackSingleLin1 = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer Lin1Buf { float lin1Data[]; };
        layout(binding = 1) writeonly buffer QBuf   { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf   { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf   { float vData[]; };
        layout(binding = 4) writeonly buffer MlpBuf { float mlpData[]; };

        layout(push_constant) uniform Params {
            uint nSeq;
            uint dim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = nSeq * dim;
            if (idx >= total) return;

            uint t = idx / dim;
            uint d = idx % dim;

            uint srcOff = t * (dim * 7u) + d;
            uint dstDOff = t * dim + d;

            qData[dstDOff] = lin1Data[srcOff];
            kData[dstDOff] = lin1Data[srcOff + dim];
            vData[dstDOff] = lin1Data[srcOff + dim * 2u];

            uint mlpSrc = t * (dim * 7u) + dim * 3u;
            uint mlpDst = t * (dim * 4u);
            for (uint m = 0u; m < 4u; m++) {
                mlpData[mlpDst + m * dim + d] = lin1Data[mlpSrc + m * dim + d];
            }
        }
        """;

    /// <summary>
    /// Interleaves Attention output [nSeq, dim] and MLP output [nSeq, 4*dim] per token into Combined [nSeq, 5*dim].
    /// </summary>
    internal const string FluxConcatAttnMlp = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer AttnBuf { float attnData[]; };
        layout(binding = 1) readonly buffer MlpBuf  { float mlpData[]; };
        layout(binding = 2) writeonly buffer OutBuf { float outData[]; };

        layout(push_constant) uniform Params {
            uint nSeq;
            uint dim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = nSeq * dim;
            if (idx >= total) return;

            uint t = idx / dim;
            uint d = idx % dim;

            uint dstBase = t * (dim * 5u);
            outData[dstBase + d] = attnData[t * dim + d];

            uint mlpSrc = t * (dim * 4u);
            for (uint m = 0u; m < 4u; m++) {
                outData[dstBase + dim + m * dim + d] = mlpData[mlpSrc + m * dim + d];
            }
        }
        """;

    /// <summary>
    /// Unpack fused QKV [nTokens, qDim + 2*kvDim] into Q [nTokens, qDim], K [nTokens, kvDim], and V [nTokens, kvDim].
    /// </summary>
    internal const string UnpackQkvGqa = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer QkvBuf { float qkvData[]; };
        layout(binding = 1) writeonly buffer QBuf   { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf   { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf   { float vData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint qDim;
            uint kvDim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint rowStride = qDim + 2u * kvDim;
            uint total = nTokens * rowStride;
            if (idx >= total) return;

            uint t = idx / rowStride;
            uint c = idx % rowStride;

            if (c < qDim) {
                qData[t * qDim + c] = qkvData[idx];
            } else if (c < qDim + kvDim) {
                kData[t * kvDim + (c - qDim)] = qkvData[idx];
            } else {
                vData[t * kvDim + (c - qDim - kvDim)] = qkvData[idx];
            }
        }
        """;

    /// <summary>
    /// Fused SwiGLU activation on [nTokens, 2*ffnDim]:
    /// out[t, i] = silu(gateup[t, i]) * gateup[t, ffnDim + i]
    /// where out is [nTokens, ffnDim].
    /// </summary>
    internal const string SwiGluSplit = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer InBuf  { float gateUpData[]; };
        layout(binding = 1) writeonly buffer OutBuf { float outData[]; };

        layout(push_constant) uniform Params {
            uint nTokens;
            uint ffnDim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = nTokens * ffnDim;
            if (idx >= total) return;

            uint t = idx / ffnDim;
            uint i = idx % ffnDim;

            uint inBase = t * (2u * ffnDim);
            float g = gateUpData[inBase + i];
            float u = gateUpData[inBase + ffnDim + i];
            outData[idx] = (g / (1.0 + exp(-g))) * u;
        }
        """;

    /// <summary>
    /// Concatenates text [nTxt, dim] and image [nImg, dim] token sequences into x [nSeq, dim].
    /// </summary>
    internal const string FluxConcatTxtImg = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer TxtBuf { float txtData[]; };
        layout(binding = 1) readonly buffer ImgBuf { float imgData[]; };
        layout(binding = 2) writeonly buffer XBuf  { float xData[]; };

        layout(push_constant) uniform Params {
            uint nTxt;
            uint nImg;
            uint dim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint txtTotal = nTxt * dim;
            uint imgTotal = nImg * dim;
            uint total = txtTotal + imgTotal;
            if (idx >= total) return;

            if (idx < txtTotal) {
                xData[idx] = txtData[idx];
            } else {
                xData[idx] = imgData[idx - txtTotal];
            }
        }
        """;

    /// <summary>
    /// Slices out the image portion [nImg, dim] from combined sequence x [nSeq, dim] (skipping nTxt tokens).
    /// </summary>
    internal const string FluxSliceImg = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly buffer XBuf   { float xData[]; };
        layout(binding = 1) writeonly buffer ImgBuf { float imgData[]; };

        layout(push_constant) uniform Params {
            uint nTxt;
            uint nImg;
            uint dim;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint total = nImg * dim;
            if (idx >= total) return;

            uint srcIdx = nTxt * dim + idx;
            imgData[idx] = xData[srcIdx];
        }
        """;

    /// <summary>
    /// In-place Euler flow matching step on GPU: x[i] += signDt * v[i].
    /// </summary>
    internal const string FluxEulerStep = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer XBuf { float xData[]; };
        layout(binding = 1) readonly buffer VBuf { float vData[]; };

        layout(push_constant) uniform Params {
            uint count;
            float signDt;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= count) return;
            xData[idx] += signDt * vData[idx];
        }
        """;

    /// <summary>
    /// Fused QKV split + per-head RMSNorm + 3D RoPE for Wan 2.1 self-attention.
    /// Workgroup size: 128 (one workgroup per head per token).
    /// </summary>
    // NOTE (2026-09-14): the RMSNorm scope here MUST match the CPU's `WanModel.RmsNormHeads` --
    // ONE RMS statistic over the FULL projected `dim`-length row (ALL heads concatenated), per the
    // real `torch.nn.RMSNorm(dim_head * heads, ...)` applied BEFORE the head split (confirmed
    // against `WanAttention.forward`, see the doc comment on `RmsNormHeads` in WanModel.cs --
    // CPU was already fixed to this scope on 2026-08-31 after a per-head-RMS-with-truncated-gamma
    // bug was found to corrupt every attention call; this GPU shader was NOT updated at the same
    // time and was still doing the old, disproven per-head reduction (one workgroup per (token,
    // head), reducing over only `headDim`=128 elements) -- a real, separate GPU-only bug from the
    // Priority-0 Wan accuracy investigation in docs/081. Fixed here by dispatching one workgroup
    // per TOKEN (not per token*head) and looping each of the `headDim` threads across all
    // `numHeads` heads, so the parallel reduction covers the full `dim`-length row exactly like
    // the CPU path.
    internal const string WanQkvSplitNormRoPE = """
        #version 450

        layout(local_size_x = 128) in;

        layout(binding = 0) readonly buffer QkvBuf  { float qkvData[]; };
        layout(binding = 1) writeonly buffer QBuf   { float qData[]; };
        layout(binding = 2) writeonly buffer KBuf   { float kData[]; };
        layout(binding = 3) writeonly buffer VBuf   { float vData[]; };
        layout(binding = 4) readonly buffer CosBuf  { float cosData[]; };
        layout(binding = 5) readonly buffer SinBuf  { float sinData[]; };
        layout(binding = 6) readonly buffer NormQBuf { float normQData[]; };
        layout(binding = 7) readonly buffer NormKBuf { float normKData[]; };

        layout(push_constant) uniform Params {
            uint numTokens;
            uint numHeads;
            uint headDim;
            uint dim;
            uint hasNormQ;
            uint hasNormK;
            float eps;
        };

        shared float s_sq_q[128];
        shared float s_sq_k[128];

        void main() {
            uint t = gl_WorkGroupID.x;
            if (t >= numTokens) return;
            uint tid = gl_LocalInvocationID.x; // 0..headDim-1

            // 1. Copy V directly and accumulate this thread's column sum-of-squares across ALL
            // heads (thread `tid` owns column `tid` of every head, e.g. head0[tid], head1[tid], ...).
            float sqQ = 0.0;
            float sqK = 0.0;
            for (uint h = 0u; h < numHeads; h++) {
                uint d = h * headDim + tid;
                uint srcOffQ = t * (dim * 3u) + d;
                uint srcOffK = t * (dim * 3u) + dim + d;
                uint srcOffV = t * (dim * 3u) + dim * 2u + d;
                float q = qkvData[srcOffQ];
                float k = qkvData[srcOffK];
                sqQ += q * q;
                sqK += k * k;
                vData[t * dim + d] = qkvData[srcOffV];
            }
            s_sq_q[tid] = sqQ;
            s_sq_k[tid] = sqK;
            barrier();

            // 2. Parallel reduction over all 128 threads -> full dim-wide sum-of-squares.
            for (uint stride = 64u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_sq_q[tid] += s_sq_q[tid + stride];
                    s_sq_k[tid] += s_sq_k[tid + stride];
                }
                barrier();
            }

            float rmsQ = inversesqrt(s_sq_q[0] / float(dim) + eps);
            float rmsK = inversesqrt(s_sq_k[0] / float(dim) + eps);

            // 3. Normalize + apply 3D-RoPE (GPT-NeoX adjacent pair rotation) per head. Only the
            // first `headDim/2` threads do this (one thread per within-head pair), looping across
            // all heads just like the sum-of-squares pass above.
            if (tid < 64u) {
                uint pairIdx = tid;
                uint j = pairIdx * 2u; // within-head element offset
                uint freqOff = t * 64u + pairIdx; // compact per-token freq table [tokens, headDim/2]
                float c = cosData[freqOff];
                float s = sinData[freqOff];

                for (uint h = 0u; h < numHeads; h++) {
                    uint dBase = h * headDim + j;
                    uint srcOffQ0 = t * (dim * 3u) + dBase;
                    uint srcOffK0 = t * (dim * 3u) + dim + dBase;

                    float q0 = qkvData[srcOffQ0];
                    float q1 = qkvData[srcOffQ0 + 1u];
                    float k0 = qkvData[srcOffK0];
                    float k1 = qkvData[srcOffK0 + 1u];

                    float gq0 = hasNormQ != 0u ? normQData[dBase]      : 1.0;
                    float gq1 = hasNormQ != 0u ? normQData[dBase + 1u] : 1.0;
                    float gk0 = hasNormK != 0u ? normKData[dBase]      : 1.0;
                    float gk1 = hasNormK != 0u ? normKData[dBase + 1u] : 1.0;

                    float q0n = q0 * rmsQ * gq0;
                    float q1n = q1 * rmsQ * gq1;
                    float k0n = k0 * rmsK * gk0;
                    float k1n = k1 * rmsK * gk1;

                    uint outBase = t * dim + dBase;
                    qData[outBase]      = q0n * c - q1n * s;
                    qData[outBase + 1u] = q0n * s + q1n * c;
                    kData[outBase]      = k0n * c - k1n * s;
                    kData[outBase + 1u] = k0n * s + k1n * c;
                }
            }
        }
        """;

    // Added 2026-09-14 for F5-TTS's own GPU-residency work (docs/080): the real
    // `pe_attn_head` config (F5TTS_Base's checkpoint sets it to 1) rotates only the FIRST
    // `numRopeHeads` attention heads, leaving the rest of Q/K unrotated -- confirmed via
    // F5Kernels.ApplyRotary's own doc comment (also shared, tensor-for-tensor identical, by
    // CosyVoice3's DiT). In-place, interleaved-pair rotation (matching FLUX/Wan/F5's shared
    // convention), applied to Q and K in one dispatch. Eliminates the CPU download/ApplyRotary/
    // re-upload round-trip F5DiTBlock.ForwardGpu previously needed for this one step (22 stall
    // points per forward pass, the real bottleneck keeping that port at CPU parity rather than a
    // win -- see docs/080's own "2026-09-14" entry).
    internal const string PartialHeadRoPE = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer QBuf { float qData[]; };
        layout(binding = 1) buffer KBuf { float kData[]; };
        layout(binding = 2) readonly buffer CosBuf { float cosData[]; };
        layout(binding = 3) readonly buffer SinBuf { float sinData[]; };

        layout(push_constant) uniform Params {
            uint numTokens;
            uint dim;
            uint headDim;
            uint numRopeHeads;
        };

        void main() {
            uint halfHead = headDim / 2u;
            uint pairsPerToken = numRopeHeads * halfHead;
            uint total = numTokens * pairsPerToken;
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            if (idx >= total) return;

            uint t = idx / pairsPerToken;
            uint rem = idx % pairsPerToken;
            uint h = rem / halfHead;
            uint p = rem % halfHead;

            uint base = t * dim + h * headDim + p * 2u;
            float c = cosData[t * halfHead + p];
            float s = sinData[t * halfHead + p];

            float q0 = qData[base];
            float q1 = qData[base + 1u];
            qData[base]      = q0 * c - q1 * s;
            qData[base + 1u] = q0 * s + q1 * c;

            float k0 = kData[base];
            float k1 = kData[base + 1u];
            kData[base]      = k0 * c - k1 * s;
            kData[base + 1u] = k0 * s + k1 * c;
        }
        """;

    internal const string RepeatInterleaveHeads = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer Src { float srcData[]; };
        layout(binding = 1) writeonly buffer Dst { float dstData[]; };

        layout(push_constant) uniform Params {
            uint numKvHeads;
            uint groups;
            uint headDim;
            uint nTok;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint totalElements = nTok * numKvHeads * groups * headDim;
            if (idx >= totalElements) return;

            uint d = idx % headDim;
            uint rem = idx / headDim;
            uint hDst = rem % (numKvHeads * groups);
            uint t = rem / (numKvHeads * groups);

            uint hSrc = hDst / groups;
            uint srcOff = (t * numKvHeads + hSrc) * headDim + d;
            dstData[idx] = srcData[srcOff];
        }
        """;

    internal const string PackProjInWindow = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer CtxBuf { float contextData[]; };
        layout(binding = 1) readonly  buffer NoisyBuf { float noisyData[]; };
        layout(binding = 2) writeonly buffer WinBuf { float windowData[]; };

        layout(push_constant) uniform Params {
            uint t;
            uint outLen;
            uint inCh;
            uint ctxCh;
            uint noisyCh;
            uint patchSize;
        };

        void main() {
            uint idx = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
            uint totalElements = outLen * patchSize * inCh;
            if (idx >= totalElements) return;

            uint p = idx / (patchSize * inCh);
            uint rem = idx % (patchSize * inCh);
            uint k = rem / inCh;
            uint c = rem % inCh;

            uint ti = p * patchSize + k;
            if (ti >= t) {
                windowData[idx] = 0.0;
            } else if (c < ctxCh) {
                windowData[idx] = contextData[ti * ctxCh + c];
            } else {
                windowData[idx] = noisyData[ti * noisyCh + (c - ctxCh)];
            }
        }
        """;

    /// <summary>
    /// Dual-stream fused AdaLN-Zero Modulation for FLUX.2's img+txt stream pairs (docs/093):
    /// processes the txt stream for rows [0, streamSplit) and the img stream for rows
    /// [streamSplit, nTokens), each with its own mod buffer and shift/scale offsets.
    /// Eliminates one separate AdaLNModulate dispatch per call site — 8 fewer dispatches per
    /// forward pass when replacing the 4 AdaLNModulate pairs in DoubleBlockGpu.
    ///
    /// Shader uses one workgroup per token (local_size_x = 256) with a parallel LDS reduction
    /// over the row to compute the LayerNorm denominator, matching the single-stream shader's
    /// semantics exactly (isRmsNorm=false: standard LayerNorm; isRmsNorm=true: RMSNorm).
    ///
    /// Push constants: { nTokens, dim, isRmsNorm, eps, streamSplit,
    ///                   shiftOffsetA, scaleOffsetA, shiftOffsetB, scaleOffsetB }
    /// Bindings: 0=inputA (txt, FP32), 1=inputB (img, FP32),
    ///           2=modA (txt mod vector), 3=modB (img mod vector),
    ///           4=outputA (normed txt), 5=outputB (normed img).
    /// Dispatch: (nTokens) workgroups with local_size_x=256.
    /// </summary>
    internal const string AdaLNModulateDual = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) readonly  buffer InA  { float inDataA[]; };   // txt input
        layout(binding = 1) readonly  buffer InB  { float inDataB[]; };   // img input
        layout(binding = 2) readonly  buffer ModA { float modDataA[]; };  // txt mod vector
        layout(binding = 3) readonly  buffer ModB { float modDataB[]; };  // img mod vector
        layout(binding = 4) writeonly buffer OutA { float outDataA[]; };  // normed txt
        layout(binding = 5) writeonly buffer OutB { float outDataB[]; };  // normed img

        layout(push_constant) uniform Params {
            uint nTokens;       // total tokens = nTxt + nImg
            uint dim;
            uint isRmsNorm;
            float eps;
            uint streamSplit;   // rows [0, streamSplit) = txt; [streamSplit, nTokens) = img
            uint shiftOffsetA;  // offset into modDataA for shift
            uint scaleOffsetA;  // offset into modDataA for scale
            uint shiftOffsetB;  // offset into modDataB for shift
            uint scaleOffsetB;  // offset into modDataB for scale
        };

        shared float s_scratch[256];

        void main() {
            uint t = gl_WorkGroupID.x;    // token index in [0, nTokens)
            uint tid = gl_LocalInvocationID.x; // 0..255
            if (t >= nTokens) return;

            // Determine which stream this token belongs to
            bool isTxt = (t < streamSplit);
            uint localT   = isTxt ? t : (t - streamSplit);
            uint shiftOff = isTxt ? shiftOffsetA : shiftOffsetB;
            uint scaleOff = isTxt ? scaleOffsetA : scaleOffsetB;
            uint rowOff   = localT * dim;

            // ---- Parallel reduction ----
            // isRmsNorm branch: sum-of-squares has no mean-subtraction, so no cancellation risk.
            // isRmsNorm==false (affine-free LayerNorm) branch: this used to compute
            // `variance = E[x^2] - mean^2` from a SINGLE combined reduction pass -- the textbook
            // numerically-unstable variance formula, doubly so here since it subtracts two
            // similarly-huge float32 values (E[x^2] and mean^2 both ~1e18 for this model's real
            // ~1e9-magnitude residual-stream rows) to recover a comparatively tiny variance. Direct
            // sibling of the same-class bug found and fixed in the standalone (non-dual)
            // `AdaLNModulate` shader above (docs/094 Phase 2 follow-up, 2026-09-20,
            // QwenImageAdaLnPrecisionTests) -- not exercised by that same test today (FLUX.2 uses
            // this dual-stream shader, not Qwen Image's single-stream one), but the same real
            // mechanism applies and is fixed proactively here rather than left for a future,
            // separately-discovered bug report. Fixed to a genuine two-pass mean-then-variance
            // (still using this shader's existing parallel tree reduction, just run twice) instead
            // of the naive one-pass formula -- mirrors what the CPU path and the fixed
            // single-stream shader both already do.
            float partialSum = 0.0;
            for (uint i = tid; i < dim; i += 256u) {
                partialSum += isTxt ? inDataA[rowOff + i] : inDataB[rowOff + i];
            }
            s_scratch[tid] = partialSum;
            barrier();
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) s_scratch[tid] += s_scratch[tid + stride];
                barrier();
            }
            float totalSum = s_scratch[0];
            barrier();

            float invStd;
            float mean = 0.0;
            if (isRmsNorm != 0u) {
                float partialSq = 0.0;
                for (uint i = tid; i < dim; i += 256u) {
                    float v = isTxt ? inDataA[rowOff + i] : inDataB[rowOff + i];
                    partialSq += v * v;
                }
                s_scratch[tid] = partialSq;
                barrier();
                for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride) s_scratch[tid] += s_scratch[tid + stride];
                    barrier();
                }
                invStd = inversesqrt(s_scratch[0] / float(dim) + eps);
            } else {
                mean = totalSum / float(dim);
                float partialSqDev = 0.0;
                for (uint i = tid; i < dim; i += 256u) {
                    float d = (isTxt ? inDataA[rowOff + i] : inDataB[rowOff + i]) - mean;
                    partialSqDev += d * d;
                }
                s_scratch[tid] = partialSqDev;
                barrier();
                for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride) s_scratch[tid] += s_scratch[tid + stride];
                    barrier();
                }
                invStd = inversesqrt(max(s_scratch[0] / float(dim), 0.0) + eps);
            }
            barrier();

            // ---- Apply norm + modulation ----
            for (uint i = tid; i < dim; i += 256u) {
                float v   = isTxt ? inDataA[rowOff + i] : inDataB[rowOff + i];
                float norm = (v - mean) * invStd;
                float s    = isTxt ? modDataA[scaleOff + i] : modDataB[scaleOff + i];
                float sh   = isTxt ? modDataA[shiftOff + i] : modDataB[shiftOff + i];
                float result = norm * (1.0 + s) + sh;
                if (isTxt) outDataA[rowOff + i] = result;
                else        outDataB[rowOff + i] = result;
            }
        }
        """;

    /// <summary>
    /// Dual-stream fused gated residual addition for FLUX.2's img+txt stream pairs (docs/093):
    /// x_A[t] += proj_A[t] * gate_A[gateOffsetA + d]  for txt rows,
    /// x_B[t] += proj_B[t] * gate_B[gateOffsetB + d]  for img rows.
    /// Replaces two ScaleGateAdd dispatches with one, saving 8 dispatches per forward pass.
    ///
    /// Push constants: { nTokens, dim, streamSplit, gateOffsetA, gateOffsetB }
    /// Bindings: 0=xA (txt residual, RW), 1=projA (txt attn/FFN output),
    ///           2=gateA (txt mod vector), 3=xB (img residual, RW),
    ///           4=projB (img attn/FFN output), 5=gateB (img mod vector).
    /// Dispatch: (ceil(dim / 256), nTokens) workgroups, rows past 32768 on the z axis.
    /// </summary>
    internal const string ScaleGateAddDual = """
        #version 450
        layout(local_size_x = 256) in;

        layout(binding = 0) buffer     XA    { float xDataA[]; };   // txt residual (RW)
        layout(binding = 1) readonly buffer ProjA { float projDataA[]; }; // txt proj
        layout(binding = 2) readonly buffer GateA { float gateDataA[]; }; // txt mod
        layout(binding = 3) buffer     XB    { float xDataB[]; };   // img residual (RW)
        layout(binding = 4) readonly buffer ProjB { float projDataB[]; }; // img proj
        layout(binding = 5) readonly buffer GateB { float gateDataB[]; }; // img mod

        layout(push_constant) uniform Params {
            uint nTokens;      // total = nTxt + nImg
            uint dim;
            uint streamSplit;  // rows [0, streamSplit) = txt; [streamSplit, nTokens) = img
            uint gateOffsetA;
            uint gateOffsetB;
        };

        // One element per invocation: x = element, y (and z above 32768 rows) = row.
        void main() {
            uint i = gl_GlobalInvocationID.x;
            uint t = gl_WorkGroupID.z * 32768u + gl_WorkGroupID.y;
            if (i >= dim || t >= nTokens) return;
            if (t < streamSplit) {
                uint at = t * dim + i;
                xDataA[at] += projDataA[at] * gateDataA[gateOffsetA + i];
            } else {
                uint at = (t - streamSplit) * dim + i;
                xDataB[at] += projDataB[at] * gateDataB[gateOffsetB + i];
            }
        }
        """;

    /// <summary>
    /// FP16 tiled flash-attention for HEAD_DIM=128 (FLUX.2's attention shape), docs/093.
    /// Identical tiling strategy to MultiHeadAttentionTiled128 (BR=32, BC=16, 128 threads,
    /// vec4 vectorized loads) but reads Q, K, V as f16vec4 to halve memory bandwidth on the
    /// memory-bound joint-attention step (87.6 GFLOP/s vs GEMM's 610 GFLOP/s on the 5700G iGPU).
    /// Accumulation is in FP32; output is FP32.
    ///
    /// Dispatch: (ceil(qSeq/32), 1, numHeads) with local_size=(128,1,1).
    /// Bindings: 0=Q (FP16), 1=K (FP16), 2=V (FP16), 3=Output (FP32).
    /// Push constants: { qSeq, kvSeq, numHeads, scale }.
    /// </summary>
    internal const string MultiHeadAttentionTiled128_FP16 = """
        #version 450
        #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
        #extension GL_EXT_shader_16bit_storage : require
        #extension GL_EXT_control_flow_attributes : enable

        #define HEAD_DIM   128
        #define BR         32
        #define BC         16
        #define WG_SIZE    128

        const float NEG_INF = -3.402823466e+38;

        layout(std430, binding = 0) readonly  buffer QVec { f16vec4 q_vec[]; };
        layout(std430, binding = 1) readonly  buffer KVec { f16vec4 k_vec[]; };
        layout(std430, binding = 2) readonly  buffer VVec { f16vec4 v_vec[]; };
        layout(std430, binding = 3) writeonly buffer OVec { vec4    o_vec[]; };

        layout(push_constant) uniform Params {
            uint qSeq;
            uint kvSeq;
            uint numHeads;
            float scale;
        } p;

        shared vec4  q_tile[BR * 32];
        shared vec4  k_tile[BC * 32];
        shared vec4  v_tile[BC * 32];
        shared float score_tile[BR * BC];
        shared float row_m[BR];
        shared float row_l[BR];
        shared float row_alpha[BR];

        layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

        void main() {
            const uint tid = gl_LocalInvocationIndex; // 0..127
            const uint qr  = tid >> 2;                // 0..31
            const uint sub = tid & 3u;                // 0..3
            const uint kc  = sub * 4u;                // 0,4,8,12
            const uint q_row = gl_WorkGroupID.x * BR + qr;

            const uint h = gl_WorkGroupID.z;
            const uint headVecOff = (h * HEAD_DIM) >> 2;
            const uint dimVec     = (p.numHeads * HEAD_DIM) >> 2;

            // Load Q tile [32, 32 vec4s] = 1024 f16vec4s, convert to fp32 in LDS
            [[unroll]] for (uint p_load = 0u; p_load < 8u; ++p_load) {
                uint idx    = tid + p_load * 128u;
                uint r      = idx >> 5;
                uint d      = idx & 31u;
                uint globalQ = gl_WorkGroupID.x * BR + r;
                if (globalQ < p.qSeq) {
                    q_tile[idx] = vec4(q_vec[globalQ * dimVec + headVecOff + d]);
                } else {
                    q_tile[idx] = vec4(0.0);
                }
            }

            if (tid < BR) {
                row_m[tid]     = NEG_INF;
                row_l[tid]     = 0.0;
                row_alpha[tid] = 0.0;
            }
            barrier();

            vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
            vec4 acc4 = vec4(0.0), acc5 = vec4(0.0), acc6 = vec4(0.0), acc7 = vec4(0.0);
            bool q_valid = (q_row < p.qSeq);

            for (uint tile_base = 0u; tile_base < p.kvSeq; tile_base += BC) {
                // Load K and V tiles [16, 32 vec4s], convert f16->fp32 in LDS
                [[unroll]] for (uint p_load = 0u; p_load < 4u; ++p_load) {
                    uint idx    = tid + p_load * 128u;
                    uint r      = idx >> 5;
                    uint d      = idx & 31u;
                    uint globalK = tile_base + r;
                    if (globalK < p.kvSeq) {
                        k_tile[idx] = vec4(k_vec[globalK * dimVec + headVecOff + d]);
                        v_tile[idx] = vec4(v_vec[globalK * dimVec + headVecOff + d]);
                    } else {
                        k_tile[idx] = vec4(0.0);
                        v_tile[idx] = vec4(0.0);
                    }
                }
                barrier();

                // QK dot products (fp32 accumulation)
                if (q_valid) {
                    uint q_base = qr * 32u;
                    float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    [[unroll]] for (uint d = 0u; d < 32u; ++d) {
                        vec4 q_val = q_tile[q_base + d];
                        s0 += dot(q_val, k_tile[(kc + 0u) * 32u + d]);
                        s1 += dot(q_val, k_tile[(kc + 1u) * 32u + d]);
                        s2 += dot(q_val, k_tile[(kc + 2u) * 32u + d]);
                        s3 += dot(q_val, k_tile[(kc + 3u) * 32u + d]);
                    }

                    s0 = (tile_base + kc + 0u < p.kvSeq) ? s0 * p.scale : NEG_INF;
                    s1 = (tile_base + kc + 1u < p.kvSeq) ? s1 * p.scale : NEG_INF;
                    s2 = (tile_base + kc + 2u < p.kvSeq) ? s2 * p.scale : NEG_INF;
                    s3 = (tile_base + kc + 3u < p.kvSeq) ? s3 * p.scale : NEG_INF;

                    score_tile[qr * BC + kc + 0u] = s0;
                    score_tile[qr * BC + kc + 1u] = s1;
                    score_tile[qr * BC + kc + 2u] = s2;
                    score_tile[qr * BC + kc + 3u] = s3;
                }
                barrier();

                // Online softmax
                if (tid < BR && (gl_WorkGroupID.x * BR + tid < p.qSeq)) {
                    float m_old = row_m[tid];
                    float l_old = row_l[tid];

                    float tile_max = NEG_INF;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        tile_max = max(tile_max, score_tile[tid * BC + k]);
                    }

                    float m_new   = max(m_old, tile_max);
                    float alpha   = exp(m_old - m_new);
                    row_alpha[tid] = alpha;

                    float tile_sum = 0.0;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob = (score_tile[tid * BC + k] > NEG_INF * 0.5) ? exp(score_tile[tid * BC + k] - m_new) : 0.0;
                        score_tile[tid * BC + k] = prob;
                        tile_sum += prob;
                    }

                    row_l[tid] = l_old * alpha + tile_sum;
                    row_m[tid] = m_new;
                }
                barrier();

                // P * V accumulate
                if (q_valid) {
                    float alpha = row_alpha[qr];
                    acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
                    acc4 *= alpha; acc5 *= alpha; acc6 *= alpha; acc7 *= alpha;

                    uint d_chunk = sub * 8u;
                    [[unroll]] for (uint k = 0u; k < BC; ++k) {
                        float prob   = score_tile[qr * BC + k];
                        uint  v_base = k * 32u + d_chunk;
                        acc0 += prob * v_tile[v_base + 0u];
                        acc1 += prob * v_tile[v_base + 1u];
                        acc2 += prob * v_tile[v_base + 2u];
                        acc3 += prob * v_tile[v_base + 3u];
                        acc4 += prob * v_tile[v_base + 4u];
                        acc5 += prob * v_tile[v_base + 5u];
                        acc6 += prob * v_tile[v_base + 6u];
                        acc7 += prob * v_tile[v_base + 7u];
                    }
                }
                barrier();
            }

            // Normalize and write FP32 output
            if (q_valid) {
                float l    = row_l[qr];
                float invL = (l > 0.0) ? (1.0 / l) : 0.0;
                uint outBase = q_row * dimVec + headVecOff + sub * 8u;
                o_vec[outBase + 0u] = acc0 * invL;
                o_vec[outBase + 1u] = acc1 * invL;
                o_vec[outBase + 2u] = acc2 * invL;
                o_vec[outBase + 3u] = acc3 * invL;
                o_vec[outBase + 4u] = acc4 * invL;
                o_vec[outBase + 5u] = acc5 * invL;
                o_vec[outBase + 6u] = acc6 * invL;
                o_vec[outBase + 7u] = acc7 * invL;
            }
        }
        """;

    /// <summary>Qwen4 hyper-connection residual injection, with token-major streams.</summary>
    internal const string Qwen4HcCombine = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) buffer Residual { float res[]; };
        layout(binding = 1) readonly buffer Block { float block_out[]; };
        layout(binding = 2) readonly buffer Inject { float inj[]; };
        layout(push_constant) uniform Params { uint width; uint hc; uint tokens; };
        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i >= width * hc * tokens) return;
            uint t = i / (width * hc);
            uint c = (i / width) % hc;
            uint d = i % width;
            float w = 2.0 / (1.0 + exp(-inj[t * hc + c] / float(hc)));
            res[i] = res[i] + block_out[t * width + d] * w;
        }
        """;

    /// <summary>Qwen4 HC grouped normalization, scaled SiLU and gated stream collapse.</summary>
    internal const string Qwen4HcTransform = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer X { float x[]; };
        layout(binding = 1) readonly buffer W { float w[]; };
        layout(binding = 2) writeonly buffer O { float o[]; };
        layout(push_constant) uniform Params { uint width; uint hc; uint tokens; uint mode; float eps; };
        shared float sums[256];
        void main() {
            uint lane = gl_LocalInvocationID.x;
            if (mode == 0u) {
                uint stream = gl_WorkGroupID.x;
                if (stream >= tokens * hc) return;
                uint base = stream * width;
                float sum = 0.0;
                for (uint d = lane; d < width; d += 256u) sum += x[base + d] * x[base + d];
                sums[lane] = sum;
                barrier();
                for (uint step = 128u; step > 0u; step >>= 1u) {
                    if (lane < step) sums[lane] += sums[lane + step];
                    barrier();
                }
                float scale = inversesqrt(sums[0] / float(width) + eps);
                for (uint d = lane; d < width; d += 256u) o[base + d] = x[base + d] * scale * w[(stream % hc) * width + d];
            } else {
                uint i = gl_GlobalInvocationID.x;
                if (i >= tokens * width) return;
                if (mode == 1u) {
                    float v = x[i] / float(hc);
                    o[i] = v / (1.0 + exp(-v));
                } else {
                    uint t = i / width, d = i % width;
                    float sum = 0.0;
                    for (uint c = 0u; c < hc; c++) {
                        uint j = (t * hc + c) * width + d;
                        sum += x[j] / (1.0 + exp(-w[j]));
                    }
                    o[i] = sum / float(hc);
                }
            }
        }
        """;

    /// <summary>Qwen4 PLE gated, dilated depthwise convolution and residual update.</summary>
    internal const string Qwen4PleStep = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer Key { float key[]; };
        layout(binding = 1) buffer QueryResidual { float res[]; };
        layout(binding = 2) readonly buffer Value { float val[]; };
        layout(binding = 3) readonly buffer Norms { float norm[]; };
        layout(binding = 4) readonly buffer History { float hist[]; };
        layout(binding = 5) readonly buffer Conv { float conv[]; };
        layout(binding = 6) writeonly buffer Next { float next[]; };
        layout(push_constant) uniform Params { uint width; uint hc; uint kernel; uint dilation; uint slots; float eps; };
        shared float sk[256];
        shared float sq[256];
        shared float sd[256];
        void main() {
            uint c = gl_WorkGroupID.x, lane = gl_LocalInvocationID.x;
            if (c >= hc) return;
            uint full = width * hc, base = c * width;
            float kk = 0.0, qq = 0.0;
            for (uint d = lane; d < width; d += 256u) {
                float k = key[base+d], q = res[base+d];
                kk += k*k; qq += q*q;
            }
            sk[lane] = kk; sq[lane] = qq; barrier();
            for (uint step = 128u; step > 0u; step >>= 1u) {
                if (lane < step) { sk[lane] += sk[lane+step]; sq[lane] += sq[lane+step]; }
                barrier();
            }
            float ik = inversesqrt(sk[0] / float(width) + eps);
            float iq = inversesqrt(sq[0] / float(width) + eps);
            float dot = 0.0;
            for (uint d = lane; d < width; d += 256u)
                dot += (key[base+d] * ik * norm[base+d]) * (res[base+d] * iq * norm[full+base+d]);
            sd[lane] = dot; barrier();
            for (uint step = 128u; step > 0u; step >>= 1u) {
                if (lane < step) sd[lane] += sd[lane+step];
                barrier();
            }
            float score = sd[0] * inversesqrt(float(width));
            float gate = 1.0 / (1.0 + exp(-(score >= 0.0 ? 1.0 : -1.0) * sqrt(max(abs(score), 1e-6))));
            float vv = 0.0;
            for (uint d = lane; d < width; d += 256u) { float g = val[d] * gate; vv += g*g; }
            sk[lane] = vv; barrier();
            for (uint step = 128u; step > 0u; step >>= 1u) {
                if (lane < step) sk[lane] += sk[lane+step];
                barrier();
            }
            float iv = inversesqrt(sk[0] / float(width) + eps);
            for (uint d = lane; d < width; d += 256u) {
                uint j = base+d;
                float gated = val[d] * gate;
                float current = gated * iv * norm[2u*full+j];
                next[j] = current;
                float acc = 0.0;
                for (uint k = 0u; k < kernel; k++) {
                    uint tap = slots - 1u - (kernel - 1u - k) * dilation;
                    float v = k + 1u == kernel ? current : hist[(tap+1u)*full+j];
                    acc += v * conv[k*full+j];
                }
                float activated = acc / (1.0 + exp(-acc));
                res[j] += gated + activated;
            }
        }
        """;

    /// <summary>Computes PLE gates and normalized convolution inputs for a token tile.</summary>
    internal const string Qwen4PlePrepareBatch = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer Key { float key[]; };
        layout(binding = 1) readonly buffer Residual { float res[]; };
        layout(binding = 2) readonly buffer Value { float val[]; };
        layout(binding = 3) readonly buffer Norms { float norm[]; };
        layout(binding = 4) writeonly buffer Gated { float gated[]; };
        layout(binding = 5) writeonly buffer Next { float next[]; };
        layout(push_constant) uniform Params { uint width; uint hc; uint kernel; uint dilation; uint slots; float eps; };
        shared float sk[256];
        shared float sq[256];
        shared float sd[256];
        void main() {
            uint group = gl_WorkGroupID.x, c = group % hc, t = group / hc, lane = gl_LocalInvocationID.x;
            uint full = width * hc, base = c * width, row = t * full;
            float kk = 0.0, qq = 0.0;
            for (uint d = lane; d < width; d += 256u) {
                float k = key[row+base+d], q = res[row+base+d];
                kk += k*k; qq += q*q;
            }
            sk[lane] = kk; sq[lane] = qq; barrier();
            for (uint step = 128u; step > 0u; step >>= 1u) {
                if (lane < step) { sk[lane] += sk[lane+step]; sq[lane] += sq[lane+step]; }
                barrier();
            }
            float ik = inversesqrt(sk[0] / float(width) + eps);
            float iq = inversesqrt(sq[0] / float(width) + eps);
            float dot = 0.0;
            for (uint d = lane; d < width; d += 256u)
                dot += (key[row+base+d] * ik * norm[base+d]) * (res[row+base+d] * iq * norm[full+base+d]);
            sd[lane] = dot; barrier();
            for (uint step = 128u; step > 0u; step >>= 1u) {
                if (lane < step) sd[lane] += sd[lane+step];
                barrier();
            }
            float score = sd[0] * inversesqrt(float(width));
            float gate = 1.0 / (1.0 + exp(-(score >= 0.0 ? 1.0 : -1.0) * sqrt(max(abs(score), 1e-6))));
            float vv = 0.0;
            for (uint d = lane; d < width; d += 256u) { float g = val[t*width+d] * gate; vv += g*g; }
            sk[lane] = vv; barrier();
            for (uint step = 128u; step > 0u; step >>= 1u) {
                if (lane < step) sk[lane] += sk[lane+step];
                barrier();
            }
            float iv = inversesqrt(sk[0] / float(width) + eps);
            for (uint d = lane; d < width; d += 256u) {
                uint j = row+base+d;
                float g = val[t*width+d] * gate;
                gated[j] = g;
                next[j] = g * iv * norm[2u*full+base+d];
            }
        }
        """;

    /// <summary>Applies causal PLE convolution using the previous history and prepared token rows.</summary>
    internal const string Qwen4PleConvolveBatch = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) buffer Residual { float res[]; };
        layout(binding = 1) readonly buffer Gated { float gated[]; };
        layout(binding = 2) readonly buffer Next { float next[]; };
        layout(binding = 3) readonly buffer History { float hist[]; };
        layout(binding = 4) readonly buffer Conv { float conv[]; };
        layout(push_constant) uniform Params { uint width; uint hc; uint kernel; uint dilation; uint slots; float eps; uint tokens; };
        void main() {
            uint full = width * hc, id = gl_GlobalInvocationID.x;
            uint t = id / full, j = id % full;
            if (t >= tokens) return;
            float acc = 0.0;
            for (uint k = 0u; k < kernel; k++) {
                int src = int(t) - int((kernel - 1u - k) * dilation);
                float v = src >= 0 ? next[uint(src)*full+j] : hist[uint(int(slots)+src)*full+j];
                acc += v * conv[k*full+j];
            }
            res[id] += gated[id] + acc / (1.0 + exp(-acc));
        }
        """;

    /// <summary>Qwen4 expert softmax, stable top-k selection and selected-weight normalization.</summary>
    internal const string Qwen4MoeRoute = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer Logits { float logits[]; };
        layout(binding = 1) writeonly buffer Indices { int indices[]; };
        layout(binding = 2) writeonly buffer Weights { float weights[]; };
        layout(push_constant) uniform Params { uint experts; uint topk; float scale; };
        shared float probs[1024];
        shared float tmp[256];
        shared uint ids[256];
        shared float selected;
        void main() {
            uint t = gl_WorkGroupID.x, lane = gl_LocalInvocationID.x, base = t * experts;
            float mx = -3.402823e38;
            for (uint i = lane; i < experts; i += 256u) mx = max(mx, logits[base+i]);
            tmp[lane] = mx; barrier();
            for (uint s = 128u; s > 0u; s >>= 1u) { if (lane < s) tmp[lane] = max(tmp[lane], tmp[lane+s]); barrier(); }
            mx = tmp[0];
            float sum = 0.0;
            for (uint i = lane; i < experts; i += 256u) { float p = exp(logits[base+i] - mx); probs[i] = p; sum += p; }
            tmp[lane] = sum; barrier();
            for (uint s = 128u; s > 0u; s >>= 1u) { if (lane < s) tmp[lane] += tmp[lane+s]; barrier(); }
            sum = tmp[0];
            for (uint i = lane; i < experts; i += 256u) probs[i] /= sum;
            if (lane == 0u) selected = 0.0;
            barrier();
            for (uint k = 0u; k < topk; k++) {
                float best = -1.0; uint id = 0xffffffffu;
                for (uint i = lane; i < experts; i += 256u) {
                    float v = probs[i];
                    if (v > best || (v == best && i < id)) { best = v; id = i; }
                }
                tmp[lane] = best; ids[lane] = id; barrier();
                for (uint s = 128u; s > 0u; s >>= 1u) {
                    if (lane < s && (tmp[lane+s] > tmp[lane] || (tmp[lane+s] == tmp[lane] && ids[lane+s] < ids[lane]))) {
                        tmp[lane] = tmp[lane+s]; ids[lane] = ids[lane+s];
                    }
                    barrier();
                }
                if (lane == 0u) {
                    uint winner = ids[0]; float p = probs[winner];
                    indices[t*topk+k] = int(winner); weights[t*topk+k] = p;
                    selected += p; probs[winner] = -1.0;
                }
                barrier();
            }
            if (lane == 0u) {
                float factor = (selected > 0.0 ? 1.0 / selected : 1.0) * (scale != 0.0 ? scale : 1.0);
                for (uint k = 0u; k < topk; k++) weights[t*topk+k] *= factor;
            }
        }
        """;

    /// <summary>Qwen4 GDN causal convolution, SiLU, Q/K normalization and head tiling.</summary>
    internal const string Qwen4SelectedGqa = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer Q { float q[]; };
        layout(binding = 1) readonly buffer K { float k[]; };
        layout(binding = 2) readonly buffer V { float v[]; };
        layout(binding = 3) writeonly buffer O { float o[]; };
        layout(push_constant) uniform Params { uint heads; uint kvHeads; uint dim; uint count; };
        void main() {
            uint h = gl_GlobalInvocationID.x;
            if (h >= heads) return;
            uint kh = h / (heads / kvHeads), qb = h * dim;
            float m = -3.402823e38, sum = 0.0, acc[256];
            for (uint d = 0; d < dim; d++) acc[d] = 0.0;
            for (uint t = 0; t < count; t++) {
                uint kb = (t * kvHeads + kh) * dim;
                float dotp = 0.0;
                for (uint d = 0; d < dim; d++) dotp += q[qb+d] * k[kb+d];
                float score = dotp * inversesqrt(float(dim));
                float next = max(m, score), correction = exp(m-next), p = exp(score-next);
                sum = sum * correction + p;
                for (uint d = 0; d < dim; d++) acc[d] = acc[d] * correction + p * v[kb+d];
                m = next;
            }
            for (uint d = 0; d < dim; d++) o[qb+d] = acc[d] / sum;
        }
        """;

    /// <summary>Grouped-query attention over per-query selections of a shared Qwen4 K/V cache.</summary>
    internal const string Qwen4SelectedGqaBatch = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer Q { float q[]; };
        layout(binding = 1) readonly buffer K { float k[]; };
        layout(binding = 2) readonly buffer V { float v[]; };
        layout(binding = 3) writeonly buffer O { float o[]; };
        layout(binding = 4) readonly buffer Selection { uint selection[]; };
        layout(binding = 5) readonly buffer Gate { float gate[]; };
        layout(push_constant) uniform Params { uint heads; uint kvHeads; uint dim; uint tokens; uint gated; };
        void main() {
            uint id = gl_GlobalInvocationID.x, t = id / heads, h = id % heads;
            if (t >= tokens) return;
            uint kh = h / (heads / kvHeads), qb = id * dim;
            uint start = selection[t], count = selection[tokens+t];
            float m = -3.402823e38, sum = 0.0, acc[256];
            for (uint d = 0; d < dim; d++) acc[d] = 0.0;
            for (uint j = 0; j < count; j++) {
                uint kb = (selection[start+j] * kvHeads + kh) * dim;
                float dotp = 0.0;
                for (uint d = 0; d < dim; d++) dotp += q[qb+d] * k[kb+d];
                float score = dotp * inversesqrt(float(dim));
                float next = max(m, score), correction = exp(m-next), p = exp(score-next);
                sum = sum * correction + p;
                for (uint d = 0; d < dim; d++) acc[d] = acc[d] * correction + p * v[kb+d];
                m = next;
            }
            for (uint d = 0; d < dim; d++) o[qb+d] = (acc[d] / sum) * (gated != 0 ? 1.0 / (1.0 + exp(-gate[qb+d])) : 1.0);
        }
        """;

    /// <summary>Qwen4 QSA indexer scores for a tile of queries and pooled keys.</summary>
    internal const string Qwen4IndexerScores = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer Q { float q[]; };
        layout(binding = 1) readonly buffer K { float k[]; };
        layout(binding = 2) writeonly buffer S { float scores[]; };
        layout(push_constant) uniform Params { uint heads; uint dim; uint pools; uint tokens; };
        void main() {
            uint id = gl_GlobalInvocationID.x, t = id / pools, p = id % pools;
            if (t >= tokens) return;
            float sum = 0.0;
            for (uint h = 0; h < heads; h++) {
                float dotp = 0.0;
                for (uint d = 0; d < dim; d++)
                    dotp += q[(t*heads+h)*dim+d] * k[p*dim+d];
                sum += max(dotp, 0.0);
            }
            scores[id] = sum * inversesqrt(float(dim));
        }
        """;

    /// <summary>Scatters routed expert rows and reduces them in the original top-k order.</summary>
    internal const string Qwen4RouteCombine = """
        #version 450
        layout(local_size_x = 256) in;
        layout(binding = 0) readonly buffer Input { float src[]; };
        layout(binding = 1) buffer Pairs { float pairs[]; };
        layout(binding = 2) readonly buffer Indices { uint indices[]; };
        layout(binding = 3) readonly buffer Weights { float weights[]; };
        layout(binding = 4) writeonly buffer Output { float dst[]; };
        layout(push_constant) uniform Params { uint width; uint tokens; uint topk; uint mode; };
        void main() {
            uint id = gl_GlobalInvocationID.x;
            if (id >= width*tokens) return;
            uint t = id / width, d = id % width;
            if (mode == 0u) pairs[indices[t]*width+d] = src[id];
            else {
                float sum = 0.0;
                for (uint k = 0; k < topk; k++) sum += pairs[(t*topk+k)*width+d] * weights[t*topk+k];
                dst[id] = sum;
            }
        }
        """;

    internal const string Qwen4GdnPrepare = """
        #version 450
        layout(local_size_x = 128) in;
        layout(binding = 0) readonly buffer Raw { float raw[]; };
        layout(binding = 1) readonly buffer History { float hist[]; };
        layout(binding = 2) readonly buffer Weights { float w[]; };
        layout(binding = 3) writeonly buffer Q { float q[]; };
        layout(binding = 4) writeonly buffer K { float k[]; };
        layout(binding = 5) writeonly buffer V { float v[]; };
        layout(push_constant) uniform Params { uint groups; uint heads; uint kernel; uint tokens; float eps; };
        shared float qs[128];
        shared float ks[128];
        float conv(int t, uint c, uint channels) {
            int retained = int(kernel) - 1;
            float x = raw[uint(t)*channels+c] * w[uint(retained)*channels+c];
            for (int tap = 0; tap < retained; tap++) {
                int at = t + tap - retained;
                float a = at < 0 ? hist[uint(retained+at)*channels+c] : raw[uint(at)*channels+c];
                x += a * w[uint(tap)*channels+c];
            }
            return x / (1.0 + exp(-x));
        }
        void main() {
            uint th = gl_WorkGroupID.x, lane = gl_LocalInvocationID.x;
            uint t = th / heads, h = th % heads;
            if (t >= tokens) return;
            uint channels = (2u*groups+heads)*128u;
            uint group = h % groups;
            float qv = conv(int(t), group*128u+lane, channels);
            float kv = conv(int(t), (groups+group)*128u+lane, channels);
            float vv = conv(int(t), (2u*groups+h)*128u+lane, channels);
            qs[lane] = qv*qv; ks[lane] = kv*kv; barrier();
            for (uint step = 64u; step > 0u; step >>= 1u) {
                if (lane < step) { qs[lane] += qs[lane+step]; ks[lane] += ks[lane+step]; }
                barrier();
            }
            uint outidx = (t*heads+h)*128u+lane;
            q[outidx] = qv * inversesqrt(qs[0]+eps);
            k[outidx] = kv * inversesqrt(ks[0]+eps);
            v[outidx] = vv;
        }
        """;
}
