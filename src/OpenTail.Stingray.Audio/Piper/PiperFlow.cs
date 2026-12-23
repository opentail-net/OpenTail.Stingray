
namespace OpenTail.Stingray.Audio.Piper;

/// <summary>
/// Piper's VITS ResidualCouplingBlock (flow), inference/reverse path only. Ported from the
/// reference VITS `models.py ResidualCouplingBlock.forward(reverse=True)`: 4 ResidualCouplingLayer
/// flows interleaved with 4 parameter-free Flip flows, each layer's WN (WaveNet-style dilated conv
/// stack) with NO external conditioning (gin_channels=0 for this checkpoint -- confirmed via node
/// inspection, no `g` input feeds `flow.flows.*.enc`).
///
/// Confirmed against the real ONNX graph: n_layers=4, kernel_size=5, dilation=1 for ALL 4 WN
/// layers (constant, not vanilla-VITS's exponential 1,3,9,27 default -- a Piper-specific config),
/// hidden_channels=192, half_channels=96, mean_only=True (post.weight has 96 output channels, not
/// 192 -- logs is always implicitly 0, so the reverse affine transform is just `x1 - m`, no `exp`).
///
/// Reverse execution order (list-reversed, matching `reversed(self.flows)` in the reference):
/// Flip(7) -&gt; Layer(6) -&gt; Flip(5) -&gt; Layer(4) -&gt; Flip(3) -&gt; Layer(2) -&gt; Flip(1) -&gt; Layer(0).
/// </summary>
public static class PiperFlow
{
    /// <summary>
    /// zp is the length-regulator-expanded latent, channel-first [hiddenDim, T] (hiddenDim=192).
    /// Returns the flow's output (z, still channel-first [192, T]) after the reverse transform.
    /// </summary>
    public static float[] Reverse(PiperOnnxWeights w, float[] zp, int t)
    {
        int dim = w.HiddenDim;
        var z = zp;

        z = Flip(z, dim, t);
        z = CouplingLayerReverse(z, t, w.FlowLayer6);
        z = Flip(z, dim, t);
        z = CouplingLayerReverse(z, t, w.FlowLayer4);
        z = Flip(z, dim, t);
        z = CouplingLayerReverse(z, t, w.FlowLayer2);
        z = Flip(z, dim, t);
        z = CouplingLayerReverse(z, t, w.FlowLayer0);

        return z;
    }

    private static float[] Flip(float[] z, int dim, int t)
    {
        // torch.flip(x, [1]): reverse channel order over the full hidden dim (not a 2-channel
        // swap like the SDP's Flip -- ResidualCouplingBlock's Flip operates on all `dim` channels).
        var output = new float[dim * t];
        for (int c = 0; c < dim; c++)
            Array.Copy(z, (dim - 1 - c) * t, output, c * t, t);
        return output;
    }

    private static float[] CouplingLayerReverse(float[] z, int t, PiperCouplingLayerWeights lw)
    {
        int half = PiperOnnxWeights.FlowHalfChannels;

        var x0 = new float[half * t];
        Array.Copy(z, 0, x0, 0, half * t);

        // h = pre(x0), channel-first [half, T] -> [hidden, T].
        var h = VitsAttentionKernels.Conv1x1(x0, half, t, lw.PreWeight, lw.PreBias, PiperOnnxWeights.FlowHalfChannels * 2);

        h = VitsAttentionKernels.WaveNet(h, PiperOnnxWeights.FlowHalfChannels * 2, t, lw.Enc.InWeight, lw.Enc.InBias, lw.Enc.ResSkipWeight, lw.Enc.ResSkipBias,
            PiperOnnxWeights.FlowWnKernel);

        // m = post(h): mean_only, so post outputs [half, T] directly (no logs channel).
        var m = VitsAttentionKernels.Conv1x1(h, PiperOnnxWeights.FlowHalfChannels * 2, t, lw.PostWeight, lw.PostBias, half);

        // reverse: x1 = (x1 - m) * exp(-logs), logs implicitly 0 (mean_only) -> x1 - m.
        var output = new float[2 * half * t];
        Array.Copy(x0, 0, output, 0, half * t);
        System.Numerics.Tensors.TensorPrimitives.Subtract(z.AsSpan(half * t, half * t), m, output.AsSpan(half * t, half * t));
        return output;
    }
}
