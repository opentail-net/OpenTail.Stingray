namespace OpenTail.Stingray.Diffusion.KandinskyImageSR;

/// <summary>Projects a single channel-last latent image into row-major Flash patch tokens.</summary>
internal sealed class KandinskyFlashPatchEmbedding
{
    private readonly int _patchHeight;
    private readonly int _patchWidth;
    private readonly int _channels;
    private readonly int _hidden;
    private readonly float[] _weight;
    private readonly float[] _bias;

    internal KandinskyFlashPatchEmbedding(int patchHeight, int patchWidth, int channels, int hidden,
        float[] weight, float[] bias)
    {
        if (patchHeight <= 0 || patchWidth <= 0 || channels <= 0 || hidden <= 0)
            throw new ArgumentOutOfRangeException(nameof(patchHeight), "Patch and channel dimensions must be positive.");
        int patchValues = checked(patchHeight * patchWidth * channels);
        if (weight.Length != checked(hidden * patchValues) || bias.Length != hidden)
            throw new ArgumentException("Patch embedding tensor lengths do not match the configured dimensions.");
        _patchHeight = patchHeight;
        _patchWidth = patchWidth;
        _channels = channels;
        _hidden = hidden;
        _weight = weight;
        _bias = bias;
    }

    /// <summary>
    /// Input is [height, width, channels]. Upstream flattens each input patch in
    /// [patch row, patch column, channel] order before applying the linear layer.
    /// </summary>
    internal float[] Forward(ReadOnlySpan<float> latents, int height, int width)
    {
        if (height <= 0 || width <= 0 || height % _patchHeight != 0 || width % _patchWidth != 0)
            throw new ArgumentOutOfRangeException(nameof(height), "Latent dimensions must be positive multiples of the patch dimensions.");
        if (latents.Length != checked(height * width * _channels))
            throw new ArgumentException("Latent length does not match the channel-last image dimensions.", nameof(latents));

        int tokenHeight = height / _patchHeight;
        int tokenWidth = width / _patchWidth;
        int patchValues = checked(_patchHeight * _patchWidth * _channels);
        float[] tokens = new float[checked(tokenHeight * tokenWidth * _hidden)];
        for (int row = 0; row < tokenHeight; row++)
        for (int column = 0; column < tokenWidth; column++)
        for (int output = 0; output < _hidden; output++)
        {
            float sum = _bias[output];
            int weightOffset = output * patchValues;
            for (int patchRow = 0; patchRow < _patchHeight; patchRow++)
            for (int patchColumn = 0; patchColumn < _patchWidth; patchColumn++)
            {
                int latentOffset = ((row * _patchHeight + patchRow) * width + column * _patchWidth + patchColumn) * _channels;
                for (int channel = 0; channel < _channels; channel++)
                    sum += latents[latentOffset + channel] * _weight[weightOffset++];
            }
            tokens[(row * tokenWidth + column) * _hidden + output] = sum;
        }
        return tokens;
    }
}
