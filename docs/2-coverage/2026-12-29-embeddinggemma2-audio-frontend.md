# EmbeddingGemma 2 audio frontend

The internal Gemma 4 frontend prepares mono PCM for the audio encoder. It resamples to 16 kHz, tracks valid tokens before padding to a 128-sample multiple, and produces frame-major 128-bin log-mel features. The default uses the Hugging Face additive floor. A separate clamp policy supports explicit llama.cpp comparisons.

The implementation and resampler are adapted from TensorSharp at bbf836269d45c4d3c405988fcce8beb1935a4c78 under BSD-3-Clause. The synthetic mel fixtures use an independent NumPy implementation of the Hugging Face frontend at 976e7a41c6615559f7a2ccb79fd5212c378b2c95. The clamp fixture changes only the logarithm floor. The resampling fixture contains selected cases from TensorSharp's torchaudio 2.11.0 reference run. The fixture metadata records the sources and tolerances.

The focused `Gemma4AudioPreprocessorTests` verify both mel policies, token counts at frame boundaries, torchaudio resampling, padding and invalid inputs. No real model inference was run for this slice. The audio encoder, model metadata validation and embedding integration remain separate work. The public text-only capability is unchanged.
