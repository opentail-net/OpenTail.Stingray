# CosyVoice 2 CLI

The native CosyVoice 2 pipeline accepts separate LLM, flow and HiFT safetensors, a Qwen text tokenizer directory, and optional ONNX helpers for reference conditioning. The `cosyvoice` engine selects version 2 for a safetensors LLM and version 3 for a GGUF.

```powershell
stingray tts --engine cosyvoice -m C:\models\cosyvoice2_llm.safetensors `
  --tokenizer C:\models\cosyvoice2-tokenizer `
  --cosy-flow C:\models\cosyvoice2_flow.safetensors `
  --cosy-hift C:\models\cosyvoice2_hift.safetensors `
  --cosy-campplus C:\models\campplus.onnx `
  --cosy-speech-tokenizer C:\models\cosyvoice_speech_tokenizer_v2.onnx `
  --ref-audio C:\voices\reference.wav --ref-text "Exact reference transcript." `
  -t "Hello world, this is a speech test." -o output.wav --backend cpu
```

The tokenizer directory contains `vocab.json`, `merges.txt` and `tokenizer_config.json` from the official CosyVoice2-0.5B CosyVoice-BlankEN directory. The ONNX helpers may be supplied explicitly or found beside the checkpoint using the existing resolver.

On 2026-12-26, the CosyVoice 2 frontend was aligned with the official 8 kHz mel limit and ESPnet relative positions. The vocoder was corrected to use the symmetric convolutions and source downsampling of the upstream `HiFTGenerator`. The causal generator is used by CosyVoice 3.

On the local Ryzen 5700G, the same reference-conditioned narration improved from 1.248 to 4.471 predicted UTMOS after the vocoder correction. This is one automated estimate on one clip, not a listening review. The reference WAV and its exact transcript remain recommended. Unconditioned output and other languages have not been verified in this pass.
