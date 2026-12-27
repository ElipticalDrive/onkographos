# rvqcodec

A compact **residual vector quantization (RVQ)** audio codec in Python. It turns
waveforms into short sequences of integer tokens and back, which is exactly the
representation an audio language model wants to consume and generate.

The core is pure **NumPy** and installs with no compiled dependencies. An
optional **PyTorch** backend adds a differentiable RVQ module for training
codebooks with gradient descent. Everything is offline-first and deterministic.

```text
waveform ──STFT──► complex frames ──► real features ──► RVQ ──► integer codes
                                                                     │
waveform ◄──ISTFT── complex frames ◄── real features ◄── RVQ ◄───────┘
```

## Features

- **Residual VQ** with any number of quantizer stages and power-of-two codebooks
- **Variable bitrate on decode** — drop trailing quantizers to trade quality for size, no re-encode
- **Streaming** encode/decode that is numerically equivalent to the batch path
- **Compact bitstream** container (`.rvq`) with a self-describing header
- **Objective metrics** — SNR, SI-SDR, log-spectral distance, codebook perplexity
- **Dependency-free WAV I/O** built on the standard library
- **Optional PyTorch backend** for trainable codebooks (straight-through estimator)

## Install

```bash
pip install -e .          # core (NumPy only)
pip install -e ".[dev]"   # + tests / lint / type-check
pip install -e ".[torch]" # + the differentiable backend
```

## Quickstart

```python
import numpy as np
from rvqcodec import Codec, CodecConfig

sr = 16000
corpus = [0.4 * np.sin(2 * np.pi * f * np.arange(sr) / sr) for f in (196, 220, 262)]

config = CodecConfig(sample_rate=sr, n_quantizers=8, codebook_size=1024)
codec = Codec.fit(corpus, config)          # learn codebooks from representative audio

x = corpus[0]
codes = codec.encode(x)                     # (n_quantizers, n_frames) int array
y = codec.decode(codes, length=len(x))      # reconstruct the waveform
low = codec.decode(codes, n_quantizers=2, length=len(x))  # ~1/4 the bitrate
```

The codec is *fitted on your audio*: reconstruction fidelity then scales smoothly
with the number of quantizers you decode.

## Command line

```bash
rvqcodec train  --input wavs/ --output codec.npz --n-quantizers 8 --codebook-size 1024
rvqcodec encode --codec codec.npz --input clip.wav --output clip.rvq
rvqcodec decode --codec codec.npz --input clip.rvq --output out.wav
rvqcodec info   clip.rvq
```

## Bitrate

The nominal bitrate is `frame_rate × n_quantizers × log2(codebook_size)`. For a
16 kHz signal with `hop_length=128`, 8 quantizers and a 1024-entry codebook that
is `125 × 8 × 10 = 10 kbps`; decoding two quantizers drops it to 2.5 kbps.

```python
config.bitrate_kbps      # 10.0
```

## Documentation

- [Architecture](docs/architecture.md) — how the pieces fit together
- [Usage guide](docs/usage.md) — fitting, encoding, streaming, bitrate control
- [Design notes](docs/design-notes.md) — why the STFT front end, the quality/bitrate tradeoff
- [API reference](docs/api-reference.md) — the public surface

## License

MIT — see [LICENSE](LICENSE).
