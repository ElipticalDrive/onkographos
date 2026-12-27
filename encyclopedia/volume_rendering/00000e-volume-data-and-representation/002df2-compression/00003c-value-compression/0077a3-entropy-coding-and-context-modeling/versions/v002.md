# Entropy Coding and Context Modeling
## Overview
Entropy Coding and Context Modeling maps decorrelated and quantized coefficient symbols to a binary bitstream with minimal redundancy [G]. It solves the problem of representing discrete data symbols using the fewest possible bits, approaching the Shannon entropy limit [G]. It is distinguished from its siblings by focusing on the statistical distribution of symbols rather than their spatial or transform-domain relationships; while [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) reduces redundancy by predicting values, and [Significance Maps and Bit-wise Encoding](5740-significance-maps-and-bit-wise-encoding.md) exploits hierarchical significance, this family relies on probability models (static or adaptive) to assign codewords [G].

## Shared principles
All methods in this family share the mechanism of mapping a sequence of input symbols $S = s_1, s_2, \dots, s_N$ to a binary string $B$ such that the expected length of $B$ is minimized [G]. The core principle is that symbols with higher probability of occurrence are assigned shorter codewords, while rare symbols are assigned longer codewords [G].
1. **Symbol Model:** The encoder maintains a probability model $P(s)$ for each symbol $s$ in the alphabet $\Sigma$. This model can be static (predefined) or adaptive (updated during encoding) [G].
2. **Codeword Assignment:** A mapping function $C: \Sigma \rightarrow \{0, 1\}^*$ assigns a unique binary string to each symbol. For prefix-free codes (e.g., Huffman), no codeword is a prefix of another, allowing unambiguous decoding [G].
3. **Bitstream Generation:** The input symbols are processed sequentially. For each symbol $s_i$, the corresponding codeword $C(s_i)$ is appended to the output bitstream [G].
4. **Decoding:** The decoder uses the same probability model and codeword mapping to parse the bitstream. It reads bits until a valid codeword is identified, outputs the corresponding symbol, and repeats [G].

## Subtopics

### [Significance Maps and Bit-wise Encoding](5740-significance-maps-and-bit-wise-encoding.md)
[Significance Maps and Bit-wise Encoding](5740-significance-maps-and-bit-wise-encoding.md) is a lossless compression technique that avoids the computational overhead of traditional entropy coders and Run-Length Encoding by explicitly tracking the significance of transform coefficients. It operates directly on the bit-level significance of wavelet coefficients, enabling rapid decoding without complex parsing logic. It is chosen when low decoding latency is critical and the data exhibits sparse significance patterns.

### [Burrows-Wheeler Transform](6541-burrows-wheeler-transform.md)
The [Burrows-Wheeler Transform](6541-burrows-wheeler-transform.md) is a reversible permutation scheme that re-sorts a block of data according to its local context, organizing it into a form that is highly compressible for subsequent entropy coding. It is distinguished from linear decorrelation transforms by rearranging symbol positions rather than changing values. Komma et al. [KFDB07] compared its compressibility against other transforms for volume data compression. It is chosen when data exhibits strong local context dependencies that can be exploited by reordering.

### [Entropy Coding](12536-entropy-coding.md)
Maps a sequence of input symbols to a binary string such that the expected length is minimized by assigning shorter codewords to more probable symbols [G]. In volume rendering and neural representations, this method follows transform and quantization steps, applying a 3D zigzag scan and differential coding to maximize zero-runs before final Huffman encoding. It is chosen when block-based decorrelation has already grouped similar frequencies together, maximizing run-length sparsity.

### [Rate-aware Compression for NeRF-based Volumetric Video](23799-rate-aware-compression-for-nerf-based-volumetric-video.md)
A compression framework for NeRF-based volumetric video that minimizes bitrate while maintaining rendering quality by using an implicit entropy model to predict voxel probability distributions based on spatial and temporal context. It differs from sibling methods like [Significance Maps and Bit-wise Encoding](5740-significance-maps-and-bit-wise-encoding.md) by employing a learned neural context model (MLP) to estimate continuous probability distributions for arithmetic coding, rather than static significance maps or block-based transforms. It is chosen when compressing neural radiance field representations where spatial-temporal correlation is high and traditional block transforms are inefficient.

### Spatial-Temporal Implicit Entropy Model
An on-the-fly learned autoregressive entropy model using a two-layer shallow MLP to estimate the bitrate of the explicit NeRF representation by incorporating spatial and temporal context information [S1]. It is trained for each frame of the NeRF model during the training stage, and the implicit entropy model is encoded into the bitstream so it can be decoded and used on the decoder side [S1]. For a voxel $V_{i,j,t}$ in the quantized representation, it uses spatially adjacent and causally decoded voxels as spatial context information, denoted as $\hat{V}_{i,j,t}$ (spatial) [S1]. It uses the voxel from the previous frame at the same relative spatial location as temporal context information, denoted as $\hat{V}_{i,j,t}$ (temporal), specifically $\hat{V}_{|x-i| \leq 1, |y-j| \leq 1, t-1}$ [S1]. The temporal and spatial context information are concatenated to predict the distribution parameters [S1].

## Background
The spatial-temporal implicit entropy model for NeRF-based volumetric video was introduced to address the non-differentiability of entropy coding during training, enabling on-the-fly rate estimation [S1]. General entropy coding techniques like Huffman coding were introduced by David A. Huffman in 1952 [G]. The Burrows-Wheeler Transform was introduced by Burrows and Wheeler in 1994 [G]. In volume rendering, these methods compress the output of transform-based codecs to reduce storage and bandwidth requirements for streaming and archival [S1].

## Sources
[S1] Rate-aware Compression for NeRF-based Volumetric Video, https://doi.org/10.1145/3664647.3680970, fetched 2026-10-27
