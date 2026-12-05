# Position Encoding and Embedding

Also called: Frequency Modulation, Ray-Space Embedding, Skeleton-Relative Encoding, Random Offset Annealed Fourier Encoding, Low-Frequency/High-Frequency Neural Fields

## Overview
Position Encoding and Embedding transforms low-dimensional input coordinates (position $\mathbf{x}$ and view direction $\mathbf{d}$) into high-dimensional feature spaces to enable neural networks to approximate high-frequency functions and recover fine scene details [S1, unofficial]. It addresses the spectral bias problem where standard MLPs struggle to learn high-frequency signals [G]. This family is distinguished from its siblings, such as [Frequency-Modulated Position Encoding](15897-frequency-modulated-position-encoding.md) and [Random Offset Annealed Fourier Encoding](18686-random-offset-annealed-fourier-encoding.md), by its focus on the input-space transformation mechanism itself, rather than the network architecture or optimization loop [G].

## Shared principles
The family builds on the canonical architecture described in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

## Subtopics

### [Frequency-Modulated Position Encoding](15897-frequency-modulated-position-encoding.md)
Frequency-Modulated Position Encoding (FM-PE) transforms input spatial coordinates and view directions into high-dimensional representations for point-based radiance field optimization. It provides fine-grained basis function support for frequency modulation by narrowing the encoding interval compared to standard NeRF positional encoding. The method uses a geometric progression with base $\sqrt{2}$ (exponents $0, 0.5, \dots, L-1$) for the lower frequencies.

### [Neural Light Fields with Ray-Space Embedding](17616-neural-light-fields-with-ray-space-embedding.md)
Neural Light Fields with Ray-Space Embedding is a view synthesis method that maps 4D ray parameters directly to integrated radiance, enabling rendering with a single network evaluation per pixel. It distinguishes itself from NeRF by avoiding hundreds of volume rendering samples per ray, instead using a ray-space embedding network to re-map input coordinates into an interpolable latent space that facilitates the registration of rays observing the same 3D points.

### [Ray-Space Embedding Network with Local Affine Transformation](18128-ray-space-embedding-network-with-local-affine-transformation.md)
This method is a neural light field representation that uses a ray-space embedding network to predict local affine transformations for color computation, enabling view-dependent effects and multi-view consistency without explicit geometry. It sets itself apart from its siblings by explicitly learning a local linear approximation of the view-dependent radiance field via affine parameters, rather than relying solely on high-frequency positional encoding or feature-based interpolation. It builds on [Position Encoding and Embedding](18459-position-encoding-and-embedding.md) by applying it to ray-space coordinates within a subdivided voxel grid.

### [Skeleton-Relative Encoding](18148-skeleton-relative-encoding.md)
Skeleton-Relative Encoding transforms query locations and view directions relative to a skeleton before determining color and opacity, incorporating domain knowledge of body part linkage. It sets itself apart from standard Position Encoding by explicitly mapping world coordinates into local bone-relative coordinate systems, thereby handling articulated motion and preserving piece-wise rigidity.

### [Position Encoding](18204-position-encoding.md)
Position Encoding (PE) transforms low-frequency coordinate representations into high-frequency information using sine and cosine functions, increasing dimensionality to help deep networks approximate high-frequency functions and prevent the loss of high-frequency spatial information. It sets itself apart from siblings like [Random Offset Annealed Fourier Encoding](18686-random-offset-annealed-fourier-encoding.md) by using a deterministic, hierarchical geometric progression of frequencies rather than random sampling, ensuring the network receives information at multiple scales simultaneously [G].

### [Random Offset Annealed Fourier Encoding](18686-random-offset-annealed-fourier-encoding.md)
Random Offset Annealed Fourier Encoding (ROAFE) is a positional encoding scheme that maps 3D coordinates to a higher-dimensional vector using Fourier basis functions modified by random Gaussian offsets and an annealing schedule. It solves the optimization landscape issues of standard NeRF encoding, specifically axis-alignment and striping artifacts, by breaking the alignment of frequency bands and gradually introducing high-frequency information. It is distinguished from standard NeRF encoding by the addition of random offsets $R_k$ and the annealing weight $w_k(\alpha)$, and from BARF/Nerfies by the explicit inclusion of these random offsets to rotate frequency bands.

### Low-Frequency Only Neural Radiance Field
- **Definition**: A neural field that uses only low-frequency positional encoding to model rough geometry. It is designed to interpolate smoothly and avoid overfitting in few-shot settings, serving as a regularizer for a subsequent high-frequency field [S1, unofficial].
- **Step**: The framework consists of two stages: first, train a low-frequency only ray-based field to predict depth (not color) for each ray; second, use this field to supervise/regularize a high-frequency added point-based field for fine details [S1, unofficial]. During inference, the low-frequency only ray-based field predicts a depth value for each ray instead of colors, allowing it to be trained easier by fitting a low-frequency smooth signal [S1, unofficial].
- **Layout**: The low-frequency field is ray-based (adapted from LFN [43]), taking ray parameters as input. The high-frequency field is point-based, taking 3D coordinates as input [S1, unofficial].
- **Comparison**: Unlike standard NeRF which uses high-frequency PE for both geometry and appearance, this method separates rough geometry (low-freq, ray-based) from fine details (high-freq, point-based) [S1, unofficial].

### NeRF with mipNeRF-style sampling and hashtable encoding
- **Definition**: A NeRF training configuration that integrates mipNeRF-style sampling with a hashtable-based positional encoding to improve rendering quality at lower resolutions and reduce stair-stepping artifacts [S2].
- **Step**: 1. Append the diagonalised variance to the sample position [S2]. 2. Feed blurred training samples into the network [S2]. 3. Use swish activations instead of relu [S2]. 4. Add a final layernorm before the last MLP layer [S2].
- **Parameter**: hashtable size: 220; hashtable levels: 12; samples: 64 × 64; MLP depth: 2; MLP width: 64; MLP width viewdir: 32; Proposal MLP depth: 2; Proposal MLP width: 64; sample dilation: 0.001; activation type: swish; density activation: squareplus [75]; density bias: −5; batch size: 16384; weight decay: 5 × 10−5; optimizer: adamw; lr init: 2 × 10−3; lr final: 4 × 10−5; warmup steps: 2048; max steps: 40000; charb padding: 0.001; distortion loss mult: 0.01; blur σmax: 12.0 [S2].
- **Pitfall**: The ceiling is not well captured by the NeRF due to a lack of data in the input video, which can cause policy failures if the robot looks upward [S2].
- **Usage**: Used in the NeRF2Real pipeline for sim2real transfer of vision-guided bipedal motion skills [S2].

### High-Frequency Added Neural Radiance Field
- **Definition**: A neural field equipped with high-frequency positional encoding that models fine details and extrapolates periodic patterns in unobserved regions, regularized by the low-frequency field [S1, unofficial].
- **Step**: After the low-frequency field is trained, the high-frequency field is trained to fit the details. The low-frequency field's output (geometry/depth) is used to supervise the high-frequency field [S1, unofficial].
- **Pitfall**: Blindly increasing the frequency of Positional Encoding (P.E.) leads to overfitting when the reconstruction problem is highly underconstrained (e.g., few-shot images), resulting in erroneous geometry [S1, unofficial].
- **Comparison**: Low-frequency only fields generate smooth interpolation but fail to extrapolate high-frequency periodic signals [S1, unofficial]. High-frequency added fields can adapt to periodic patterns but bring high-frequency interpolation artifacts if used alone [S1, unofficial].

## Background
Positional Encoding is a critical factor that brings the impressive performance of NeRF, mapping low-dimensional coordinates to high-dimensional space to better recover scene details [S1, unofficial]. The method was later extended to address few-shot view synthesis by harnessing low-frequency neural fields to regularize high-frequency ones, conducting regularization in the input space (signal frequency) rather than the output space (rendered images) [S1, unofficial]. This approach allows for effective few-shot view synthesis on both static and dynamic scenes [S1, unofficial].

## Sources
[S1] Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis, https://doi.org/10.48550/arxiv.2303.08370, fetched 2026-10-29 (unofficial)
[S2] NeRF2Real: Sim2real Transfer of Vision-guided Bipedal Motion Skills using Neural Radiance Fields, https://doi.org/10.1109/icra48891.2023.10161544, fetched 2026-10-29
