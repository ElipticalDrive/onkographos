# Fourier Positional Encoding

Also called: Fourier Features, Sinusoidal Encoding, Sinusoidal Embedding, Fourier Feature Mappings, Fourier Feature Embedding, Sinusoidal Positional Encoding, Fourier Feature Positional Encoding, Positional Encoding (Mildenhall et al, 2020)

## Overview
Fourier Positional Encoding (FPE) maps low-dimensional input coordinates (such as 3D spatial positions or 2D viewing directions) into a higher-dimensional feature space using a deterministic sequence of sinusoidal functions at exponentially increasing frequencies [S1][S2, unofficial][S7]. It solves the problem of spectral bias in Multi-Layer Perceptrons (MLPs), where ReLU-based networks inherently prioritize smooth, low-frequency signals and fail to capture high-frequency scene details from raw coordinates [S7][S25, unofficial]. Unlike [Uncertainty-Aware SIREN](10449-uncertainty-aware-siren.md), which incorporates uncertainty estimates into the field representation, FPE is a fixed (or optionally learned) input transformation that lifts the query space to enable the MLP to represent fine geometric and appearance details [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A tensor of coordinates $x \in \mathbb{R}^{B \times D}$, where $B$ is the batch size and $D$ is the input dimensionality (typically $D=3$ for spatial position $\mathbf{p}$ or $D=2$ for viewing direction $\mathbf{d}$) [S1, S15].
- Output: A tensor $z \in \mathbb{R}^{B \times D_{out}}$, where $D_{out}$ is the encoded feature dimension [S4, S8, unofficial].

**Data Structures:**
- `freq_bands`: A 1D tensor of shape $(N_{freqs})$ containing frequency multipliers, which may be scaled by $2\pi$ in some implementations [S3, S16, unofficial].
- `embed_fns`: A list of callable functions that compute $\sin(x \cdot f)$ and $\cos(x \cdot f)$ for each frequency $f$ [S5, S21, unofficial].
- `embedded_samples`: An output tensor of shape $(B, D \cdot 2 \cdot N_{freqs})$ or $(B, D \cdot (2 \cdot N_{freqs} + 1))$ if the identity is included [S3, S4, unofficial].

**Numbered Steps:**
1. **Generate Frequencies:** Create the `freq_bands` tensor based on `num_freqs`, `max_freq_log2`, and `log_sampling` [S4, S5, unofficial].
2. **Initialize Embedding Functions:** Create an empty list `embed_fns` and set `out_dim = 0` [S5, S21, unofficial].
3. **Add Identity (Optional):** If `include_input` is True, append an identity function to `embed_fns` and increment `out_dim` by `input_dims` [S5, S21, unofficial].
4. **Add Sinusoidal Functions:** For each frequency $f$ in `freq_bands`:
   a. Append a sine function for $f$ to `embed_fns` [S21, S23, unofficial].
   b. Append a cosine function for $f$ to `embed_fns` [S21, S23, unofficial].
   c. Increment `out_dim` by `input_dims` for each appended function [S21, unofficial].
   *Note: Variables must be bound as default arguments in closures to avoid capturing the final loop value [S21, unofficial].*
5. **Apply Functions:** For the input tensor $x$, compute the output by concatenating the results of all functions in `embed_fns` along the last dimension [S17, S21, unofficial]:
   $$
   z = \text{concat}([fn(x) \text{ for } fn \text{ in } \text{embed\_fns}], \text{dim}=-1)
   $$

**Formulas:**
The encoding for a scalar input $p$ with $L$ frequency bands is defined as [S1][S9, S11, unofficial]:
$$
\gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p))
$$
If `log_sampling` is True, the frequency bands are generated as [S4, S16, unofficial]:
$$
f_k = 2^{k \cdot \frac{\text{max\_freq\_log2}}{N_{freqs}-1}} \quad \text{for } k \in [0, N_{freqs}-1]
$$
If `log_sampling` is False, frequencies are linearly spaced [S5, S16, unofficial]:
$$
f_k = 2^0 + \frac{k}{N_{freqs}-1} (2^{\text{max\_freq\_log2}} - 2^0) \quad \text{for } k \in [0, N_{freqs}-1]
$$
The total output dimension is [S4, S21, unofficial]:
$$
D_{out} = D \times (2 \cdot N_{freqs} + \mathbb{I}_{\text{include\_input}})
$$
where $\mathbb{I}$ is the indicator function (1 if true, 0 if false).

**Parameters:**
- `input_dims` ($D$): Dimensionality of the input vector (e.g., 3 for 3D coordinates) [S21, unofficial].
- `num_freqs` ($N_{freqs}$ or $L$): Number of frequency bands (or octaves), controlling the highest spatial frequency captured [S3, S19, unofficial]. Typical values: $L=10$ for position, $L=4$ for viewing direction in NeRF [S12, S30, unofficial].
- `log_sampling` (bool): If True, frequencies are spaced logarithmically (powers of 2); if False, linearly [S4, S5, unofficial]. Default: True [S5, S6, unofficial].
- `include_input` (bool): If True, the original input $x$ is concatenated to the encoded output [S4, S21, unofficial]. Default: True [S5, S8, unofficial].
- `omega0` (float): A global scaling factor for frequencies. Default: 1.0 [S4, S8, unofficial].
- `max_freq_log2` (float): The maximum frequency exponent. If `log_sampling` is True, the highest frequency is $2^{\text{max\_freq\_log2}}$ [S6, S16, unofficial].

**Edge Cases and Pitfalls:**
- **Lambda Closure Bug:** In Python, if `freq` is not bound as a default argument in the lambda (e.g., `lambda x: torch.sin(x * freq)`), all lambdas will capture the final value of `freq` from the loop [S21, unofficial].
- **Spectral Bias:** Without FPE, MLPs struggle to learn high-frequency details due to spectral bias [S7].
- **Overfitting:** High-dimensional FPE can cause the network to fit high-frequency noise if the radiance field is underconstrained, leading to poor generalization [S31, unofficial].
- **Parameter Cost:** FPE increases the input dimension significantly, requiring a larger MLP to achieve similar quality compared to sparse grid encodings like [Multiresolution Hash Encoding](2765-fourier-feature-networks.md) [S2, unofficial][S28].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def get_fourier_embedder(input_dims, num_freqs, max_freq_log2=10, log_sampling=True, include_input=True):
    """
    Creates a Fourier Positional Encoding function and returns the output dimension.
    """
    embed_fns = []
    out_dim = 0

    # Step 3: Add identity if requested
    if include_input:
        embed_fns.append(lambda x: x)
        out_dim += input_dims

    # Step 1: Generate frequencies
    if log_sampling:
        # Powers of 2 scaled by max_freq_log2
        freq_bands = 2.0 ** torch.linspace(0, max_freq_log2, num_freqs)
    else:
        # Linear spacing between 2^0 and 2^max_freq_log2
        freq_bands = torch.linspace(2.0 ** 0, 2.0 ** max_freq_log2, num_freqs)

    # Step 4: Add sinusoidal functions
    for freq in freq_bands:
        # Bind freq to default argument to avoid closure bug
        embed_fns.append(lambda x, f=freq: torch.sin(x * f))
        embed_fns.append(lambda x, f=freq: torch.cos(x * f))
        out_dim += input_dims

    def embed(x):
        # Step 5: Apply and concatenate
        # x shape: (..., input_dims)
        # We need to apply each function and concatenate along the last dim
        parts = [fn(x) for fn in embed_fns]
        return torch.cat(parts, dim=-1)

    return embed, out_dim

# Usage example:
# embed_fn, out_dim = get_fourier_embedder(input_dims=3, num_freqs=10, include_input=True)
# encoded_pos = embed_fn(positions)
```

## Subtopics

### [Off-Axis Positional Encoding](3503-off-axis-positional-encoding.md)
Off-Axis Positional Encoding is a feature representation technique for neural radiance fields that uses a large projection matrix $P$ to encode the shape of anisotropic Gaussians, allowing disambiguation of Gaussians with identical marginal distributions along basis axes. It solves the ambiguity where axis-aligned encodings produce identical features for distinct Gaussian shapes that share the same diagonal covariance elements. It differs from standard Fourier Positional Encoding by utilizing a non-identity basis matrix derived from the vertices of a twice-tessellated icosahedron to capture off-axis correlations, enabling accurate Kalman-like warping in the presence of highly anisotropic primitives.

### [Integrated Positional Encoding](5255-integrated-positional-encoding.md)
Integrated Positional Encoding (IPE) generalizes standard sinusoidal positional encoding by computing the expected value of the encoding over a 3D Gaussian distribution that approximates a camera pixel's conical frustum, rather than evaluating the encoding at a single point. This approach anti-aliases high-frequency features by shrinking dimensions where the frequency period is small relative to the interval size, effectively encoding the size and shape of the volume of space. Unlike its parent [Fourier Positional Encoding](1267-fourier-positional-encoding.md), which assumes point-wise evaluation, IPE accounts for ray width and interval length to represent each interval as a Gaussian distribution, and solves the jagged and discontinuous artifacts caused by discrete sampling at varying resolutions.

### [Integrated Positional Encoding (Diagonal Covariance)](12189-integrated-positional-encoding-diagonal-covariance.md)
Integrated Positional Encoding (Diagonal Covariance) computes the expected value of sinusoidal positional encodings when input coordinates are modeled as Gaussian random variables with diagonal covariance. It solves the aliasing problem in neural fields by integrating over the spatial uncertainty (ray thickness) represented by the variance. Unlike standard Fourier Positional Encoding, which treats inputs as point samples, this method accounts for the query's spatial extent and naturally suppresses high-frequency components when variance is large.

### [2D Positional Embedding](12829-2d-positional-embedding.md)
2D Positional Embedding maps 2D spatial coordinates to a higher-dimensional feature space using sine and cosine functions. It builds on [Fourier Positional Encoding](1267-fourier-positional-encoding.md) by specifically handling 2D grid or batched coordinate inputs common in vision tasks [G].

### [Frequency Annealing](13443-frequency-annealing.md)
Frequency Annealing is a training regularization strategy that progressively exposes high-frequency components of a [Fourier Positional Encoding](1267-fourier-positional-encoding.md) during optimization to stabilize convergence and prevent high-frequency artifacts. Unlike standard Fourier Positional Encoding which activates all frequency bands simultaneously, Frequency Annealing applies a time-dependent mask or window to the encoding frequencies, forcing the network to learn coarse, low-frequency structures before refining fine details. This coarse-to-fine approach mitigates the "noise manipulation" problem where high-frequency noise at initialization becomes difficult to converge, and prevents artifacts caused by naive frequency regularization in Gaussian Splatting.

### [Truncated Dynamic Low-pass Filter](14016-truncated-dynamic-low-pass-filter.md)
The Truncated Dynamic Low-pass Filter (TDLF) is a frequency masking strategy applied to positional encoding during the optimization of Neural Radiance Fields (NeRFs), specifically designed to prevent convergence to local optima in pose estimation tasks. Unlike standard Dynamic Low-pass Filters (such as BARF) which begin with zero frequency content, TDLF initializes the frequency threshold at a non-zero value, ensuring valid color information is available from the first iteration while still suppressing high-frequency details that cause instability. This coarse-to-fine approach allows for robust global localization in large-scale scenes where initial pose estimates may be inaccurate.

### [Rotary Position Embedding (RoPE)](15851-rotary-position-embedding-rope.md)
Rotary Position Embedding (RoPE) is a positional encoding method that modifies token representations using rotational transformations [G]. This article describes the 2D variant (RoPE2D), which applies 1D RoPE independently to split feature halves based on 2D spatial positions (y and x).

### [Conditional and Temporal Positional Encoding](17025-conditional-and-temporal-positional-encoding.md)
This family extends [Fourier Positional Encoding](1267-fourier-positional-encoding.md) to handle dynamic scenes, conditional generation, and temporal dynamics by incorporating time indices, latent codes, or attribute-specific displacements into the frequency basis [G]. It solves the problem of representing non-static 3D data or data conditioned on external inputs (such as text or time) where static spatial encoding fails to capture temporal evolution or semantic variations [G]. It differs from its parent by introducing explicit dependencies on time, deformation, or latent variables, rather than mapping static coordinates to a fixed frequency space [G].

### [Tri-Plane Positional Encoding](17482-tri-plane-positional-encoding.md)
Tri-Plane Positional Encoding (PET) is a neural surface reconstruction method that integrates frequency inductive biases into tri-plane representations to suppress high-frequency noise caused by the discrete nature of grid-based features. Unlike standard tri-planes which lack positional constraints, PET expands the 3D implicit function into a sum of trigonometric terms multiplied by 2D plane features, allowing an MLP to learn the coefficients directly. It sets itself apart from siblings like [Fourier Feature Networks](2765-fourier-feature-networks.md) by operating on 2D planar projections rather than 3D coordinates, and from [Off-Axis Positional Encoding](3503-off-axis-positional-encoding.md) by using orthogonal projections with specific windowed convolutions to avoid depth bleeding.

### [Self-Attention Convolutions](17500-self-attention-convolutions.md)
Self-Attention Convolutions (SAC) generate features across multiple frequency scales to complement positional encoding in neural surface reconstruction, specifically addressing discretization discontinuities and noise in tri-plane representations. Unlike static positional encodings that map coordinates to a fixed basis, SAC dynamically produces multi-frequency feature maps by applying self-attention mechanisms with varying window sizes, effectively smoothing noise while preserving high-frequency details.

### [Intrinsic Neural Fields Training Pipeline](18393-intrinsic-neural-fields-training-pipeline.md)
The Intrinsic Neural Fields Training Pipeline learns functions on discrete 2-manifolds by embedding surface points into the first $d$ eigenfunctions of the Laplace-Beltrami operator and predicting properties (e.g., RGB color) via a neural network. It differs from [Fourier Positional Encoding](1267-fourier-positional-encoding.md) by embedding points into the eigenfunctions of the Laplace-Beltrami operator rather than fixed-frequency trigonometric functions, adapting to the manifold's intrinsic geometry.

### [Standard and Baseline Fourier Encoding](21924-standard-and-baseline-fourier-encoding.md)
Standard and Baseline Fourier Encoding is a family of positional encoding methods that map low-dimensional input coordinates to a higher-dimensional feature space using fixed sinusoidal basis functions [G]. It serves as a deterministic baseline for neural fields and 3D Gaussian Splatting appearance modeling [G, S1]. It differs from [Fourier Feature Networks](2765-fourier-feature-networks.md) by using fixed, non-learned frequencies rather than random or learned projections [G].

### Scale Featurization
Scale Featurization is a method to provide scale information to the MLP by averaging and concatenating a featurized version of the downweighting factors $\omega_{j,\ell}$, ensuring features have consistent magnitude regardless of training progression [S34]. The featurized scale input is calculated as $(2 \cdot \operatorname{mean}_j(\downweight_{j, \ell}) - 1)\sqrt{\initval^2 + \stopgrad(\operatorname{mean}(\grid_\ell^2))}$, where $\downweight_{j, \ell}$ is the downweighting factor, $\initval$ is the initialization magnitude of $V_\ell$, and $\grid_\ell$ represents the values in $V_\ell$ [S34]. The result is scaled by the standard deviation of values in $V_\ell$, padded with $\initval$ to prevent zero values [S34]. A stop-gradient operator is applied to the mean of the squared grid values to prevent optimization from indirectly modifying the scale-feature via $V_\ell$ [S34]. The erf approximation $\operatorname{erf}(x) \approx \operatorname{sign}(x) \sqrt{1 - \exp(-(\frac{4}{\pi})x^2)}$ is used for speed, with no discernible impact on quality and only a marginal impact on performance [S34].

### Gated Positional Encoding (BARF)
Gated Positional Encoding (BARF) is a positional encoding scheme where higher frequency bands are multiplied by a time-dependent gating factor $\alpha(t)$ to gradually introduce high-frequency details during training [S35]. The encoding is $\gamma_{\text{BARF}}(x, t) = [x, \sin(2^0 \pi x), \cos(2^0 \pi x), \alpha(t)\sin(2^1 \pi x), \alpha(t)\cos(2^1 \pi x), \dots, \alpha(t)\sin(2^L \pi x), \alpha(t)\cos(2^L \pi x)]$ [S35]. The base frequency $x$ remains ungated, while frequencies $2^i$ for $i > 0$ are gated by $\alpha(t)$, which varies with training time $t$ [S35]. The number of frequency bands for the view-direction encoding is set to $L_d = 4$ [S35].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Requires a larger network (e.g., 8 hidden layers, 256 wide) compared to hash encoding to achieve similar quality, and trains slower [S2, unofficial][S28].
- **Strengths:** Continuous derivatives suitable for higher-order derivative computations (e.g., curvature regularization) [S13]. Does not suffer from gradient locality issues [S13].
- **Limitations:** High-dimensional encoding can lead to overfitting if underconstrained [S31, unofficial]. Lightweight architectures may struggle with the augmented input signal [S25, unofficial].

## Background
Fourier Positional Encoding was introduced in the NeRF paper (Mildenhall et al., ECCV 2020) [S9, S30, unofficial]. It was inspired by positional encoding in natural language processing (Vaswani et al., 2017) [S2, unofficial][S7]. It is widely used in neural radiance fields to encode the five dimensions of the spatiodirectionally varying light field (3D position and 2D viewing direction) [S2, unofficial][S28].

## Sources
[S1] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S2] Nvidia – learning representations of positions in a 3D scene [pdf], https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf, fetched 2026-10-26 (unofficial)
[S3] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S4] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S5] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S6] yenchenlin/nerf-pytorch, https://github.com/yenchenlin/nerf-pytorch, fetched 2026-10-26 (unofficial)
[S7] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S8] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S9] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S10] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S11] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S12] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S13] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
[S14] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)
[S15] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S16] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
[S17] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S18] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S19] mdmubarak/OctaNeRF, https://github.com/mdmubarak/OctaNeRF, fetched 2026-10-27 (unofficial)
[S20] suvadityamuk/NeRF-Experiments, https://github.com/suvadityamuk/NeRF-Experiments, fetched 2026-10-27 (unofficial)
[S21] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S22] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks | NVIDIA, https://www.youtube.com/watch?v=IfgeduMv_ns, fetched 2026-11-04 (unofficial)
[S23] YoujiaZhang/NeMF, https://github.com/YoujiaZhang/NeMF, fetched 2026-10-27 (unofficial)
[S24] brandonyzhao/rtnf, https://github.com/brandonyzhao/rtnf, fetched 2026-10-27 (unofficial)
[S25] On the Effectiveness of Weight-Encoded Neural Implicit 3D Shapes, https://doi.org/10.48550/arxiv.2009.09808, fetched 2026-10-27 (unofficial)
[S26] Deblurring Neural Radiance Fields with Event-driven Bundle Adjustment, https://doi.org/10.1145/3664647.3680569, fetched 2026-10-27
[S27] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S28] Instant Neural Graphics Primitives with a Multiresolution ..., https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Mueller22.pdf, fetched 2026-10-28
[S29] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S30] NeRF — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-NeRF_SOTA_Updated.html, fetched 2026-10-29 (unofficial)
[S31] Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis, https://doi.org/10.48550/arxiv.2303.08370, fetched 2026-10-29 (unofficial)
[S32] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S33] https://github.com/CPREgroup/CaSE-NeRF, fetched 2026-10-30 (unofficial)
[S34] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01804, fetched 2026-10-26
[S35] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
