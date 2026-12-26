# Conditional Radiance Field Architecture
## Overview
Conditional Radiance Field Architecture extends the standard Neural Radiance Field (NeRF) by conditioning the network's output on external latent codes, enabling the representation of multiple distinct scenes or variations within a single model [S1, S2]. It sets itself apart from sibling methods like [GRAF](8539-graf.md) by utilizing local conditioning or specific architectural bottlenecks for efficient feature caching and editing [S1, S2].
## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D spatial coordinates $\mathbf{x}$, viewing direction $\mathbf{v}$, and one or more latent codes (e.g., shape code $\mathbf{c}_{shape}$, color code $\mathbf{c}_{color}$, or local latent code $w_{ij}$) [S1, S2].
*   **Outputs:** Density $\sigma$ and appearance/color $\mathbf{c}$ (or appearance $a$) [S2].

**Data Structures:**
*   **Latent Codes:** Vectors of varying dimensions depending on the variant (e.g., 8-dimensional for color branch caching [S1], or $w_{ij}$ for local conditioning [S2]).
*   **Modulated Linear Layers:** Linear layers with parameters conditioned on latent codes [S2].
*   **Feature Buffers:** Cached intermediate features, particularly at bottleneck layers [S1].

**Algorithm Steps:**
1.  **Latent Code Processing:** If using a global generator, map a global latent code $z$ to an intermediate non-linear latent space using a mapping network consisting of normalization followed by three linear layers with LeakyReLU activations [S2]. If using local conditioning, retrieve the local latent code $w_{ij}$ corresponding to the spatial region [S2].
2.  **Network Forward Pass with Conditioning:** Embed the input point $\mathbf{x}$ and direction $\mathbf{v}$ [G]. When injecting a shape or color code into a layer, pass the code through a linear layer with ReLU nonlinearity and concatenate the output with the layer's input [S1]. In locally conditioned variants, condition each modulated linear layer with $w_{ij}$ [S2]. Use skip connections to feed the shape code and embedded input points into the fusion shape network and the very beginning of the network [S1]. Pass features through a bottleneck layer to reduce dimensionality, enabling computationally feasible feature caching [S1].
3.  **Output Generation:** The network outputs density $\sigma$ and appearance/color [S2]. Threshold occupancy values $\sigma$ using a softplus function instead of a standard ReLU to ensure stable training [S2]. Apply a sigmoid activation to bound the final output [S2].
4.  **Volumetric Rendering:** Sample $N$ points along the ray (typically 64 samples per ray [S2]). Evaluate the conditioned network at each point. Accumulate color and density using the standard volume rendering equation $\hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i$ [G], where $\sigma_i$ is density, $\delta_i$ is step size, $\mathbf{c}_i$ is color, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is transmittance [G]. If generating images, upsample the resulting feature map with refinement blocks until the desired resolution is achieved [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def softplus(x):
    return math.log(1.0 + math.exp(x))

def linear_relu(x, w, b):
    return max(0.0, sum(wi * xi for wi, xi in zip(w, x)) + b)

def embed(x, v):
    return [xi + vi for xi, vi in zip(x, v)]

def concatenate(a, b):
    return a + b

def conditional_nerf_forward(x, v, latent_code, w, b):
    embedded_input = embed(x, v)
    if latent_code is not None:
        injected_code = linear_relu(latent_code, w, b)
        embedded_input = concatenate(embedded_input, injected_code)
    # Forward pass through network layers with skip connections and bottleneck [S1, S2]
    features = embedded_input
    sigma = features
    color = features
    sigma = softplus(sigma)
    color = sigmoid(color)
    return sigma, color

def render_ray(x_start, direction, t_min, t_max, num_samples=64):
    color_accum = [0.0, 0.0, 0.0]
    transmittance = 1.0
    delta = (t_max - t_min) / num_samples
    for i in range(num_samples):
        t = t_min + i * delta
        point = [x_start[j] + direction[j] * t for j in range(3)]
        sigma, color = conditional_nerf_forward(point, direction, latent_code=None, w=[], b=[])
        alpha = 1.0 - math.exp(-sigma * delta)
        contribution = [transmittance * alpha * c for c in color]
        color_accum = [color_accum[j] + contribution[j] for j in range(3)]
        transmittance *= (1.0 - alpha)
    return color_accum
```

**Parameters:**
*   **Samples per ray:** 64 [S2].
*   **Modulated Linear Layer Channels:** 128 [S2].
*   **Feature Map Resolution:** 32×32 for 64×64 images; 64×64 for 128×128 images [S2].
*   **Color Branch Input Dimension:** 8-dimensional vector (cached during editing) [S1].

**Edge Cases and Pitfalls:**
*   **Color Inconsistency:** Using only one training view per instance causes color inconsistency across rendered views, addressed by regularizing view dependence with self-consistency losses [S1].
*   **Computational Cost:** Sampling higher resolution feature maps directly yields higher quality but incurs significantly higher computational cost compared to sampling at low resolution and applying refinement blocks [S2].
## Subtopics

### [Hybrid Updates for Editing](15974-hybrid-updates-for-editing.md)
Hybrid Updates for Editing targets specific network components for updates to balance efficiency and accuracy during user interaction. It updates only specific layers (later layers) and latent codes, avoiding the slowness of updating all weights and the low quality of updating only latent codes. This achieves significant computational speed-up.

### [Conditional Radiance Field Editing](15977-conditional-radiance-field-editing.md)
Conditional Radiance Field Editing modifies a trained conditional radiance field by freezing the coarse network and optimizing only the fine network $F_{fine}$ and its associated latent codes. It solves efficient, targeted scene manipulation, requiring only 100 optimization iterations at a learning rate of $10^{-2}$.

### [Network with Shared Branch](15980-network-with-shared-branch.md)
A modular conditional radiance field architecture that incorporates a shape branch shared across object instances to capture part semantics and improve shape reconstruction accuracy. It sets itself apart from sibling methods like CodeNeRF, which learns separate embeddings for each instance, by enforcing an inductive bias that encourages a common representation across different objects of the same class. This shared structure enhances shape editing consistency and generalization.

### [GSN Model Architecture Components](16659-gsn-model-architecture-components.md)
GSN decomposes a scene into many independent locally conditioned radiance fields to improve generative performance over global conditioning methods like GRAF. It distinguishes itself by using modulated linear layers in the generator and a local latent code representation $W \in \mathbb{R}^{c \times s \times s}$, whereas GRAF uses global conditioning with standard linear layers and $\pi$-GAN uses modulated sine layers.

### [Generative Vertex-based Radiance Fields](19577-generative-vertex-based-radiance-fields.md)
VeRi3D is a generative radiance field method that maps 3D points to color and density using the $K$ nearest SMPL vertices and their local coordinate systems, enabling free control over camera pose, human pose, shape, and part-level editing. It differs from surface-based warping methods (which suffer from ghosting artifacts due to inaccurate mapping) and blend-weight-field methods (which struggle to generalize to out-of-distribution poses) by using fixed SMPL skinning weights and individual local coordinate systems for each point.

### Locally Conditioned Radiance Field Network
A neural radiance field network that maps 3D coordinates and view directions to appearance $a$ and occupancy $\sigma$, conditioned on local latent codes $w_{ij}$ to represent multiple distinct radiance fields [S2]. It mimics the original NeRF architecture but swaps fixed linear layers for modulated linear layers conditioned on $w_{ij}$ (128 channels) [S2]. During rendering, occupancy $\sigma$ is thresholded with softplus instead of ReLU for stable training [S2]. Feature maps are upsampled with refinement blocks to the desired resolution (32×32 for 64×64 images, 64×64 for 128×128 images) [S2]. Sampling higher resolution feature maps directly yields higher quality but higher cost [S2].

### Convolutional Shading
A post-processing step that converts duplex features and view directions to per-pixel colors in image space using a small receptive field CNN [S3]. It increases the correlation of samples by considering neighboring local geometry positions $x_i$ whose projection $K(Rx_i + t)$ lies in a local window around the pixel location, where $R$ is camera pose, $t$ is translation, and $K$ is the intrinsic matrix [S3]. This resolves spatial artifacts caused by limited sampling of the duplex field [S3]. The CNN uses 2–3 layers with a 2×2 kernel [S3]. It is implemented in two rendering passes, one per layer, executed in a pixel-parallel way [S3]. The WebGL version uses 8-dimensional features and removes the final convolution layer compared to the CUDA version (which uses 20-dimensional features and 3 layers) [S3].

### Audio-Driven Neural Radiance Fields
An audio-driven neural radiance field that maps audio features to a conditioning feature for the radiance field MLP, providing explicit control over rigid head pose [S4, unofficial]. It employs two separate radiance fields: one for the head and one for the torso [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples per ray (typically 64 [S2]) and the depth of the network. Local conditioning adds overhead for latent code retrieval and modulation [S2].
*   **Memory Complexity:** Reduced by the bottleneck layer enabling feature caching [S1].
*   **Performance:** Feature caching enables efficient editing [S1]. Convolutional shading allows real-time rendering on WebGL with reduced feature dimensions (8D vs 20D) [S3].
*   **Strengths:** Enables multi-scene representation, editing, and generative capabilities [S1, S2].
*   **Limitations:** Higher computational cost for high-resolution feature map sampling [S2]. Potential for color inconsistency with single-view training [S1].
## Background
Conditional Radiance Field Architectures emerged as an extension of Neural Radiance Fields (NeRF) to support generative modeling and multi-instance representation [S1, S2]. The architecture builds on the differentiable rendering principles of NeRF [G] but incorporates mechanisms like modulated linear layers and latent code injection to condition the output on external variables [S1, S2].
## Sources
[S1] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S2] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
[S3] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
[S4] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
