# MLPRender_Fea

Also called: MLP Render with Features, MLP Render with Feature Encoding

## Overview
MLPRender_Fea is a neural rendering module that predicts RGB color from input features, view directions, and optional positional encodings using a Multi-Layer Perceptron (MLP) [S3, S8, unofficial]. It solves the problem of view-dependent appearance modeling by mapping high-dimensional input vectors to color space, typically applying positional encoding to features and view directions while leaving raw positions unencoded [S8, unofficial]. It sets itself apart from its parent [NeRF MLP Architecture](910-nerf-mlp-architecture.md) by explicitly separating the feature extraction (often from a grid or other representation) from the view-dependent color decoding, allowing the MLP to focus on shading and material properties rather than spatial interpolation [S3, S8, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `features`: A tensor of shape `(batch, num_samples, inChanel)` representing pre-computed scene features (e.g., from a voxel grid, triplane, or image-based extractor) [S3, S8, unofficial].
  - `viewdirs`: A tensor of shape `(batch, num_samples, 3)` representing the viewing direction for each sample point [S3, S8, unofficial].
  - `feape`: Integer, number of positional encoding frequencies for features. Default: 0 [S3, S8, unofficial].
  - `viewpe`: Integer, number of positional encoding frequencies for view directions. Default: 6 [S3, S8, unofficial].
- **Outputs:**
  - `rgb`: A tensor of shape `(batch, num_samples, 3)` containing the predicted RGB color values, normalized to $[0, 1]$ via sigmoid [S3, S8, unofficial].

**Data Structures:**
The MLP consists of 3 sequential linear layers [S8, unofficial].
- **Layer 1:** Input dimension $in\_mlpC$, Output dimension $featureC$ [S8, unofficial].
- **Layer 2:** Input dimension $featureC$, Output dimension $featureC$ [S8, unofficial].
- **Layer 3:** Input dimension $featureC$, Output dimension 3 [S8, unofficial].
- **Activation:** ReLU after Layer 1 and Layer 2. Sigmoid after Layer 3 [S8, unofficial].
- **Bias Initialization:** The bias of the final layer (Layer 3) is initialized to 0 [S3, S8, unofficial].

**Input Dimension Calculation:**
The input dimension $in\_mlpC$ is calculated based on the raw features, raw view directions, and their positional encodings [S8, unofficial]:
$$ in\_mlpC = (3 + 2 \cdot viewpe \cdot 3) + (3 + 2 \cdot feape \cdot 3) + inChanel $$
Note: The term $(3 + 2 \cdot feape \cdot 3)$ implies that positional encoding is applied to a 3D representation of the features, or the code assumes features are 3D for the purpose of expansion, while `inChanel` is added separately [S8, unofficial]. In some implementations, if `feape` is 0, this term is just 3 [S8, unofficial].

**Numbered Steps:**
1. Initialize an input list `indata` with `[features, viewdirs]` [S3, unofficial].
2. If `feape > 0`, compute positional encoding of `features` with size `feape` and append to `indata` [S3, S8, unofficial].
3. If `viewpe > 0`, compute positional encoding of `viewdirs` with size `viewpe` and append to `indata` [S3, S8, unofficial].
4. Concatenate all tensors in `indata` along the last dimension to form `mlp_in` [S3, S8, unofficial].
5. Pass `mlp_in` through the MLP sequence:
   - $h_1 = \text{ReLU}(\text{Linear}_1(mlp\_in))$ [S8, unofficial]
   - $h_2 = \text{ReLU}(\text{Linear}_2(h_1))$ [S8, unofficial]
   - $rgb_{raw} = \text{Linear}_3(h_2)$ [S8, unofficial]
6. Apply sigmoid activation to $rgb_{raw}$ to obtain final RGB output: $rgb = \sigma(rgb_{raw})$ [S3, S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MLPRender_Fea(nn.Module):
    def __init__(self, inChanel, viewpe=6, feape=0, featureC=128):
        super().__init__()
        self.inChanel = inChanel
        self.viewpe = viewpe
        self.feape = feape
        self.featureC = featureC
        
        # Calculate input dimension based on [S8, unofficial]
        self.in_mlpC = (3 + 2 * viewpe * 3) + (3 + 2 * feape * 3) + inChanel
        
        self.mlp = nn.Sequential(
            nn.Linear(self.in_mlpC, featureC),
            nn.ReLU(),
            nn.Linear(featureC, featureC),
            nn.ReLU(),
            nn.Linear(featureC, 3)
        )
        
        # Initialize bias of the final layer to 0 [S3, S8, unofficial]
        nn.init.constant_(self.mlp[-1].bias, 0)

    def forward(self, features, viewdirs):
        indata = [features, viewdirs]
        
        if self.feape > 0:
            indata.append(positional_encoding(features, self.feape))
        if self.viewpe > 0:
            indata.append(positional_encoding(viewdirs, self.viewpe))
            
        mlp_in = torch.cat(indata, dim=-1)
        rgb = self.mlp(mlp_in)
        rgb = torch.sigmoid(rgb)
        return rgb

def positional_encoding(x, embedding_size):
    """
    Apply sinusoidal positional encoding to input tensor.
    x: tensor of shape (..., D)
    embedding_size: int L
    """
    out = [x]
    for i in range(embedding_size):
        freq = 2 ** i
        out.append(torch.sin(freq * x))
        out.append(torch.cos(freq * x))
    return torch.cat(out, dim=-1)
```

**Edge Cases and Pitfalls:**
- **Bias Initialization:** The bias of the final layer must be initialized to 0 to prevent initial color bias [S3, S8, unofficial].
- **Feature Dimension Assumption:** The input dimension formula assumes a 3D expansion for features when `feape > 0`, which may differ from implementations where features have arbitrary channel dimensions [S8, unofficial].

## Subtopics

### [NeRF with Per-Image Embeddings](2484-nerf-with-per-image-embeddings.md)
NeRF with Per-Image Embeddings (also known as GLO) learns a global, camera-specific feature vector for each input image to account for per-image photometric variations (such as lighting changes or white balance differences). It sets itself apart from standard NeRF variants by injecting these learned embeddings into the color prediction MLP, effectively neutralizing photometric variation during training to produce a consistent, photometrically averaged reconstruction at test time. Unlike Stable View Synthesis (SVS), which modifies scene brightness to explain camera variation, GLO learns a dedicated embedding per image.

### [Volume Radiance Network](2576-volume-radiance-network.md)
The Volume Radiance Network is a neural rendering module that predicts color from input features and view directions using a Multi-Layer Perceptron (MLP). It builds on [MLPRender_Fea](2414-mlprender-fea.md) by applying positional encoding to features and view directions, but not to positions.

### [Linear Feature Decoder with Learned Color Basis](3352-linear-feature-decoder-with-learned-color-basis.md)
This method replaces the nonlinear Multi-Layer Perceptron (MLP) decoder used in hybrid neural rendering models with a white-box linear decoder that uses spatially-localized features as coefficients for a learned basis to describe view-dependent color and density. It sets itself apart from its parent [MLPRender_Fea](2414-mlprender-fea.md) by explicitly modeling view dependence through a learned basis rather than a black-box MLP. This approach enables adaptivity for scenes with variable appearance and avoids the limited expressivity of spherical harmonic decoders.

### [Hybrid View-dependent Color Modeling](5083-hybrid-view-dependent-color-modeling.md)
Hybrid View-dependent Color Modeling predicts RGB color by combining a precomputed feature voxel grid with a shallow Multi-Layer Perceptron (MLP). It solves the trade-off between the slow convergence of pure neural fields and the limited expressivity of static voxel grids. Unlike its sibling [NeRF with Per-Image Embeddings](2484-nerf-with-per-image-embeddings.md) which uses global latent codes, or [Volume Radiance Network](2576-volume-radiance-network.md) which may use deeper networks, this method explicitly separates view-independent diffuse color storage (in the grid) from view-dependent specular/color variation (in the MLP).

### [Neural Texture Decoder](6704-neural-texture-decoder.md)
The Neural Texture Decoder is a convolutional neural network that generates a 3D volumetric feature map from a latent input vector, serving as the final synthesis step in neural texture-based rendering pipelines. It differs from MLP-based decoders by operating on 3D voxel grids to preserve volumetric structure. It builds on [MLPRender_Fea](2414-mlprender-fea.md) [G].

### [Color Network Architecture](7200-color-network-architecture.md)
The Color Network Architecture is a Multi-Layer Perceptron (MLP) module that predicts the radiance (RGB color) of a scene point given its spatial position, viewing direction, and learned feature representations. It solves the problem of view-dependent appearance modeling by mapping high-dimensional input vectors to color space, typically applying positional encoding to position and view direction while leaving raw position or other features unencoded depending on the specific variant. It differs from sibling methods by its specific structural choices, such as the omission of positional encoding for position in the base NeRF MLP or the use of specific layer widths and activation functions like ReLU and Sigmoid.

### [Neural BRDF and Geometry Decoding](8139-neural-brdf-and-geometry-decoding.md)
Neural BRDF and Geometry Decoding maps learned scene appearance features to physically plausible material properties, surface normals, and RGB colors using distinct Multi-Layer Perceptrons (MLPs). It solves the problem of disentangling geometry and appearance in neural radiance fields by explicitly predicting BRDF parameters and normals alongside color, enabling accurate relighting and normal estimation. It differs from sibling methods like [NeRF with Per-Image Embeddings](2484-nerf-with-per-image-embeddings.md) by focusing on per-point material decoding rather than global image-level biases, and from [Linear Feature Decoder with Learned Color Basis](3352-linear-feature-decoder-with-learned-color-basis.md) by using non-linear MLPs for explicit BRDF and normal outputs rather than linear basis mixing.

### [MLPRender_Fea_WeakView](10541-mlprender-fea-weakview.md)
MLPRender_Fea_WeakView is a neural rendering module that predicts RGB color from input features and view directions using a Multi-Layer Perceptron (MLP) with Gaussian positional encoding applied to features and view directions, but not positions. It builds on the parent module [MLPRender_Fea](2414-mlprender-fea.md) by explicitly processing view directions alongside features through a dedicated encoding and concatenation step.

### [Gaussian Activated Radiance Fields Render](10546-gaussian-activated-radiance-fields-render.md)
Gaussian Activated Radiance Fields Render (GaRF_Render) is a neural rendering module that predicts RGB color from input features and view directions using a Multi-Layer Perceptron (MLP) with Gaussian activation applied to the feature and view direction branches. It builds on [MLPRender_Fea](2414-mlprender-fea.md) by applying Gaussian kernels to the encoded inputs before the MLP, distinguishing it from sibling architectures that use standard activations or linear projections.

### [Output Activation & Time Encoding](16333-output-activation-time-encoding.md)
This module applies dataset-specific output constraints to neural features and encodes temporal inputs for dynamic scene representation. It maps latent feature vectors to valid RGB color ranges and handles time-varying scene appearance using either linear or sinusoidal time encoding.

### [RNR-Map Rendering (Decoding)](16535-rnr-map-rendering-decoding.md)
RNR-Map Rendering (Decoding) reconstructs an RGBD image from a 2D latent map by sampling latent codes along camera rays and converting them into locally conditioned radiance fields using modulation linear layers. It solves the problem of generalizable neural rendering by enabling image synthesis from arbitrary, unseen environments without per-scene optimization, distinguishing it from standard NeRF which requires continuous field optimization for each specific scene.

#### Volumetric Appearance Network Layout
- **Definition:** A layout variant for volumetric appearance networks [S10].
- **Step:** Compute normals by calculating normalized gradients of the SDFs using finite differences with $\epsilon = 10^{-4}$ [S10].
- **Layout:** Input includes encoded position, spherical harmonics encoding (degree 3) of view direction $v$, normal vector $n$ of rendered SDF, and geometric feature vector $z$ from k-SDF [S10]. Encoding uses trainable positional encoding from Rosu and Behnke [44] [S10]. MLP Structure: Three layers with 128, 128, and 64 features respectively [S10]. Activations: Hidden layers use GELU. Final layer applies Sigmoid activation to produce outputs in range $[0, 1]$ [S10]. Output Dimensions: 3 for RGB, 1 for transparency [S10].

#### MLP Opacity Regression
- **Definition:** A fusion ablation technique where opacity is regressed from an MLP using 8-dim feature vectors sampled from HexPlane, rather than being directly represented or fused [S11].
- **Comparison:** Using MLP to regress opacities substantially boosts results (PSNR, SSIM, LPIPS) for all designs but comes at the cost of slower rendering speeds [S11].

#### Gated Convolutions
- **Definition:** Introduction of gated convolutions to dynamically select features for each channel and spatial location, distinguishing pixels inside and outside holes and filtering out invalid features [S12].
- **Formula:** Output feature $F_{output}$ is computed as: $F_{output} = F_{input} + \phi(W_f \cdot F_{input}) \odot \sigma(W_g \cdot F_{input})$, where $W_f$ and $W_g$ are convolution filters, $\phi$ is ELU activation, and $\sigma$ is sigmoid function [S12].

#### Convolutional Shading Network
- **Definition:** A learnable convolutional neural network applied to screen-space feature buffers to generate view-dependent RGB colors from neural radiance field features attached to mesh vertices [S13].
- **Parameter:** CUDA version positional encoding dimension for position and view direction: 10. WebGL version positional encoding dimension for view direction: 5; all other encoding dimensions: 0 [S13].
- **Layout:** 
  - CUDA architecture: Layer 1: 2DConv, kernel 3×3, stride (1,1), channels 256→256, activation ReLU [S13]. Layer 2: 2DConv, kernel 3×3, stride (1,1), channels 256→256, activation ReLU [S13]. Layer 3: 2DConv, kernel 1×1, stride (1,1), channels 256→3, activation Sigmoid [S13].
  - WebGL architecture: Layer 1: 2DConv, kernel 2×2, stride (1,1), channels 55→32, activation ReLU [S13]. Layer 2: 2DConv, kernel 2×2, stride (1,1), channels 32→3, activation Sigmoid [S13].
- **Code:** To ensure the CNN efficiency of the CUDA version, we use depthwise separable convolution [10] to avoid expensive computations [S13].

#### Color Prediction
- **Definition:** Predicts RGB color $\hat{c}$ for a 3D point $x$ and viewing direction $v$ using a second function $c_\theta$ [S14].
- **Step:** Compute 3D unit normal $\hat{n}$ as the analytical gradient of the SDF function. Compute feature vector $\hat{z}$ as the output of a second linear head of the SDF network (or via interp for dense grid) [S14]. Parameterize $c_\theta$ with a two-layer MLP [S14].

#### Color Feature Skip-Connection
- **Definition:** A parameter-free, lightweight skip-connection layer that mitigates diminished color vibrancy after passing through the MLP by blending the MLP prediction with the first four channels of the color feature interpreted as RGBA [S15, unofficial].
- **Step:** 1. Extract the first four channels of the color feature vector as RGBA [S15, unofficial]. 2. Compute the final RGB output as a blend of this RGBA feature and the MLP prediction [S15, unofficial].
- **Parameter:** The skip-connection is parameter-free [S15, unofficial].

#### Vision-language Decoder MLP
- **Definition:** A five-layer Multi-Layer Perceptron (MLP) used to decode features into vision-language outputs [S16, unofficial]. A multi-layer MLP used to predict vision-language features from scene grid features [S16, unofficial].
- **Step:** Pre-process training scenes from Sr3D, Nr3D, and ScanRefer following the Locate-3D method to obtain point and feature sets $\{X^k\}, \{Y^k\}$ [S16, unofficial]. Perform joint optimization using the vision-language feature loss, Adam optimizer with learning rate $10^{-3}$, processing 100 scenes at a time in batches of 10 scenes with up to 30,000 sampled points per scene for 40 epochs per chunk [S16, unofficial]. Pre-process 1114 training scenes from Sr3D, Nr3D, and ScanRefer following the Locate-3D protocol [S16, unofficial].
- **Parameter:** Hidden dimensions of the vision-language decoder MLP: 256, 256, 512, 512, 768. Optimizer: Adam (Kingma 2014). Learning rate for vision-language decoder training: $10^{-3}$ [S16, unofficial]. Epochs per chunk for vision-language decoder: 40 [S16, unofficial]. Training dataset: 1114 scenes total from Sr3D, Nr3D, and ScanRefer [S16, unofficial].
- **Layout:** Network architecture: five-layer MLP. Hidden dimensions: 256, 256, 512, 512, 768 [S16, unofficial].

## Operating characteristics
- **Time Complexity:** The MLP inference is $O(N \cdot D \cdot W)$, where $N$ is the number of samples, $D$ is the number of layers (3), and $W$ is the hidden dimension ($featureC$). This is efficient compared to deeper networks or spherical harmonic expansions [S8, unofficial].
- **Memory Complexity:** Memory usage is dominated by the feature storage (grid, triplane, etc.) and the MLP weights ($O(D \cdot W^2)$). The MLP itself is lightweight [S8, unofficial].
- **Measured Performance:** Not given in the sources [S8, unofficial].
- **Scaling:** Scales linearly with the number of samples and features. The use of positional encoding increases input dimensionality but allows the MLP to capture high-frequency details [S8, unofficial].
- **Strengths:** Decouples spatial feature storage from view-dependent shading, allowing for flexible feature sources (grids, images, etc.). Simple architecture with few parameters [S3, S8, unofficial].
- **Limitations:** Relies on the quality of the input features.
- **When to use:** When using hybrid neural rendering approaches where features are pre-computed or extracted from other representations (e.g., Triplanes, Voxels) [S3, unofficial][S7].
- **When not:** When a fully end-to-end differentiable field from raw coordinates is required (use [NeRF MLP Architecture](910-nerf-mlp-architecture.md) instead) [S2, unofficial].

## Background
- **Origin:** The MLPRender_Fea architecture is a component of hybrid neural rendering methods, where a neural field is combined with explicit feature representations. It is cited in works such as "Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction" [S1] and "Collaborative Neural Radiance Fields for Novel View Synthesis" [S8, unofficial].
- **History:** It evolved from the original NeRF MLP [S2, unofficial] by separating the feature extraction from the color prediction, allowing for more efficient rendering and integration with other neural representations like Triplanes [S7] or image-based features [S6].
- **Usage:** Used in various neural rendering pipelines for novel view synthesis, particularly in hybrid methods [S3, unofficial][S6, S7].

## Sources
[S1] Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_18, fetched 2026-10-26
[S2] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
[S3] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
[S4] AlbertAffectus/NeRF, https://github.com/AlbertAffectus/NeRF, fetched 2026-10-27 (unofficial)
[S5] YoujiaZhang/NeMF, https://github.com/YoujiaZhang/NeMF, fetched 2026-10-27 (unofficial)
[S6] Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur, http://arxiv.org/abs/2304.12652v1, fetched 2026-10-27
[S7] TriDF: Triplane-Accelerated Density Fields for Few-Shot Remote Sensing Novel View Synthesis, https://doi.org/10.1109/tgrs.2025.3643432, fetched 2026-10-30
[S8] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S9] PI-NeRF: A Partial-Invertible Neural Radiance Fields for Pose Estimation, https://doi.org/10.1145/3581783.3612590, fetched 2026-11-08
[S10] Volumetric Surfaces: Representing Fuzzy Geometries with Layered Meshes, https://doi.org/10.1109/cvpr52734.2025.01991, fetched 2026-10-26
[S11] HexPlane: A Fast Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.00021, fetched 2026-10-26
[S12] DGNR: Density-Guided Neural Point Rendering of Large Driving Scenes, https://doi.org/10.1109/tase.2024.3410891, fetched 2026-10-27
[S13] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
[S14] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26
[S15] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
[S16] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
