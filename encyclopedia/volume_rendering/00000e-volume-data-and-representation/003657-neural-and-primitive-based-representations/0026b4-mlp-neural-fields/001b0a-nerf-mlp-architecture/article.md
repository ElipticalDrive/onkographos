# NeRF MLP Architecture

Also called: Mildenhall et al, NeRF MLP, Neural Radiance Field (NeRF) MLP, standard NeRF network

## Overview
The NeRF MLP Architecture is a multi-layer perceptron (MLP) that maps 3D spatial coordinates and viewing directions to volume density and view-dependent color, serving as the core implicit representation for Neural Radiance Fields [S1, S2, S3]. It solves the problem of representing complex 3D scenes as continuous functions by decomposing the output into a view-independent density field and a view-dependent color field, enabling high-fidelity novel view synthesis through differentiable volume rendering [S2][S11, unofficial]. It sets itself apart from its siblings by explicitly enforcing multiview consistency through a two-branch structure where density depends only on position, while color depends on both position and direction, a design choice that prevents the network from hallucinating geometry to explain angular color variations [S2, S13].

## How it works
The architecture implements the function $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\mathbf{c}, \sigma)$, where $\mathbf{x} = (x, y, z)$ is the 3D spatial location, $\mathbf{d}$ is the 3D Cartesian unit vector representing the viewing direction (derived from spherical coordinates $(\theta, \phi)$), $\mathbf{c} = (r, g, b)$ is the emitted color, and $\sigma$ is the volume density [S2][S11, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   Position $\mathbf{x} \in \mathbb{R}^3$ [S2].
    *   Viewing direction $\mathbf{d} \in \mathbb{R}^3$ (unit vector) [S2].
    *   Both inputs are typically passed through a positional encoding function $\gamma(\cdot)$ before entering the MLP [S2][S12, unofficial].
*   **Outputs**:
    *   Volume density $\sigma \in \mathbb{R}$ (scalar) [S2].
    *   Color $\mathbf{c} \in \mathbb{R}^3$ (RGB vector) [S2].

### Data Structures and Layout
The network consists of two main components: a position MLP (density backbone) and a direction MLP (color head) [S2][S12, unofficial].

**1. Positional Encoding**
Inputs are expanded using Fourier features (positional encoding) [S2][S18, unofficial]:
$$ \gamma(\mathbf{v}) = [\mathbf{v}, \sin(2^0 \pi \mathbf{v}), \cos(2^0 \pi \mathbf{v}), \dots, \sin(2^{L-1} \pi \mathbf{v}), \cos(2^{L-1} \pi \mathbf{v})] $$
*   For position $\mathbf{x}$: $L_{pos} = 10$, resulting in an input dimension $D_{pos} = 3 \times (1 + 2 \times 10) = 63$ [S12, S18, unofficial].
*   For direction $\mathbf{d}$: $L_{dir} = 4$ (or 6 in some implementations [S18, unofficial]), resulting in an input dimension $D_{dir} = 3 \times (1 + 2 \times 4) = 27$ (or 39) [S12, S18, unofficial].

**2. Position MLP (Density Backbone)**
*   **Layers**: 8 fully-connected (linear) layers [S2][S12, unofficial].
*   **Width**: 256 channels per layer [S2][S12, unofficial].
*   **Activation**: ReLU for all hidden layers [S2][S12, unofficial].
*   **Skip Connections**: The original encoded position input $\gamma(\mathbf{x})$ is concatenated to the output of the 5th layer (index 4, 0-indexed) before the 6th layer [S2][S12, S18, unofficial].
    *   Layer 0: Input $D_{pos} \rightarrow 256$ [S2][S12, unofficial].
    *   Layers 1-3: Input $256 \rightarrow 256$ [S2][S12, unofficial].
    *   Layer 4: Input $256 + D_{pos} \rightarrow 256$ (concatenation occurs here) [S2][S12, unofficial].
    *   Layers 5-7: Input $256 \rightarrow 256$ [S2][S12, unofficial].
*   **Output Heads**:
    *   **Density Head**: A linear layer mapping the output of layer 7 (256 channels) to 1 channel. The output is passed through a ReLU activation to ensure $\sigma \ge 0$ [S2][S18, unofficial]. Some implementations use a softplus activation with a shift: $\sigma = \text{softplus}(h - 1)$ to encourage sparsity [S9, unofficial].
    *   **Feature Head**: A linear layer mapping the output of layer 7 (256 channels) to 256 channels. This produces the intermediate feature vector $\mathbf{e}$ [S2][S12, unofficial].

**3. Direction MLP (Color Head)**
*   **Input**: Concatenation of the feature vector $\mathbf{e}$ (256 dims) and the encoded direction $\gamma(\mathbf{d})$ ($D_{dir}$ dims) [S2][S12, unofficial].
*   **Layers**: 1 fully-connected layer [S2][S12, unofficial].
*   **Width**: 128 channels [S2][S12, unofficial].
*   **Activation**: ReLU [S2][S12, unofficial].
*   **Output Layer**: A linear layer mapping 128 channels to 3 channels (RGB) [S2][S18, unofficial].
*   **Activation**: Sigmoid to clamp color values to $[0, 1]$ [S2][S18, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, num_frequencies):
        super().__init__()
        self.num_frequencies = num_frequencies

    def forward(self, x):
        # x shape: (..., 3)
        # Output shape: (..., 3 * (1 + 2 * num_frequencies))
        freq_bands = 2.0 ** torch.arange(self.num_frequencies, device=x.device).float() * math.pi
        # Expand x to (..., 3, 1) and freq_bands to (1, 1, num_freq)
        x = x.unsqueeze(-1)
        x = x * freq_bands.view(1, 1, -1)
        x_sin = torch.sin(x)
        x_cos = torch.cos(x)
        x_sin = x_sin.view(*x.shape[:-2], -1)
        x_cos = x_cos.view(*x.shape[:-2], -1)
        return torch.cat([x.squeeze(-1), x_sin, x_cos], dim=-1)

class NeRFMLP(nn.Module):
    def __init__(self, pos_freqs=10, dir_freqs=4, hidden_dim=256, skip_layer=4):
        super().__init__()
        self.pos_enc = PositionalEncoding(pos_freqs)
        self.dir_enc = PositionalEncoding(dir_freqs)
        
        # Calculate input dimensions
        self.pos_in_dim = 3 * (1 + 2 * pos_freqs)
        self.dir_in_dim = 3 * (1 + 2 * dir_freqs)
        
        # Position MLP (Density Backbone)
        # Layer 0
        self.fc0 = nn.Linear(self.pos_in_dim, hidden_dim)
        # Layers 1-3
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        # Layer 4 (with skip connection)
        self.fc4 = nn.Linear(hidden_dim + self.pos_in_dim, hidden_dim)
        # Layers 5-7
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        self.fc6 = nn.Linear(hidden_dim, hidden_dim)
        self.fc7 = nn.Linear(hidden_dim, hidden_dim)
        
        # Output heads from layer 7
        self.sigma_head = nn.Linear(hidden_dim, 1)
        self.feature_head = nn.Linear(hidden_dim, hidden_dim)
        
        # Direction MLP (Color Head)
        # Input: hidden_dim (features) + dir_in_dim (direction)
        self.fc_color = nn.Linear(hidden_dim + self.dir_in_dim, hidden_dim // 2)
        self.color_head = nn.Linear(hidden_dim // 2, 3)
        
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, d):
        """
        x: (N, 3) spatial coordinates
        d: (N, 3) viewing directions
        """
        # 1. Positional Encoding
        x_enc = self.pos_enc(x)
        d_enc = self.dir_enc(d)
        
        # 2. Position MLP
        h = self.fc0(x_enc)
        h = self.relu(h)
        
        h = self.fc1(h)
        h = self.relu(h)
        
        h = self.fc2(h)
        h = self.relu(h)
        
        h = self.fc3(h)
        h = self.relu(h)
        
        # Skip connection at layer 4
        h = torch.cat([h, x_enc], dim=-1)
        h = self.fc4(h)
        h = self.relu(h)
        
        h = self.fc5(h)
        h = self.relu(h)
        
        h = self.fc6(h)
        h = self.relu(h)
        
        h = self.fc7(h)
        h = self.relu(h)
        
        # 3. Output Heads
        sigma_raw = self.sigma_head(h)
        sigma = self.relu(sigma_raw) # Ensure non-negative density
        
        features = self.feature_head(h)
        
        # 4. Direction MLP
        color_input = torch.cat([features, d_enc], dim=-1)
        color_h = self.fc_color(color_input)
        color_h = self.relu(color_h)
        color = self.sigmoid(self.color_head(color_h))
        
        return sigma, color
```

### Parameters and Typical Values
*   **Hidden Dimension ($W$)**: 256 [S2][S12, unofficial].
*   **Number of Position Layers ($D$)**: 8 [S2][S12, unofficial].
*   **Positional Encoding Frequencies ($L_{pos}$)**: 10 [S12, S18, unofficial].
*   **Directional Encoding Frequencies ($L_{dir}$)**: 4 [S12, unofficial] or 6 [S18, unofficial].
*   **Skip Connection Layer**: 4 (0-indexed) [S2][S12, S18, unofficial].
*   **Color Head Width**: 128 [S2][S12, unofficial].
*   **Weight Initialization**: Weights initialized uniformly in $[-1/\sqrt{out\_features}, 1/\sqrt{out\_features}]$, biases to 0 [S18, unofficial].

### Edge Cases and Pitfalls
*   **View Independence**: The network must enforce that density $\sigma$ is predicted solely from position $\mathbf{x}$, not direction $\mathbf{d}$, to ensure multiview consistency [S2, S13].
*   **Density Non-Negativity**: Density must be non-negative. This is achieved via ReLU or softplus activation on the density head output [S2][S9, S18, unofficial].
*   **Color Clamping**: Color values must be in $[0, 1]$. This is achieved via Sigmoid activation on the color head output [S2][S18, unofficial].
*   **High-Frequency Representation**: Direct input of raw coordinates leads to poor high-frequency reconstruction. Positional encoding is essential [S2].
*   **Initialization Sparsity**: Using softplus with a shift ($\sigma = \text{softplus}(h - 1)$) helps initialize the network to be sparse, which can aid training [S9, unofficial].

## Subtopics

### [Unbounded inward-facing scene parameterization](957-unbounded-inward-facing-scene-parameterization.md)
Parameterizes unbounded 3D scenes into a bounded coordinate space to enable the use of voxel grids or hash encodings.

### [Position-Only NeRF Field](1253-position-only-nerf-field.md)
Omits the viewing direction input to reduce model size and training time, trading view-dependent accuracy for efficiency.

### [Tiny NeRF](1275-tiny-nerf.md)
Compresses voxel-based NeRFs using DCT and quantization.

### [MLPRender_Fea](2414-mlprender-fea.md)
Separates feature extraction from view-dependent color decoding.

### [View-Dependent MLP](2444-view-dependent-mlp.md)
Replaces the small view-dependent bottleneck with a larger MLP to better express view-dependent effects.

### [NeUDF Network Architecture](3732-neudf-network-architecture.md)
Represents geometry as an Unsigned Distance Field (UDF) and color separately.

### [InstantNGP Network Architecture](5049-instantngp-network-architecture.md)
Replaces positional encoding with multiresolution hash encoding for fast training.

### [Neural Depth Fields (NeDF)](21101-neural-depth-fields-nedf.md)
Maps a ray to the distance to the surface intersection.

### Recursive Neural Field
A sub-network $F_{\Phi_i}$ that takes its parent branch's output $y_{p_i}$ and viewing direction $d$ as inputs, and predicts color $c_i$, density $\sigma_i$, uncertainty $\delta_i$, and a latent vector $y_i$ [S27]. The root sub-network $F_{\Phi_1}$ takes the query coordinate $(x, y, z)$ as $y_{p_i}$ [S27]. The sub-network consists of an MLP module, a Branch module, and an Out module [S27]. The Branch module predicts uncertainty $\delta_i$, forwards low uncertainty points to the Out module, and distributes high uncertainty points to different sub-networks based on distances to $k_i$ cluster centers [S27]. The Out module decodes features into $c_i$ and $\sigma_i$ [S27].

### VFR Network Architecture
Uses a Multiresolution Hash Grid (MHG) for feature representation [S28]. The Color NN consists of a Spatial MLP (2 layers, 256 hidden neurons) and a Directional MLP (4 layers, 256 hidden neurons) with a bottleneck feature size of 256 and GELU activation [S28].

### CT-NeRF Network Architecture
Follows the BARF approach and uses a single 8-layer MLP network with a width of 128 [S29, unofficial].

### Soft Zero-Skipping Gate
A component added to the MLP to ensure that a feature compressed to 0 translates to a zero density in the 3D space [S30]. It applies a differentiable gate $\hat{g}(v)$ to the MLP decoder output $M(v)$ to enforce $\hat{M}(0) = 0$ [S30]. The gate is defined as $\hat{g}(v) = \tanh(\alpha \cdot \|v\|_2)$, where $\alpha$ controls the steepness of the transition [S30]. $\alpha$ is scheduled: $10^4$ for epochs $< 1000$, $10^5$ for epochs $\ge 1000$ [S30]. A hard gate causes abrupt changes and zero gradients, preventing effective pruning via ADMM, whereas the soft gate allows smooth transitions [S30].

### DoubleField Network
A joint implicit function $f_{db}$ represented by MLPs that fits both a surface field and a radiance field simultaneously, conditioned on pixel-aligned image features [S31]. The function is $f_{db}(x, d, \phi(x, I)) = (s, \sigma, c)$, where $x$ is the query point, $d$ is the viewing direction, $\phi(x, I)$ are pixel-aligned image features, $s$ is the surface field, $\sigma$ is the density field, and $c$ is the texture field [S31]. The architecture uses a shared MLP ($E_{db}$) to produce a double embedding $e_{db}$ from positional encoding $\gamma(x)$ and image features $\phi(x, I)$ [S31]. A Geometry MLP ($E_g$) takes $e_{db}$ to output $s$ and $\sigma$, and a Texture MLP ($E_c$) takes $e_{db}$ and $d$ to output $c$ [S31].

## Operating characteristics
*   **Time Complexity**: Rendering takes approximately 30 seconds per frame on a V100 for 1008x756 resolution [S2].
*   **Memory Complexity**: The model size is small (e.g., 5 MB for weights) compared to voxel-based methods, but requires storing the network weights and potentially large datasets of rays for training [S2].
*   **Strengths**: High-quality novel view synthesis, compact representation, differentiable rendering allows optimization from images alone [S2].
*   **Limitations**: Slow training and rendering, requires known camera poses, struggles with unbounded scenes without parameterization, and can produce floaters or artifacts if view-dependent capacity is insufficient [S1, S2].

## Background
The NeRF MLP Architecture was introduced by Mildenhall et al. in the paper "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" (ECCV 2020) [S1, S2]. It represents a scene as a continuous 5D function mapping spatial coordinates and viewing directions to volume density and color, approximated by a fully-connected MLP [S2]. The architecture was designed to overcome the limitations of discrete volumetric representations and CNN-based methods by providing a compact, high-fidelity implicit representation [S2]. It has become the foundational architecture for many subsequent NeRF variants and neural rendering methods [S3].

## Sources
[S1] Efficient View Synthesis with Neural Radiance Distribution Field, https://doi.org/10.1109/iccv51070.2023.01696, fetched 2026-10-26
[S2] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S3] ScanNeRF: a Scalable Benchmark for Neural Radiance Fields, https://doi.org/10.1109/wacv56688.2023.00088, fetched 2026-10-26
[S4] Non-line-of-Sight Imaging via Neural Transient Fields, https://doi.org/10.1109/tpami.2021.3076062, fetched 2026-10-26
[S5] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S6] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S7] yenchenlin/nerf-pytorch, https://github.com/yenchenlin/nerf-pytorch, fetched 2026-10-26 (unofficial)
[S8] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S9] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S10] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S11] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S12] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S13] 3D volumetric rendering with NeRF - Keras, https://keras.io/examples/vision/nerf/, fetched 2026-10-26
[S14] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S15] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S16] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
[S17] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S18] charan2598/NeRF-PyTorch, https://github.com/charan2598/NeRF-PyTorch, fetched 2026-10-27 (unofficial)
[S19] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S20] sr-bang/NeRF, https://github.com/sr-bang/NeRF, fetched 2026-10-27 (unofficial)
[S21] asheibanifard/EndtoEndCompression, https://github.com/asheibanifard/EndtoEndCompression, fetched 2026-10-27 (unofficial)
[S22] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S23] MultiPlaneNeRF: Neural radiance field with non-trainable representation, https://doi.org/10.1016/j.eswa.2025.127350, fetched 2026-10-29
[S24] NeuMan: Neural Human Radiance Field from a Single Video, https://doi.org/10.1007/978-3-031-19824-3_24, fetched 2026-10-29
[S25] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
[S26] MELON: NeRF with Unposed Images in SO(3), https://doi.org/10.1109/3dv62453.2024.00084, fetched 2026-10-30
[S27] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S28] PDF Volume Feature Rendering for Fast Neural Radiance Field Reconstruction, https://papers.neurips.cc/paper_files/paper/2023/file/ce182e31662883d4decc84a0255335b6-Paper-Conference.pdf, fetched 2026-10-27
[S29] CT-NeRF: Incremental Optimizing Neural Radiance Field and Poses with Complex Trajectory, https://doi.org/10.48550/arxiv.2404.13896, fetched 2026-10-26 (unofficial)
[S30] HollowNeRF: Pruning Hashgrid-Based NeRFs with Trainable Collision Mitigation, https://doi.org/10.1109/iccv51070.2023.00322, fetched 2026-10-26
[S31] DoubleField: Bridging the Neural Surface and Radiance Fields for High-fidelity Human Reconstruction and Rendering, https://doi.org/10.1109/cvpr52688.2022.01541, fetched 2026-10-29
