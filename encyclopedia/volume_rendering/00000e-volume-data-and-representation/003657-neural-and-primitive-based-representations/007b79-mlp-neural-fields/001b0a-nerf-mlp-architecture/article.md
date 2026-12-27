# NeRF MLP Architecture

Also called: Mildenhall et al, NeRF MLP, Neural Radiance Field (NeRF) MLP, standard NeRF network

## Overview
The NeRF MLP Architecture is a multi-layer perceptron (MLP) that maps 3D spatial coordinates and viewing directions to volume density and view-dependent color, serving as the core implicit representation in Neural Radiance Fields [S1, S2, S3]. It solves the problem of representing complex 3D scenes with high-frequency details by using positional encoding to map inputs to a higher-dimensional space, enabling the network to approximate high-frequency functions that standard MLPs struggle with [S2]. It sets itself apart from its siblings by enforcing a specific two-branch structure: a view-independent density branch and a view-dependent color branch, connected by a bottleneck feature vector and skip connections [S2][S12, unofficial].

## How it works
**Inputs and Outputs:**
The network $F_\Theta$ takes a 5D input vector consisting of a 3D spatial position $\mathbf{x} = (x, y, z)$ and a 3D viewing direction $\mathbf{d}$ (derived from spherical coordinates $(\theta, \phi)$) [S2]. The output is a scalar volume density $\sigma$ and a 3D RGB color vector $\mathbf{c} = (r, g, b)$ [S2].

**Data Structures and Layout:**
The architecture consists of two main components: a position MLP (density backbone) and a color MLP (view-dependent head) [S2][S12, unofficial].

1.  **Positional Encoding:** Inputs are expanded using a Fourier feature mapping (positional encoding) $\gamma(\cdot)$ [S2]. For an input $v$, the encoding is:
    $$ \gamma(v) = [\sin(2^0 \pi v), \cos(2^0 \pi v), \dots, \sin(2^{L-1} \pi v), \cos(2^{L-1} \pi v)] $$
    The standard configuration uses $L_{pos} = 10$ for position and $L_{dir} = 4$ for direction [S11, unofficial][S14]. This transforms the 3D position into a $3 \times (1 + 2 \times 10) = 63$-dimensional vector and the 3D direction into a $3 \times (1 + 2 \times 4) = 27$-dimensional vector [S11, S12, unofficial]. Note: Some implementations use $L_{dir}=6$ resulting in 39 dimensions [S18, unofficial].

2.  **Position MLP (Density Backbone):**
    *   **Layers:** 8 fully connected linear layers [S2].
    *   **Width:** 256 channels per layer [S2].
    *   **Activation:** ReLU for all layers except the final output layer [S2].
    *   **Skip Connections:** The original encoded position input $\gamma(\mathbf{x})$ is concatenated to the hidden state at layer index 4 (0-indexed, i.e., the 5th layer) [S2][S12, unofficial].
    *   **Output:** The final layer outputs two vectors:
        *   A scalar raw density $h_\sigma$.
        *   A 256-dimensional feature vector $\mathbf{e}$ [S2].

3.  **Color MLP (View-Dependent Head):**
    *   **Input:** The concatenation of the feature vector $\mathbf{e}$ (256 dims) and the encoded viewing direction $\gamma(\mathbf{d})$ (27 or 39 dims) [S2][S12, unofficial].
    *   **Layers:** 1 fully connected linear layer [S2].
    *   **Width:** 128 channels [S2].
    *   **Activation:** ReLU [S2].
    *   **Output Layer:** A final linear layer with no activation (or Sigmoid for clamping) outputs the 3D RGB color [S2][S12, unofficial].

**Formulas:**
The scene function is defined as:
$$ F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\mathbf{c}, \sigma) $$
where $\mathbf{x} \in \mathbb{R}^3$ and $\mathbf{d} \in \mathbb{R}^3$ is a unit vector [S2].

Density is computed from the position MLP output $h_\sigma$:
$$ \sigma = \text{ReLU}(h_\sigma) $$
Some implementations use a softplus activation with a shift for sparser initialization: $\sigma = \text{softplus}(h_\sigma - 1)$ [S9, unofficial].

Color is computed from the color MLP output:
$$ \mathbf{c} = \text{Sigmoid}(\text{MLP}_{rgb}([\mathbf{e}, \gamma(\mathbf{d})])) $$
The Sigmoid activation clamps color to $[0, 1]$ [S2][S18, unofficial].

**Parameters:**
*   **Hidden Layers (Position):** 8 [S2].
*   **Hidden Width (Position):** 256 [S2].
*   **Hidden Layers (Color):** 1 [S2].
*   **Hidden Width (Color):** 128 [S2].
*   **Positional Encoding Depth (Pos):** $L=10$ [S11, unofficial].
*   **Positional Encoding Depth (Dir):** $L=4$ [S11, unofficial] or $L=6$ [S18, unofficial].
*   **Skip Connection Index:** 4 [S2][S9, unofficial].
*   **Weight Initialization:** Weights initialized uniformly in $[-1/\sqrt{\text{out\_features}}, 1/\sqrt{\text{out\_features}}]$, biases to 0 [S18, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(v, num_encoding_functions=10):
    """
    Applies Fourier feature positional encoding to input v.
    v: list of floats (length 3 for pos, 3 for dir)
    num_encoding_functions: int, L
    Returns: list of floats, length 3 * (1 + 2 * L)
    """
    encoded = list(v)
    for i in range(num_encoding_functions):
        freq = 2 ** i * math.pi
        for val in v:
            encoded.append(math.sin(freq * val))
            encoded.append(math.cos(freq * val))
    return encoded

def relu(x):
    return max(0.0, x)

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def linear_layer(input_vec, weights, biases):
    """
    Performs a linear transformation: output = W * input + b
    input_vec: list of floats
    weights: list of lists (out_dim x in_dim)
    biases: list of floats (out_dim)
    Returns: list of floats
    """
    out_dim = len(biases)
    in_dim = len(input_vec)
    output = [0.0] * out_dim
    for j in range(out_dim):
        val = biases[j]
        for k in range(in_dim):
            val += weights[j][k] * input_vec[k]
        output[j] = val
    return output

def nerf_mlp_forward(x, d, pos_weights, pos_biases, color_weights, color_biases, 
                     pos_enc_len=10, dir_enc_len=4, skip_index=4, 
                     pos_hidden_dim=256, color_hidden_dim=128):
    """
    Forward pass for the standard NeRF MLP architecture.
    
    x: list of 3 floats (spatial coordinates)
    d: list of 3 floats (viewing direction)
    pos_weights: list of 8 weight matrices for the position MLP
    pos_biases: list of 8 bias vectors for the position MLP
    color_weights: list of 2 weight matrices for the color MLP (1 hidden, 1 output)
    color_biases: list of 2 bias vectors for the color MLP
    """
    # 1. Positional Encoding
    x_enc = positional_encoding(x, pos_enc_len)
    d_enc = positional_encoding(d, dir_enc_len)
    
    # 2. Position MLP (Density Backbone)
    h = list(x_enc)
    for i in range(8):
        # Linear transformation
        h = linear_layer(h, pos_weights[i], pos_biases[i])
        
        # Apply ReLU activation if not the last layer
        if i < 7:
            h = [relu(val) for val in h]
        
        # Skip connection: concatenate original encoded position at layer 4 (index 4)
        if i == skip_index:
            h = h + x_enc
            
    # 3. Extract Density and Feature Vector from last layer output
    # The last layer outputs [sigma_raw, feature_1, ..., feature_256]
    # Assuming the last linear layer has output_dim = 257 (1 for sigma + 256 for features)
    sigma_raw = h[0]
    feature_vec = h[1:]
    
    # Apply ReLU to density to ensure non-negativity
    sigma = relu(sigma_raw)
    
    # 4. Color MLP (View-Dependent Head)
    # Concatenate feature vector with encoded direction
    color_input = feature_vec + d_enc
    
    # First layer of color MLP (128 hidden units)
    h_color = linear_layer(color_input, color_weights[0], color_biases[0])
    h_color = [relu(val) for val in h_color]
    
    # Second layer of color MLP (3 output units: RGB)
    rgb_raw = linear_layer(h_color, color_weights[1], color_biases[1])
    
    # Apply Sigmoid to clamp color to [0, 1]
    color = [sigmoid(val) for val in rgb_raw]
    
    return sigma, color
```

## Subtopics

### [Unbounded inward-facing scene parameterization](957-unbounded-inward-facing-scene-parameterization.md)
This method parameterizes unbounded 3D scenes into a bounded coordinate space, mapping $[-\infty, \infty]^d$ to $[-2, 2]^d$ to enable the use of voxel grids or hash encodings that require finite bounds. It solves the problem where infinite coordinate values break bounded data structures or cause MLPs to fail to generalize to distant background geometry. It sets itself apart from standard normalization by preserving angular direction while non-linearly compressing radial distance, ensuring that points at infinity map to the boundary of the bounded space and that model capacity is allocated proportional to disparity (inverse distance). See [Unbounded inward-facing scene parameterization](957-unbounded-inward-facing-scene-parameterization.md).

### [Position-Only NeRF Field](1253-position-only-nerf-field.md)
A position-only NeRF field is an implicit neural representation that maps 3D spatial coordinates directly to volume density and color, omitting the viewing direction input to reduce model size and training time. Unlike the original NeRF architecture which uses a view-dependent MLP, this variant omits the viewing direction input to keep the model small enough to train quickly on a single scene. It serves as a simplified baseline for neural radiance fields, trading view-dependent accuracy for computational efficiency. See [Position-Only NeRF Field](1253-position-only-nerf-field.md).

### [Tiny NeRF](1275-tiny-nerf.md)
Tiny NeRF is a method for compressing voxel-based neural radiance fields by transforming voxel grids into the frequency domain via block-wise Discrete Cosine Transformation (DCT), pruning redundant coefficients, and quantizing the remaining values to low-bit integers. It addresses the high storage demand of voxel grid NeRFs (such as DVGO) by reducing model size by over 100x with minimal degradation in rendering quality or speed. Unlike standard spatial pruning which is limited by foreground-background ratios, Tiny NeRF exploits frequency-domain sparsity to achieve higher compression rates. See [Tiny NeRF](1275-tiny-nerf.md).

### [MLPRender_Fea](2414-mlprender-fea.md)
MLPRender_Fea is a neural rendering module that predicts RGB color from input features, view directions, and optional positional encodings using a Multi-Layer Perceptron (MLP). It solves the problem of view-dependent appearance modeling by mapping high-dimensional input vectors to color space, typically applying positional encoding to features and view directions while leaving raw positions unencoded. It sets itself apart from its parent [NeRF MLP Architecture](910-nerf-mlp-architecture.md) by explicitly separating the feature extraction (often from a grid or other representation) from the view-dependent color decoding, allowing the MLP to focus on shading and material properties rather than spatial interpolation. See [MLPRender_Fea](2414-mlprender-fea.md).

### [View-Dependent MLP](2444-view-dependent-mlp.md)
The View-Dependent MLP replaces the small view-dependent bottleneck in InstantNGP with a larger MLP to better express view-dependent effects and reduce floaters. It addresses the problem where insufficient bottleneck capacity forces the network to explain angular color variations by reconstructing spurious semi-transparent geometry near the camera. See [View-Dependent MLP](2444-view-dependent-mlp.md).

### [NeUDF Network Architecture](3732-neudf-network-architecture.md)
The NeUDF network architecture is a neural field method that represents 3D geometry as an Unsigned Distance Field (UDF) and color as a separate radiance field, using two distinct Multi-Layer Perceptrons (MLPs). It differs from standard NeRF by modeling unsigned distance rather than volume density, allowing for explicit surface extraction via the zero-level set of the UDF, and by decoupling geometry and appearance into separate networks. This approach builds on the principles of [NeuS](2444-view-dependent-mlp.md) and [IDR](2444-view-dependent-mlp.md) but specifically utilizes the UDF formulation to handle non-manifold geometries and occlusions without prior assumptions about surface intersections. See [NeUDF Network Architecture](3732-neudf-network-architecture.md).

### [InstantNGP Network Architecture](5049-instantngp-network-architecture.md)
InstantNGP is a neural field architecture designed to train Neural Radiance Fields (NeRF) in approximately 5 seconds by combining multiresolution hash encoding with customized hardware optimizations. It sets itself apart from its parent [NeRF MLP Architecture](910-nerf-mlp-architecture.md) by replacing the computationally expensive positional encoding with a learnable, sparse multiresolution hash grid, enabling interactive training speeds while maintaining high-quality reconstruction. Unlike standard NeRF MLPs which require hundreds of thousands of iterations, InstantNGP achieves convergence in roughly 20,000 iterations. See [InstantNGP Network Architecture](5049-instantngp-network-architecture.md).

### [Neural Depth Fields (NeDF)](21101-neural-depth-fields-nedf.md)
Neural Depth Fields (NeDF) is an implicit surface representation that maps a ray to the distance from its origin to the intersection point with an object's surface, enabling fast depth estimation and spatial occlusion computation for NeRF composition. It differs from standard NeRF depth regression by predicting a local distance parameter $\mu$ relative to a tangency point rather than the absolute depth, which avoids the impossibility of learning an infinite space and stabilizes training. See [Neural Depth Fields (NeDF)](21101-neural-depth-fields-nedf.md).

### Recursive Neural Field
A sub-network $F_{\Phi_i}$ that takes its parent branch's output $y_{p_i}$ and viewing direction $d$ as inputs, and predicts color $c_i$, density $\sigma_i$, uncertainty $\delta_i$, and a latent vector $y_i$ [S27]. Sub-network $F_{\Phi_i}$ consists of three main components: an MLP module, a Branch module, and an Out module. The MLP module includes two or more Linear layers. The Branch module predicts uncertainty $\delta_i$, forwards low uncertainty points to the Out module, and distributes high uncertainty points to different sub-networks based on distances to $k_i$ cluster centers. The Out module decodes features into $c_i$ and $\sigma_i$ [S27]. The function is defined as $F_{\Phi_i} : (y_{p_i}, d) \rightarrow (c_i, \sigma_i, y_i, \delta_i)$, where $F_{\Phi_1}$ is the root of the recursive network and $y_{p_i}$ is set to the query coordinate $(x, y, z)$ [S27].

### VFR Network Architecture
Uses a Multiresolution Hash Grid (MHG) for feature representation. The Color NN consists of a Spatial MLP (2 layers, 256 hidden neurons) and a Directional MLP (4 layers, 256 hidden neurons) with a bottleneck feature size of 256 and GELU activation [S28]. Optimizer is Adam with learning rate 0.01 [S28].

### CT-NeRF Network Architecture
Follows the BARF approach using a single 8-layer MLP network with a width of 128 [S29, unofficial].

### Soft Zero-Skipping Gate
A component added to the MLP in the NeRF model to ensure that a feature compressed to 0 translates to a zero density in the 3D space [S30]. It applies a differentiable gate $\hat{g}(v)$ to the MLP decoder output to enforce $\hat{M}(0) = 0$, preventing non-zero densities from sparse zero features [S30]. The gate is defined as $\hat{g}(v) = \tanh(\alpha \cdot \|v\|_2)$, where $\alpha$ controls the steepness of the 0-to-1 transition [S30]. The output is $\hat{M}(v) = \hat{g}(v) \cdot M(v)$ [S30]. $\alpha$ is scheduled: $10^4$ for epochs < 1000, $10^5$ for epochs >= 1000 [S30]. A hard gate causes abrupt changes and zero gradients, preventing effective pruning via ADMM, whereas the soft gate allows smooth transitions [S30].

### DoubleField Network
A joint implicit function $f_{db}$ represented by multi-layer perceptrons (MLPs) that fits both a surface field and a radiance field simultaneously, conditioned on pixel-aligned image features [S31]. The function is $f_{db}(x, d, \phi(x, I)) = (s, \sigma, c)$, where $x$ is the query point, $d$ is the viewing direction, $\phi(x, I)$ are pixel-aligned image features, $s$ is the surface field, $\sigma$ is the density field, and $c$ is the texture field [S31]. It uses a shared MLP ($E_{db}$) to produce a double embedding $e_{db}$ from positional encoding $\gamma(x)$ and image features, a geometry MLP ($E_g$) to predict $s$ and $\sigma$, and a texture MLP ($E_c$) to predict $c$ using $e_{db}$ and $d$ [S31].

## Operating characteristics
**Time and Memory Complexity:**
The standard NeRF MLP has approximately 8-9 million parameters (depending on encoding dimensions) [S2]. Training requires hundreds of thousands of iterations (e.g., 500k steps) and takes several hours to days on a single GPU (e.g., V100) [S2][S6, unofficial]. Rendering a single frame requires querying the network for hundreds of thousands of points along rays, taking approximately 30 seconds per frame on a V100 [S2]. Memory usage is dominated by the network weights (~5 MB) [S2].

**Scaling:**
Performance scales with the number of training images and scene complexity. Increasing the positional encoding depth $L$ improves high-frequency reconstruction but increases input dimensionality and training time [S2].

**Strengths and Limitations:**
Strengths include high-quality novel view synthesis, compact storage, and differentiability [S2]. Limitations include slow training and rendering speeds, and sensitivity to the choice of positional encoding frequencies [S2]. Removing view dependence or positional encoding significantly degrades quality [S2].

**When to use/not use:**
Use when high-quality novel view synthesis is required and training time is not a constraint. Do not use when real-time rendering or interactive training is needed (use InstantNGP instead) [S2, S3].

## Background
The NeRF MLP Architecture was introduced by Mildenhall et al. in 2020 in the paper "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" [S2]. It was developed to address the limitations of previous neural rendering methods like Neural Volumes and SRN, which either required large storage or produced lower quality results [S2]. The method leverages positional encoding and a specific two-branch MLP structure to achieve state-of-the-art results in view synthesis [S2]. It has become the foundational architecture for many subsequent NeRF variants [S3].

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
