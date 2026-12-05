# Conditional Radiance Field Architecture


## Overview
Conditional Radiance Field Architecture modifies the standard Neural Radiance Field (NeRF) network to condition the volumetric representation on instance-specific latent codes, enabling the modeling of multiple object instances [S1]. It distinguishes itself from standard NeRF by disentangling shape and appearance into separate latent codes and modifying the network topology with skip connections, code injection layers, and a bottleneck to support efficient editing and feature caching [S1].

## How it works
The architecture maps a 3D position $\mathbf{x} \in \mathbb{R}^3$ [S1], viewing direction $\mathbf{d} \in \mathbb{R}^3$ [S1], and instance-specific latent codes to density $\sigma$ and radiance $\mathbf{c} \in \mathbb{R}^3$ [S1]. The rendering process follows the standard differentiable volume rendering equation [G], but the network inputs and internal structure are modified to support conditional generation and editing [S1].

### Inputs and Outputs
*   **Inputs:**
    *   3D position $\mathbf{x} \in \mathbb{R}^3$ [S1].
    *   Viewing direction $\mathbf{d} \in \mathbb{R}^3$ [S1].
    *   Shape code $z^{(s)}$: Instance-specific latent vector controlling geometry [S1].
    *   Color code $z^{(c)}$: Instance-specific latent vector controlling appearance [S1].
*   **Outputs:**
    *   Density $\sigma \in \mathbb{R}$.
    *   Radiance $\mathbf{c} \in \mathbb{R}^3$.

### Data Structures and Network Layout
The network is composed of modular parts to disentangle shape and color [S1]. It builds on the standard NeRF architecture [4972-neural-radiance-fields.md] with the following specific modifications [S1]:

1.  **Skip Connections:** The shape code $z^{(s)}$ and the embedded input points (position $\mathbf{x}$ and direction $\mathbf{d}$) are fed into two places: the "fusion shape network" (the initial layers processing geometry) and the very beginning of the network [S1].
2.  **Code Injection:** When injecting a shape code $z^{(s)}$ or color code $z^{(c)}$ into a specific layer $l$:
    *   The code is passed through a linear layer followed by a ReLU nonlinearity [S1].
    *   The output is concatenated with the layer's input features [S1].
    *   Formula for injection at layer $l$:
        $$ \text{input}_l' = \text{concat}(\text{input}_l, \text{ReLU}(W_l z^{(k)})) $$
        where $k \in \{s, c\}$ and $W_l$ is the learnable weight matrix for layer $l$ [S1].
3.  **Bottleneck:** A bottleneck layer is introduced in the architecture to reduce dimensionality, making feature caching computationally feasible during editing [S1].
4.  **Color Branch Input:** The input to the color branch is an 8-dimensional vector [S1]. This vector is cached during color editing to avoid recomputation [S1].

### Numbered Steps
1.  **Embedding:** Embed position $\mathbf{x}$ and direction $\mathbf{d}$ using positional encoding (as in standard NeRF) [G].
2.  **Shape Processing:**
    *   Concatenate embedded $\mathbf{x}$, embedded $\mathbf{d}$, and shape code $z^{(s)}$ [S1].
    *   Pass through the initial layers (fusion shape network) [S1].
    *   Inject $z^{(s)}$ into subsequent layers via the linear+ReLU+concat mechanism [S1].
3.  **Color Processing:**
    *   Extract the 8-dimensional bottleneck feature vector [S1].
    *   Inject color code $z^{(c)}$ into the later layers of the network via the linear+ReLU+concat mechanism [S1].
4.  **Output Prediction:**
    *   The network outputs density $\sigma$ and radiance $\mathbf{c}$ [S1].
    *   Density $\sigma$ is typically passed through a softplus or ReLU to ensure non-negativity [G].
5.  **Rendering:**
    *   Sample points along rays.
    *   Evaluate $\sigma$ and $\mathbf{c}$ for each point using the conditional network [S1].
    *   Compute transmittance $T_i$ and accumulated color $\hat{C}(\mathbf{r})$ using the standard volume rendering equation [G]:
        $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
        where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [G].

### Parameters
*   **Shape Code Dimension ($d_s$):** Not given in the sources [S1].
*   **Color Code Dimension ($d_c$):** Not given in the sources [S1].
*   **Bottleneck Dimension:** 8 dimensions for the color branch input [S1].
*   **Linear Layer Channels:** Not specified for the base conditional architecture [S1].

### Edge Cases and Pitfalls
*   **View Direction Dependence:** Using only one training view per instance can cause color inconsistency across rendered views [S1]. This is addressed by regularizing the view dependence of radiance $\mathbf{c}$ with a self-consistency loss [S1].
*   **Editing Stability:** Updating all network weights is slow; updating only latent codes yields low quality [S1]. The hybrid update strategy (updating specific layers and codes) is required for efficient editing [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conditional_nerf_forward(x, d, z_s, z_c, shape_layers, color_layers, bottleneck_dim=8):
    """
    Forward pass for Conditional Radiance Field.
    
    Args:
        x: 3D position, shape (..., 3)
        d: Viewing direction, shape (..., 3)
        z_s: Shape code, shape (..., d_s)
        z_c: Color code, shape (..., d_c)
        shape_layers: List of layer objects where shape code is injected.
        color_layers: List of layer objects where color code is injected.
        bottleneck_dim: Dimensionality of the bottleneck feature vector.
        
    Returns:
        sigma: Density, shape (..., 1)
        c: Radiance, shape (..., 3)
    """
    # 1. Embedding (Standard NeRF positional encoding)
    x_embed = positional_encoding(x)
    d_embed = positional_encoding(d)
    
    # 2. Initial Fusion Shape Network
    # Concatenate embedded inputs and shape code
    initial_input = concatenate([x_embed, d_embed, z_s], axis=-1)
    
    # Process through initial layers
    # Note: Exact layer definitions are not provided in [S1], 
    # assuming a standard MLP structure with skip connections.
    h = initial_mlp(initial_input)
    
    # 3. Inject Shape Code into Intermediate Layers
    # The shape code is injected into the "fusion shape network" and 
    # potentially other layers as per the modular design.
    # For each layer l where shape code is injected:
    for layer in shape_layers:
        z_s_projected = relu(matmul(z_s, layer.weight) + layer.bias)
        h = concatenate([h, z_s_projected], axis=-1)
        h = layer(h)
        
    # 4. Bottleneck and Color Branch
    # Extract 8-dimensional bottleneck vector
    bottleneck_vec = h[:, :bottleneck_dim]
    
    # Inject Color Code into Later Layers
    # The color code is injected into the later layers of the network
    for layer in color_layers:
        z_c_projected = relu(matmul(z_c, layer.weight) + layer.bias)
        h = concatenate([h, z_c_projected], axis=-1)
        h = layer(h)
        
    # 5. Output Prediction
    sigma = sigmoid(matmul(h, sigma_weight) + sigma_bias)
    c = sigmoid(matmul(h, color_weight) + color_bias)
    
    return sigma, c

def volume_rendering(rays, conditional_nerf, z_s, z_c, shape_layers, color_layers):
    """
    Standard differentiable volume rendering.
    """
    # Sample points along rays
    points = sample_points_along_rays(rays)
    
    # Evaluate network
    sigma, c = conditional_nerf_forward(points, rays.direction, z_s, z_c, shape_layers, color_layers)
    
    # Compute transmittance and accumulated color
    # T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
    # C = sum_{i=1}^N T_i * (1 - exp(-sigma_i * delta_i)) * c_i
    deltas = rays.delta
    alpha = 1.0 - exp(-sigma * deltas)
    transmittance = cumprod(1.0 - alpha, axis=-2)
    transmittance = concatenate([ones_like(transmittance[:, :1, :]), transmittance[:, :-1, :]], axis=-2)
    accumulated_color = sum(transmittance * alpha * c, axis=-2)
    
    return accumulated_color
```

## Subtopics

### [Hybrid Updates for Editing](15974-hybrid-updates-for-editing.md)
Hybrid Updates for Editing targets specific network components for updates to balance efficiency and accuracy during user interaction in conditional radiance fields. It updates only specific layers and latent codes, avoiding the slowness of updating all weights and the low quality of updating only latent codes. Unlike updating the entire network or only codes, this method updates only a subset of components (later layers) to achieve significant computational speed-up.

### [Conditional Radiance Field Editing](15977-conditional-radiance-field-editing.md)
Conditional Radiance Field Editing modifies a trained conditional radiance field to alter its appearance or geometry without retraining the entire model from scratch. It solves the problem of efficient, targeted scene manipulation by freezing the coarse network and optimizing only the fine network's parameters and associated latent codes. Unlike Hybrid Updates for Editing, which may involve more complex update strategies, this method relies on a strict separation of coarse and fine networks to isolate the editing domain.

### [Network with Shared Branch](15980-network-with-shared-branch.md)
A modular conditional radiance field architecture that incorporates a shape branch shared across object instances to capture part semantics and improve shape reconstruction accuracy. It sets itself apart from sibling methods like CodeNeRF, which learns separate embeddings for each instance, by enforcing an inductive bias that encourages a common representation across different objects of the same class. This shared structure enhances shape editing consistency and generalization.

### [GSN Model Architecture Components](16659-gsn-model-architecture-components.md)
GSN decomposes a scene into many independent locally conditioned radiance fields to improve generative performance over global conditioning methods like GRAF. It distinguishes itself by using modulated linear layers in the generator and a local latent code representation $W \in \mathbb{R}^{c \times s \times s}$, whereas GRAF uses global conditioning with standard linear layers and $\pi$-GAN uses modulated sine layers.

### [Generative Vertex-based Radiance Fields](19577-generative-vertex-based-radiance-fields.md)
VeRi3D is a generative radiance field method that maps 3D points to color and density using the $K$ nearest SMPL vertices and their local coordinate systems, enabling free control over camera pose, human pose, shape, and part-level editing. It differs from surface-based warping methods (which suffer from ghosting artifacts due to inaccurate mapping) and blend-weight-field methods (which struggle to generalize to out-of-distribution poses) by using fixed SMPL skinning weights and individual local coordinate systems for each point.

### Locally Conditioned Radiance Field Network
A neural radiance field network that maps 3D coordinates and view directions to appearance $a$ and occupancy $\sigma$, conditioned on local latent codes $w_{ij}$ to represent multiple distinct radiance fields [S2]. It conditions each modulated linear layer with $w_{ij}$, where each modulated linear layer has 128 channels [S2]. During volumetric rendering, it thresholds occupancy values $\sigma$ using a softplus function instead of a standard ReLU [S2]. After rendering, it upsamples the resulting feature map with refinement blocks until the desired resolution is achieved, then applies a sigmoid activation to bound the final output [S2]. It samples 64 points per ray, and uses feature map sampling resolution of 32×32 for 64×64 images or 64×64 for 128×128 images [S2]. Sampling higher resolution feature maps directly yields higher quality but incurs significantly higher computational cost [S2].

### Convolutional Shading
A post-processing step that converts duplex features and view directions to per-pixel colors in image space using a small receptive field CNN [S3]. For each pixel, it identifies neighboring local geometry positions $x_i$ whose projection $K(Rx_i + t)$ lies in a local window around the pixel location, where $R$ is camera pose, $t$ is translation, and $K$ is the intrinsic matrix [S3]. It uses a 2×2 convolution kernel and 2 to 3 convolutional layers [S3]. The CNN is implemented in two rendering passes, one pass for each layer, executed in a pixel-parallel way [S3]. The WebGL implementation uses 8-dimensional features and removes the final convolution layer compared to the CUDA version [S3].

### Audio-Driven Neural Radiance Fields
An audio-driven neural radiance field that maps audio features to a conditioning feature for the radiance field MLP, providing explicit control over rigid head pose [S4, unofficial]. It employs two separate radiance fields: one for the head and one for the torso [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** The base architecture has similar time complexity to standard NeRF per ray evaluation, but the modular design and code injection add minor overhead [G]. Hybrid updates reduce training time for editing tasks by limiting the number of parameters updated [S1].
*   **Memory Complexity:** The bottleneck layer (8-dimensional input to color branch) allows for feature caching, reducing memory usage during editing [S1]. Standard NeRF memory usage applies to the forward pass [G].
*   **Performance:** The architecture enables effective user edits with significant computational speed-up compared to updating the entire network [S1]. It handles complex edits without explicit spatial or boundary constraints, and edits appear consistently across viewpoints [S1].
*   **Strengths:** Disentangles shape and appearance; supports editing of entire object classes; efficient editing via hybrid updates [S1].
*   **Limitations:** Requires careful tuning of injection layers and code dimensions; view dependence can cause inconsistencies if not regularized [S1].

## Background
Conditional Radiance Field Architecture was introduced in "Editing Conditional Radiance Fields" [S1]. It builds on the original NeRF representation [4972-neural-radiance-fields.md] to enable editing over an entire shape class (e.g., "chairs") rather than a single static scene [S1]. The work investigates which parts of the network affect different editing tasks, showing that shape and color edits can effectively take place in the later layers of the network [S1]. It also introduces a shape branch shared across object instances to implicitly bias the network to encode a shared representation [S1].

## Sources
[S1] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S2] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
[S3] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
[S4] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05846, fetched 2026-10-26 (unofficial)
