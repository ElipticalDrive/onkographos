# Neural Deformable Anchor (NeuDA)


## Overview
NeuDA is a neural implicit representation for high-fidelity surface reconstruction that replaces learnable feature vectors at voxel vertices with optimized 3D positions, termed "anchors," to adaptively encode local geometry [S1]. It solves the limitation of standard voxel grids where uniformly distributed features fail to capture small structures with complicated topologies by allowing anchors to move from grid corners to the vicinity of abrupt geometry-changing areas [S1]. Unlike [Instant-NGP](18147-instant-ngp.md) which uses multi-resolution hash encoding and may suffer from hash collision, NeuDA uses hierarchical voxel grids with deformable anchors to better exploit spatial context [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera parameters (origin $o$, direction $d$), hierarchical voxel grid structure $G$.
*   **Output:** Rendered color $\hat{C}$ for a pixel, and implicitly, a signed distance function (SDF) field $f(x)$ and color field.

**Data Structures:**
The core data structure is the hierarchical anchor grid $G$.
*   **Anchors:** Each vertex $v$ in the voxel grid stores a deformable anchor defined by a base position $p_v$ and an offset $\Delta p_v$.
*   **Set Definition:** The set of all deformable anchors is $\psi(G) = \{p_v, \Delta p_v \mid v \in G\}$ [S1].
*   **Initialization:** Anchors are uniformly distributed at voxel vertices initially [S1].
*   **Networks:**
    *   **SDF Network ($F$):** A 4-layer Multi-Layer Perceptron (MLP) [S1]. It takes the encoded feature $\phi$ and outputs the SDF value $f$ and a geometric feature vector $z$ [S1].
    *   **Color Network ($M$):** A 4-layer MLP [S1]. It takes the view direction $d$, surface normal $n$, and geometric feature $\hat{z} = z(x; \theta)$ to approximate color [S1].

**Step-by-Step Method:**

1.  **Coordinate Normalization:**
    For a sample point $p \in \mathbb{R}^3$ along a ray, normalize its coordinate to the grid's scale, denoted as $x$ [S1].

2.  **Voxel Mapping:**
    Map the normalized coordinate $x$ to a specific voxel $V$ using the formula:
    $$ V = \{v \mid \lfloor x \cdot N \rfloor \le v < \lceil x \cdot N \rceil \} $$
    where $N$ is the grid size. The anchor points are stored at the eight vertices of this voxel [S1].

3.  **Feature Interpolation (Deformable Anchors):**
    Compute the input feature $\phi(p, \psi(G))$ by interpolating the frequency encoding of the eight adjacent anchors. The formula is:
    $$ \phi(p, \psi(G)) = \sum_{v \in V} w(p_v) \cdot \gamma(p_v + \Delta p_v) $$
    where:
    *   $\gamma$ is the frequency encoding function.
    *   $w(p_v)$ is the weight for anchor $v$.
    
    The weight $w(p_n)$ is calculated using cosine similarity to measure the contribution of different anchors:
    $$ w(p_n) = \frac{\hat{w}(p_n)}{\sum_n \hat{w}(p_n)}, \quad \hat{w}(p_n) = \frac{p \cdot p_n}{\|p\| \|p_n\|} $$
    where $p_n$ is the position of the $n$-th anchor [S1].

4.  **Hierarchical Positional Encoding (HPE):**
    NeuDA employs a hierarchical positional encoding strategy. For a specific level $l$, the frequency function $\gamma(p_l)$ is applied to the three coordinate values in $p_l$ individually:
    $$ \gamma(p_l) = (\sin(2^l \pi p_l), \cos(2^l \pi p_l)) $$
    This returns a small 6-dimensional embedding $\phi(\hat{p}_l)$ for each anchor grid level. Multi-level embeddings are concatenated to form the final input feature for the SDF network [S1].

5.  **SDF and Feature Prediction:**
    Feed the concatenated feature into the SDF network $F$ to obtain the SDF value $f(p)$ and the geometric feature $\hat{z}$ [S1].

6.  **Opacity Calculation:**
    Calculate the discrete opacity $\alpha_i$ for the $i$-th sample point $p(t_i)$ along the ray using the SDF value $f(p(t_i))$ and a trainable parameter $s$:
    $$ \alpha_i = \max\left( \frac{\Phi_s(f(p(t_i))) - \Phi_s(f(p(t_{i+1})))}{\Phi_s(f(p(t_i)))}, 0 \right) $$
    where $\Phi_s(x)$ is defined as:
    $$ \Phi_s(x) = (1 + e^{-sx})^{-1} $$
    The parameter $s$ is trainable, and $1/s$ approaches zero as optimization converges [S1].

7.  **Volume Rendering:**
    Accumulate the rendered color $\hat{C}$ along the ray with $N$ discrete sampled points:
    $$ \hat{C} = \sum_{i=1}^{N} T_i \alpha_i c_i $$
    where $T_i = \prod_{j=1}^{i-1}(1-\alpha_j)$ is the accumulated transmittance, and $c_i$ is the color predicted by the color network $M$ using the view direction, normal, and geometric feature at $p(t_i)$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def neuda_render(ray_origin, ray_direction, grid_size, anchors, s_param, sdf_net, color_net):
    """
    Renders a single pixel using the NeuDA method.
    
    Args:
        ray_origin: (3,) Tensor, camera origin o.
        ray_direction: (3,) Tensor, ray direction d.
        grid_size: int, N, the size of the voxel grid.
        anchors: Dict or Tensor structure containing base positions p_v and offsets delta_p_v for all grid vertices.
        s_param: float, trainable parameter s.
        sdf_net: 4-layer MLP, returns (sdf_value, geometric_feature).
        color_net: 4-layer MLP, returns color.
        
    Returns:
        color: (3,) Tensor, rendered color.
    """
    
    # 1. Sample points along the ray
    # Assuming standard NeRF sampling strategy for t values
    t_values = sample_t_values(ray_origin, ray_direction) 
    points = ray_origin + t_values.unsqueeze(1) * ray_direction # (N_samples, 3)
    
    accumulated_transmittance = 1.0
    final_color = torch.zeros(3)
    
    for i, p in enumerate(points):
        # 2. Normalize coordinate to grid scale
        # Note: Exact normalization range depends on grid bounds, assumed [-1, 1] or similar scaling
        x = normalize_to_grid_scale(p, grid_bounds)
        
        # 3. Map to voxel
        # Find the 8 neighboring voxel vertices
        voxel_indices = get_voxel_indices(x, grid_size)
        
        # 4. Interpolate features from deformable anchors
        # Get base positions and offsets for the 8 neighbors
        neighbor_positions = [anchors['p'][v] for v in voxel_indices]
        neighbor_offsets = [anchors['delta_p'][v] for v in voxel_indices]
        
        # Calculate weights using cosine similarity
        weights = compute_cosine_weights(p, neighbor_positions)
        
        # Compute encoded features for each anchor
        # Hierarchical Positional Encoding (HPE) is applied here
        # Assuming multiple levels are handled by concatenating results
        encoded_features = []
        for level in range(num_levels):
            # Apply frequency encoding to (p_v + delta_p_v)
            # gamma(p_l) = (sin(2^l * pi * p_l), cos(2^l * pi * p_l))
            # Applied to each coordinate individually
            anchor_coords = [pos + offset for pos, offset in zip(neighbor_positions, neighbor_offsets)]
            level_embeddings = []
            for coord in anchor_coords:
                # coord is (3,)
                sin_vals = torch.sin(2**level * math.pi * coord)
                cos_vals = torch.cos(2**level * math.pi * coord)
                level_embeddings.append(torch.cat([sin_vals, cos_vals])) # (6,)
            
            # Interpolate using weights
            # weights sum to 1
            interpolated_level = sum(w * emb for w, emb in zip(weights, level_embeddings))
            encoded_features.append(interpolated_level)
            
        # Concatenate multi-level embeddings
        input_feature = torch.cat(encoded_features)
        
        # 5. Predict SDF and geometric feature
        sdf_val, geo_feat = sdf_net(input_feature)
        
        # 6. Calculate Opacity
        # Need SDF at current point and next point for alpha calculation
        # Note: The formula uses f(p(t_i)) and f(p(t_{i+1}))
        # In a loop, we might need to look ahead or store previous SDF
        if i == len(points) - 1:
            alpha = 0.0
        else:
            # Re-evaluate SDF for next point or use cached value
            # For simplicity, assume we have access to next SDF
            next_sdf = get_sdf_for_next_point(i, points, anchors, sdf_net) # Implementation detail
            
            phi_curr = 1.0 / (1.0 + torch.exp(-s_param * sdf_val))
            phi_next = 1.0 / (1.0 + torch.exp(-s_param * next_sdf))
            
            alpha = torch.clamp((phi_curr - phi_next) / phi_curr, min=0.0)
            
        if alpha > 1e-3:
            # 7. Predict Color
            # Need normal n. Normal can be derived from SDF gradient or predicted.
            # NeuDA paper mentions normal n as input to color network.
            # Assuming normal is computed via finite differences or predicted by a separate head/auxiliary loss
            normal = compute_normal(sdf_val, p, anchors, sdf_net) 
            
            color = color_net(input_feature, ray_direction, normal, geo_feat)
            
            final_color += accumulated_transmittance * alpha * color
            accumulated_transmittance *= (1.0 - alpha)
            
        if accumulated_transmittance < 1e-3:
            break
            
    return final_color

def compute_cosine_weights(p, neighbor_positions):
    weights_hat = []
    for pos in neighbor_positions:
        # w_hat = (p . pos) / (||p|| ||pos||)
        dot_product = torch.dot(p, pos)
        norm_p = torch.norm(p)
        norm_pos = torch.norm(pos)
        w_hat = dot_product / (norm_p * norm_pos + 1e-8)
        weights_hat.append(w_hat)
    
    weights_hat = torch.tensor(weights_hat)
    weights = weights_hat / (torch.sum(weights_hat) + 1e-8)
    return weights
```

**Parameters:**
*   **$s$:** Trainable parameter for the sigmoid approximation of the Heaviside function. $1/s$ approaches zero as optimization converges [S1].
*   **Grid Size ($N$):** Determines the resolution of the voxel grid [S1].
*   **MLP Layers:** SDF network is 4-layer; Color network is 4-layer [S1].

**Edge Cases and Pitfalls:**
*   **Uniform Distribution Failure:** Standard voxel grids store uniformly distributed features which may fail to capture small structures with complicated topologies. NeuDA addresses this by optimizing anchor positions to move towards geometry [S1].
*   **Hash Collision:** Unlike hash-based methods like Instant-NGP, NeuDA avoids hash collision issues inherent in compact multi-resolution hash encodings [S1].

## Operating characteristics
*   **Complexity:** Time and memory complexity are not explicitly given in the sources. However, the use of hierarchical voxel grids and 4-layer MLPs (shallower than NeuS's 8-layer MLP) suggests efficiency improvements over previous SDF-based methods [S1].
*   **Performance:** Experiments on DTU and BlendedMVS datasets show NeuDA is superior in recovering high-quality geometry with fine-grained details compared to baselines and SOTA methods [S1].
*   **Strengths:** Flexibly exploits spatial context around object surfaces to recover fine-grained topologies. The deformable anchor structure allows adaptive encoding of local geometry [S1].
*   **Limitations:** Not explicitly stated beyond the general challenges of neural implicit surface reconstruction.

## Background
NeuDA was introduced by Bowen Cai, Jinchi Huang, Rongfei Jia, Chengfei Lv, and Huan Fu from Alibaba Group. It was published on arXiv on March 26, 2023 (arXiv:2303.02375v2) [S1]. The method was developed to address limitations in previous works like IDR and NeuS, which overlook spatial context in 3D space when predicting and rendering surfaces, potentially failing to capture sharp local topologies such as small holes and structures [S1]. It builds upon the NeuS baseline but replaces the feature vector storage with deformable anchors and employs a hierarchical positional encoding strategy [S1].

## Sources
[S1] NeuDA: Neural Deformable Anchor for High-Fidelity Implicit Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00819, fetched 2026-10-26
