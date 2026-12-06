# Ced-NeRF

Also called: Compact and Efficient Dynamic Neural Radiance Fields

## Overview
Ced-NeRF is a method for reconstructing dynamic 3D scenes from multi-view video by combining a high-resolution hash grid with a canonical space deformation network [S1]. It solves the problem of overfitting artifacts (floaters, noisy geometry) that typically plague hybrid representations in dynamic scenes, where the grid converges too quickly before accurate motion is predicted [S1]. It distinguishes itself from siblings like [SinNeRF](6199-sinnerf.md) or [CLIP-NeRF](8661-clip-nerf.md) by explicitly targeting the stability of grid-based dynamic reconstruction through a compact auxiliary deformation model, avoiding the slow convergence of sparse voxels or the training instability of separated static/dynamic fields [S1].

## How it works
**Inputs:** A set of images $I$ with known camera poses and timestamps $t$.
**Outputs:** A radiance field function $\Phi_r$ capable of predicting density $\sigma$ and color $c$ for any 3D point and viewing direction, parameterized by grid features and neural network weights.

**Data Structures:**
1.  **Grid $G$:** A hash table storing feature vectors. As per Instant-NGP [S1], for any coordinate $(x,y,z)$, the eight closest grid cells are selected for trilinear interpolation. The exact bit-packing or hash function details are not specified in the sources [S1].
2.  **Deformation Network $\Phi_d$:** A small neural network mapping encoded spatial coordinates and time to a displacement vector.
3.  **Radiance Network $\Phi_r$:** A neural network mapping encoded spatial features and viewing direction to density and color.

**Parameters:**
*   **Frequency Encoding Levels ($L$):** Used for $\gamma(\cdot)$. Typical value not explicitly given, but standard NeRF uses $L=10$ [S1, S1].
*   **Number of Samples ($N$):** Number of points sampled along a ray. Not given in the sources [S1].
*   **Grid Resolution:** High-resolution grid is used to ensure fast convergence [S1].

**Steps:**

1.  **Frequency Encoding:** Encode the spatial coordinate $\mathbf{x} = (x, y, z)$ and the timestamp $t$ using positional encoding $\gamma(\cdot)$ [S1]:
    $$ \gamma(\mathbf{p}) = (\sin(2^0 \mathbf{p}), \cos(2^0 \mathbf{p}), \dots, \sin(2^{L-1} \mathbf{p}), \cos(2^{L-1} \mathbf{p})) $$
    where $\mathbf{p}$ is the input vector (either $\mathbf{x}$ or $t$) [S1].

2.  **Deformation to Canonical Space:** Pass the encoded spatial coordinate $\gamma(\mathbf{x})$ and encoded timestamp $\gamma(t)$ into the deformation network $\Phi_d$ to predict a displacement. Add this displacement to the original coordinate $\mathbf{x}$ to obtain the canonical coordinate $\mathbf{x}'$ [S1]:
    $$ \mathbf{x}' = \Phi_d(\gamma(\mathbf{x}), \gamma(t)) + \mathbf{x} $$
    [S1]

3.  **Grid Feature Retrieval:** Encode the canonical coordinate $\mathbf{x}'$ using grid encoding $\gamma_{grid}$ to retrieve features from the grid $G$ [S1]:
    $$ \mathbf{f}_{grid} = \gamma_{grid}(\mathbf{x}') = \text{interp}(\mathbf{x}', G) $$
    This involves selecting the eight closest grid cells to $\mathbf{x}'$ and performing linear interpolation [S1].

4.  **View Direction Encoding:** Encode the viewing direction $\mathbf{d} = (\theta, \phi)$ using frequency encoding $\gamma(\cdot)$ [S1].

5.  **Radiance Prediction:** Pass the grid features $\mathbf{f}_{grid}$ and the direction features $\gamma(\mathbf{d})$ into the radiance network $\Phi_r$ to predict density $\sigma$ and color $c$ [S1]:
    $$ \sigma, c = \Phi_r(\mathbf{f}_{grid}, \gamma(\mathbf{d})) $$
    [S1]

6.  **Volume Rendering:** For a camera ray $\mathbf{r} = \mathbf{o} + s\mathbf{d}$, sample $N$ points $\mathbf{r}_i = \mathbf{o} + s_i \mathbf{d}$ along the ray [S1]. Compute the final color $\bar{C}(\mathbf{r})$ using standard volume rendering [S1]:
    $$ \bar{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i $$
    where $\delta_i = s_{i+1} - s_i$ is the distance between samples, and $T_i$ is the accumulated transmittance:
    $$ T_i = \prod_{j=1}^{i-1} \exp(-\sigma_j \delta_j) $$
    [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def frequency_encoding(p, L=10):
    """
    Standard positional encoding for vector p.
    p: list of floats (coordinate or time)
    L: number of frequency bands
    Returns: list of floats
    """
    encoded = []
    for i in range(L):
        freq = 2**i
        for val in p:
            encoded.append(math.sin(freq * val))
            encoded.append(math.cos(freq * val))
    return encoded

def get_grid_features(x_prime, grid):
    """
    Retrieve features from the hash grid for coordinate x_prime.
    x_prime: tuple (x, y, z)
    grid: Hash table mapping integer coordinates to feature vectors
    Returns: Feature vector (list of floats)
    """
    # Determine the 8 surrounding grid cells
    # Note: Exact hashing and interpolation logic from Instant-NGP is assumed
    # but not detailed in sources [S1]. We assume a helper function exists.
    neighbors = get_8_neighbors(x_prime, grid)
    weights = compute_trilinear_weights(x_prime, neighbors)
    features = sum(w * grid[cell] for w, cell in zip(weights, neighbors))
    return features

def deformation_network(x_encoded, t_encoded):
    """
    Small neural network predicting displacement.
    x_encoded: encoded spatial coordinate
    t_encoded: encoded timestamp
    Returns: displacement vector (list of floats)
    """
    # Implementation details of Phi_d are not provided in sources [S1]
    # Placeholder for the actual network forward pass
    return predict_displacement(x_encoded, t_encoded)

def radiance_network(grid_features, dir_encoded):
    """
    Neural network predicting density and color.
    grid_features: features from grid
    dir_encoded: encoded viewing direction
    Returns: density (float), color (list of floats)
    """
    # Implementation details of Phi_r are not provided in sources [S1]
    return predict_sigma_c(grid_features, dir_encoded)

def render_ray(o, d, grid, deformation_net, radiance_net, L=10, N=128):
    """
    Render a single ray.
    o: origin (x, y, z)
    d: direction (theta, phi)
    t: timestamp (float)
    """
    # 1. Encode inputs
    x_enc = frequency_encoding(o, L)
    t_enc = frequency_encoding([t], L) # Assuming t is scalar
    d_enc = frequency_encoding([d[0], d[1]], L) # Assuming d is spherical coords

    # 2. Deform to canonical space
    displacement = deformation_network(x_enc, t_enc)
    x_prime = tuple(o[i] + displacement[i] for i in range(3))

    # 3. Get grid features
    f_grid = get_grid_features(x_prime, grid)

    # 4. Sample along ray and render
    # Note: Standard NeRF sampling strategy (e.g., uniform + importance) is assumed
    # but specific sampling logic is not detailed in sources [S1].
    samples = sample_along_ray(o, d, N)
    
    total_color = [0.0, 0.0, 0.0]
    T = 1.0
    
    for s in samples:
        # Re-encode s for deformation? 
        # The source says "Encode spatial coordinates x... Deformation... maps x to x'".
        # It implies the deformation is applied to the sample point.
        s_enc = frequency_encoding(s, L)
        disp_s = deformation_network(s_enc, t_enc)
        s_prime = tuple(s[i] + disp_s[i] for i in range(3))
        
        f_grid_s = get_grid_features(s_prime, grid)
        sigma, c = radiance_network(f_grid_s, d_enc)
        
        delta = distance_between_samples(s) # Placeholder for delta_i
        alpha = 1.0 - math.exp(-sigma * delta)
        weight = T * alpha
        total_color = [total_color[i] + weight * c[i] for i in range(3)]
        T *= (1.0 - alpha)
        
    return total_color
```

**Edge Cases and Pitfalls:**
*   **Overfitting:** Hybrid representations for dynamic scenes are prone to overfitting because the grid may converge rapidly before the deformation network accurately predicts motion, leading to floaters and noisy geometry on novel views [S1].
*   **Coordinate Mapping:** The deformation network must correctly map time-varying coordinates to a canonical space; errors here propagate directly to the grid lookup [S1].

## Subtopics

### Dynamic Scene Reconstruction
Ced-NeRF is specifically designed for dynamic scenes, unlike static NeRF variants. It uses a canonical space to handle motion, distinguishing it from static grid-based methods like [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md) which do not account for time [S1].

### Hybrid Representations
It employs a hybrid representation (grid + neural network) to balance speed and quality. It avoids sparse voxel grids which lack the fast convergence of high-resolution grids, and separated static/dynamic fields which increase training difficulty [S1].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than state-of-the-art methods. The source cites training times of 4 minutes for certain datasets, compared to 9-21 minutes for competitors like HyperNeRF and DyNeRF [S1].
*   **Memory Complexity:** Uses a high-resolution hash grid. The memory footprint depends on the grid size and feature dimension, which are not explicitly quantified in the sources [S1].
*   **Performance:** Achieves high-quality rendering (e.g., 34.2 dB PSNR) with fast rendering speeds [S1].
*   **Strengths:** Fast convergence due to high-resolution grid; compact parameter count; avoids artifacts common in other dynamic hybrid methods [S1].
*   **Limitations:** Potential for overfitting if the deformation network is not properly regularized or if the grid converges too quickly relative to motion complexity [S1].
*   **When to use:** When reconstructing dynamic scenes from multi-view video and requiring fast training and rendering speeds while maintaining high quality [S1].
*   **When not to use:** For static scenes where simpler NeRF variants may suffice, or for scenes with extremely complex, non-rigid motion that a small deformation network cannot capture accurately [S1].

## Background
Ced-NeRF was proposed in the paper "Ced-NeRF: A Compact and Efficient Method for Dynamic Neural Radiance Fields" presented at the AAAI Conference on Artificial Intelligence in 2024 [S1]. It builds on the Instant-NGP grid representation [S1] and the canonical space deformation approach introduced in D-NeRF [S1]. The method was developed to address the specific issue of overfitting in dynamic hybrid representations, offering a compact solution that outperforms existing state-of-the-art methods in both quality and speed [S1].

## Sources
[S1] Ced-NeRF: A Compact and Efficient Method for Dynamic Neural Radiance Fields, https://doi.org/10.1609/aaai.v38i4.28138, fetched 2026-10-26
