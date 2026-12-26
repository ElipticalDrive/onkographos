# Neural Prefiltering for Correlation-Aware Levels of Detail

Also called: Neural Prefiltering, Neural Prefiltering for Correlation-Aware LoD, ROVER

## Overview
Neural Prefiltering is a physically-based rendering method that decomposes global light transport into a learned intra-voxel visibility function and a learned average intra-voxel throughput, enabling multi-scale rendering without light leaks [S1]. It sets itself apart from previous prefiltering techniques by retaining visibility correlations in the distribution of prefiltered geometry through local intra-regional aggregation, whereas alternatives like Hybrid LoD suffer from blurring and undesired brightening at lower resolutions [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D asset (geometry and materials) and a camera ray [S1].
*   **Output:** The final pixel color (throughput and radiance) [S1].

**Data Structures:**
1.  **Sparse Voxel Grid:** Stores binary occupancy for voxels across multiple Levels of Detail (LoD) [S1].
    *   LoD 0 resolution: $512^3$ voxels [S1].
    *   Subsequent LoDs form a geometrically decreasing sequence stopping at $8^3$ voxels [S1].
    *   Storage includes LoD 0-6 [S1].
2.  **Appearance Network:** A dense Multi-Layer Perceptron (MLP) [S1].
    *   Architecture: 4 hidden layers, 128 neurons each, ReLU activation, no output activation [S1].
    *   Input: Outgoing direction $\omega_o$, incident direction $\omega_i$, voxel center $\mathbf{c}$ [S1].
    *   Output: Average intra-voxel throughput $\varphi_{\mathcal{V}}(\omega_o, \omega_i)$ [S1].
3.  **Visibility Network:** A dense MLP [S1].
    *   Architecture: 4 hidden layers, 128 neurons each, ReLU activation, sigmoid output activation [S1].
    *   Input: Two boundary vertices $\mathbf{p}_o, \mathbf{p}_i$ [S1].
    *   Output: Probability of mutual visibility $V_{\mathcal{M}}(\mathbf{p}_o, \mathbf{p}_i)$ [S1].
4.  **Recurrent Composite Encoding:** A single multiresolution hash grid encoding used for both $\mathbf{p}_o$ and $\mathbf{p}_i$ in the visibility network to halve trainable parameters [S1].
    *   Hash table size $S = 2^{19}$ (default), $S = 2^{21}$ (for stochastic thresholding comparison) [S1].
    *   Number of levels matches the number of LoDs [S1].
    *   Base resolution matches the lowest resolution processed [S1].
    *   Per-level scaling: 2 [S1].
    *   Learned features per level: 2, 4, or 8 (e.g., 8 for Oak Tree visibility, 4 for Oak Tree appearance, 4 for Bare Tree visibility/appearance) [S1].
5.  **Directional Encoding:** Spherical harmonics coefficients up to degree 8 for directions [S1].

**Formulas:**
The generalized voxel path space measurement contribution is:
$$T_{\omega_i, \mathbf{p}_i \rightarrow \mathbf{p}_o, \omega_o}(\tilde{\mathbf{v}}) = f(\omega_o, \mathbf{p}_o, -\omega_o) \prod_{j=1}^{n+1} G(\mathbf{v}_{j-1}, \mathbf{v}_j) f(\omega_{j-1}, \mathbf{v}_j, -\omega_j)$$
where $G$ is the geometric term, $f$ is the reflectance distribution function, $\mathbf{v}_{n+1} = \mathbf{p}_i$, $\mathbf{v}_0 = \mathbf{p}_o \in \partial\mathcal{V}$, and null-scattering distributions at boundaries are delta functions marginalizing endpoint positions and directions [S1].

The average throughput is calculated as:
$$\varphi_{\mathcal{V}}(\omega_o, \omega_i) := \frac{\iint_{\partial\mathcal{V}} T_{\mathcal{V}}(\mathbf{p}_o, \omega_o; \mathbf{p}_i, \omega_i) |\omega_o \cdot \mathbf{n}_o| |\omega_i \cdot \mathbf{n}_i| dA(\mathbf{p}_i, \mathbf{p}_o)}{\int_{\partial\mathcal{V}} (1 - V_{\mathcal{M}}(\mathbf{p}_o, \mathcal{R}_{\partial\mathcal{V}}(\mathbf{p}_o, -\omega_o))) |\omega_o \cdot \mathbf{n}_o| dA(\mathbf{p}_o)}$$
where $\mathcal{R}_{\partial\mathcal{V}}(\mathbf{p}_o, \omega_o)$ finds the next boundary point along a ray from $\mathbf{p}_o$ in direction $-\omega_o$ [S1].

The final throughput under far-field assumption is:
$$T(\tilde{\mathbf{x}}) = \prod_{j=1}^{l-2} \left( \varphi_{\mathcal{V}_j}(\omega_{j-1}, -\omega_j) (1 - V_{\mathcal{M}}(\mathbf{p}_j, \mathbf{p}_{j+1})) + f(\omega_{j-1}, \mathbf{p}_j, -\omega_j) |\omega_j \cdot \mathbf{n}_j| V_{\mathcal{M}}(\mathbf{p}_j, \mathbf{p}_{j+1}) \right) \Big|_{c_j=0}$$
with integral $I_j = \int_{\mathcal{X}} W(\tilde{\mathbf{x}}) T(\tilde{\mathbf{x}}) L(\tilde{\mathbf{x}}) d\mu'(\tilde{\mathbf{x}})$ [S1].

**Parameters:**
*   **Training Loss:** Noise-to-noise relative $L_2$ loss [S1].
*   **Training Time:** 10–20 minutes per network per asset; under one hour total on a single GPU [S1].
*   **Rendering Resolution:** Highest resolution rendered at 512 x 512 pixels [S1].

**Steps:**
1.  **Preprocessing (Training):**
    1.  Voxelize the scene into a sparse grid with LoDs from $512^3$ down to $8^3$ [S1].
    2.  For each voxel and LoD, generate Monte Carlo samples of the intra-voxel throughput using a path tracer to estimate Eq. (3) [S1].
    3.  Train the Appearance Network to predict $\varphi_{\mathcal{V}}(\omega_o, \omega_i)$ using the noise-to-noise relative $L_2$ loss [S1].
    4.  Train the Visibility Network to predict $V_{\mathcal{M}}(\mathbf{p}_o, \mathbf{p}_i)$ using the recurrent composite encoding [S1].
    5.  Compute optimal classification thresholds for the visibility classifier to address hash collisions and control light leaks [S1].
2.  **Rendering (Inference):**
    1.  For each camera ray, query the sparse voxel grid for the next non-empty voxel $\mathcal{V}$ [S1].
    2.  Obtain entry point $\mathbf{p}_i$ and exit point $\mathbf{p}_o$ [S1].
    3.  Query the Visibility Network for $V_{\mathcal{M}}(\mathbf{p}_o, \mathbf{p}_i)$ [S1].
    4.  If occluded (based on thresholded visibility):
        a. Sample direction $\omega_i$ [S1].
        b. Query the Appearance Network for $\varphi_{\mathcal{V}}(\omega_o, \omega_i)$ [S1].
        c. Update throughput [S1].
    5.  Otherwise (if visible):
        a. Continue grid traversal to the next voxel [S1].
    6.  Recursively trace the ray from $\mathbf{p}_o$ until it escapes the scene or hits a light source [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def relu(x):
    return max(0.0, x)

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def linear(x, weights, bias):
    return sum(xi * wi for xi, wi in zip(x, weights)) + bias

def spherical_harmonic_encode(direction, degree=8):
    """Computes SH coefficients up to degree 8 [G]."""
    # Returns a fixed-size vector of (degree+1)^2 coefficients
    return [0.0] * ((degree + 1) ** 2)

def hash_grid_encode(position, levels, base_res, scale, features_per_level, hash_table_size):
    """Encodes position using multiresolution hash grid [G]."""
    encoded_features = []
    for level in range(levels):
        current_res = base_res * (scale ** level)
        grid_pos = [math.floor(p * current_res) for p in position]
        index = hash(tuple(grid_pos)) % hash_table_size
        features = HASH_TABLE[index]  # Learned feature lookup [G]
        encoded_features.extend(features)
    return encoded_features

def appearance_network_forward(omega_o, omega_i, voxel_center, hash_table_size, features_per_level):
    sh_o = spherical_harmonic_encode(omega_o)
    sh_i = spherical_harmonic_encode(omega_i)
    center_enc = hash_grid_encode(voxel_center, levels=7, base_res=8, scale=2, features_per_level=features_per_level, hash_table_size=hash_table_size)
    input_vector = sh_o + sh_i + center_enc
    x = input_vector
    for _ in range(4):
        x = relu(linear(x, APP_WEIGHTS, APP_BIAS))
    return x

def visibility_network_forward(p_o, p_i, hash_table_size, features_per_level):
    enc_o = hash_grid_encode(p_o, levels=7, base_res=8, scale=2, features_per_level=features_per_level, hash_table_size=hash_table_size)
    enc_i = hash_grid_encode(p_i, levels=7, base_res=8, scale=2, features_per_level=features_per_level, hash_table_size=hash_table_size)
    input_vector = enc_o + enc_i
    x = input_vector
    for _ in range(4):
        x = relu(linear(x, VIS_WEIGHTS, VIS_BIAS))
    return sigmoid(x)

def sample_hemisphere_direction():
    """Uniform hemisphere sampling [G]."""
    u1, u2 = random.random(), random.random()
    theta = math.acos(1 - u1)
    phi = 2 * math.pi * u2
    return [math.sin(theta)*math.cos(phi), math.sin(theta)*math.sin(phi), math.cos(theta)]

def trace_ray(ray, voxel_grid, optimal_thresholds, vis_features, app_features):
    """Recursive ray tracing matching the rendering pipeline steps [S1]."""
    throughput = 1.0
    current_ray = ray
    while True:
        voxel = voxel_grid.query(current_ray)
        if voxel is None:
            break
        p_i, p_o = voxel.intersect(current_ray)
        v_prob = visibility_network_forward(p_o, p_i, hash_table_size=2**19, features_per_level=vis_features)
        threshold = optimal_thresholds[voxel.id]
        is_visible = v_prob > threshold
        if not is_visible:
            omega_i = sample_hemisphere_direction()
            phi = appearance_network_forward(current_ray.direction, omega_i, voxel.center, hash_table_size=2**19, features_per_level=app_features)
            throughput *= phi
            current_ray.origin = p_o
        else:
            current_ray.origin = p_o
        if not voxel_grid.contains(p_o):
            break
    return throughput
```

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Hash collisions in the multiresolution hash grid encoding can introduce undesired artifacts. Addressed by applying optimized classification thresholds to the visibility classifier [S1].
*   **Thin Structures:** Thin hair-like structures (e.g., PANDANUS leaves) lead to high-frequency appearance changes, causing difficulty in robustly learning visibility and appearance such that overall transported energy is fully conserved. Accuracy may fluctuate across training reruns [S1].
*   **High-Frequency Appearance:** Sharp glossy highlights may not be fully captured by spherical harmonics-based directional encodings. Requires directional adaptations of all-frequency encodings (e.g., optimized hash grid, tri-planar, or octahedral maps) [S1].
*   **Stochastic Thresholding:** Stochastic visibility thresholding is susceptible to light leaks in general scenes. Fully correlation-preserving thresholds are more robust [S1].

## Operating characteristics
*   **Time Complexity:** Training time is under one hour on a single GPU [S1].
*   **Memory Complexity:** Achieves 70–95% compression ratios. Up to 96% space savings for the most complex assets [S1]. For the Oak Tree, the method stores 60.36MB (22.64MB voxel grid + 37.72MB networks) compared to Hybrid LoD's 82.94MB [S1].
*   **Performance:** Achieves interactive to real-time framerates, depending on the level of detail [S1].
*   **Quality:** Achieves around 25% quality improvements over previous work [S1].
*   **Strengths:** Retains visibility correlations, avoids light leaks, high compression rates, fast training, no assumptions on geometry/materials [S1].
*   **Limitations:** Thin hair-like structures (e.g., PANDANUS leaves) lead to high-frequency appearance changes, causing difficulty in robustly learning visibility and appearance such that overall transported energy is fully conserved, with accuracy fluctuating across training reruns [S1]. Sharp glossy highlights may not be fully captured by spherical harmonics-based directional encodings [S1].

## Background
*   **Origin:** The method was introduced by Philippe Weier, Tobias Zirr, Anton Kaplanyan, Ling-Qi Yan, and Philipp Slusallek in 2023 [S1].
*   **Paper:** "Neural Prefiltering for Correlation-Aware Levels of Detail," ACM Trans. Graph. 42, 4, Article 1 (August 2023) [S1].
*   **History:** It addresses limitations of previous LoD geometry aggregation methods regarding visibility loss and light leaks, and improves upon Hybrid LoD and Deep Appearance Prefiltering [S1].
*   **Usage:** Source code is publicly available at https://github.com/WeiPhil/neural_lod [S1].

## Sources
[S1] Neural Prefiltering for Correlation-Aware Levels of Detail, https://zenodo.org/records/8420313, fetched 2026-10-26
