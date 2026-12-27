# Quadri-Plane Radiance Fields

Also called: 4-Plane Representation, Quadri-Plane Model

## Overview
Quadri-Plane Radiance Fields represent a 3D scene using four multi-channel 2D feature planes coupled with a decoder MLP, designed to enable computationally efficient volumetric super-resolution by leveraging 2D image super-resolution techniques [S1, unofficial]. Unlike standard NeRF which uses a dense 3D grid or hash table, this method projects 3D coordinates onto 2D planes, significantly reducing memory usage while maintaining high visual fidelity [S1, unofficial]. It diverges from sibling methods like [AdaNeRF](6195-adanerf.md) and [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) by relying on fixed orthogonal planes rather than adaptive spatial partitioning or learned embeddings, making it particularly suitable for upscaling low-resolution neural radiance fields [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D position $\mathbf{p} = (x, y, z)$ and a viewing direction $\mathbf{d}$ defined by azimuth $\theta$ and elevation $\phi$ [S1, unofficial].
*   **Output:** Volume density $\sigma \in \mathbb{R}$ and RGB radiance $\mathbf{c} \in \mathbb{R}^3$ [S1, unofficial].

**Data Structures:**
The scene representation $P_s$ consists of four planes [S1, unofficial]:
1.  Three positional planes: $P_{xy}, P_{xz}, P_{yz}$, each with dimensions $N \times N \times C$ [S1, unofficial].
2.  One view-direction plane: $P_{dir}$, with dimensions $N_{dir} \times N_{dir} \times C$ [S1, unofficial].

Typical parameter values for low-resolution (LR) training (e.g., 100px images) are $N=200$, $N_{dir}=32$, and channel depth $C=48$ [S1, unofficial]. The view-direction plane resolution is set smaller than positional planes ($N_{dir} < N$) because each pixel's information is relevant to only one point on $P_{dir}$ (same viewing direction for all points on a ray), whereas it is relevant to many points on positional planes [S1, unofficial].

**Decoders:**
Two fully-connected MLPs are used [S1, unofficial]:
1.  **Coarse Decoder ($D_c$):** 4 layers, 128 channels [S1, unofficial].
2.  **Fine Decoder ($D_f$):** 4 layers, 128 channels [S1, unofficial].
Both take the average of positional feature vectors as input for density prediction [S1, unofficial].

**Algorithm:**
1.  **Positional Feature Retrieval:** For a point $\mathbf{p} = (x, y, z)$, retrieve feature vectors from the three positional planes via bilinear interpolation [S1, unofficial]:
    *   $v_{xy} = \text{BilinearInterpolate}(P_{xy}, (x, y))$ [S1, unofficial].
    *   $v_{xz} = \text{BilinearInterpolate}(P_{xz}, (x, z))$ [S1, unofficial].
    *   $v_{yz} = \text{BilinearInterpolate}(P_{yz}, (y, z))$ [S1, unofficial].
    *   Aggregate into a single positional feature vector: $v_p = \frac{1}{3}(v_{xy} + v_{xz} + v_{yz})$ [S1, unofficial].
2.  **View-Direction Feature Retrieval:** Determine the viewing direction $(\theta_p, \phi_p)$ for point $\mathbf{p}$ [S1, unofficial]. Retrieve the complementary feature vector from the view-direction plane:
    *   $v_{pdir} = \text{BilinearInterpolate}(P_{dir}, (\theta_p, \phi_p))$ [S1, unofficial].
3.  **Density Prediction:** Compute density $\sigma$ using the coarse decoder $D_c$ and fine decoder $D_f$ [S1, unofficial]. The input to both is $v_p$ [S1, unofficial]. Both decoders are used to render coarse and fine estimates $G_c(r)$ and $G_f(r)$ through volume rendering [S1, unofficial].
    *   $\sigma_c = D_c(v_p)$
    *   $\sigma_f = D_f(v_p)$
4.  **Radiance Prediction:** Compute radiance $\mathbf{c}$ using a decoder MLP [S1, unofficial]. The input is the concatenation of all four feature vectors:
    *   $v_{concat} = [v_{xy}; v_{xz}; v_{yz}; v_{pdir}]$ [S1, unofficial].
    *   $\mathbf{c} = D_{rad}(v_{concat})$
    The MLP $D_{rad}$ has identical characteristics to the density MLPs (128 channels, 4 layers) [S1, unofficial]. Note that $P_{dir}$ affects radiance but not density, as volume density does not vary with viewing direction [S1, unofficial].
5.  **Rendering Integration:** During training, rays are sampled at points $\mathbf{x}_i$ along the ray [G]. The MLPs predict $\sigma_i$ and $\mathbf{c}_i$ [G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
    $$
    C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$
    and $\delta_i$ is the distance between samples [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def quadri_plane_render(p, d, planes, N, N_dir, weights):
    """
    p: (3,) float, 3D position (x, y, z) in normalized [0, 1] range
    d: (2,) float, viewing direction (theta, phi) in normalized [0, 1] range
    planes: dict with keys 'P_xy', 'P_xz', 'P_yz', 'P_dir'
            Each value is a (N or N_dir, N or N_dir, C) array
    N: int, resolution of positional planes
    N_dir: int, resolution of view-direction plane
    weights: dict with keys 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4'
             Each weight matrix is (in_features, 128), each bias is (128,)
    """
    x, y, z = p
    
    # 1. Retrieve positional features via bilinear interpolation
    v_xy = bilinear_interpolate(planes['P_xy'], (x, y))
    v_xz = bilinear_interpolate(planes['P_xz'], (x, z))
    v_yz = bilinear_interpolate(planes['P_yz'], (y, z))
    
    # Aggregate positional features
    v_p = (v_xy + v_xz + v_yz) / 3.0
    
    # 2. Retrieve view-direction feature
    theta, phi = d
    v_pdir = bilinear_interpolate(planes['P_dir'], (theta, phi))
    
    # 3. Predict Density (Coarse & Fine)
    sigma_c = mlp_forward(v_p, weights)
    sigma_f = mlp_forward(v_p, weights)
    
    # 4. Predict Radiance
    v_concat = np.concatenate([v_xy, v_xz, v_yz, v_pdir])
    radiance = mlp_forward(v_concat, weights)
    
    return sigma_f, radiance

def bilinear_interpolate(plane, coords):
    """
    plane: (H, W, C) array
    coords: (2,) float, (u, v) in [0, 1] range
    Returns: (C,) vector
    """
    h, w, c = plane.shape
    u, v = np.clip(coords, 0.0, 1.0)
    
    px = u * (w - 1)
    py = v * (h - 1)
    
    x0 = int(np.floor(px))
    y0 = int(np.floor(py))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    
    dx = px - x0
    dy = py - y0
    
    q11 = plane[y0, x0]
    q12 = plane[y0, x1]
    q21 = plane[y1, x0]
    q22 = plane[y1, x1]
    
    top = q11 * (1 - dx) + q12 * dx
    bottom = q21 * (1 - dx) + q22 * dx
    result = top * (1 - dy) + bottom * dy
    
    return result

def mlp_forward(x, weights):
    """
    x: (C,) input vector
    weights: dict with W1, b1, W2, b2, W3, b3, W4, b4
    Returns: (1,) density or (3,) radiance depending on weight shapes
    """
    # 3 hidden layers with ReLU, 1 output layer [G]
    x = np.maximum(0, x @ weights['W1'] + weights['b1'])
    x = np.maximum(0, x @ weights['W2'] + weights['b2'])
    x = np.maximum(0, x @ weights['W3'] + weights['b3'])
    return x @ weights['W4'] + weights['b4']
```

**Edge Cases and Pitfalls:**
*   **Plane Resolution:** If $N$ is too small, high visual frequencies are prohibited. If $N$ is too large, plane regions may have insufficient information from LR training images, causing artifacts [S1, unofficial].
*   **View-Direction Dependency:** Omitting $P_{dir}$ significantly drops performance, especially for shiny/reflective objects with non-uniform lighting (e.g., PSNR drops from 29.6 dB to 23.7 dB in reported experiments) [S1, unofficial].
*   **Coordinate Normalization:** The positional planes assume a normalized coordinate space. Points outside the training volume may yield undefined features if not clamped or masked [G].
*   **When not to use:** Not given in the sources.

## Operating characteristics
*   **Memory Complexity:** $O(N^2 C)$ for positional planes and $O(N_{dir}^2 C)$ for the view-direction plane [S1, unofficial].
*   **Time Complexity:** Linear in the number of samples per ray, with fast 2D lookups and small MLPs (128 channels, 4 layers) [S1, unofficial].
*   **Strengths:** Enables efficient volumetric super-resolution by reusing 2D SR techniques [S1, unofficial]. Low memory footprint compared to dense NeRF [S1, unofficial].
*   **Limitations:** Performance degrades if plane resolution is mismatched to input image resolution. Requires careful tuning of $N$ and $N_{dir}$ [S1, unofficial].
*   **When to use:** When training on low-resolution images and aiming for super-resolution, or when memory is constrained [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Quadri-Plane Radiance Fields were introduced in "Neural Volume Super-Resolution" (2022) by researchers aiming to leverage advances in 2D image super-resolution for 3D scenes [S1, unofficial]. The method builds on the feature plane representation proposed by Chan et al. for human faces, extending it to general scenes by adding a view-direction plane and using coarse/fine decoders [S1, unofficial]. It is used in contexts requiring efficient upscaling of neural radiance fields from low-resolution captures [S1, unofficial].

## Sources
[S1] Neural Volume Super-Resolution, https://doi.org/10.48550/arXiv.2212.04666, fetched 2026-10-30 (unofficial)
