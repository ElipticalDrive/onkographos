# Ray-Space Embedding Network with Local Affine Transformation

Also called: Local affine transformation-based embedding, Ours (no subdivision)

## Overview
This method is a neural light field representation that uses a ray-space embedding network to predict local affine transformations for color computation, enabling view-dependent effects and multi-view consistency without explicit geometry [S1, unofficial]. It sets itself apart from its siblings by explicitly learning a local linear approximation of the view-dependent radiance field via affine parameters, rather than relying solely on high-frequency positional encoding or feature-based interpolation [S1, unofficial]. It builds on [Position Encoding and Embedding](18459-position-encoding-and-embedding.md) by applying it to ray-space coordinates within a subdivided voxel grid.

## How it works
**Inputs and Outputs:**
*   **Input:** A ray $r$ defined by origin and direction; a set of sample points $\{r_i\}$ along the ray within voxels.
*   **Output:** A final color $c$ for the ray.

**Data Structures:**
*   **Voxel Grid:** A regular grid covering NDC space. For sparse light fields (e.g., Real Forward-Facing, Shiny), a $32^3$ grid is used, except for specific Shiny sequences (CD/Lab) which use a $4^3$ grid. For dense/small-baseline light fields (Stanford), no subdivision is used (effectively a single global field) [S1, unofficial].
*   **Embedding Network $E_\phi$:** An 8-layer MLP with 256 hidden units and one skip connection. It takes ray coordinates and positional encoding as input and outputs local affine parameters [S1, unofficial].
*   **Color Network $F_\theta$:** An 8-layer MLP with 256 hidden units and one skip connection. It takes the transformed coordinates and positional encoding as input and outputs color and alpha [S1, unofficial].
*   **Shared Weights:** A single network instance is shared for all local light fields in the subdivided representation, indexed by voxel center points $p_i$ [S1, unofficial].

**Numbered Steps:**

1.  **Ray Intersection and Sampling:** For each ray $r$, intersect it with the front and back planes of each voxel in the grid. This yields a series of local ray coordinates $\{r_i\}_{i \in V(r)}$ sorted by distance from the ray origin [S1, unofficial].
2.  **Positional Encoding:** Compute the positional encoding $\gamma(i)$ for the voxel index $i$ (or ray index in non-subdivided case). The frequencies follow a geometric progression with base 2. The number of frequency bands $L$ is 8 for the subdivided model and 10 for the one-evaluation model [S1, unofficial].
3.  **Local Affine Parameter Prediction:** For each voxel $i$, predict the affine transformation parameters $(A_i, b_i)$ using the embedding network:
    $$ (A_i, b_i) = E_\phi(r_i, \gamma(i)) $$
    where $A_i$ is a $32 \times 4$ matrix and $b_i$ is a 32-dimensional bias vector [S1, unofficial].
4.  **Normalization of Parameters:**
    *   Normalize the matrix $A_i$ with its Frobenius norm and multiply by $\sqrt{32} \cdot 4$.
    *   Apply $\tanh$ activation to the predicted bias vector $b_i$ [S1, unofficial].
5.  **Coordinate Transformation:** Transform the local ray coordinate $r_i$ using the affine parameters:
    $$ z_i = A_i r_i + b_i $$
    where $r_i$ is treated as a 4-dimensional vector (likely homogeneous coordinates or ray parameters) [S1, unofficial].
6.  **Feature Embedding and Normalization:** The output of the affine transformation is treated as a feature vector $f$. Normalize $f$ with L2 normalization and multiply by $\sqrt{32}$ so the average square value is close to one [S1, unofficial].
7.  **Color and Alpha Prediction:** Compute color $c_i$ and alpha $\alpha_i$ using the color network:
    $$ (c_i, \alpha_i) = F_\theta(\gamma(A_i r_i + b_i), \gamma(i)) $$
    Note: The input to $F_\theta$ is the transformed coordinate $\gamma(A_i r_i + b_i)$ concatenated with the positional encoding $\gamma(i)$ [S1, unofficial].
8.  **Volume Rendering Accumulation:** Composite the sample colors and alphas sorted by distance from the ray origin:
    $$ c = \sum_{j \in V(r) \land j < i} \left( (1 - \alpha_j) \alpha_i c_i \right) \prod_{i \in V(r)} (1 - \alpha_i) $$
    This formula implies standard volume rendering accumulation where $\alpha_i$ is the alpha of the current sample and the product term represents the transmittance up to that point [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def positional_encoding(p, L):
    """
    Computes positional encoding for scalar p with L frequency bands.
    gamma(p) = (sin(2^0 pi p), cos(2^0 pi p), ..., sin(2^(L-1) pi p), cos(2^(L-1) pi p))
    """
    freq_bands = np.array([2**i for i in range(L)])
    angles = p * freq_bands * math.pi
    return np.concatenate([np.sin(angles), np.cos(angles)])

def ray_space_embedding_network(ray_coords, voxel_index, L):
    """
    Predicts local affine transformation parameters.
    Inputs: ray_coords (4,), voxel_index (scalar)
    Outputs: A (32x4 matrix), b (32,) vector
    """
    # 1. Positional Encoding of voxel index
    gamma_i = positional_encoding(voxel_index, L)
    
    # 2. Embedding Network E_phi (8-layer MLP, 256 hidden, skip connection)
    # Note: The specific weights of E_phi are not provided in the source.
    # This is a placeholder for the neural network forward pass.
    # In implementation, this would be a defined MLP class.
    raw_A, raw_b = E_phi_forward(ray_coords, gamma_i)
    
    # 3. Normalize A with Frobenius norm and scale
    frobenius_norm = np.linalg.norm(raw_A, 'fro')
    A = raw_A * (math.sqrt(32) * 4) / frobenius_norm
    
    # 4. Tanh activation for bias
    b = np.tanh(raw_b)
    
    return A, b

def color_network(transformed_coords, voxel_index, L):
    """
    Predicts color and alpha.
    Inputs: transformed_coords (32,), voxel_index (scalar)
    Outputs: color (3,), alpha (scalar)
    """
    # 1. Positional Encoding of voxel index
    gamma_i = positional_encoding(voxel_index, L)
    
    # 2. Feature Normalization
    # Normalize with L2 and multiply by sqrt(32)
    f = transformed_coords
    f = f / np.linalg.norm(f) * math.sqrt(32)
    
    # 3. Color Network F_theta (8-layer MLP, 256 hidden, skip connection)
    # Note: The specific weights of F_theta are not provided in the source.
    # This is a placeholder for the neural network forward pass.
    color, alpha = F_theta_forward(f, gamma_i)
    
    return color, alpha

def render_ray(ray, voxel_grid, L, subdivided=True):
    """
    Renders a single ray using the ray-space embedding method.
    """
    # 1. Intersect ray with voxel grid to get sample points
    if subdivided:
        # Intersect with each voxel's front and back planes
        # Yields local ray coordinates {r_i} for each voxel i in V(r)
        samples = intersect_ray_with_voxel_grid(ray, voxel_grid)
    else:
        # For small-baseline light fields, single evaluation per ray
        # samples = [ray] # Or appropriate sampling along the ray
        samples = sample_along_ray(ray)
    
    final_color = 0.0
    transmittance = 1.0
    
    # Sort samples by distance from ray origin
    samples.sort(key=lambda s: s.distance)
    
    for sample in samples:
        r_i = sample.coords
        i = sample.voxel_index
        
        # 2. Predict local affine parameters
        A, b = ray_space_embedding_network(r_i, i, L)
        
        # 3. Transform coordinates
        # r_i is treated as 4D vector
        transformed_coords = np.dot(A, r_i) + b
        
        # 4. Compute color and alpha
        c_i, alpha_i = color_network(transformed_coords, i, L)
        
        # 5. Accumulate
        # c = sum( (1 - alpha_j) * alpha_i * c_i ) * product(1 - alpha_i)
        # Note: The formula in source is slightly garbled but implies standard accumulation
        contribution = transmittance * alpha_i * c_i
        final_color += contribution
        transmittance *= (1 - alpha_i)
        
        # Early termination if transmittance is negligible
        if transmittance < 1e-5:
            break
            
    return final_color
```

**Parameters:**
*   **Embedding Space Dimension $N$:** 32 [S1, unofficial].
*   **Affine Matrix Size:** $32 \times 4$ [S1, unofficial].
*   **Bias Vector Size:** 32 [S1, unofficial].
*   **Positional Encoding Bands $L$:** 8 for subdivided model, 10 for one-evaluation model [S1, unofficial].
*   **Batch Size:** 4,096 for subdivided model, 8,192 for one-evaluation model [S1, unofficial].
*   **Training Iterations:** 50,000 with subdivision, 80,000 without [S1, unofficial].
*   **Network Architecture:** 8-layer MLP, 256 hidden units, one skip connection [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Plücker Coordinates:** Color level sets for Plücker coordinates are no longer affine, limiting the method's effectiveness for 360-degree scenes parameterized this way [S1, unofficial].
*   **Subdivision Cost:** Subdivision increases render time and training time linearly with grid resolution $N$ [S1, unofficial].
*   **Small-Baseline Scenes:** For small-baseline light fields (e.g., Stanford), subdivision should not be used; a single-evaluation per ray model with ray-space embedding is preferred [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is approximately 20 hours for sparse light fields (Real Forward-Facing, Shiny) at $32^3$ resolution, and 10 hours for dense light fields (Stanford) [S1, unofficial]. Rendering speed on Stanford is 0.11 seconds per frame (9.14 FPS at 512x512) [S1, unofficial].
*   **Memory Complexity:** The memory footprint is 5.4 MB for the model weights, compared to 4.6 MB for NeRF and 38.4 MB for NeX [S1, unofficial].
*   **Performance:** Outperforms AutoInt in quality (~2 dB) and speed (~30%) on Real Forward-Facing, and is competitive with NeRF on PSNR/SSIM while being >4.5x faster [S1, unofficial]. Outperforms NeRF, NeX, and X-Fields on Stanford Light Field dataset in all metrics [S1, unofficial].
*   **Strengths:** Handles complex view-dependent effects better than baselines; better trade-off between quality, speed, and memory [S1, unofficial].
*   **Limitations:** Requires subdivision for sparse light fields, increasing render and training time; less effective for 360-degree scenes with Plücker coordinates [S1, unofficial].

## Background
The method was introduced in "Learning Neural Light Fields with Ray-Space Embedding Networks" [S1, unofficial]. It is designed to handle both sparse (wide-baseline) and dense (narrow-baseline) light fields, achieving state-of-the-art quality on small-baseline datasets and competitive performance on sparse ones [S1, unofficial].

## Sources
[S1] Learning Neural Light Fields with Ray-Space Embedding Networks, https://doi.org/10.48550/arxiv.2112.01523, fetched 2026-10-26 (unofficial)
