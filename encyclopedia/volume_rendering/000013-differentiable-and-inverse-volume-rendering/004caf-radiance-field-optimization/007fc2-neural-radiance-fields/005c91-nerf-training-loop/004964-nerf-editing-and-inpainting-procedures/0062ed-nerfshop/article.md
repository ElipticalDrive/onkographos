# NeRFshop

Also called: Interactive Editing of Neural Radiance Fields

## Overview
NeRFshop is an end-to-end method for the interactive editing of full Neural Radiance Field (NeRF) scenes, specifically designed to allow users to select and deform objects through cage-based transformations [S1]. It distinguishes itself from other editing methods by integrating directly into the rendering pipeline of Instant-NGP, enabling real-time interaction via a GPU-friendly two-level interpolation scheme and volumetric membrane correction to minimize artifacts [S1]. Unlike methods that rely on external diffusion models or semantic priors for guidance, NeRFshop relies on direct geometric manipulation defined by user-drawn cages and scribbles [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF representation built on Instant-NGP, a user-defined cage mesh surrounding the target object, and displacement vectors for the cage vertices [S1].
*   **Output:** A modified NeRF representation where the selected object has been deformed, translated, scaled, rotated, or duplicated, with artifacts reduced by membrane interpolation [S1].

**Data Structures:**
The method relies on the data structures of Instant-NGP [S1]:
*   **Sparse Occupancy Grid:** A trainable grid used for acceleration, queried directly from CUDA kernels [S1].
*   **Cage Mesh:** A bounding mesh defined by vertices $\{\mathbf{v}_1, ..., \mathbf{v}_n\}$ surrounding the object to be edited [S1].
*   **Barycentric Coordinates:** Pre-computed Mean Value Coordinates (MVC) $\{\lambda_1, ..., \lambda_n\}$ for points within the cage volume [S1].

**Numbered Steps:**

1.  **Object Selection and Cage Building:**
    The user selects the region or object to edit using a scribble-based interface [S1]. The system then performs semi-automatic cage building, creating a bounding mesh around the selected volume [S1]. This process may involve adaptive cage mesh simplification inspired by Bounding Proxies [S1].

2.  **Ray Marching and Sample Remapping:**
    During rendering, rays are sampled [S1]. Before the neural network inference step, intermediate kernel routines remap the 3D sample positions $\mathbf{x}$ according to the user-defined edits [S1]. This maintains memory coherency and minimal throughput within the Instant-NGP SIMT (Single Instruction, Multiple Threads) execution model [S1].

3.  **Cage-Based Deformation:**
    To displace a sample point $\mathbf{x}$, the method computes generalized barycentric coordinates $\{\lambda_1, ..., \lambda_n\}$ relative to the canonical positions of the cage vertices $\{\mathbf{v}_1, ..., \mathbf{v}_n\}$ [S1]. These coordinates satisfy:
    $$
    \mathbf{x} = \sum_{i=1}^n \lambda_i \mathbf{v}_i
    $$
    subject to:
    $$
    \sum_{i=1}^n \lambda_i = 1 \quad \text{and} \quad \lambda_i \ge 0
    $$
    The method uses Mean Value Coordinates (MVC) for this computation due to their efficiency and simplicity [S1].

    The new position $\hat{\mathbf{x}}$ is derived as a weighted sum of the displaced cage vertices $\{\hat{\mathbf{v}}_1, ..., \hat{\mathbf{v}}_n\}$:
    $$
    \hat{\mathbf{x}} = \sum_{i=1}^n \lambda_i \hat{\mathbf{v}}_i
    $$
    The displaced vertices $\hat{\mathbf{v}}_i$ are determined by the user's interaction (e.g., dragging vertices) [S1].

4.  **Neural Network Inference:**
    The remapped point $\hat{\mathbf{x}}$ and the viewing direction $\mathbf{d}$ are passed to the Instant-NGP neural network to query density $\sigma$ and color $\mathbf{c}$ [S1].

5.  **Volume Rendering:**
    The final color $\hat{C}(r)$ along a ray $r$ is computed using standard volume rendering integration:
    $$
    \hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i
    $$
    where $T_i = \exp \left( -\sum_{j=1}^{i-1} \sigma_j \delta_j \right)$, $\sigma_i$ is the density, $c_i$ is the color, and $\delta_i$ is the interval between samples [S1].

6.  **Membrane-Based Correction (Artifact Reduction):**
    To reduce color and density artifacts resulting from the deformation, a preliminary membrane-based correction method is applied [S1]. This technique is inspired by Poisson Image Editing and operates on the volumetric data to smooth discontinuities introduced by the cage deformation [S1].

7.  **Distillation:**
    Once edits are finalized, a "distillation" step collapses all modifications and saves the result as a standard hashgrid NeRF representation, allowing it to be loaded in established pipelines without the editing overhead [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_with_edit(nerf_model, ray_origin, ray_direction, step_size, 
                     cage_vertices_original, cage_vertices_displaced, barycentric_coords):
    """
    Renders a single ray with cage-based deformation applied during sample remapping.
    
    Args:
        nerf_model: The Instant-NGP model (query function for sigma and color).
        ray_origin: 3D ray origin [x, y, z].
        ray_direction: Normalized 3D ray direction [dx, dy, dz].
        step_size: Uniform interval delta between samples.
        cage_vertices_original: List of original cage vertex positions [v1, ..., vn].
        cage_vertices_displaced: List of displaced cage vertex positions [v1_hat, ..., vn_hat].
        barycentric_coords: Pre-computed MVC weights [lambda1, ..., lambda_n] for the ray samples.
        
    Returns:
        Rendered color [r, g, b] and final transmittance T.
    """
    # 1. Sample points along the ray
    # Assuming N samples are determined by scene bounds and step_size
    N = 64  # Typical Instant-NGP sample count per ray
    samples_x = []
    for k in range(N):
        t = ray_origin[0] + k * step_size * ray_direction[0]
        t = ray_origin[1] + k * step_size * ray_direction[1]
        t = ray_origin[2] + k * step_size * ray_direction[2]
        # Note: In practice, bounds checking and sparse grid traversal handle this.
        # Here we simulate uniform sampling for clarity.
        samples_x.append([ray_origin[0] + k * step_size * ray_direction[0],
                          ray_origin[1] + k * step_size * ray_direction[1],
                          ray_origin[2] + k * step_size * ray_direction[2]])
        
    # 2. Remap samples using cage deformation
    samples_x_deformed = []
    for x in samples_x:
        # x is assumed to be inside the cage volume
        # barycentric_coords are pre-computed for this x relative to original cage
        x_hat = [0.0, 0.0, 0.0]
        for i in range(len(barycentric_coords)):
            x_hat[0] += barycentric_coords[i] * cage_vertices_displaced[i][0]
            x_hat[1] += barycentric_coords[i] * cage_vertices_displaced[i][1]
            x_hat[2] += barycentric_coords[i] * cage_vertices_displaced[i][2]
        samples_x_deformed.append(x_hat)
        
    # 3. Query NeRF at deformed positions
    densities = []
    colors = []
    for x_hat in samples_x_deformed:
        sigma, c = nerf_model.query(x_hat, ray_direction)
        densities.append(sigma)
        colors.append(c)
        
    # 4. Volume Render
    T = 1.0
    color = [0.0, 0.0, 0.0]
    for i in range(len(densities)):
        alpha = 1.0 - math.exp(-densities[i] * step_size)
        color[0] += T * alpha * colors[i][0]
        color[1] += T * alpha * colors[i][1]
        color[2] += T * alpha * colors[i][2]
        T *= (1.0 - alpha)
        
    return color, T

def apply_membrane_correction(nerf_model):
    """
    Applies volumetric membrane interpolation to reduce artifacts.
    Inspired by Poisson Image Editing.
    """
    # This step operates on the density and color fields of the NeRF
    # to smooth discontinuities caused by deformation.
    # Implementation details are preliminary in the source [S1].
    pass
```

**Parameters:**
*   **Coordinate System:** Mean Value Coordinates (MVC) are used for barycentric coordinate computation [S1].
*   **Base Architecture:** Instant-NGP [S1].

**Edge Cases and Pitfalls:**
*   **Points Outside Cage:** The deformation formula assumes points are within the convex hull or valid domain of the cage. Points outside the cage are not deformed (or behavior is undefined by the source, but typically MVC is only valid inside the cage or requires extension). The source notes $\lambda_i \ge 0$, which implies the point is within the convex hull of the cage vertices for standard MVC [S1].
*   **Memory Coherency:** The method must respect the SIMT execution model of Instant-NGP. Disrupting the traversal/inference/compaction cycle can lead to performance drops or incorrect rendering. The remapping must be done via intermediate kernel routines [S1].

## Operating characteristics
*   **Performance:** The method is designed for interactivity, leveraging the GPU acceleration of Instant-NGP. It maintains uniform GPU occupancy by distributing the fixed inference workload according to the number of active rays [S1].
*   **Complexity:** The complexity is dominated by the Instant-NGP rendering pipeline, with the added cost of computing barycentric coordinates and remapping samples. The use of MVC is noted for its efficiency [S1].
*   **Strengths:** Interactive free-form editing (deformation, translation, scale, rotation, duplication); reduction of "floaters" and other NeRF artifacts; direct integration with high-performance rendering [S1].
*   **Limitations:** Relies on user-defined cages, which can be tedious to create (though semi-automatic tools are provided); the membrane correction is described as "preliminary" [S1].

## Background
NeRFshop was introduced by Clément Jambon, Bernhard Kerbl, Georgios Kopanas, Stavros Diolatzis, Thomas Leimkühler, and George Drettakis in 2023 [S1]. It is published in the Proceedings of the ACM on Computer Graphics and Interactive Techniques [S1]. The work addresses the limitations of previous NeRF editing methods, which often lacked interactivity or comprehensive editing capabilities [S1]. It builds upon Instant-NGP [Müller et al. 2022] and utilizes concepts from cage-based deformations [Nieto and Susín 2013] and Mean Value Coordinates [Hormann and Floater 2006] [S1].

## Sources
[S1] NeRFshop: Interactive Editing of Neural Radiance Fields, https://doi.org/10.1145/3585499, fetched 2026-10-26
