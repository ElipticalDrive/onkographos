# GSurf

Also called: GSurf: Learning Signed Distance Fields from Splatting Opaque Gaussians for High-quality 3D Reconstruction

## Overview
GSurf is a single-branch framework for high-fidelity 3D surface reconstruction that jointly optimizes 2D Gaussian primitives and a neural Signed Distance Field (SDF) without an auxiliary volume-rendering branch [S1]. It solves the trade-off between the computational intensity of neural implicit surfaces and the geometric fragmentation of standard Gaussian Splatting by using Gaussian centroids for direct SDF supervision and opacity regularization to enforce a compact, opaque surface shell [S1]. Unlike hybrid approaches that rely on heavy volumetric sampling (e.g., NeuS, VolSDF, GSDF, 3DGSR) or point-cloud deformation methods that produce oversmoothed surfaces (e.g., GS-Pull), GSurf leverages the efficiency of splatting to achieve faster convergence and sharper geometric details [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view images of a scene [S1].
*   **Outputs:** An optimized set of 2D Gaussian primitives, a neural SDF network, and a final 3D mesh extracted via Marching Cubes on the SDF zero-level set [S1, 17501-3d-gaussian-splatting-for-surface-reconstruction.md].

**Data Structures:**
1.  **2D Gaussian Primitives:** Each primitive $k$ is defined by:
    *   Central position: $p_k \in \mathbb{R}^3$ [S1].
    *   Two principal tangent vectors: $t_u, t_v \in \mathbb{R}^3$ [S1].
    *   Two scaling factors: $s_u, s_v \in \mathbb{R}$ [S1].
    *   Opacity: $\alpha_k$ (scalar) [S1].
    *   Color/Appearance parameters: Managed by an MLP (see Appearance Modeling) [S1].
2.  **Neural SDF Network:** A Multi-Layer Perceptron (MLP) mapping 3D coordinates to signed distance values and normals [S1].
3.  **Appearance MLP:** A network integrating geometry cues (normals and geometric features from SDF) and viewing directions to predict view-dependent colors [S1].

**Transformation Matrix:**
The local tangent plane for primitive $k$ is defined by the transformation matrix $H \in \mathbb{R}^{4 \times 4}$ [S1]:
$$
H = \begin{bmatrix} R_k S_k & 0 \\ p_k & 1 \end{bmatrix}
$$
where $R_k = [t_u, t_v, t_u \times t_v]$ is the rotation matrix and $S_k = \text{diag}(s_u, s_v, 0)$ is the scaling matrix [S1]. A point in the local plane $P(u, v)$ is computed as:
$$
P(u, v) = p_k + s_u t_u u + s_v t_v v = H \begin{bmatrix} u \\ v \\ 1 \\ 1 \end{bmatrix}
$$
The 2D Gaussian value for a point $u = (u, v)^T$ in the local plane is:
$$
G(u) = \exp \left( -\frac{u^2 + v^2}{2} \right)
$$

**Algorithm Steps:**
1.  **Initialization:** Initialize a set of 2D Gaussian primitives from input images using standard 2DGS initialization [S1]. Initialize the SDF MLP and Appearance MLP with random weights [G].
2.  **Sorting:** Sort the 2D Gaussians based on the depth of their centers relative to the camera [S1].
3.  **Rendering (Splatting):** For each pixel $x$, cast a ray and accumulate color using volumetric alpha blending [S1]:
    $$
    c(x) = \sum_{i=1}^{N} w_i c_i
    $$
    where the weight $w_i$ for the $i$-th Gaussian is:
    $$
    w_i = \alpha_i G_i(u(x)) \prod_{j=1}^{i-1} (1 - \alpha_j G_j(u(x)))
    $$
    Here, $c_i$ is the color predicted by the Appearance MLP, and $u(x)$ is the local coordinate of the ray intersection with the Gaussian's tangent plane [S1].
4.  **SDF Supervision:** Feed the Gaussian centroids $p_k$ into the SDF network to obtain distances $d(p_k)$ and normals $n(p_k)$ [S1]. Supervise the SDF using a loss $L_{sdf}$ that encourages $d(p_k) \approx 0$ and $n(p_k)$ to align with surface normals [S1].
5.  **Opacity Regularization:** Apply an entropy-based loss $L_{ent}$ to the Gaussian opacities $\alpha_k$ to drive them toward binary values (0 or 1), effectively binarizing primitives into an opaque bounding shell and removing semi-transparent artifacts [S1].
6.  **Appearance Modeling:** Use the SDF-derived normals and geometric features, along with the viewing direction, as inputs to the Appearance MLP to predict view-dependent colors $c_i$ [S1]. Compute the image reconstruction loss $L_{gs}$ (including $L_{rgb}$, depth distortion $L_{dep}$, and depth-normal consistency $L_{dnc}$) [S1].
7.  **Pruning:** Periodically prune Gaussians with low opacity to retain a compact set of surface-supporting primitives [S1].
8.  **Optimization:** Minimize the total loss:
    $$
    L_{total} = L_{gs} + L_{sdf} + L_{ent}
    $$
    The specific weighting hyperparameters for the losses are not given in the sources.
9.  **Mesh Extraction:** After training, extract the mesh from the optimized SDF using Marching Cubes on the zero-level set [S1, 17501-3d-gaussian-splatting-for-surface-reconstruction.md].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_gaussian_value(u, v):
    return math.exp(-(u**2 + v**2) / 2.0)

def render_pixel(ray_origin, ray_direction, gaussians, sdf_network, appearance_network):
    # Sort Gaussians by depth along the ray
    sorted_gs = sorted(gaussians, key=lambda g: np.dot(g.position - ray_origin, ray_direction))
    accumulated_color = np.zeros(3)
    accumulated_alpha = 0.0

    for g in sorted_gs:
        # Project ray direction onto local tangent plane basis [t_u, t_v]
        u = float(np.dot(ray_direction, g.t_u))
        v = float(np.dot(ray_direction, g.t_v))

        g_val = compute_gaussian_value(u, v)
        weight = g.opacity * g_val
        alpha_contribution = weight * (1.0 - accumulated_alpha)

        # Query SDF for normal at centroid
        sdf_distance, sdf_normal = sdf_network(g.position)
        view_dir = ray_direction / np.linalg.norm(ray_direction)

        # Predict color using appearance network
        color = appearance_network(g.position, sdf_normal, view_dir)

        accumulated_color += alpha_contribution * color
        accumulated_alpha += alpha_contribution

        if accumulated_alpha >= 0.99:
            break
    return accumulated_color

def compute_entropy_loss(opacities):
    eps = 1e-7
    alpha = np.clip(opacities, eps, 1.0 - eps)
    return -np.mean(alpha * np.log(alpha) + (1.0 - alpha) * np.log(1.0 - alpha))

def prune_low_opacity(gaussians, threshold):
    return [g for g in gaussians if g.opacity >= threshold]

# Initialization
gaussians = initialize_2d_gaussians_from_images(images)  # Standard 2DGS initialization from multi-view images [S1]
sdf_network = init_random_mlp()  # Initialize SDF MLP with random weights [G]
appearance_network = init_random_mlp()  # Initialize Appearance MLP with random weights [G]

for iteration in range(num_iterations):
    # Render
    rendered_colors = []
    for pixel in pixels:
        ray_origin, ray_direction = cast_ray_from_pixel(pixel, camera)
        rendered_colors.append(render_pixel(ray_origin, ray_direction, gaussians, sdf_network, appearance_network))

    # Losses
    loss_gs = np.mean((np.array(rendered_colors) - np.array(ground_truth_images))**2)
    loss_sdf = np.mean([sdf_network(g.position)[0]**2 for g in gaussians])
    loss_ent = compute_entropy_loss([g.opacity for g in gaussians])

    # Total loss (weights not given in sources)
    total_loss = loss_gs + loss_sdf + loss_ent

    # Optimization step (standard backpropagation)
    optimizer.step()

    # Periodic pruning
    if iteration % prune_interval == 0:
        gaussians = prune_low_opacity(gaussians, threshold=0.01)

# Mesh extraction
mesh = marching_cubes(sdf_network, grid_resolution=256)  # Extract zero-level set [S1]
```

**Parameters:**
*   $\lambda_{sdf}$: Weight for SDF supervision loss. Not given in the sources.
*   $\lambda_{ent}$: Weight for opacity entropy loss. Not given in the sources.
*   Pruning threshold: Opacity threshold for removing Gaussians. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Reflective Surfaces:** Standard spherical harmonics for color representation struggle with reflective surfaces. GSurf uses an MLP for appearance modeling to handle view-dependent reflections more smoothly [S1].
*   **Semi-transparent Objects:** The opacity entropy regularization helps handle semi-transparent objects by binarizing opacities, but extreme transparency may still require careful tuning of $\lambda_{ent}$ [S1].
*   **Sparse Point Clouds:** GSurf is designed to fill geometric holes and suppress noise inherent in sparse point clouds by leveraging the continuous nature of the SDF [S1].
*   **Ill-posed Scenarios:** In highly ill-posed scenarios, the method may output a clean, outermost envelope as a predictable failure mode [S1].

## Operating characteristics
*   **Time Complexity:** $O(N_{gs})$ per iteration, where $N_{gs}$ is the number of Gaussians. This is significantly faster than hybrid methods like VolSDF or NeuS which have complexity $O(N_{ray} N_{smp})$ due to volumetric sampling [S1].
*   **Memory Complexity:** Proportional to the number of Gaussians and the size of the MLPs. GSurf produces fewer Gaussians than standard 3DGS or GS+SDF approaches, reducing memory footprint [S1].
*   **Performance:** Requires less training time (avoiding the 2-16 hours typical of volumetric SDF approaches) and produces fewer Gaussians while maintaining or exceeding reconstruction quality [S1].
*   **Strengths:** Fast convergence, compact representation, sharp geometric details, robust handling of reflective and semi-transparent surfaces, no need for an additional volume-rendering branch [S1].
*   **Limitations:** Relies on the quality of the initial Gaussian initialization. In highly ill-posed scenarios, the method may output a clean, outermost envelope as a predictable failure mode [S1].
*   **When to use:** Multi-view surface reconstruction where efficiency and geometric continuity are critical, especially for scenes with reflective or semi-transparent materials [S1].
*   **When not to use:** When explicit volumetric density information is required (e.g., for volume visualization), as GSurf focuses on surface reconstruction [S1].

## Background
GSurf was proposed by Baixin Xu, Jiangbei Hu, Jiaze Li, and Ying He from Nanyang Technological University and Dalian University of Technology [S1]. It was first published on arXiv in November 2024 (arXiv:2411.15723) and later published in the Computer-Aided Design journal in 2026 [S1]. The method addresses the limitations of existing neural implicit surfaces (computational intensity) and Gaussian Splatting (geometric fragmentation) by coupling continuous SDF learning with discrete Gaussian splatting [S1]. It builds on the principles of [Surface Reconstruction via SDF](22162-surface-reconstruction-via-sdf.md), specifically the joint optimization of Gaussians and SDFs, but distinguishes itself by eliminating the volume-rendering branch and using direct centroid supervision with opacity regularization [S1].

## Sources
[S1] GSurf: Learning signed distance fields from splatting opaque Gaussians for high-quality 3D reconstruction, https://doi.org/10.1016/j.cad.2026.104106, fetched 2026-10-26
