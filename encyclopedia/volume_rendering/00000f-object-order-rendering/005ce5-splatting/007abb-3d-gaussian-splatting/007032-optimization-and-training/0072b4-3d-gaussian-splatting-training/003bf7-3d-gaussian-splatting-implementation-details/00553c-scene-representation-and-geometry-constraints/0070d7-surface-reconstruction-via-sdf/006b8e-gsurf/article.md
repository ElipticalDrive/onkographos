# GSurf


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
    *   Opacity: $o_k$ (scalar) [S1].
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
1.  **Initialization:** Initialize a set of 2D Gaussian primitives using standard 2DGS initialization [23] (cited in [S1]). Initialize the SDF MLP and Appearance MLP with random weights [G].
2.  **Sorting:** Sort the 2D Gaussians based on the depth of their centers relative to the camera [S1].
3.  **Rendering (Splatting):** For each pixel $x$, cast a ray into the scene and accumulate color using volumetric alpha blending [S1]:
    $$
    c(x) = \sum_{i=1}^{N} w_i c_i
    $$
    where the weight $w_i$ for the $i$-th Gaussian is:
    $$
    w_i = o_i G_i(u(x)) \prod_{j=1}^{i-1} (1 - o_j G_j(u(x)))
    $$
    Here, $c_i$ is the color predicted by the Appearance MLP, and $u(x) = (u, v)^T$ denotes the local 2D coordinates of the ray-plane intersection on the Gaussian's tangent plane [S1].
4.  **SDF Supervision:** Feed the Gaussian centroids $p_k$ into the SDF network to obtain distances $d(p_k)$ and normals $n(p_k)$ [S1]. Supervise the SDF using a loss $L_{sdf}$ that encourages $d(p_k) \approx 0$ and aligns $n(p_k)$ with surface geometry [S1].
5.  **Opacity Regularization:** Apply an entropy-based loss $L_{ent}$ to the Gaussian opacities $o_k$ to drive them toward binary values (0 or 1), effectively binarizing primitives into an opaque bounding shell and removing semi-transparent artifacts [S1].
6.  **Appearance Modeling:** To handle view-dependent and reflective appearance, GSurf replaces standard spherical harmonics with an Appearance MLP that takes SDF-derived normals and geometric features alongside viewing directions [S1]. Compute the image reconstruction loss $L_{gs}$ (including $L_{rgb}$, depth distortion $L_{dep}$, and depth-normal consistency $L_{dnc}$) [S1].
7.  **Pruning:** Periodically prune Gaussians with low opacity to retain a compact set of surface-supporting primitives [S1].
8.  **Optimization:** Minimize the total loss:
    $$
    L_{total} = L_{gs} + L_{sdf} + L_{ent}
    $$
    The specific weighting hyperparameters for the losses are not given in the sources [S1].
9.  **Mesh Extraction:** After training, extract the mesh from the optimized SDF using Marching Cubes on the zero-level set [S1, 17501-3d-gaussian-splatting-for-surface-reconstruction.md].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

class MLP:
    def __init__(self, hidden_dim=256):
        self.W1 = np.random.randn(hidden_dim, 3) * 0.1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * 0.1
        self.b2 = np.zeros(hidden_dim)
        self.W3 = np.random.randn(4, hidden_dim) * 0.1
        self.b3 = np.zeros(4)

    def forward(self, x):
        h = np.maximum(0, np.dot(x, self.W1) + self.b1)
        h = np.maximum(0, np.dot(h, self.W2) + self.b2)
        return np.dot(h, self.W3) + self.b3

def compute_gaussian_value(u, v):
    return math.exp(-(u**2 + v**2) / 2.0)

def compute_entropy_loss(opacities):
    eps = 1e-7
    alpha = np.clip(opacities, eps, 1.0 - eps)
    return -np.mean(alpha * np.log(alpha) + (1.0 - alpha) * np.log(1.0 - alpha))

def ray_plane_intersection(ray_origin, ray_direction, center, t_u, t_v):
    n = np.cross(t_u, t_v)
    denom = np.dot(ray_direction, n)
    if abs(denom) < 1e-6:
        return None, None
    t = np.dot(center - ray_origin, n) / denom
    intersection = ray_origin + t * ray_direction
    vec = intersection - center
    u = np.dot(vec, t_u)
    v = np.dot(vec, t_v)
    return u, v

def render_pixel(ray_origin, ray_direction, gaussians, sdf_network, appearance_network):
    sorted_gs = sorted(gaussians, key=lambda g: np.dot(g.position - ray_origin, ray_direction))
    accumulated_color = np.zeros(3)
    accumulated_alpha = 0.0

    for g in sorted_gs:
        u, v = ray_plane_intersection(ray_origin, ray_direction, g.position, g.t_u, g.t_v)
        if u is None:
            continue
        g_val = compute_gaussian_value(u, v)
        weight = g.opacity * g_val
        alpha_contribution = weight * (1.0 - accumulated_alpha)

        sdf_output = sdf_network.forward(g.position)
        sdf_distance = sdf_output[0]
        sdf_normal = sdf_output[1:4]
        view_dir = ray_direction / np.linalg.norm(ray_direction)
        color = appearance_network.forward(np.concatenate([g.position, sdf_normal, view_dir]))

        accumulated_color += alpha_contribution * color
        accumulated_alpha += alpha_contribution
        if accumulated_alpha >= 0.99:
            break
    return accumulated_color

# Standard 2DGS initialization from multi-view images [23] (cited in [S1])
gaussians = initialize_2d_gaussians_from_images(images)
sdf_network = MLP(hidden_dim=256)
appearance_network = MLP(hidden_dim=256)
optimizer = Adam(parameters=[g.position, g.t_u, g.t_v, g.s_u, g.s_v, g.opacity, sdf_network.W1, sdf_network.b1, sdf_network.W2, sdf_network.b2, sdf_network.W3, sdf_network.b3, appearance_network.W1, appearance_network.b1, appearance_network.W2, appearance_network.b2, appearance_network.W3, appearance_network.b3])

for iteration in range(num_iterations):
    rendered_colors = []
    for pixel in pixels:
        ray_origin, ray_direction = cast_ray_from_pixel(pixel, camera)
        rendered_colors.append(render_pixel(ray_origin, ray_direction, gaussians, sdf_network, appearance_network))

    loss_gs = np.mean((np.array(rendered_colors) - np.array(ground_truth_images))**2)
    loss_sdf = np.mean([sdf_network.forward(g.position)[0]**2 for g in gaussians])
    loss_ent = compute_entropy_loss([g.opacity for g in gaussians])

    total_loss = loss_gs + loss_sdf + loss_ent
    optimizer.step()

    if iteration % prune_interval == 0:
        gaussians = [g for g in gaussians if g.opacity >= threshold]

mesh = marching_cubes(sdf_network, grid_resolution=256)
```

**Parameters:**
*   $\lambda_{sdf}$: Weight for SDF supervision loss. Not given in the sources [S1].
*   $\lambda_{ent}$: Weight for opacity entropy loss. Not given in the sources [S1].
*   Pruning threshold: Opacity threshold for removing Gaussians. Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Reflective Surfaces:** To handle view-dependent and reflective appearance, GSurf replaces standard spherical harmonics with an Appearance MLP that takes SDF-derived normals and geometric features alongside viewing directions [S1].
*   **Semi-transparent Objects:** The opacity entropy regularization helps handle semi-transparent objects by binarizing opacities, but extreme transparency may still require careful tuning of $\lambda_{ent}$ [S1].
*   **Sparse Point Clouds:** GSurf is designed to fill geometric holes and suppress noise inherent in sparse point clouds by leveraging the continuous nature of the SDF [S1].
*   **Ill-posed Scenarios:** In highly ill-posed scenarios, the method may output a clean, outermost envelope as a predictable failure mode [S1].

## Operating characteristics
*   **Time Complexity:** $O(N_{gs})$ per iteration, where $N_{gs}$ is the number of Gaussians [S1].
*   **Memory Complexity:** Proportional to the number of Gaussians and the size of the MLPs [S1].
*   **Performance:** Requires less training time (avoiding the 2-16 hours typical of volumetric SDF approaches) and produces fewer Gaussians while maintaining or exceeding reconstruction quality [S1].
*   **Strengths:** Fast convergence, compact representation, sharp geometric details, robust handling of reflective and semi-transparent surfaces, no need for an additional volume-rendering branch [S1].
*   **Limitations:** Relies on the quality of the initial Gaussian initialization. In highly ill-posed scenarios, the method may output a clean, outermost envelope as a predictable failure mode [S1].
*   **When to use:** Multi-view surface reconstruction where efficiency and geometric continuity are critical, especially for scenes with reflective or semi-transparent materials [S1].
*   **When not to use:** When explicit volumetric density information is required (e.g., for volume visualization), as GSurf focuses on surface reconstruction [S1].

## Background
GSurf was proposed by Baixin Xu, Jiangbei Hu, Jiaze Li, and Ying He from Nanyang Technological University and Dalian University of Technology [S1]. It was first published on arXiv in November 2024 (arXiv:2411.15723) and later published in the Computer-Aided Design journal in 2026 [S1]. The method addresses the limitations of existing neural implicit surfaces (computational intensity) and Gaussian Splatting (geometric fragmentation) by coupling continuous SDF learning with discrete Gaussian splatting [S1]. It builds on the principles of [Surface Reconstruction via SDF](22162-surface-reconstruction-via-sdf.md), specifically the joint optimization of Gaussians and SDFs, but distinguishes itself by eliminating the volume-rendering branch and using direct centroid supervision with opacity regularization [S1].

## Sources
[S1] GSurf: Learning signed distance fields from splatting opaque Gaussians for high-quality 3D reconstruction, https://doi.org/10.1016/j.cad.2026.104106, fetched 2026-10-26
