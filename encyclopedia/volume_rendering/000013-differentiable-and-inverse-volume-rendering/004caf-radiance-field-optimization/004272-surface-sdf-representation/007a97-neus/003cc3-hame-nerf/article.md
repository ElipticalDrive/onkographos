# HAME-NeRF

Also called: High Accuracy Mesh Extraction Leveraging Neural Radiance Fields

## Overview
HAME-NeRF is a two-stage framework for extracting high-fidelity, textured surface meshes from RGB images by defining volume density as a Secant Hyperbolic Function applied to a Signed Distance Function (SDF) [S1]. It builds on [NeuS](6060-neus.md) by introducing a spatially-varying sharpness parameter $\beta(\mathbf{x})$ learned via an MLP, which enhances flexibility for complex surfaces compared to methods using fixed $\beta$ values [S1]. The method explicitly optimizes a mesh through differentiable rendering and iterative refinement, achieving superior geometric accuracy and visual quality on synthetic benchmarks compared to NeRF2Mesh [S1].

## How it works
HAME-NeRF operates in two stages: initialization of geometry and appearance using a grid-based NeRF, followed by mesh refinement via differentiable rendering [S1].

### Inputs and Outputs
*   **Inputs:** A set of $N$ RGB images with known camera poses [S1].
*   **Outputs:** A textured triangular mesh (vertices, faces, and diffuse/specular textures) and a learned scene representation [S1].

### Data Structures
1.  **Geometry Representation:**
    *   Multi-resolution feature grid $E^{\text{geo}}$ storing spatial features for SDF computation [S1].
    *   A shallow MLP that maps features from $E^{\text{geo}}$ to the SDF value [S1].
2.  **Appearance Representation:**
    *   Multi-resolution feature grid $E^{\text{app}}$ storing spatial features for appearance [S1].
    *   MLP$_1$: Maps $E^{\text{app}}(\mathbf{x})$ to diffuse color $\mathbf{c}_d$ and specular feature $\mathbf{f}_s$ [S1].
    *   MLP$_2$: Maps $\mathbf{f}_s$ and view direction $\mathbf{d}$ to specular color $\mathbf{c}_s$ [S1].
    *   MLP$_\beta$: Maps spatial coordinates $\mathbf{x}$ to the sharpness parameter $\beta(\mathbf{x})$ [S1].
3.  **Mesh Data:**
    *   Vertices $\mathbf{V}$ with per-vertex offsets learned during refinement [S1].
    *   Faces $\mathbf{F}$ with adaptive resolution based on rendering error [S1].

### Formulas
The volume density $\sigma$ is derived from the SDF and the spatially varying parameter $\beta(\mathbf{x})$:
$$
\sigma(\text{SDF}, \beta) = \frac{1}{4\beta} \cdot \frac{1}{\cosh^2\left(\frac{\text{SDF}}{2\beta}\right)} \quad (2)
$$
where $\beta(\mathbf{x})$ is output by MLP$_\beta(\mathbf{x})$ [S1].

Appearance is decomposed into diffuse and specular components:
$$
\mathbf{c}_d, \mathbf{f}_s = \psi(\text{MLP}_1(E^{\text{app}}(\mathbf{x}))) \quad (4)
$$
$$
\mathbf{c}_s = \psi(\text{MLP}_2(\mathbf{f}_s, \mathbf{d})) \quad (4)
$$
$$
\mathbf{c} = \mathbf{c}_d + \mathbf{c}_s \quad (5)
$$
where $\psi$ denotes a sigmoid activation, $\mathbf{f}_s$ encodes specular information, and $\mathbf{d}$ is the view direction [S1].

### Parameters
*   $\lambda_{\text{elk}}$: Weight for the Eikonal Loss [S1].
*   $\lambda_\beta$: Weight for the Beta Regularization Loss [S1].
*   Typical values: Not given in the sources [S1].

### Steps

#### Stage 1: Initialization
1.  **Train Grid-based NeRF:** Initialize a grid-based NeRF structure with an SDF component [S1].
    *   Compute SDF using $E^{\text{geo}}$ and a shallow MLP [S1].
    *   Compute density $\sigma$ using Equation (2) [S1].
    *   Compute appearance using Equations (4) and (5) [S1].
2.  **Optimize:** Minimize the total loss (defined below) to converge the NeRF representation [S1].
3.  **Extract Coarse Mesh:** Apply Marching Cubes to the converged SDF field to generate an initial coarse mesh [S1].

#### Stage 2: Refinement
1.  **Differentiable Rendering:** Use a differentiable rasterizer to render the current mesh and compute the photometric rendering loss against input images [S1].
2.  **Vertex Optimization:** Optimize vertex positions by learning per-vertex offsets using gradients from the pixel-wise rendering loss [S1].
3.  **Adaptive Mesh Resolution:**
    *   Identify faces with high rendering errors using k-means clustering [S1].
    *   Subdivide high-error faces to increase resolution [S1].
    *   Simplify low-error regions to decrease resolution [S1].
4.  **Iterate:** Repeat the refinement loop (rendering, vertex optimization, adaptive resolution) until convergence [S1].
5.  **Unbounded Scene Handling:** For unbounded scenes, partition the environment into regions of progressively lower resolution away from the center and apply regularization terms for smooth surfaces and bounded vertex displacements [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(grid, x, y, z, res):
    x = (x + 1.0) / 2.0 * (res - 1)
    y = (y + 1.0) / 2.0 * (res - 1)
    z = (z + 1.0) / 2.0 * (res - 1)
    x0, y0, z0 = math.floor(x), math.floor(y), math.floor(z)
    x1, y1, z1 = min(x0 + 1, res - 1), min(y0 + 1, res - 1), min(z0 + 1, res - 1)
    wx, wy, wz = x - x0, y - y0, z - z0
    c000 = grid[x0, y0, z0]; c100 = grid[x1, y0, z0]
    c010 = grid[x0, y1, z0]; c110 = grid[x1, y1, z0]
    c001 = grid[x0, y0, z1]; c101 = grid[x1, y0, z1]
    c011 = grid[x0, y1, z1]; c111 = grid[x1, y1, z1]
    c00 = (1 - wx) * c000 + wx * c100
    c01 = (1 - wx) * c001 + wx * c101
    c10 = (1 - wx) * c010 + wx * c110
    c11 = (1 - wx) * c011 + wx * c111
    c0 = (1 - wy) * c00 + wy * c10
    c1 = (1 - wy) * c01 + wy * c11
    return (1 - wz) * c0 + wz * c1

def mlp_forward(weights, biases, x):
    h = [max(0.0, sum(w * xi for w, xi in zip(weights[0], x)) + biases[0][i]) for i in range(len(biases[0]))]
    return [sum(w * hi for w, hi in zip(weights[1], h)) + biases[1][i] for i in range(len(biases[1]))]

def compute_density(sdf, beta):
    beta = max(beta, 1e-6)
    arg = sdf / (2 * beta)
    cosh_arg = (math.exp(arg) + math.exp(-arg)) / 2
    return (1.0 / (4 * beta)) * (1.0 / (cosh_arg ** 2))

def compute_appearance(app_grid, mlp1_w, mlp1_b, mlp2_w, mlp2_b, x, d, res):
    feat = trilinear_interpolate(app_grid, x[0], x[1], x[2], res)
    out = mlp_forward(mlp1_w, mlp1_b, feat)
    c_d = [1.0 / (1.0 + math.exp(-v)) for v in out[:3]]
    f_s = out[3:]
    c_s_in = [f_s[i] + d[i] for i in range(3)]
    c_s_out = mlp_forward(mlp2_w, mlp2_b, c_s_in)
    c_s = [1.0 / (1.0 + math.exp(-v)) for v in c_s_out]
    return [c_d[i] + c_s[i] for i in range(3)]

def compute_losses(mesh, camera_params, gt_colors, geo_grid, geo_mlp_w, geo_mlp_b, app_grid, mlp1_w, mlp1_b, mlp2_w, mlp2_b, beta_mlp_w, beta_mlp_b, lambda_elk, lambda_beta, res):
    c_hat = differentiable_rasterize(mesh.vertices, mesh.faces, camera_params) # [G] standard differentiable rasterizer
    L_render = sum((c_hat[i] - gt_colors[i]) ** 2 for i in range(len(gt_colors))) / len(gt_colors)

    x_samples = sample_near_surface(mesh)
    sdf_vals = [trilinear_interpolate(geo_grid, x[0], x[1], x[2], res) for x in x_samples]
    grad_sdf = compute_numerical_gradient(sdf_vals, x_samples)
    L_eik = sum((math.sqrt(sum(g**2 for g in grad)) - 1.0) ** 2 for grad in grad_sdf) / len(x_samples)

    beta_vals = mlp_forward(beta_mlp_w, beta_mlp_b, x_samples)
    L_beta = lambda_beta * sum(abs(b) for b in beta_vals) / len(beta_vals)

    L_total = L_render + lambda_elk * L_eik + L_beta
    return L_total

def refine_mesh(mesh, images, poses, num_iterations, lambda_elk, lambda_beta, geo_grid, geo_mlp, app_grid, mlp1, mlp2, mlp_beta, res):
    for i in range(num_iterations):
        L_total = compute_losses(mesh, poses, images, geo_grid, geo_mlp, app_grid, mlp1, mlp2, mlp_beta, lambda_elk, lambda_beta, res)
        gradients = compute_gradients(L_total)
        mesh.vertices += gradients.vertex_offsets
        errors = compute_rendering_errors(mesh, poses, images)
        high_error_faces = kmeans_cluster(errors, k=1)[0]
        mesh.subdivide_faces(high_error_faces)
        low_error_faces = kmeans_cluster(errors, k=1)[1]
        mesh.simplify_faces(low_error_faces)
    return mesh
```

### Edge Cases and Pitfalls
*   **Unbounded Scenes:** Requires partitioning the environment into regions of progressively lower resolution away from the center to maintain efficiency and accuracy [S1].
*   **Beta Instability:** Without regularization, $\beta(\mathbf{x})$ may vary unstably. The L1 penalty $\lambda_\beta |\beta(\mathbf{x})|$ is used to prevent this [S1].
*   **Precision:** The density formula involves division by $\beta$. If $\beta$ approaches zero, numerical instability may occur. The sources do not specify a lower bound for $\beta$, but the regularization encourages smooth transitions [S1].

## Subtopics

### NeRF2Mesh
A baseline method that applies Marching Cubes directly to a density field. HAME-NeRF improves upon this by using an SDF for mesh extraction and adaptive mesh refinement. See NeRF2Mesh.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. Training involves two stages: NeRF initialization and mesh refinement [S1]. The refinement stage includes iterative k-means clustering and mesh subdivision, which may increase computational cost compared to static NeRF methods [S1].
*   **Memory Complexity:** Uses multi-resolution feature grids for geometry and appearance, which are memory-efficient compared to dense voxel grids. The mesh size adapts to scene complexity [S1].
*   **Measured Performance:**
    *   On the NeRF-Synthetic dataset, HAME-NeRF outperforms NeRF2Mesh in Chamfer Distance, Normal Consistency, PSNR, and visual quality [S1].
    *   On the Mip-NeRF 360 dataset, it achieves comparable, though slightly lower, performance than NeRF2Mesh [S1].
*   **Strengths:** High-fidelity surface extraction, spatially varying sharpness control, adaptive mesh resolution, and compatibility with real-time graphics via mesh output [S1].
*   **Limitations:** Slightly lower performance on complex real-world scenes (Mip-NeRF 360) compared to NeRF2Mesh [S1]. Lighting is pre-baked into textures to avoid complex light estimation [S1].
*   **When to use:** When high-quality, editable 3D meshes are required for real-time rendering or simulation, and the scene is well-lit or pre-baked lighting is acceptable [S1].
*   **When not to use:** For unbounded scenes with extreme dynamic range or complex lighting without pre-baking, as the method relies on baked lighting [S1].

## Background
HAME-NeRF was proposed to address the difficulty of extracting accurate and editable 3D meshes from NeRFs, which are inherently volumetric and incompatible with polygonal meshes needed for real-time graphics and simulation [S1]. The method builds on the NeRF2Mesh pipeline but introduces an SDF-based density modeling and a learned spatially varying $\beta$ parameter [S1]. It was evaluated on the NeRF-Synthetic and Mip-NeRF 360 datasets [S1].

## Sources
[S1] HAME-NeRF: High Accuracy Mesh Extraction Leveraging Neural Radiance Fields, https://zenodo.org/records/18469075, fetched 2026-10-26
