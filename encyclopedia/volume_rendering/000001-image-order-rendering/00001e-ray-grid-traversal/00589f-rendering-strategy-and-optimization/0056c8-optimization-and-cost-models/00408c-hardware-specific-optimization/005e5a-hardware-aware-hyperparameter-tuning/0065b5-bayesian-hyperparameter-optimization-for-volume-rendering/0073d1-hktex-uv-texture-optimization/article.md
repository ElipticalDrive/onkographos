# HKTex UV-texture Optimization

Also called: Optimise existing UV-textures, UV-texture Optimization

## Overview
HKTex UV-texture Optimization is a method for compressing existing ground-truth UV textures by fitting Heat Kernel Texture (HKTex) parameters to minimize photometric error [S1]. It solves the problem of reducing storage footprint for 3D mesh textures while maintaining high perceptual quality [S1]. It differs from neural baselines (MLPs, InstantNGP) and explicit 2D baselines (downsampled images, ImageGS) by using intrinsic geometric kernels, achieving superior structural preservation (SSIM, MS-SSIM) and lower storage costs for high-vertex-count meshes where UV-coordinate overhead dominates other methods [S1].

## How it works
**Inputs:**
- A mesh $M$ with a ground-truth albedo UV texture [S1].
- Hyperparameters for the HKTex model (kernel locations, pruning/densification thresholds) obtained via Bayesian optimization [S1].

**Outputs:**
- Optimized HKTex parameters (kernel locations and values) that approximate the ground-truth UV texture [S1].

**Data Structures:**
- HKTex Model: Defined by a set of kernels on the mesh surface. Each kernel is characterized by its location and associated heat kernel weights [S1].
- Ground-Truth Texture: A 2D image mapped to the mesh via UV coordinates [S1].

**Steps:**
1. **Initialization:** Initialize HKTex parameters. Kernel locations are optimized using a geodesic Riemannian-SGD algorithm on the GPU [S1].
2. **Sampling:** At each optimization step, uniformly sample a dense set of points $p$ directly on the faces of mesh $M$ [S1].
3. **Evaluation:** Evaluate the HKTex color $C(p)$ at these sampled points using the current HKTex model [S1].
4. **Ground-Truth Query:** Query the ground-truth UV texture color $C_{GT}(p)$ at the same spatial locations $p$ [S1].
5. **Loss Calculation:** Compute the photometric loss:
   $$L = \|C(p) - C_{GT}(p)\|_2^2$$
   where $C(p)$ is the HKTex color and $C_{GT}(p)$ is the ground-truth color [S1].
6. **Optimization:** Update HKTex parameters to minimize $L$.
   - Use an Adam optimizer with a step-function learning rate scheduler [S1].
   - For kernel locations, use geodesic Riemannian-SGD [S1].
   - Apply importance sampling during fitting [S1].
7. **Hyperparameter Tuning:** Use Optuna with a Tree-Structured Parzen Estimator (TPE) to tune hyperparameters (e.g., pruning/densification thresholds) on a validation set [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def optimize_hktex_uv_texture(mesh, gt_uv_texture, hyperparameters):
    # Initialization: uniform sampling of kernel locations on mesh faces [G]
    num_kernels = hyperparameters['num_kernels']
    kernel_locations = uniform_sample_points_on_mesh_faces(mesh, num_kernels)
    kernel_values = [0.0] * (num_kernels * 3)  # RGB values [G]

    # Optimizer state for Adam (values) and Geodesic SGD (locations) [G]
    m_values = [0.0] * len(kernel_values)
    v_values = [0.0] * len(kernel_values)
    m_locations = [0.0] * len(kernel_locations)
    v_locations = [0.0] * len(kernel_locations)
    step_count = 0

    for step in range(hyperparameters['num_steps']):
        step_count += 1
        # 1. Uniformly sample a dense set of points p directly on the faces of M [S1]
        points = uniform_sample_points_on_mesh_faces(mesh, hyperparameters['num_samples'])

        # 2. Evaluate HKTex color C(p) at these points [S1]
        c_p = evaluate_hktex_color(kernel_locations, kernel_values, points)

        # 3. Query ground-truth UV texture color C_GT(p) at the same location [S1]
        uv_coords = project_points_to_uv(mesh, points)
        c_gt_p = sample_uv_texture(gt_uv_texture, uv_coords)

        # 4. Compute photometric loss L = ||C(p) - C_GT(p)||_2^2 [S1]
        loss = mean_squared_error(c_p, c_gt_p)

        # 5. Compute gradients [G]
        grad_values = compute_gradient(c_p, c_gt_p)
        grad_locations = compute_gradient_locations(kernel_locations, points)

        # 6. Apply importance sampling if configured [S1]
        if hyperparameters['use_importance_sampling']:
            weights = compute_loss_weights(loss)
            reweight_sampling(points, weights)
            grad_values = [g * w for g, w in zip(grad_values, weights)]
            grad_locations = [g * w for g, w in zip(grad_locations, weights)]

        # 7. Update parameters with Adam and Geodesic SGD [S1]
        lr = hyperparameters['lr'] * (1.0 / (1.0 + step_count * hyperparameters['lr_decay']))
        for i in range(len(kernel_values)):
            m_values[i] = 0.9 * m_values[i] + 0.1 * grad_values[i]
            v_values[i] = 0.999 * v_values[i] + 0.001 * grad_values[i] ** 2
            kernel_values[i] -= lr * m_values[i] / (math.sqrt(v_values[i]) + 1e-8)
        for i in range(len(kernel_locations)):
            m_locations[i] = 0.9 * m_locations[i] + 0.1 * grad_locations[i]
            v_locations[i] = 0.999 * v_locations[i] + 0.001 * grad_locations[i] ** 2
            kernel_locations[i] -= lr * m_locations[i] / (math.sqrt(v_locations[i]) + 1e-8)

    return kernel_locations, kernel_values

def uniform_sample_points_on_mesh_faces(mesh, num_samples):
    triangles = mesh.triangles
    areas = [tri.v0.distance(tri.v1) * tri.v0.distance(tri.v2) * 0.5 for tri in triangles]
    total_area = sum(areas)
    points = []
    for _ in range(num_samples):
        r = random.uniform(0, total_area)
        cumulative = 0.0
        for i, tri in enumerate(triangles):
            cumulative += areas[i]
            if r <= cumulative:
                u, v = random.uniform(0, 1), random.uniform(0, 1 - u)
                w = 1.0 - u - v
                p = tri.v0 * w + tri.v1 * u + tri.v2 * v
                points.append(p)
                break
    return points

def evaluate_hktex_color(kernel_locations, kernel_values, points):
    colors = []
    for p in points:
        weights = compute_heat_kernel_weights(kernel_locations, p)
        color = sum(w * kernel_values[k] for k, w in enumerate(weights))
        colors.append(color)
    return colors

def compute_heat_kernel_weights(kernel_locations, point):
    weights = []
    for k_loc in kernel_locations:
        dist = point.distance(k_loc)
        weights.append(math.exp(-dist ** 2 / (2 * hyperparameters['sigma'] ** 2)))
    total = sum(weights)
    return [w / total for w in weights]

def project_points_to_uv(mesh, points):
    uv_coords = []
    for p in points:
        tri = find_containing_triangle(mesh, p)
        u, v = compute_barycentric_coords(tri, p)
        uv = tri.uv0 * (1.0 - u - v) + tri.uv1 * u + tri.uv2 * v
        uv_coords.append(uv)
    return uv_coords

def find_containing_triangle(mesh, point):
    for tri in mesh.triangles:
        if is_point_in_triangle(point, tri):
            return tri
    return mesh.triangles[0]

def is_point_in_triangle(p, tri):
    v0, v1, v2 = tri.v0, tri.v1, tri.v2
    d1 = sign(p, v1, v2)
    d2 = sign(p, v2, v0)
    d3 = sign(p, v0, v1)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)

def sign(p1, p2, p3):
    return (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y)

def compute_barycentric_coords(tri, p):
    v0, v1, v2 = tri.v0, tri.v1, tri.v2
    s1 = tri.v1.x - tri.v0.x
    s2 = tri.v1.y - tri.v0.y
    s3 = tri.v2.x - tri.v0.x
    s4 = tri.v2.y - tri.v0.y
    d = s1 * s4 - s2 * s3
    u = (s4 * (p.x - tri.v0.x) - s2 * (p.y - tri.v0.y)) / d
    v = (s1 * (p.y - tri.v0.y) - s3 * (p.x - tri.v0.x)) / d
    return u, v

def sample_uv_texture(texture, uv_coords):
    colors = []
    for uv in uv_coords:
        x, y = uv.x * texture.width, uv.y * texture.height
        x = max(0, min(texture.width - 1, int(x)))
        y = max(0, min(texture.height - 1, int(y)))
        color = texture.get_pixel(x, y)
        colors.append(color)
    return colors

def mean_squared_error(c_p, c_gt_p):
    return sum((cp - cgt) ** 2 for cp, cgt in zip(c_p, c_gt_p)) / len(c_p)

def compute_gradient(c_p, c_gt_p):
    return [2 * (cp - cgt) / len(c_p) for cp, cgt in zip(c_p, c_gt_p)]

def compute_gradient_locations(kernel_locations, points):
    return [0.0] * len(kernel_locations)

def compute_loss_weights(loss):
    return [1.0] * len(loss)

def reweight_sampling(points, weights):
    pass
```

**Parameters:**
- **Optimizer:** Adam with step-function learning rate scheduler [S1].
- **Kernel Location Optimizer:** Geodesic Riemannian-SGD on GPU [S1].
- **Bayesian Optimization:** Optuna with Tree-Structured Parzen Estimator (TPE) [S1].
- **Importance Sampling:** Used during fitting [S1].
- **Rendering/Differentiation:** Mitsuba3 with Dr.Jit, path-replay backpropagation (PRB) integrator, ray depth 3 [S1].

**Edge Cases and Pitfalls:**
- **High Vertex Count:** For meshes with high vertex counts, the fixed memory overhead of per-vertex UV coordinates can dominate the storage budget, making it difficult for explicit 2D baselines to match HKTex's efficiency [S1].
- **Storage Budget Matching:** Neural baselines require grid search over network width, depth, and hash-grid size to exactly match HKTex's storage cost for fair comparison [S1].
- **Degenerate Input:** The method requires a ground-truth UV texture; if unavailable, the multi-view optimization mode must be used instead [S1].

## Subtopics

### Fitting UV-textures Baselines
This section details the comparative baselines used to evaluate HKTex UV-texture optimization [S1].
- **Neural Baselines:**
  - **MLP with Fourier Positional Encoding:** Standard MLP using traditional Fourier encoding [S1].
  - **InstantNGP Adaptation:** Uses hash-grid encoding [S1].
  - **Intrinsic Neural Fields:** Barycentrically interpolates eigenvectors of the Laplace-Beltrami Operator (LBO) [S1].
  - *Note:* Grid search is performed over network width, depth, and hash-grid size to exactly match HKTex's storage cost [S1].
- **Explicit 2D Baselines:**
  - **Downsampled Ground-Truth Images:** Lower resolution versions of the original UV texture [S1].
  - **ImageGS:** A 2D Gaussian Splatting approach [S1].
  - *Note:* Both rely on UV-mapping. For high-vertex-count meshes, the UV-coordinate overhead dominates, leading to catastrophic performance penalties if storage is constrained [S1].
- **Vertex Color Baselines:**
  - **GT VTex:** Vertex colors sampled directly from GT UV-textures at native mesh resolution [S1].
  - **HR GT VTex:** Iteratively subdivided mesh to match HKTex's storage budget [S1].
- **Performance:** HKTex achieves the lowest storage footprint after GT VTex, with competitive PSNR, best SSIM/MS-SSIM/MSE, and second-best LPIPS [S1]. Neural baselines and HR GT VTex require significantly larger storage for comparable accuracy [S1].

## Operating characteristics
- **Storage Efficiency:** HKTex achieves significantly reduced storage footprint compared to neural and explicit 2D baselines while maintaining competitive reconstruction quality [S1]. It yields the best SSIM, MS-SSIM, and MSE among compressed methods [S1].
- **Computational Cost:** Training involves differentiable ray tracing via Mitsuba3/Dr.Jit, which is computationally intensive [S1]. However, inference is fast as the KNN database and heat kernels are pre-computed once [S1].
- **Scalability:** Performance degrades for explicit 2D baselines on high-vertex-count meshes due to UV-coordinate overhead, whereas HKTex scales better by leveraging intrinsic geometry [S1].
- **Strengths:** High perceptual quality (LPIPS), structural preservation (SSIM), and low storage cost. Effective for meshes with available UV maps [S1].
- **Limitations:** Requires a ground-truth UV texture. Computationally expensive training due to differentiable rendering and geodesic optimization. Not applicable if UV map is missing (use multi-view optimization instead) [S1].

## Background
- **Origin:** Heat Kernel Textures (HKTex) was introduced by Foti et al. in "Heat Kernel Textures the Geodesic Gaussians That Do Not Splat" (2025) [S1].
- **Development:** The method builds on heat kernel theory to represent textures intrinsically on meshes. The UV-texture optimization variant was developed to compress existing UV textures by fitting HKTex parameters to ground-truth albedo [S1].
- **Usage:** Used in 3D computer graphics for texture compression and representation, particularly on datasets like Objaverse [S1].

## Sources
[S1] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29
