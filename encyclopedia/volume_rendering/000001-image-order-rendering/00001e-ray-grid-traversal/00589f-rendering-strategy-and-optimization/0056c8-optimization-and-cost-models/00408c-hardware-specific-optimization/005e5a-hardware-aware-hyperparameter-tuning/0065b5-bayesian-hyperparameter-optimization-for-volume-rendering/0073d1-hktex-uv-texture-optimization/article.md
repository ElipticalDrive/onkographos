# HKTex UV-texture Optimization

Also called: Optimise existing UV-textures, UV-texture Optimization

## Overview
HKTex UV-texture Optimization compresses existing ground-truth UV textures by fitting Heat Kernel Texture (HKTex) parameters to minimize photometric error [S1]. It reduces storage footprint for 3D mesh textures while preserving high perceptual quality [S1]. It differs from neural baselines (MLPs, InstantNGP) and explicit 2D baselines (downsampled images, ImageGS) by leveraging intrinsic geometric kernels, achieving superior structural preservation (SSIM, MS-SSIM) and lower storage costs for high-vertex-count meshes where UV-coordinate overhead dominates [S1].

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
6. **Optimization:** Update HKTex parameters to minimize $L$. Use an Adam optimizer with a step-function learning rate scheduler [S1]. For kernel locations, use geodesic Riemannian-SGD [S1]. Apply importance sampling during fitting [S1].
7. **Hyperparameter Tuning:** Use Optuna with a Tree-Structured Parzen Estimator (TPE) to tune hyperparameters (e.g., pruning/densification thresholds) on a validation set [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def optimize_hktex_uv_texture(mesh, gt_uv_texture, hyperparameters):
    # Initialize HKTex parameters (kernel locations and values) [G]
    kernel_locations = initialize_kernel_locations(mesh, hyperparameters['num_kernels'])
    kernel_values = initialize_kernel_values(hyperparameters['num_kernels'])

    # Optimizer state for Adam (values) and Geodesic SGD (locations) [G]
    m_values = [0.0] * len(kernel_values)
    v_values = [0.0] * len(kernel_values)
    m_locations = [0.0] * len(kernel_locations)
    v_locations = [0.0] * len(kernel_locations)
    step_count = 0

    for step in range(hyperparameters['num_steps']):
        step_count += 1
        # 1. Uniformly sample a dense set of points p directly on the faces of M [S1]
        # Implementation details for mesh sampling and UV projection are not provided in the sources [G]
        points = sample_points_on_mesh_faces(mesh, hyperparameters['num_samples'])
        uv_coords = project_to_uv(mesh, points)

        # 2. Evaluate the HKTex color C(p) at these points [S1]
        # Heat kernel weight computation and color evaluation are not fully specified [G]
        c_p = evaluate_hktex_color(kernel_locations, kernel_values, points)

        # 3. Query the ground-truth UV texture color C_GT(p) at the same location [S1]
        c_gt_p = sample_uv_texture(gt_uv_texture, uv_coords)

        # 4. Compute photometric loss L = ||C(p) - C_GT(p)||_2^2 [S1]
        loss = mean_squared_error(c_p, c_gt_p)

        # 5. Compute gradients [G]
        grad_values = compute_gradient_values(c_p, c_gt_p)
        grad_locations = compute_gradient_locations(kernel_locations, points)

        # 6. Apply importance sampling if configured [S1]
        if hyperparameters['use_importance_sampling']:
            weights = compute_loss_weights(loss)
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

# Helper stubs for steps not detailed in the sources [G]
def initialize_kernel_locations(mesh, n): pass
def initialize_kernel_values(n): pass
def sample_points_on_mesh_faces(mesh, n): pass
def project_to_uv(mesh, points): pass
def evaluate_hktex_color(locs, vals, pts): pass
def sample_uv_texture(tex, uv): pass
def mean_squared_error(c_p, c_gt_p): return sum((a-b)**2 for a,b in zip(c_p, c_gt_p)) / len(c_p)
def compute_gradient_values(c_p, c_gt_p): return [2*(a-b)/len(c_p) for a,b in zip(c_p, c_gt_p)]
def compute_gradient_locations(locs, pts): pass
def compute_loss_weights(loss): return [1.0] * len(loss)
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
- **Input Requirement:** The method requires a ground-truth UV texture [S1]. A separate multi-view optimization mode exists for scenarios where only multi-view images are available [S1].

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
- **Limitations:** Requires a ground-truth UV texture. Computationally expensive training due to differentiable rendering and geodesic optimization. A separate multi-view optimization mode handles cases without UV maps [S1].

## Background
- **Origin:** Heat Kernel Textures (HKTex) was introduced by Foti et al. in "Heat Kernel Textures the Geodesic Gaussians That Do Not Splat" (2025) [S1].
- **Development:** The method builds on heat kernel theory to represent textures intrinsically on meshes. The UV-texture optimization variant was developed to compress existing UV textures by fitting HKTex parameters to ground-truth albedo [S1].
- **Usage:** Used in 3D computer graphics for texture compression and representation, particularly on datasets like Objaverse [S1].

## Sources
[S1] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29
