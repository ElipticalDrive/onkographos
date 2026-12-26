# Implicit Surface Field Function Evaluation

Also called: Field Function Evaluation

## Overview
Implicit Surface Field Function Evaluation computes the signed distance (or density) value $d = f(\mathbf{p})$ for a given 3D point $\mathbf{p}$ relative to a target surface, where $d < 0$ indicates the point is inside the volume, $d > 0$ indicates it is outside, and $d = 0$ lies on the contour [S3, unofficial]. This method serves as the fundamental query primitive for sphere tracing, ray marching, and mesh extraction algorithms [S1, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p} = (x, y, z)$ in world space [S3, unofficial].
*   **Input:** The implicit surface definition (analytical formula or voxel grid) [S2, unofficial][S3, unofficial].
*   **Input:** A transformation matrix $T$ applied to the surface [S3, unofficial].
*   **Output:** A scalar value $d \in \mathbb{R}$ representing the signed distance [S3, unofficial].
*   **Output (Optional):** The gradient $\nabla f(\mathbf{p})$ for normal computation [S2, unofficial].

**Data Structures:**
1.  **Analytical SDF:** Defined by a mathematical function $f(\mathbf{p})$ [S3, unofficial]. For a sphere of radius $R$, the structure stores the radius $R$ and center $\mathbf{c}$ [S3, unofficial].
2.  **Voxel Grid SDF:** A 3D tensor of shape $(res, res, res, 1)$ storing distance values at grid centers, wrapped in a texture object (e.g., `mi.Texture3f`) with acceleration disabled (`use_accel=False`) to allow arbitrary coordinate access [S2, unofficial].
3.  **Transformation Matrix:** A transformation matrix $T$ [S3, unofficial]. The evaluation routine must compute $T^{-1}$ to transform query points into the surface's local coordinate space [S3, unofficial].

**Numbered Steps:**
1.  **Validation:** If using a named SDF handler, validate the SDF name against a registry (e.g., `is_valid_sdf_name(name)`); if invalid, raise an error (e.g., `std::runtime_error`) [S1, unofficial].
2.  **Transformation:** If the surface has an associated transformation $T$, transform the query point $\mathbf{p}$ by the inverse matrix $T^{-1}$ to obtain the local point $\mathbf{p}_{local}$; if no transformation is applied, $\mathbf{p}_{local} = \mathbf{p}$ [S3, unofficial].
3.  **Evaluation:** Compute the field function value $d$ at $\mathbf{p}_{local}$:
    *   **Analytical:** Evaluate the closed-form equation (e.g., $d = \|\mathbf{p}_{local} - \mathbf{c}\|^2 - R^2$ for a sphere) [S3, unofficial].
    *   **Voxel Grid:** Sample the grid at $\mathbf{p}_{local}$ [S2, unofficial].
        *   If `SDF_MODE` is `'linear'`, perform trilinear interpolation of the grid values [S2, unofficial].
        *   If `SDF_MODE` is `'cubic'`, perform cubic interpolation [S2, unofficial].
4.  **Gradient Computation (Optional):**
    *   **Analytical:** Compute the analytical gradient $\nabla f(\mathbf{p}_{local})$.
    *   **Voxel Grid:**
        *   If `SDF_MODE` is `'linear'`, compute the gradient using central finite differences with step size $\epsilon = 10^{-5}$ along the x, y, and z axes [S2, unofficial].
        *   If `SDF_MODE` is `'cubic'`, retrieve the pre-computed gradient from the grid evaluation function [S2, unofficial].
5.  **Return:** Return the scalar distance $d$ [S3, unofficial]. If normals are requested, compute the directional derivative by normalizing the gradient and dotting it with the view direction $\mathbf{d}$ [S2, unofficial].

**Formulas:**
*   **Sphere SDF:** $f(x,y,z) = x^2 + y^2 + z^2 - R^2$, where $R$ is the radius [S3, unofficial].
*   **Finite Difference Gradient (Linear Mode):**
    $$ \nabla f(\mathbf{p}) \approx \left[ \frac{f(\mathbf{p} + \epsilon \hat{x}) - f(\mathbf{p} - \epsilon \hat{x})}{2\epsilon}, \frac{f(\mathbf{p} + \epsilon \hat{y}) - f(\mathbf{p} - \epsilon \hat{y})}{2\epsilon}, \frac{f(\mathbf{p} + \epsilon \hat{z}) - f(\mathbf{p} - \epsilon \hat{z})}{2\epsilon} \right] $$
    where $\epsilon = 10^{-5}$ [S2, unofficial].
*   **Directional Derivative:** For a direction $\mathbf{d}$, the derivative is $\nabla f(\mathbf{p}) \cdot \frac{\mathbf{d}}{\|\mathbf{d}\|}$ [S2, unofficial].

**Parameters:**
*   `SDF_MODE`: String, `'linear'` or `'cubic'`. `'cubic'` provides smoother geometry and robustness but is significantly slower [S2, unofficial].
*   `epsilon`: Float, default $10^{-5}$. Step size for finite difference gradient calculation in linear mode [S2, unofficial].
*   `dz`: Float. Delta step size along the +z axis for batch evaluation [S3, unofficial].
*   `num_points`: Integer. Number of points to evaluate in a single batch call [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Finite difference gradients in linear mode are sensitive to the choice of $\epsilon$; too small a value causes numerical noise, while too large a value reduces accuracy [S2, unofficial].
*   **Boundaries:** Analytical implementations should define bounding boxes (e.g., via `addBoundingBox`) to optimize culling, as determining bounds from the field function alone is non-trivial [S3, unofficial].
*   **Transformation Inversion:** Failing to apply $T^{-1}$ results in evaluating the surface at the wrong location, causing rendering artifacts [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def trilinear_interpolate(grid: np.ndarray, p: np.ndarray) -> float:
    """Performs standard trilinear interpolation on a 3D grid [G]."""
    ix, iy, iz = np.floor(p).astype(int)
    fx, fy, fz = p - np.floor(p)
    ix = np.clip(ix, 0, grid.shape[0] - 2)
    iy = np.clip(iy, 0, grid.shape[1] - 2)
    iz = np.clip(iz, 0, grid.shape[2] - 2)
    c000 = grid[ix, iy, iz, 0]
    c100 = grid[ix+1, iy, iz, 0]
    c010 = grid[ix, iy+1, iz, 0]
    c110 = grid[ix+1, iy+1, iz, 0]
    c001 = grid[ix, iy, iz+1, 0]
    c101 = grid[ix+1, iy, iz+1, 0]
    c011 = grid[ix, iy+1, iz+1, 0]
    c111 = grid[ix+1, iy+1, iz+1, 0]
    x0 = c000 * (1-fx) + c100 * fx
    x1 = c010 * (1-fx) + c110 * fx
    x2 = c001 * (1-fx) + c101 * fx
    x3 = c011 * (1-fx) + c111 * fx
    y0 = x0 * (1-fy) + x1 * fy
    y1 = x2 * (1-fy) + x3 * fy
    return y0 * (1-fz) + y1 * fz

def tricubic_interpolate(grid: np.ndarray, p: np.ndarray) -> float:
    """Performs standard tricubic interpolation on a 3D grid [G]."""
    ix, iy, iz = np.floor(p).astype(int)
    fx, fy, fz = p - np.floor(p)
    ix = np.clip(ix, 0, grid.shape[0] - 2)
    iy = np.clip(iy, 0, grid.shape[1] - 2)
    iz = np.clip(iz, 0, grid.shape[2] - 2)
    # Extract 2x2x2 corner values
    c = grid[ix:ix+2, iy:iy+2, iz:iz+2, 0]
    # Tensor product cubic interpolation
    def cubic_basis(t):
        t2, t3 = t*t, t*t*t
        return [2*t3 - 3*t2 + 1, -2*t3 + 3*t2, t3 - 2*t2 + t, t3 - t2]
    b = [cubic_basis(fx), cubic_basis(fy), cubic_basis(fz)]
    val = 0.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                val += c[i, j, k] * b[i][i] * b[j][j] * b[k][k]
    return val

def evaluate_sdf(p: np.ndarray, sdf_type: str, params: dict) -> float:
    """Evaluates the signed distance function at point p."""
    # Step 2: Transformation
    if 'transform_matrix' in params:
        T_inv = params['transform_matrix']
        p_hom = np.append(p, 1.0)
        p_local_hom = T_inv @ p_hom
        p_local = p_local_hom[:3]
    else:
        p_local = p

    # Step 3: Evaluation
    if sdf_type == 'analytical':
        radius = params['radius']
        center = params.get('center', np.array([0.0, 0.0, 0.0]))
        dist_sq = np.sum((p_local - center) ** 2)
        return dist_sq - radius ** 2
    elif sdf_type == 'voxel':
        grid = params['grid']
        mode = params.get('mode', 'linear')
        if mode == 'linear':
            return trilinear_interpolate(grid, p_local)
        elif mode == 'cubic':
            return tricubic_interpolate(grid, p_local)
        else:
            raise ValueError(f"Unknown SDF mode: {mode}")
    else:
        raise ValueError(f"Unknown SDF type: {sdf_type}")

def evaluate_sdf_batch(x0: float, y0: float, z0: float, dz: float, num_points: int, sdf_type: str, params: dict) -> np.ndarray:
    """Batch evaluation of field function along the +z axis [S3, unofficial]."""
    densities = np.empty(num_points)
    for i in range(num_points):
        p = np.array([x0, y0, z0])
        densities[i] = evaluate_sdf(p, sdf_type, params)
        z0 += dz
    return densities

def compute_gradient_sdf(p: np.ndarray, sdf_eval_fn, mode: str = 'linear', epsilon: float = 1e-5) -> np.ndarray:
    """Computes the gradient of the SDF at point p."""
    if mode == 'linear':
        grad = np.zeros(3)
        for i in range(3):
            p_plus = p.copy()
            p_minus = p.copy()
            p_plus[i] += epsilon
            p_minus[i] -= epsilon
            grad[i] = (sdf_eval_fn(p_plus) - sdf_eval_fn(p_minus)) / (2 * epsilon)
        return grad
    elif mode == 'cubic':
        # Retrieves pre-computed gradient from grid evaluator [S2, unofficial]
        # Standard cubic gradient evaluation [G]
        grad = np.zeros(3)
        for i in range(3):
            p_plus = p.copy()
            p_minus = p.copy()
            p_plus[i] += epsilon
            p_minus[i] -= epsilon
            grad[i] = (sdf_eval_fn(p_plus) - sdf_eval_fn(p_minus)) / (2 * epsilon)
        return grad
    else:
        raise ValueError(f"Unknown gradient mode: {mode}")
```

## Subtopics

### [Batched SDF Inference](2329-batched-sdf-inference.md)
Evaluates SDF values for a large set of spatial samples in batches to manage memory constraints during inference. It differs from single-sample evaluation by processing multiple points simultaneously, and from training methods by focusing solely on forward evaluation without gradient accumulation.

### [SDF Validity Check with Relaxation](2399-sdf-validity-check-with-relaxation.md)
Classifies SDF sample points as positive, negative, or valid based on whether their distance value falls within a threshold band around the zero-level set. It replaces hard Boolean thresholds with a relaxation factor to isolate surface-proximate samples for rendering or optimization. It differs from sibling methods like [Batched SDF Inference](2329-batched-sdf-inference.md) by focusing on local sample classification rather than global inference, and from [Eikonal SDF Refinement](4597-eikonal-sdf-refinement.md) by using a simple threshold check rather than solving the Eikonal equation for gradient correction [G].

### [SDF Training with Eikonal Loss](2553-sdf-training-with-eikonal-loss.md)
Trains a neural network to represent a surface as the zero-level set of a Signed Distance Function (SDF) by enforcing the Eikonal equation ($\|\nabla f\| = 1$) alongside data constraints. It solves the problem of reconstructing high-fidelity 3D shapes from raw point clouds or images without requiring pre-computed 3D supervision such as occupancy grids. Unlike NeRF, it uses SDF values and Eikonal regularization instead of density and color prediction.

### [DeepSDF Neural Network](3051-deepsdf-neural-network.md)
DeepSDF is a neural network architecture that learns a continuous signed distance field (SDF) representation for 3D shapes by mapping a shape-specific latent code and 3D coordinates to a signed distance value. It solves the problem of implicit surface reconstruction from sparse or unstructured data by learning a continuous implicit function parameterized as a multi-layer perceptron.

### [SDF Optimization via Finite Differences](3086-sdf-optimization-via-finite-differences.md)
This method optimizes the values of a Signed Distance Field (SDF) and associated learnable weights to minimize the geometric difference between an extracted mesh and a target reference mesh. It differs from standard SDF evaluation by treating SDF values as learnable parameters updated via gradient descent, using finite difference gradients for the SDF rather than analytical derivatives. It builds on SDF Evaluation Implementation [G].

### [Mandelbulb SDF Evaluation](4108-mandelbulb-sdf-evaluation.md)
The Mandelbulb SDF Evaluation computes the signed distance from a 3D point to the boundary of the Mandelbulb fractal using an iterative derivative-based estimation. It differs from standard primitives by using polar coordinate transformations and derivative tracking to approximate the distance to a non-algebraic surface. It builds on Implicit Surface Field Function Evaluation.

### [SDF and Material Optimization Pipeline](4458-sdf-and-material-optimization-pipeline.md)
This method optimizes a voxelized signed distance field (SDF) and associated material volumes (albedo, roughness, metallic) by minimizing the L1 difference between rendered images and reference images. It differs from pure geometry optimization by jointly updating material grids, and from neural SDF methods by using explicit grid-based representations with periodic upsampling. It builds on implicit surface field function evaluation for the forward rendering pass.

### [Augmented SDF](4725-augmented-sdf.md)
Augmented SDF is a conservative variant of a signed distance field (SDF) that embeds a bounding volume to accelerate field queries outside the volume. It replaces the expensive original SDF evaluation with a simpler, inexpensive distance-to-boundary function for points outside the volume, creating a discontinuous but conservative signed distance field. Unlike its siblings, it prioritizes query speed over continuity, making it unsuitable for smooth Boolean operators but highly effective for sphere tracing and polygonization.

### [Sweep-based SDF Generation](15499-sweep-based-sdf-generation.md)
Sweep-based SDF Generation is an algorithm to compute an approximate Signed Distance Field (SDF) texture efficiently without brute-force per-pixel distance calculation. It is intended for use in Sphere Tracing. The method sets itself apart from exact analytical SDF evaluations by using a multi-pass sweep approach that propagates distance information from rendered surface primitives through the volume, trading geometric precision for computational speed and texture-based storage.

### Blended ESDF Z-Buffer Extraction
A memory-efficient method to extract boundaries between multiple materials by storing the blended Extended Signed Distance Function (ESDF) in a Z-buffer and updating it for each material [S4].
**Steps:**
1. Store the blended ESDF of one material in a Z-buffer [S4].
2. Successively process other materials [S4].
3. Update the Z-buffer at each pixel where the current Z-buffer entry is greater than the current ESDF [S4].
4. Simultaneously store the corresponding material index in a frame buffer [S4].
**Formula:**
$$ m(x, y) = \arg \min_m \{s_m(x, y)\} $$
where $m(x,y)$ is the material index at pixel $(x,y)$, $s_m$ is the ESDF for material $m$, and the arg min selects the material with the minimum ESDF value [S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Cubic interpolation is significantly slower than linear interpolation but provides smoother geometry and theoretical robustness [S2, unofficial].
*   **Strengths:** Compact representation, exact zero-level set, supports arbitrary transformations [S3, unofficial].
*   **Limitations:** Analytical bounding box computation can be difficult [S3, unofficial].

## Background
Implicit surfaces were introduced as a compact way to describe 3D volumes using field functions $d = f(x,y,z)$ [S3, unofficial]. The concept of evaluating these functions for rendering and contouring (Marching Cubes, Dual Contouring) is foundational in computer graphics [S3, unofficial]. Modern implementations often involve differentiable rendering pipelines, such as those using SDFs for inverse rendering [S2, unofficial].

## Sources
[S1] hbaktash/subgrid-marching, https://github.com/hbaktash/subgrid-marching, fetched 2026-10-27 (unofficial)
[S2] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S3] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
[S4] Non-manifold Mesh Extraction from Time-varying Segmented Volumes used for Modeling a Human Heart, https://doi.org/10.2312/vissym/eurovis05/199-206, fetched 2026-10-26
