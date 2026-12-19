# Implicit Surface Field Function Evaluation

Also called: Field Function Evaluation, SDF Query, Isosurface Density Evaluation

## Overview
Implicit Surface Field Function Evaluation computes the signed distance (or density) value $d = f(\mathbf{p})$ for a given 3D point $\mathbf{p}$ relative to a target surface, where $d < 0$ indicates the point is inside the volume, $d > 0$ indicates it is outside, and $d = 0$ lies on the contour [S3, unofficial]. This method serves as the fundamental query primitive for sphere tracing, ray marching, and mesh extraction algorithms [S1, unofficial][S3, unofficial]. It differs from sibling methods like [Batched SDF Inference](2329-batched-sdf-inference.md) by focusing on the mathematical evaluation of the field function itself rather than memory-constrained batch processing, and from [SDF Validity Check with Relaxation](2399-sdf-validity-check-with-relaxation.md) by providing raw metric values rather than classification labels [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p} = (x, y, z)$ in world space.
*   **Input:** The implicit surface definition (analytical formula, voxel grid, or neural network).
*   **Input:** A transformation matrix $T$ applied to the surface.
*   **Output:** A scalar value $d \in \mathbb{R}$ representing the signed distance.
*   **Output (Optional):** The gradient $\nabla f(\mathbf{p})$ for normal computation.

**Data Structures:**
1.  **Analytical SDF:** Defined by a mathematical function $f(\mathbf{p})$. For a sphere of radius $R$, the structure stores the radius $R$ and center $\mathbf{c}$ [S3, unofficial].
2.  **Voxel Grid SDF:** A 3D tensor of shape $(res, res, res, 1)$ storing distance values at grid centers. The grid is wrapped in a texture object (e.g., `mi.Texture3f`) with acceleration disabled (`use_accel=False`) to allow arbitrary coordinate access [S2, unofficial].
3.  **Transformation Matrix:** A $4 \times 4$ matrix $T$. The evaluation routine must compute $T^{-1}$ to transform query points into the surface's local coordinate space [S3, unofficial].

**Numbered Steps:**
1.  **Validation:** If using a named SDF handler, validate the SDF name against a registry. If invalid, raise an error (e.g., `std::runtime_error`) [S1, unofficial].
2.  **Transformation:** If the surface has an associated transformation $T$, transform the query point $\mathbf{p}$ by the inverse matrix $T^{-1}$ to obtain the local point $\mathbf{p}_{local}$. If no transformation is applied, $\mathbf{p}_{local} = \mathbf{p}$ [S3, unofficial].
3.  **Evaluation:** Compute the field function value $d$ at $\mathbf{p}_{local}$:
    *   **Analytical:** Evaluate the closed-form equation (e.g., $d = \|\mathbf{p}_{local} - \mathbf{c}\|^2 - R^2$ for a sphere) [S3, unofficial].
    *   **Voxel Grid:** Sample the grid at $\mathbf{p}_{local}$.
        *   If `SDF_MODE` is `'linear'`, perform trilinear interpolation of the grid values [S2, unofficial].
        *   If `SDF_MODE` is `'cubic'`, perform tricubic interpolation [S2, unofficial].
4.  **Gradient Computation (Optional):**
    *   **Analytical:** Compute the analytical gradient $\nabla f(\mathbf{p}_{local})$.
    *   **Voxel Grid:**
        *   If `SDF_MODE` is `'linear'`, compute the gradient using central finite differences with step size $\epsilon = 10^{-5}$ along the x, y, and z axes [S2, unofficial].
        *   If `SDF_MODE` is `'cubic'`, retrieve the pre-computed gradient from the grid evaluation function [S2, unofficial].
5.  **Return:** Return the scalar distance $d$. If normals are requested, return the normalized gradient vector.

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
*   **Precision:** Finite difference gradients in linear mode are sensitive to the choice of $\epsilon$. Too small a value causes numerical noise; too large a value reduces accuracy [S2, unofficial].
*   **Boundaries:** Analytical implementations should define bounding boxes (e.g., via `addBoundingBox`) to optimize culling, as determining bounds from the field function alone is non-trivial [S3, unofficial].
*   **Transformation Inversion:** Failing to apply $T^{-1}$ results in evaluating the surface at the wrong location, causing rendering artifacts [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_sdf(p: np.ndarray, sdf_type: str, params: dict) -> float:
    """
    Evaluates the signed distance function at point p.
    
    Args:
        p: Query point (3,)
        sdf_type: 'analytical' or 'voxel'
        params: Dictionary containing type-specific parameters
        
    Returns:
        d: Signed distance value
    """
    # Step 2: Transformation
    if 'transform_matrix' in params:
        T_inv = params['transform_matrix']
        # Homogeneous coordinates for transformation
        p_hom = np.append(p, 1.0)
        p_local_hom = T_inv @ p_hom
        p_local = p_local_hom[:3]
    else:
        p_local = p

    # Step 3: Evaluation
    if sdf_type == 'analytical':
        # Example: Sphere
        radius = params['radius']
        center = params.get('center', np.array([0.0, 0.0, 0.0]))
        dist_sq = np.sum((p_local - center) ** 2)
        d = dist_sq - radius ** 2
    elif sdf_type == 'voxel':
        grid = params['grid']
        mode = params.get('mode', 'linear')
        if mode == 'linear':
            # Trilinear interpolation placeholder
            d = trilinear_interpolate(grid, p_local)
        elif mode == 'cubic':
            # Tricubic interpolation placeholder
            d = tricubic_interpolate(grid, p_local)
        else:
            raise ValueError(f"Unknown SDF mode: {mode}")
    else:
        raise ValueError(f"Unknown SDF type: {sdf_type}")

    return d

def compute_gradient_sdf(p: np.ndarray, sdf_eval_fn, mode: str = 'linear', epsilon: float = 1e-5) -> np.ndarray:
    """
    Computes the gradient of the SDF at point p.
    
    Args:
        p: Query point (3,)
        sdf_eval_fn: Function that evaluates SDF given a point
        mode: 'linear' (finite difference) or 'cubic' (analytical/grid gradient)
        epsilon: Step size for finite differences
        
    Returns:
        grad: Gradient vector (3,)
    """
    if mode == 'linear':
        # Central finite differences
        grad = np.zeros(3)
        for i in range(3):
            p_plus = p.copy()
            p_minus = p.copy()
            p_plus[i] += epsilon
            p_minus[i] -= epsilon
            grad[i] = (sdf_eval_fn(p_plus) - sdf_eval_fn(p_minus)) / (2 * epsilon)
        return grad
    elif mode == 'cubic':
        # Placeholder for cubic gradient retrieval
        # In practice, this might call a specialized grid function
        return cubic_gradient_evaluator(p)
    else:
        raise ValueError(f"Unknown gradient mode: {mode}")
```

## Subtopics

### [Batched SDF Inference](2329-batched-sdf-inference.md)
Evaluates SDF values for a large set of spatial samples in batches to manage memory constraints during inference. It differs from single-sample evaluation by processing multiple points simultaneously, and from training methods by focusing solely on forward evaluation without gradient accumulation.

### [SDF Validity Check with Relaxation](2399-sdf-validity-check-with-relaxation.md)
Classifies SDF sample points as positive, negative, or valid based on whether their distance value falls within a threshold band around the zero-level set. It replaces hard Boolean thresholds with a relaxation factor to isolate surface-proximate samples for rendering or optimization. It differs from sibling methods like [Batched SDF Inference](2329-batched-sdf-inference.md) by focusing on local sample classification rather than global inference, and from [Eikonal SDF Refinement](4597-eikonal-sdf-refinement.md) by using a simple threshold check rather than solving the Eikonal equation for gradient correction [G].

### [SDF Training with Eikonal Loss](2553-sdf-training-with-eikonal-loss.md)
Trains a neural network to represent a surface as the zero-level set of a Signed Distance Function (SDF) by enforcing the Eikonal equation ($\|\nabla f\| = 1$) alongside data constraints. It solves the problem of reconstructing high-fidelity 3D shapes from raw point clouds or images without requiring pre-computed 3D supervision such as occupancy grids. Unlike occupancy-based methods, it explicitly regularizes the gradient magnitude to ensure the output is a valid metric distance field, distinguishing it from siblings like [DeepSDF Neural Network](3051-deepsdf-neural-network.md) which focuses on latent code optimization, and [SDF Optimization via Finite Differences](3086-sdf-optimization-via-finite-differences.md) which may lack the global geometric regularization.

### [DeepSDF Neural Network](3051-deepsdf-neural-network.md)
DeepSDF is a neural network architecture that learns a continuous signed distance field (SDF) representation for 3D shapes by mapping a shape-specific latent code and 3D coordinates to a signed distance value. It solves the problem of implicit surface reconstruction from sparse or unstructured data by learning a continuous implicit function parameterized as a multi-layer perceptron. Unlike [Vox2SDF](4047-vox2sdf.md), which encodes a discrete voxel grid into a latent vector for exact reconstruction, DeepSDF uses a learned prior over shape variations, enabling generalization to unseen shapes within a category at the cost of producing a probabilistic average rather than an exact replica.

### [SDF Optimization via Finite Differences](3086-sdf-optimization-via-finite-differences.md)
This method optimizes the values of a Signed Distance Field (SDF) and associated learnable weights to minimize the geometric difference between an extracted mesh and a target reference mesh. It differs from standard SDF evaluation by treating SDF values as learnable parameters updated via gradient descent, using finite difference gradients for the SDF rather than analytical derivatives. It builds on SDF Evaluation Implementation [G].

### [Mandelbulb SDF Evaluation](4108-mandelbulb-sdf-evaluation.md)
The Mandelbulb SDF Evaluation computes the signed distance from a 3D point to the boundary of the Mandelbulb fractal using an iterative derivative-based estimation. It differs from standard primitives by using polar coordinate transformations and derivative tracking to approximate the distance to a non-algebraic surface. It builds on SDF Evaluation Implementation.

### [SDF and Material Optimization Pipeline](4458-sdf-and-material-optimization-pipeline.md)
This method optimizes a voxelized signed distance field (SDF) and associated material volumes (albedo, roughness, metallic) by minimizing the L1 difference between rendered images and reference images. It differs from pure geometry optimization by jointly updating material grids, and from neural SDF methods by using explicit grid-based representations with periodic upsampling. It builds on SDF Evaluation Implementation for the forward rendering pass.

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
*   **Time Complexity:** $O(1)$ for analytical primitives. $O(1)$ for voxel grid lookups (with interpolation overhead). Batched evaluation reduces overhead per point [S3, unofficial].
*   **Memory Complexity:** $O(1)$ for analytical primitives. $O(res^3)$ for voxel grid storage [S2, unofficial].
*   **Performance:** Cubic interpolation is theoretically more robust and produces smoother geometry but is significantly slower than linear interpolation [S2, unofficial].
*   **Strengths:** Compact representation, exact zero-level set, supports arbitrary transformations [S3, unofficial].
*   **Limitations:** Analytical bounding box computation can be difficult [S3, unofficial]. Voxel grids suffer from resolution limits and memory usage [S2, unofficial].

## Background
Implicit surfaces were introduced as a compact way to describe 3D volumes using field functions $d = f(x,y,z)$ [S3, unofficial]. The concept of evaluating these functions for rendering and contouring (Marching Cubes, Dual Contouring) is foundational in computer graphics [S3, unofficial]. Modern implementations often involve differentiable rendering pipelines, such as those using SDFs for inverse rendering [S2, unofficial].

## Sources
[S1] hbaktash/subgrid-marching, https://github.com/hbaktash/subgrid-marching, fetched 2026-10-27 (unofficial)
[S2] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S3] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
[S4] Non-manifold Mesh Extraction from Time-varying Segmented Volumes used for Modeling a Human Heart, https://doi.org/10.2312/vissym/eurovis05/199-206, fetched 2026-10-26
