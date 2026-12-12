# Deformation Field Parametrization

Also called: Dynamic Deformation Modeling, Canonical Space Warping

## Overview
Deformation Field Parametrization addresses the problem of rendering dynamic, non-rigid scenes in volume rendering by mapping observed spatiotemporal coordinates to a static canonical space [G]. It solves the inconsistency of standard Neural Radiance Fields (NeRF), which assume static geometry, by introducing a learnable or parametric displacement field that warps query points before appearance evaluation [G]. It distinguishes itself from sibling methods by its specific choice of basis functions for the displacement field: some use structured splines for sparse data efficiency [11457-spline-based-deformation-field.md], others use neural networks conditioned on semantic codes [12044-deformation-guided-neural-fields.md], and others use global polynomial expansions for continuous time [19540-polynomial-motion-field.md] [G].

## Shared principles
Builds on [Dynamic and Deformation Modeling](13664-dynamic-and-deformation-modeling.md). The fundamental mathematical operation is the coordinate transformation from the observed space $(\mathbf{x}, t)$ to the canonical space $\mathbf{x}_0$:
$$ \mathbf{x}_0 = \mathbf{D}(\mathbf{x}, t) $$
where $\mathbf{D}$ is the deformation field. The radiance field is then queried as:
$$ \mathbf{V}(\mathbf{x}, t) = \mathbf{V}_0(\mathbf{D}(\mathbf{x}, t)) $$
where $\mathbf{V}_0$ is the static canonical volume. The deformation field $\mathbf{D}$ is parametrized differently in each child method (splines, MLPs, polynomials), but the integration step remains:
$$ C(r) = \sum_{i=1}^{N} T_i \left( 1 - \exp(-\sigma_i \delta_i) \right) c_i $$
with $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$.

## Subtopics

### [Spline-based Deformation Field](11457-spline-based-deformation-field.md)
This method parametrizes the deformation field using cubic B-splines with time-modulated weights to map observed spatial coordinates to a canonical static space, enabling volume reconstruction from sparse projection data [11457-spline-based-deformation-field.md]. It distinguishes itself from Neural Deformation Fields by replacing complex MLP-based displacement networks with structured spline bases, which allows for reconstruction from as few as two projections without requiring complex regularization like elastic energy [11457-spline-based-deformation-field.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_deformation_field(x, y, z, t, spline_grid, time_weights):
    # 1. Find surrounding grid cells for (x, y, z)
    # 2. Compute B-spline basis functions for the local cell
    # 3. Interpolate displacement vector using basis functions and control points
    # Note: Exact B-spline evaluation and time-weighting formula are not specified in sources [11457-spline-based-deformation-field.md]
    displacement = 0.0 # Placeholder for B-spline interpolation [G]
    # Interpolate time weights for continuous time t
    weighted_displacement = displacement * 1.0 # Placeholder for time weighting [G]
    return (x, y, z) + weighted_displacement

def render_dynamic_volume(camera_pose, time_t, canonical_volume, spline_grid, time_weights):
    # For each ray, sample points along the ray
    for point in ray_samples:
        # Map point from observed space to canonical space
        canonical_point = evaluate_deformation_field(point.x, point.y, point.z, time_t, spline_grid, time_weights)
        
        # Query the static canonical volume for density and color
        sigma, color = query_canonical_volume(canonical_volume, canonical_point)
        
        # Accumulate color using standard volume rendering equation
        # C(r) = sum(T_i * (1 - exp(-sigma_i * delta_i)) * c_i)
        pass
```

### [Deformation-Guided Neural Fields](12044-deformation-guided-neural-fields.md)
Deformation-Guided Neural Fields address the problem of rendering dynamic, articulated subjects (specifically faces) from static or sparse inputs by decoupling identity from pose and expression. Unlike standard [Neural Radiance Fields](4972-neural-radiance-fields.md) which assume a static scene, or methods relying solely on learned implicit deformations, this approach uses a parametric 3D Morphable Model (3DMM) to guide a deformation field MLP. This ensures that the deformation is physically plausible and controllable via explicit semantic sliders (pose, expression coefficients) rather than opaque latent vectors [12044-deformation-guided-neural-fields.md]. It sets itself apart from sibling methods like [Neural Deformation Field](12724-neural-deformation-field.md) by anchoring the deformation to a known geometric prior (the 3DMM mesh), reducing the degrees of freedom and preventing artifacts common in unconstrained deformation fields [12044-deformation-guided-neural-fields.md].

### [Neural Deformation Field](12724-neural-deformation-field.md)
The Neural Deformation Field (NDF) predicts per-point displacement in canonical space to accommodate non-rigid deformation in dynamic scenes, conditioned on target pose and signed height [12724-neural-deformation-field.md]. It extends Linear Blend Skinning (LBS), which only accounts for rigid transformations, by adding a neural network to model non-rigid motion for human avatars [12724-neural-deformation-field.md].

### [Local Rotation Estimation via SVD](14864-local-rotation-estimation-via-svd.md)
Local Rotation Estimation via SVD is a technique used in point-based neural radiance fields to correct view-dependent rendering artifacts caused by large rigid-body rotations during deformation [14864-local-rotation-estimation-via-svd.md]. It estimates the local rotation for each point in a deformed point cloud and interpolates this rotation to the query view direction, ensuring consistency between the deformed space and the canonical space training representation [14864-local-rotation-estimation-via-svd.md]. It differs from methods that twist rays back in canonical space or add extra information to features by introducing a dedicated ray-bending module that redirects the querying ray, avoiding increased model complexity [14864-local-rotation-estimation-via-svd.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_rotation_matrix(X, X_prime):
    # Center neighbor sets
    X_c = X - np.mean(X, axis=0)
    X_prime_c = X_prime - np.mean(X_prime, axis=0)
    # Covariance matrix
    H = X_prime_c.T @ X_c
    # SVD
    U, _, Vt = np.linalg.svd(H)
    # Rotation matrix
    R = U @ Vt
    # Reflection correction
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    return R

def render_with_ray_bending(query_point, query_view, point_cloud, deformation_mlp, radiance_field, k_neighbors):
    # 1. Deform query point
    translation = deformation_mlp(query_point)
    deformed_point = query_point + translation

    # 2. Extract canonical and deformed positions of neighbors
    # Note: k_neighbors selection and interpolation weights are not given in the sources [14864-local-rotation-estimation-via-svd.md]
    canonical_neighbors = np.array([p.x for p in k_neighbors])
    deformed_neighbors = np.array([deformation_mlp(p.x) + p.x for p in k_neighbors])

    # 3. Estimate local rotation via SVD
    R_local = compute_rotation_matrix(canonical_neighbors, deformed_neighbors)

    # 4. Interpolate rotation to query view direction
    # Specific interpolation formula not provided in sources [14864-local-rotation-estimation-via-svd.md]
    R_query = R_local

    # 5. Ray bending
    v_prime = R_query @ query_view

    # 6. Query radiance field
    sigma, r = radiance_field(deformed_point, v_prime)
    return sigma, r
```

### [Polynomial Motion Field](19540-polynomial-motion-field.md)
The Polynomial Motion Field models temporal deformation in dynamic volume rendering by representing the displacement of scene voxels as a polynomial function of time. It solves the problem of reconstructing dynamic scenes from sparse or limited angular views by warping a static template volume to arbitrary time points, enabling reconstruction without specialized sampling schemes or phase information [19540-polynomial-motion-field.md]. It differs from spline-based or neural deformation fields by using a global parametric polynomial basis, which allows for continuous time representation and post-optimization upsampling to arbitrary frame rates [19540-polynomial-motion-field.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def polynomial_motion_field(template_volume, sinograms, num_time_samples, target_resolution, poly_order=5):
    # 1. Time Sampling: N time samples linearly spaced in [0, 1]
    times = [i / (num_time_samples - 1) for i in range(num_time_samples)]
    
    # 2. Hierarchical Initialization: base resolution alpha < target_resolution
    alpha = 8
    # Initialize coefficient tensor C_alpha: shape (alpha^3, k, 3)
    C = [[[0.0 for _ in range(3)] for _ in range(poly_order + 1)] for _ in range(alpha**3)]
    
    # 3. Coarse-to-Fine Optimization
    while alpha < target_resolution:
        # Optimize C_alpha against sinogram measurements
        for _ in range(100):
            W = compute_warp_field(C, times, poly_order)
            predicted_volumes = warp_volume(template_volume, W, alpha)
            loss = compute_sinogram_loss(predicted_volumes, sinograms)
            # Standard gradient descent update step [G]
        
        # 4. Linear Upsampling to next resolution
        next_alpha = alpha * 2
        # Note: Upsampling formula not provided in sources [19540-polynomial-motion-field.md]
        C = linear_upsample_coefficients(C, next_alpha)
        alpha = next_alpha
        
    return C

def compute_warp_field(C, times, k):
    # C: list of voxels, each voxel has (k+1) coefficients for 3 dims
    # Returns W: list of voxels, each voxel has (N) time steps for 3 dims
    V = len(C)
    N = len(times)
    W = [[[0.0 for _ in range(N)] for _ in range(3)] for _ in range(V)]
    
    for v in range(V):
        for i in range(N):
            t = times[i]
            for d in range(3):
                val = 0.0
                for j in range(k + 1):
                    val += C[v][j][d] * (t ** j)
                W[v][i][d] = val
    return W

def linear_upsample_coefficients(C, next_alpha):
    # Trilinear interpolation upsampling for parametric field [19540-polynomial-motion-field.md]
    # Applies standard 3D trilinear interpolation to each of the (k+1)*3 coefficient channels
    next_C = [[[0.0 for _ in range(3)] for _ in range(len(C[0]))] for _ in range(next_alpha**3)]
    # Standard trilinear interpolation loop omitted; applies to each coefficient slice [G]
    return next_C

def warp_volume(template, W, resolution):
    # Differentiable grid sampling function [19540-polynomial-motion-field.md]
    # Samples template at coordinates offset by displacement W
    return template # Standard differentiable grid sampling [G]

def compute_sinogram_loss(predicted, sinograms):
    # Computes differentiable loss between predicted and measured sinograms [19540-polynomial-motion-field.md]
    return sum((p - s)**2 for p, s in zip(predicted, sinograms)) # Standard MSE loss [G]
```

## Background
The concept of canonical space warping for dynamic scenes originated in the context of Neural Radiance Fields to handle non-rigid motion [G]. Early works like [NeRFies](13428-deformable-neural-radiance-fields-nerfies.md) introduced MLP-based deformation fields [G]. Subsequent research explored more structured representations, such as spline bases for sparse data [11457-spline-based-deformation-field.md], 3DMM-guided fields for faces [12044-deformation-guided-neural-fields.md], and polynomial expansions for continuous time [19540-polynomial-motion-field.md] [G]. These methods are primarily used in dynamic novel view synthesis, medical imaging from sparse projections, and digital human avatars [G].

## Sources
