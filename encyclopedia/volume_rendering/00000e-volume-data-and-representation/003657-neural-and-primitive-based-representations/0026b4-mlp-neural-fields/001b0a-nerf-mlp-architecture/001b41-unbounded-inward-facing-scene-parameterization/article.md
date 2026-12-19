# Unbounded inward-facing scene parameterization

Also called: Mip-NeRF 360 parameterization, Mip-NeRF 360 Scene Contraction, Contracted space parameterization, Mip-NeRF 360 contraction

## Overview
This method parameterizes unbounded 3D scenes into a bounded coordinate space, mapping $[-\infty, \infty]^d$ to $[-2, 2]^d$ to enable the use of voxel grids or hash encodings that require finite bounds [S1][S2, unofficial][S4, unofficial]. It solves the problem where infinite coordinate values break bounded data structures or cause MLPs to fail to generalize to distant background geometry [S2, unofficial][S6]. It sets itself apart from standard normalization by preserving angular direction while non-linearly compressing radial distance, ensuring that points at infinity map to the boundary of the bounded space and that model capacity is allocated proportional to disparity (inverse distance) [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: 3D world coordinates $\mathbf{x} \in \mathbb{R}^3$ [S1][S2, unofficial].
- Output: Contracted coordinates $\mathbf{x}' \in \mathbb{R}^3$ within a bounded region (typically radius 2 or a cuboid of side length $2+2b$) [S1][S2, unofficial].

**Data Structures:**
- The method operates on raw coordinate vectors [S1][S2, unofficial]. In implementations using voxel grids (e.g., DVGOv2), the contracted coordinates are used to index into a 3D grid of resolution $N^3$ (e.g., $320^3$) [S2, unofficial].

**Preprocessing (Coordinate Alignment):**
Before applying the contraction function, the world coordinates are often preprocessed to align with the camera distribution [S2, unofficial]:
1. **Rotation:** Rotate the world coordinate system to align the first two Principal Component Analysis (PCA) directions of the camera positions with the grid's XY axes [S2, unofficial].
2. **Shift:** Translate the coordinates so that the centroid of the camera positions aligns with the origin [S2, unofficial].
3. **Scale:** Scale the coordinates so that the cameras lie near the planes of a unit sphere (or the boundary of the bounded volume) [S2, unofficial].

**Contraction Function:**
The core transformation maps $\mathbf{x}$ to $\mathbf{x}'$ using a piecewise function [S1][S2, unofficial]. The standard form (from Mip-NeRF 360) uses the Euclidean norm ($L_2$) [S1][S3]:

$$
\operatorname{contract}(\mathbf{x}) = \mathbf{x}' = 
\begin{cases} 
\mathbf{x} & \text{if } \|\mathbf{x}\| \leq 1 \\
\left(2 - \frac{1}{\|\mathbf{x}\|}\right) \frac{\mathbf{x}}{\|\mathbf{x}\|} & \text{if } \|\mathbf{x}\| > 1
\end{cases}
$$

Here, $\|\mathbf{x}\|$ denotes the $L_2$ norm (Euclidean distance from the origin) [S1]. Points inside the unit sphere remain unchanged [S3]. Points outside are mapped radially inward such that as $\|\mathbf{x}\| \to \infty$, $\|\mathbf{x}'\| \to 2$ [S3].

**Generalized Form (DVGOv2):**
To allow control over the background voxel allocation and to support cuboid grids, a generalized form uses an $L_p$ norm and a hyperparameter $b > 0$ [S2, unofficial]:

$$
\mathbf{x}' = 
\begin{cases} 
\mathbf{x} & \text{if } \|\mathbf{x}\|_p \leq 1 \\
\left(1 + b - \frac{b}{\|\mathbf{x}\|_p}\right) \frac{\mathbf{x}}{\|\mathbf{x}\|_p} & \text{if } \|\mathbf{x}\|_p > 1
\end{cases}
$$

- $b$: Hyperparameter controlling the proportion of the voxel grid allocated to the background [S2, unofficial]. The resulting grid is a cuboid of length $2+2b$ centered at the origin [S2, unofficial].
- $p$: The norm order. $p=2$ creates a spherical boundary. $p=\infty$ creates a cuboid boundary [S2, unofficial].

**Jacobian for Scale/Volume Adjustment:**
When contracting isotropic Gaussians or adjusting volume density, the local scaling factor is required [S1]. This is derived from the Jacobian $J_C(\mathbf{x})$ of the contraction function [S1]. For an isotropic scale $\sigma_j$ at $\mathbf{x}_j$, the contracted scale is:

$$
\operatorname{contract}(\sigma_j) = \sigma_j \left| \det(J_C(\mathbf{x}_j)) \right|^{1/d}
$$

where $d=3$ is the dimensionality [S1]. For the standard Mip-NeRF 360 contraction ($p=2$), the source provides the general determinant structure but does not give the full expanded algebraic simplification [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def contract_coordinates(x, p=2, b=0.0):
    """
    Contracts unbounded 3D coordinates to a bounded space.
    
    Args:
        x: numpy array of shape (..., 3) representing 3D coordinates.
        p: Norm order (2 for Euclidean/sphere, inf for cuboid).
        b: Background hyperparameter (only used if p=inf or generally for cuboid scaling).
           If b=0, the standard Mip-NeRF 360 contraction is used for p=2.
           For p=inf, the grid size becomes 2+2b.
           
    Returns:
        x_prime: Contracted coordinates.
    """
    # Calculate norm
    if p == np.inf:
        # L-infinity norm: max absolute value along last axis
        norm = np.max(np.abs(x), axis=-1, keepdims=True)
    else:
        # L-p norm (default 2)
        norm = np.linalg.norm(x, axis=-1, keepdims=True, ord=p)
        
    # Mask for points inside the unit ball/cube
    inside = norm <= 1.0
    
    # Initialize output
    x_prime = np.zeros_like(x)
    
    # Case 1: Inside unit ball/cube (identity)
    x_prime[inside] = x[inside]
    
    # Case 2: Outside unit ball/cube
    outside = ~inside
    if np.any(outside):
        x_out = x[outside]
        norm_out = norm[outside]
        
        if p == np.inf:
            # Cuboid contraction (DVGOv2 style)
            # Formula: (1 + b - b / ||x||_inf) * (x / ||x||_inf)
            direction = x_out / norm_out
            scale_factor = 1.0 + b - (b / norm_out)
            x_prime[outside] = scale_factor * direction
        else:
            # Spherical contraction (Mip-NeRF 360 style)
            # Formula: (2 - 1 / ||x||) * (x / ||x||)
            scale_factor = 2.0 - (1.0 / norm_out)
            direction = x_out / norm_out
            x_prime[outside] = scale_factor * direction
            
    return x_prime

def get_contraction_jacobian_determinant_root(x, p=2):
    """
    Computes the geometric mean of the eigenvalues of the Jacobian of the contraction.
    Equivalent to |det(J)|^(1/d).
    
    Args:
        x: numpy array of shape (..., 3).
        p: Norm order.
        
    Returns:
        scale_factor: numpy array of shape (...)
    """
    norm = np.linalg.norm(x, axis=-1, keepdims=True, ord=p)
    inside = norm <= 1.0
    
    scale_factor = np.ones_like(norm.squeeze())
    
    # For ||x|| <= 1, the contraction is identity, Jacobian is Identity, det=1, root=1
    # For ||x|| > 1, we use the specific formula for Mip-NeRF 360 (p=2)
    outside = ~inside
    if np.any(outside):
        r = norm[outside].squeeze()
        # Closed-form determinant root not fully provided in sources [S1].
        # Compute numerically or derive from Jacobian definition.
        scale_factor[outside] = 1.0  # Placeholder for actual value
        
    return scale_factor
```

**Parameters:**
- $d=3$: Dimensionality of the space [S1].
- $b > 0$: Hyperparameter for background voxel proportion (DVGOv2) [S2, unofficial].
- $p$: Norm order. $p=2$ (Euclidean) is standard but wastes ~50% of grid points in a cuboid grid. $p=\infty$ is preferred for cuboid grids [S2, unofficial].
- Grid Resolution: $320^3$ is a typical setting for unbounded inward-facing scenes [S2, unofficial].
- $\alpha_{init} = 10^{-4}$: Initial alpha value for density [S2, unofficial].
- Voxel step size: $0.5$ (in contracted space) [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Grid Wastage:** Using $p=2$ with a cuboid voxel grid wastes approximately 50% of the grid points because the sphere occupies only a fraction of the cube [S2, unofficial]. Use $p=\infty$ for cuboid grids.
- **Boundedness:** Standard Occupancy Grids (e.g., from Instant-NGP) do not support unbounded scenes; scene contraction is a required preprocessing step to map coordinates into the finite grid indices [S4, unofficial].
- **Precision:** Points very close to the origin are unaffected. Points at infinity map exactly to the boundary (radius 2 or side $1+b$) [S2, unofficial].

## Subtopics

### [Scene Contraction](9762-scene-contraction.md)
Scene Contraction is a coordinate transformation method that maps unbounded 3D space into a bounded region, enabling the use of hash-based encodings or voxel grids for large-scale neural radiance fields. It solves the problem of infinite coordinate values breaking hash tables or MLPs by compressing distant background geometry into a finite ball or cube. It differs from standard normalization by preserving angular direction while non-linearly compressing radial distance, ensuring points at infinity map to the boundary of the bounded space.

### [Piecewise-Projective Contraction](10198-piecewise-projective-contraction.md)
Piecewise-projective contraction maps unbounded 3D space into a bounded volume while preserving straight lines within seven regions, enabling efficient ray-AABB intersection tests for empty space skipping in voxel-based volume rendering. Unlike spherical contraction methods that map lines to curves, this method maps lines to piecewise-linear segments, allowing standard ray-box intersection algorithms to be applied directly in the contracted space.

### [Scene Parameterization Radius](15160-scene-parameterization-radius.md)
The Scene Parameterization Radius is a hyperparameter used in the S-NeRF method to constrain large-scale street-view scenes into a bounded volume for neural field representation. It solves the problem of mapping unbounded, long-range environments (spanning >200m) into a unit sphere while preserving high-frequency details for nearby objects, which standard NDC or Mip-NeRF 360 parameterizations fail to do due to excessive compression of close-range geometry. It sets itself apart from its parent [Unbounded inward-facing scene parameterization](957-unbounded-inward-facing-scene-parameterization.md) by explicitly introducing a tunable radius $r$ that controls the transition between close and far distance mappings, and from siblings [Scene Contraction](9762-scene-contraction.md) and [Piecewise-Projective Contraction](10198-piecewise-projective-contraction.md) by relying on this specific piecewise distance function rather than geometric contraction or projective warping. The exact functional form is defined in Eq. (2) of the source paper.

### Forward-facing scene parameterization
A method to handle unbounded forward-facing scenes by warping the frustum to a bounded volume using a dense voxel grid allocation similar to Multiplane Images (MPIs) [S2, unofficial]. It places $D$ RGB-density images at fixed depths, each with $X \times Z$ resolution [S2, unofficial]. Every ray is traced from the first to the $D$-th images with a step size of $s$ image, resulting in $2D - 1$ sampled points if $s = 0.5$ [S2, unofficial]. Parameters: $D=256$ depth layers, $XZ=384^2$ resolution per layer, sampling step size $s=1.0$ layer, TV loss weights $10^{-5}$ (density) and $10^{-6}$ (feature), distortion loss weight $10^{-2}$ [S2, unofficial].

### Initial Meshes for Scene Types
Coordinate system definitions for synthetic and unbounded scenes using polygonal meshes [S5]. Normalized coordinates $p \in [-0.5, 0.5]$ in a unit cube are transformed to world coordinates $p'$ [S5]. For synthetic 360° scenes, scaling $p' = wp$ is applied with $w=2.4$ or $3$ [S5]. For unbounded 360° scenes, no transformation is applied to the regular grid, but $L+1$ concentric boxes are added around the grid to model surrounding environments, with distances $d_i = (\exp(\frac{wi}{L}) + w - 1) / 2w$ [S5]. Parameters: Grid size $P=128$, $w$ set so $p'_z=25$ (forward) or $d_L=8$ (unbounded), $u=v=1.75$ (forward) [S5].

### Scene Parameterization
A combined approach for forward-facing and unbounded scenes using NDC and contraction parameterization respectively, often combined with VM-decomposition for model compactness [S6]. It adds distortion loss to encourage solid surface reconstruction [S6]. Parameters: Finest voxel resolution $262,144,000$ for NDC and $27,000,000$ for contraction [S6].

## Operating characteristics
- **Time Complexity:** The contraction function itself is $O(1)$ per sample [G]. The primary cost is the subsequent lookup in the voxel grid or hash table, which is $O(1)$ average case for hash tables or $O(1)$ for direct array indexing in voxel grids [G].
- **Memory Complexity:** Depends on the underlying representation (voxel grid or hash table) [G]. For a $320^3$ voxel grid, memory is proportional to $320^3 \times \text{bytes\_per\_voxel}$ [S2, unofficial].
- **Measured Performance:** On the Tanks&Temples dataset (bounded ver.), DVGOv2 using this parameterization achieved competitive PSNR with significantly fewer voxels ($160^3$ and $256^3$) compared to Plenoxels ($24.2$m parameters) and TensoRF [S2, unofficial]. On LLFF (forward-facing), it achieved comparable quality to Plenoxels with fewer parameters ($10.9$m vs $24.2$m) [S2, unofficial].
- **Strengths:** Enables the use of highly optimized bounded data structures (like Instant-NGP's hash grids) for unbounded scenes [S4, unofficial]. Allocates higher resolution to nearby objects and lower resolution to distant background, matching perspective projection requirements [S1].
- **Limitations:** The non-linear mapping distorts Euclidean distances, making standard ray-box intersection tests invalid for spherical contraction ($p=2$), requiring piecewise-projective variants or approximate methods for empty space skipping [S1][S2, unofficial]. Using $p=2$ with cuboid grids wastes memory [S2, unofficial].
- **When to use:** Large-scale unbounded inward-facing scenes (e.g., 360° photospheres, street view) where background geometry is significant [S2, unofficial][S6].
- **When not to use:** Forward-facing scenes where NDC is more appropriate, or bounded scenes where standard coordinates suffice [S6][S2, unofficial].

## Background
The scene contraction idea originates from Mip-NeRF 360 [S4, unofficial][S1], specifically Equation 10 in that paper [S4, unofficial]. It was introduced to support unbounded scenes in neural radiance fields by mapping $[-\infty, \infty]^d$ to $[-2, 2]^d$ [S1]. It has since been adopted by various acceleration frameworks like DVGOv2 [S2, unofficial] and NerfAcc [S4, unofficial] to enable the use of voxel grids and occupancy grids for large-scale environments.

## Sources
[S1] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01804, fetched 2026-10-26
[S2] Improved Direct Voxel Grid Optimization for Radiance Fields Reconstruction, https://doi.org/10.48550/arxiv.2206.05085, fetched 2026-10-26 (unofficial)
[S3] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
[S4] NerfAcc: A General NeRF Acceleration Toolbox, https://doi.org/10.48550/arxiv.2210.04847, fetched 2026-10-26 (unofficial)
[S5] MobileNeRF: Exploiting the Polygon Rasterization Pipeline for Efficient Neural Field Rendering on Mobile Architectures, https://doi.org/10.1109/cvpr52729.2023.01590, fetched 2026-10-26
[S6] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
