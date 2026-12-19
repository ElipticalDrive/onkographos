# Iterative Reconstruction with Local Support Basis Functions

Also called: Algebraic Reconstruction with Visual Hull and Local Basis, Sparse-View Tomographic Reconstruction of Flames

## Overview
A tomographic method for reconstructing a volumetric density field from a small number of camera images by modeling the scene as a linear combination of basis functions with local support [S1]. It differs from Fourier-space methods like [Filtered Back-Projection (FBP)](16502-iterative-reconstruction-with-basis-expansion.md) by using basis functions with finite support to create a sparse system matrix, which allows the solution space to be restricted by a visual hull to discard zero-valued variables [S1].

## How it works
**Inputs:**
- A set of $N$ images from different camera viewpoints [S1].
- Camera calibration data (intrinsics and extrinsics) for each viewpoint [S1].
- A 3D voxel grid defining the spatial domain [S1].
- A visual hull mask indicating regions where density is known to be zero [S1].

**Outputs:**
- A vector of coefficients $\mathbf{a}$ representing the density field [S1].
- The reconstructed 3D density field $\phi$ [S1].

**Data Structures:**
- **Voxel Grid:** A regular 3D grid defining the spatial domain [S1].
- **Basis Functions:** Defined on the voxel grid. Two types are described:
    1. **Box Basis:** Defined on a single voxel $i$ [S1].
    2. **Trilinear Basis:** Arranged on the voxel grid with a one-voxel overlap in every dimension to ensure smooth blending [S1].
- **System Matrix $S$:** A sparse matrix where rows correspond to pixels and columns to basis functions. Entry $s_{ni}$ is the integral of the $i$-th basis function along the backprojected ray of pixel $p$ [S1].

**Steps:**

1.  **Define the Image Formation Model:**
    Model the image intensity $I_p$ for pixel $p$ as the line integral of the density field $\phi$ along the backprojected ray $c$ [S1]:
    $$ I_p = \int_c \phi \, ds \quad (1) $$
    Assumptions: negligible absorption/scattering and proportional self-emission [S1].

2.  **Basis Expansion:**
    Assume $\phi$ is a linear combination of basis functions $\phi_i$ with coefficients $a_i$ [S1]:
    $$ \phi(\mathbf{x}) = \sum_i a_i \phi_i(\mathbf{x}) $$
    Substitute into (1) and swap sum and integral [S1]:
    $$ I_p = \sum_i a_i \left( \int_c \phi_i \, ds \right) \quad (2) $$
    This forms the linear system $\mathbf{p} = S\mathbf{a}$, where $\mathbf{p}$ is the vector of pixel intensities, $S_{pi} = \int_c \phi_i \, ds$, and $\mathbf{a}$ is the vector of coefficients [S1].

3.  **Construct Matrix $S$ (Sparse Setup):**
    Compute entries $s_{ni}$ by intersecting backprojected rays with basis function supports [S1].
    -   Use **voxel-aligned** basis functions to reduce intersection computation from $O(n^3)$ to $O(3n)$ by intersecting $3n$ planes and performing a lookup [S1].
    -   **Box Basis:** For a box basis function $\phi_i^{Box}$ defined on voxel $i$ with bounds $[x_{min}^j, x_{max}^j]$, $[y_{min}^j, y_{max}^j]$, $[z_{min}^j, z_{max}^j]$ [S1]:
        $$ \phi_i^{Box}(x,y,z) = \begin{cases} 1 & \text{if } x_{min}^j < x \leq x_{max}^j \land y_{min}^j < y \leq y_{max}^j \land z_{min}^j < z \leq z_{max}^j \\ 0 & \text{otherwise} \end{cases} \quad (3) $$
        Let $x_1$ and $x_2$ be the intersection points of ray $c_n$ with voxel $i$. The entry is the distance between these points [S1]:
        $$ s_{ni} = \|x_2 - x_1\| \quad (4) $$
    -   **Trilinear Basis:** Arranged on the voxel grid with one-voxel overlap in every dimension [S1]. The intersection of the ray with the support is a cubic polynomial, which is integrated analytically [S1].

4.  **Restrict Solution Space (Visual Hull):**
    Discard variables (coefficients $a_i$) corresponding to basis functions entirely outside the visual hull (known to be zero) [S1]. This restricts the solution space by keeping only coefficients that need to be computed [S1].

5.  **Solve Linear System:**
    Compute a least-squares solution $\mathbf{a} = (S^T S)^{-1} S^T \mathbf{p}$, but solve it via an iterative method due to ill-conditioning [S1]. The matrix $S$ is often ill-conditioned with a large condition number (quotient of largest to smallest singular value), making direct inversion difficult [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def reconstruct_density(pixels, cameras, voxel_grid, visual_hull_mask, basis_type='box'):
    # 1. Identify active basis functions based on visual hull
    active_indices = []
    for i, bounds in enumerate(voxel_grid.basis_bounds(basis_type)):
        if bounds.intersects(visual_hull_mask):
            active_indices.append(i)

    num_pixels = len(pixels)
    num_active = len(active_indices)

    # 2. Construct matrix S using standard lists
    S = [[0.0] * num_active for _ in range(num_pixels)]

    for p_idx, pixel in enumerate(pixels):
        ray = cameras[pixel.camera_id].backproject_ray(pixel.u, pixel.v)
        for col, basis_idx in enumerate(active_indices):
            if basis_type == 'box':
                x1, x2 = ray.intersect_voxel(voxel_grid.basis_bounds(basis_idx))
                # Euclidean distance ||x2 - x1||
                S[p_idx][col] = math.sqrt(sum((x2[j] - x1[j])**2 for j in range(3)))
            elif basis_type == 'trilinear':
                # Intersection is a cubic polynomial c0 + c1*t + c2*t^2 + c3*t^3
                poly_coeffs = ray.intersect_trilinear_support(voxel_grid.basis_position(basis_idx))
                # Analytical integral from 0 to 1: c0 + c1/2 + c2/3 + c3/4
                S[p_idx][col] = poly_coeffs[0] + poly_coeffs[1]/2 + poly_coeffs[2]/3 + poly_coeffs[3]/4
            else:
                raise ValueError("Unknown basis type")

    # 3. Solve least squares system: a = (S^T S)^-1 S^T p
    # Compute S^T S and S^T p
    StS = [[sum(S[r][c] * S[r][k] for r in range(num_pixels)) for k in range(num_active)] for c in range(num_active)]
    StP = [sum(S[r][c] * pixels[r] for r in range(num_pixels)) for c in range(num_active)]

    # The source specifies solving via an iterative method due to ill-conditioning [S1].
    # Standard iterative solver (e.g., Conjugate Gradient) implementation omitted.
    a = [0.0] * num_active
    return a
```

## Operating characteristics
- **Time Complexity:** Matrix construction is $O(3n)$ per ray/basis pair due to voxel-aligned intersection optimization, where $n$ is the number of planes intersected [S1]. Solving the linear system uses an iterative method due to ill-conditioning [S1].
- **Memory Complexity:** The matrix $S$ is sparse, requiring memory proportional to the number of non-zero entries, which is significantly less than the full matrix required by Fourier basis functions [S1].
- **Strengths:** Allows high-quality reconstruction from a small number of camera images (sparse-view) by restricting the solution space with a visual hull [S1]. Handles perspective projection correctly [S1]. Trilinear basis functions are arranged with a one-voxel overlap in every dimension to ensure smooth blending during rendering and are well suited for graphics hardware visualization [S1].
- **Limitations:** The system matrix $S$ is ill-conditioned, making inversion difficult [S1]. Requires a static camera setup for dynamic flames [S1]. Assumes negligible absorption/scattering and proportional self-emission [S1].

## Background
Originated in the paper "Image-based tomographic reconstruction of flames" [S1]. It was developed to address the difficulty of generating convincing computer-animated fire, which is chaotic and hard to simulate [S1]. The method adapts algebraic reconstruction techniques (ART) to tomography, differing from Radon transform methods by using local support basis functions and a visual hull constraint [S1]. It is applicable to static camera setups observing dynamic flames, enabling fast processing of multi-video sequences for time-varying models [S1].

## Sources
[S1] Image-based tomographic reconstruction of flames, https://doi.org/10.1145/1028523.1028572, fetched 2026-10-26
