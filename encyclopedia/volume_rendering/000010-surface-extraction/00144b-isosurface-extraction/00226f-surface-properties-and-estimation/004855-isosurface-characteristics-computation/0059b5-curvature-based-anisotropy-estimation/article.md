# Curvature-Based Anisotropy Estimation
Also called: Kindlmann et al
## Overview
This method estimates anisotropy for surface shading by computing the principal curvatures of an isosurface [S1]. It serves as a baseline comparison against covariance-based methods, relying on the differential geometry property that principal curvature directions form an orthonormal basis in the tangent plane [S1]. Common to both approaches is that anisotropy is estimated locally, which can produce disturbing visual patterns when the dataset is noisy or features are small relative to image resolution [S1].
## How it works
**Inputs:** Scalar field volume, precomputed gradient field, and precomputed Hessian field [S1].
**Outputs:** Principal curvature magnitudes and directions for use in anisotropic BRDFs (e.g., Ward’s BRDF) [S1].

**Data Structures:**
*   **Gradient Field:** 3-component vector per voxel ($\nabla f$) [S1].
*   **Hessian Field:** Symmetric $3 \times 3$ matrix per voxel ($H$) stored as 6 values due to symmetry ($H_{xx}, H_{xy}, H_{xz}, H_{yy}, H_{yz}, H_{zz}$) [S1].

**Steps:**
1.  **Precomputation:** Compute the Hessian matrix of the scalar field on a 3D grid and filter it to reduce noise [S1].
2.  **Gradient Computation:** Compute the gradient vector $\nabla f$ at each voxel [S1].
3.  **Geometry Tensor Construction:** At rendering time, for each shading point on the isosurface, construct the geometry tensor using the filtered gradient and Hessian [S1]. The geometry tensor corresponds to the shape operator in differential geometry [G].
4.  **Eigen Decomposition:** Compute the eigenvalues and eigenvectors of the geometry tensor on-the-fly [S1].
    *   The eigenvalues correspond to the principal curvature magnitudes ($\kappa_1, \kappa_2$) [S1].
    *   The eigenvectors correspond to the principal curvature directions [S1].
5.  **Shading:** Use the principal curvatures and their directions as input for an anisotropic BRDF, such as Ward’s BRDF [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def precompute_curvature_fields(volume):
    grad_field = volume.compute_gradient()  # Standard finite differences [G]
    hess_field = volume.compute_hessian()   # Standard finite differences [G]
    hess_field = filter_hessian(hess_field) # Spatial smoothing to reduce noise [G]
    return grad_field, hess_field

def compute_curvature_anisotropy(shading_point, grad_field, hess_field):
    grad = grad_field.sample(shading_point)
    hess = hess_field.sample(shading_point)
    grad_norm = sqrt(sum(g * g for g in grad))
    if grad_norm == 0:
        return 0.0, 0.0, [1, 0, 0], [0, 1, 0]  # Degenerate case guard [G]
    n = [g / grad_norm for g in grad]
    # Projection matrix P = I - n * n^T
    P = [[1 - n[0]**2, -n[0]*n[1], -n[0]*n[2]],
         [-n[1]*n[0], 1 - n[1]**2, -n[1]*n[2]],
         [-n[2]*n[0], -n[2]*n[1], 1 - n[2]**2]]
    # Geometry tensor S = P * H * P / |grad| [G]
    S = matmul(matmul(P, hess), P)
    S = [[S[i][j] / grad_norm for j in range(3)] for i in range(3)]
    eigenvalues, eigenvectors = eig(S)
    return eigenvalues[0], eigenvalues[1], eigenvectors[0], eigenvectors[1]

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

def eig(M):
    # Computes eigenvalues and eigenvectors of a symmetric 3x3 matrix [G]
    return standard_symmetric_eig(M)

def filter_hessian(H):
    # Applies a spatial filter (e.g., Gaussian) to the Hessian field [G]
    return H
```

**Parameters:**
*   **Filtering:** The Hessian matrix is filtered during precomputation [S1]. Specific filter type and kernel size are not given in the sources. [G]
*   **BRDF:** Ward’s BRDF is used as the shading model [S1].

**Edge Cases and Pitfalls:**
*   **Artifacts at Transitions:** The method is susceptible to visual artifacts close to transitions of structures (e.g., boundaries of ellipsoids) [S1].
*   **Aliasing:** Local estimation can lead to disturbing visual patterns (aliasing) when the dataset is noisy or features are small compared to image resolution [S1].
*   **Precision:** Eigen decomposition is performed on-the-fly, which may introduce numerical instability if the geometry tensor is ill-conditioned [G].
## Subtopics

### [Covariance Matrix Estimation for Anisotropy](16666-covariance-matrix-estimation-for-anisotropy.md)
This method estimates anisotropy by sampling a scalar field within an ambient sphere around each voxel to construct a 2D covariance matrix on the local tangent plane. It differs from curvature-based approaches by evaluating feature extent in both spatial and data domains, allowing it to capture anisotropy in volumetric structures rather than just sharp isosurfaces.

## Operating characteristics
*   **Precomputation Time:** Faster than covariance-based methods. Measured at 465 ms for the tested dataset [S1].
*   **Memory Footprint:** Higher than covariance-based methods. Requires storing 3 values for the gradient and 6 values for the symmetric $3 \times 3$ Hessian per voxel. Total memory consumption was 67.4 MB for the tested dataset [S1].
*   **Rendering Performance:** Slower than covariance-based methods. Measured at 69 fps compared to 81 fps for the covariance method [S1]. This is attributed to the need to store and access a symmetric $3 \times 3$ matrix and perform on-the-fly eigen decomposition [S1].
*   **Hardware:** Results obtained on Intel Core i7 3.4 GHz CPU, 32 GB RAM, and NVIDIA Titan GPU [S1].
*   **Dataset Resolution:** 250 × 92 × 512 voxels [S1].
*   **Strengths:** Faster precomputation [S1].
*   **Limitations:** Higher memory usage, slower rendering, and susceptibility to artifacts at structural transitions [S1].
## Background
This method is based on the work of Kindlmann et al. [24], as cited in the source [S1]. It utilizes principles from differential geometry, specifically the property that principal curvature directions form an orthonormal basis in the tangent plane [S1]. It is used as a comparative baseline for evaluating new anisotropy estimation techniques in volume rendering, particularly in the context of anisotropic ambient volume shading [S1].
## Sources
[S1] Anisotropic Ambient Volume Shading, https://doi.org/10.1109/tvcg.2015.2467963, fetched 2026-10-28
