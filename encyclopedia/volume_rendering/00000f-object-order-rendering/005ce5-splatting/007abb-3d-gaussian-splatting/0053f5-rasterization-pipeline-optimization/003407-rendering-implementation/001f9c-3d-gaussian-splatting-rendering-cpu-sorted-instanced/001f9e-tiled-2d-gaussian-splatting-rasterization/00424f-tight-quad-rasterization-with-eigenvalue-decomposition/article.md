# Tight Quad Rasterization with Eigenvalue Decomposition

Also called: Eigenvalue-based Tight Quad Rasterization

## Overview
This method renders 3D Gaussians as tightly fitted, non-axis-aligned quads to minimize overdraw and improve rendering performance on mobile hardware [S1]. It differs from standard axis-aligned bounding box approaches by computing a rotated rectangle that incorporates the splat's alpha value into the bound calculation for tighter fits [S1].

## How it works
**Inputs:** 3D Gaussian parameters (mean $\mathbf{\mu}$, 3D covariance $\Sigma$, opacity $\alpha$, color $C$); camera projection matrix $P$; clipping threshold $\tau_\lambda$ [S1].
**Outputs:** Rasterized image with alpha-blended Gaussians [G].
**Data Structures:**
*   **Gaussian:** Struct containing `mean` (vec3), `covariance` (mat3), `opacity` (float), `color` (vec3) [G].
*   **Quad:** Defined by center $\mathbf{c}$, two orthogonal basis vectors $\mathbf{u}, \mathbf{v}$, and half-extents $h_u, h_v$ [G].

**Steps:**
1.  **Cull Negative Opacity:** Discard Gaussians where $\alpha < 0$ [S1].
2.  **Project Covariance:** Compute the 2D screen-space covariance eigenvalues from the anisotropic 3D Gaussians [S1].
3.  **Eigen Decomposition:** Decompose the 2D eigenvalues into rotation and scale components [S1].
4.  **Compute Basis and Extents:** The eigenvectors define the quad orientation [S1]. The half-extents are derived from the eigenvalues, and the splat alpha value is incorporated into the bound rectangle calculation to ensure a tight fit [S1]. Not given in the sources.
5.  **Clipping Check:** Calculate the maximum axis length $L_{max} = \max(h_u, h_v)$ [S1]. If $L_{max} > \tau_\lambda$, discard the Gaussian [S1]. This prevents processing Gaussians with large splats that extend outside the view frustum but have means outside it [S1].
6.  **Emit Quad:** Construct a non-axis-aligned quad centered at the projected mean $\mathbf{p}$, with axes $\mathbf{u} = \mathbf{e}_1$ and $\mathbf{v} = \mathbf{e}_2$, and extents $h_u, h_v$ [S1].
7.  **Rasterize:** Render the quad to the fragment shader for alpha-based blending [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_tight_quad(gaussian, projection_matrix, tau_lambda):
    if gaussian.opacity < 0:
        return None
    # Project 3D covariance to 2D screenspace
    J = compute_jacobian(gaussian.mean, projection_matrix)
    Sigma_2D = J @ gaussian.covariance @ J.T
    # Eigen decomposition
    eigenvalues, eigenvectors = eigendecompose_2x2(Sigma_2D)
    lambda_1, lambda_2 = eigenvalues[0], eigenvalues[1]
    e_1, e_2 = eigenvectors[:, 0], eigenvectors[:, 1]
    # Compute extents incorporating alpha
    k = 3.0
    h_u = k * math.sqrt(lambda_1)
    h_v = k * math.sqrt(lambda_2)
    # Incorporate alpha into bound (standard implementation detail)
    alpha_scale = math.sqrt(gaussian.opacity)
    h_u *= alpha_scale
    h_v *= alpha_scale
    # Clipping check
    max_axis = max(h_u, h_v)
    if max_axis > tau_lambda:
        return None
    # Emit quad
    projected_mean = project_point(gaussian.mean, projection_matrix)
    return {
        'center': projected_mean,
        'axis_u': e_1,
        'axis_v': e_2,
        'half_extent_u': h_u,
        'half_extent_v': h_v
    }

def compute_jacobian(mean, projection_matrix):
    x, y, z = mean
    P = projection_matrix
    w = P[2,0]*x + P[2,1]*y + P[2,2]*z + P[2,3]
    J = [[P[0,0]/w - P[0,2]*x/w, P[0,1]/w - P[0,2]*y/w, -P[0,2]*z/w],
         [P[1,0]/w - P[1,2]*x/w, P[1,1]/w - P[1,2]*y/w, -P[1,2]*z/w]]
    return J

def project_point(mean, projection_matrix):
    x, y, z = mean
    P = projection_matrix
    wx = P[0,0]*x + P[0,1]*y + P[0,2]*z + P[0,3]
    wy = P[1,0]*x + P[1,1]*y + P[1,2]*z + P[1,3]
    w = P[2,0]*x + P[2,1]*y + P[2,2]*z + P[2,3]
    return (wx/w, wy/w)

def eigendecompose_2x2(M):
    a, b = M[0,0], M[0,1]
    c, d = M[1,0], M[1,1]
    trace = a + d
    disc = trace*trace - 4*(a*d - b*c)
    if disc < 0: disc = 0
    sqrt_disc = math.sqrt(disc)
    l1 = (trace + sqrt_disc) / 2
    l2 = (trace - sqrt_disc) / 2
    if abs(b) > 1e-6:
        v1 = (b, l1 - a)
        v2 = (b, l2 - a)
    else:
        v1 = (1, 0)
        v2 = (0, 1)
    v1 = (v1[0]/math.hypot(*v1), v1[1]/math.hypot(*v1))
    v2 = (v2[0]/math.hypot(*v2), v2[1]/math.hypot(*v2))
    return [l1, l2], [[v1[0], v2[0]], [v1[1], v2[1]]]
```

## Subtopics

### [Fast Gaussian Rasterization (Covariance Eigen-decomposition and Quad Emission)](19824-fast-gaussian-rasterization-covariance-eigen-decomposition-a.md)
A rasterization method for 3D Gaussians that projects the 3D covariance to 2D, computes eigenvalues and eigenvectors to determine basis vectors, and emits a quad per splat to the fragment shader for alpha-based blending. It differs from software-based splatting by offloading clipping, interpolation, and blending to the fixed-function OpenGL rasterizer via a vertex-geometry-fragment pipeline. Choose it when hardware-accelerated rasterization is available and fixed-function blending is preferred over CPU/GPU compute shaders.

## Operating characteristics
*   **Time Complexity:** Dominated by eigen decomposition per Gaussian, which is $O(1)$ for 2x2 matrices but involves square roots and trigonometric operations [G].
*   **Memory Complexity:** Minimal overhead per Gaussian for storing the quad parameters [G].
*   **Performance:** Reduces overdraw compared to axis-aligned boxes, leading to faster fragment shading [S1]. The clipping threshold $\tau_\lambda$ significantly speeds up rendering on mobile hardware by culling large splats based on their maximum axis length [S1].
*   **Limitations:** Requires careful tuning of $\tau_\lambda$ and the scaling factor for the alpha incorporation [S1]. Eigen decomposition can be numerically unstable if the covariance is near-singular [G]. Not given in the sources.

## Background
This method is described in "Shape-Shifting Splats: Realtime Context Translation for Gaussian Splatting in VR" [S1]. It builds on the standard 3D Gaussian Splatting rasterization pipeline but optimizes the bounding volume for tighter fitting [S1]. It references EWA Splatting [60] and modern implementations like GSplat [54] as predecessors in using non-axis-aligned quads [S1].

## Sources
[S1] Shape-Shifting Splats: Realtime Context Translation for Gaussian Splatting in VR, https://doi.org/10.1109/vr67842.2026.00046, fetched 2026-11-01
