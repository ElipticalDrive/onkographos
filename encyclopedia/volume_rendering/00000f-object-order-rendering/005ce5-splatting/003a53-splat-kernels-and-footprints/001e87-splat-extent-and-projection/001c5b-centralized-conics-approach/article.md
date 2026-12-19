# Centralized Conics Approach

Also called: Botsch et al. Splat Extent Approximation, Botsch et al.'s approximation, Zwicker et al. Centralized Conics Approach

## Overview
The Centralized Conics Approach is an efficient approximation method for computing the screen-space position and extents of a splat in point-based rendering [S1, unofficial]. It approximates the exact screen-space footprint by utilizing the inverse of a 2D-to-2D projective mapping from the splat's local parameter space to screen space [S1, unofficial]. It sets itself apart from exact methods by prioritizing computational performance over geometric precision, though this comes at the cost of numerical stability and potential underestimation of extents [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The splat's center position, two vectors spanning the ellipse in its local parameter space, and the current view/projection matrices defining the transformation to screen space [S1, unofficial].
*   **Output:** The screen-space center coordinates and the 2D bounding box (or ellipse parameters) representing the splat's footprint [G].

**Data Structures:**
The method relies on constructing a $2 \times 2$ matrix representing the linear part of the projective mapping from the splat's tangent plane to the screen [S1, unofficial]. Let the splat's local basis vectors be $\mathbf{u}$ and $\mathbf{v}$, and the center be $\mathbf{c}$ [S1, unofficial]. The mapping involves projecting these 3D vectors into 2D screen coordinates [G].

**Steps:**
1.  **Parameter Space Definition:** Define the splat's local parameter space using the center $\mathbf{c}$ and two spanning vectors $\mathbf{u}, \mathbf{v}$ that define the orientation and scale of the splat's ellipse [S1, unofficial].
2.  **Projective Mapping Construction:** Compute the 2D-to-2D projective mapping matrix $M$ that transforms coordinates from the splat's local parameter space to screen space [S1, unofficial]. This involves projecting the basis vectors and center through the view and projection matrices [G].
3.  **Matrix Inversion:** Calculate the inverse of the mapping matrix, $M^{-1}$ [S1, unofficial]. This step is critical for determining the screen-space extents from the unit circle or ellipse in parameter space [G].
4.  **Extent Calculation:** Apply $M^{-1}$ to the canonical splat shape (e.g., a unit circle) to derive the screen-space ellipse parameters or bounding box [S1, unofficial]. The extents are derived from the eigenvalues or singular values of the transformed shape [G].

**Formulas:**
Let the projective mapping from parameter space $(u, v)$ to screen space $(x, y)$ be approximated by the linear transformation:
$$ \begin{bmatrix} x \\ y \end{bmatrix} = M \begin{bmatrix} u \\ v \end{bmatrix} + \mathbf{t} $$
where $M$ is a $2 \times 2$ matrix and $\mathbf{t}$ is a translation vector [G]. The screen-space extents are determined by the inverse mapping:
$$ \begin{bmatrix} u \\ v \end{bmatrix} = M^{-1} \left( \begin{bmatrix} x \\ y \end{bmatrix} - \mathbf{t} \right) $$
The boundary of the splat in screen space is found by mapping the unit circle $u^2 + v^2 \le 1$ through $M$ [G].

**Parameters:**
*   **Splat Radius:** Typically defined in the local parameter space (e.g., radius 1 for a unit circle) [G].
*   **Kernel Cutoff:** The distance at which the splat weight drops to zero, defining the effective extent [G].

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** The method is numerically unstable due to large roundoff errors when the projection of a splat approaches a line [S1, unofficial]. In such cases, the condition number of the mapping matrix $M$ increases rapidly, making the inversion $M^{-1}$ unreliable [S1, unofficial].
*   **Underestimation:** Under certain conditions, the screen-space extents of a splat are underestimated by this approximation, which causes rendering artifacts such as holes or missing fragments [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def centralized_conics_approach(splat_center, basis_u, basis_v, view_proj_matrix):
    """
    Approximate screen-space extents using the inverse of the 2D projective mapping.
    
    Args:
        splat_center: 3D vector (x, y, z)
        basis_u: 3D vector spanning the splat
        basis_v: 3D vector spanning the splat
        view_proj_matrix: 4x4 matrix transforming world to clip space
        
    Returns:
        screen_center: 2D vector (x, y)
        extents: 2D vector (width, height) or ellipse parameters
    """
    # 1. Project center to screen space
    center_homogeneous = view_proj_matrix @ [splat_center.x, splat_center.y, splat_center.z, 1.0]
    if center_homogeneous.w == 0:
        return None # Degenerate case [G]
    
    screen_center = [center_homogeneous.x / center_homogeneous.w, 
                     center_homogeneous.y / center_homogeneous.w]
    
    # 2. Construct the 2x2 mapping matrix M
    # Project basis vectors to screen space to determine the linear transformation
    u_homogeneous = view_proj_matrix @ [basis_u.x, basis_u.y, basis_u.z, 0.0]
    v_homogeneous = view_proj_matrix @ [basis_v.x, basis_v.y, basis_v.z, 0.0]
    
    # Handle perspective division for vectors (approximate for small splats or use derivative)
    # Note: Exact handling requires careful perspective correction, but the centralized
    # conics approach typically uses a linear approximation at the center [G].
    u_screen = [u_homogeneous.x / center_homogeneous.w, 
                u_homogeneous.y / center_homogeneous.w]
    v_screen = [v_homogeneous.x / center_homogeneous.w, 
                v_homogeneous.y / center_homogeneous.w]
    
    # M maps local (u,v) to screen (dx, dy)
    M = [[u_screen[0], v_screen[0]],
         [u_screen[1], v_screen[1]]]
    
    # 3. Invert M
    det_M = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if abs(det_M) < 1e-9:
        # Singular matrix: projection is degenerate (line or point)
        # This is the numerically unstable case mentioned in sources [S1, unofficial]
        return None # Or handle with fallback [G]
    
    inv_M = [[ M[1][1] / det_M, -M[0][1] / det_M],
             [-M[1][0] / det_M,  M[0][0] / det_M]]
    
    # 4. Compute extents
    # The splat is a unit circle in parameter space.
    # The screen-space shape is an ellipse defined by M.
    # The bounding box can be derived from the singular values of M.
    # For simplicity, we return the transformed basis vectors as the extent bounds.
    # A more robust implementation would compute the eigenvalues of M^T M [G].
    
    # Approximate width and height as the max extent of the transformed basis
    width = max(abs(u_screen[0]), abs(v_screen[0])) * 2
    height = max(abs(u_screen[1]), abs(v_screen[1])) * 2
    
    return screen_center, [width, height]
```

## Subtopics

### [Projective Splat Rasterization with Depth Optimization](2088-projective-splat-rasterization-with-depth-optimization.md)
A rasterization technique that avoids explicit matrix inversion by using adjoint matrices and optimizes depth computation. It sets itself apart by addressing the numerical instability of the Centralized Conics Approach.

### [Perspective Accurate Splatting via Projective Conic Mapping](3485-perspective-accurate-splatting-via-projective-conic-mapping.md)
This method computes perspective-correct splat shapes by approximating the projective mapping using affine mappings derived from conic isocontours. It sets itself apart by ensuring accuracy at the kernel cutoff boundary, preventing holes under extreme perspective. It builds on the Centralized Conics Approach by providing the specific mechanism for deriving the correct variance matrix.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per splat, as it involves a fixed number of matrix multiplications and an inversion of a $2 \times 2$ matrix [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per splat [G].
*   **Performance:** It is considered one of the most performant ways to compute splat extents on NVIDIA hardware [S1, unofficial].
*   **Strengths:** High computational efficiency; simple to implement [G].
*   **Limitations:** Numerically unstable when the splat projection approaches a line due to high condition numbers [S1, unofficial]. Can underestimate extents, leading to rendering artifacts [S1, unofficial].
*   **When to use:** When performance is critical and the scene does not contain extreme perspective distortions or splats projected near the horizon/line of sight [G].
*   **When not to use:** When high geometric accuracy is required, or when splats are likely to be projected as thin lines or points, causing numerical instability [G].

## Background
The Centralized Conics Approach was proposed by Zwicker et al. [S1, unofficial]. It is also referred to as Botsch et al.'s approximation in some contexts [S1, unofficial]. The method is noted for being efficient but approximate, with known issues regarding numerical stability and extent underestimation [S1, unofficial].

## Sources
[S1] sebastianlipponer/surface_splatting, https://github.com/sebastianlipponer/surface_splatting, fetched 2026-10-28 (unofficial)
