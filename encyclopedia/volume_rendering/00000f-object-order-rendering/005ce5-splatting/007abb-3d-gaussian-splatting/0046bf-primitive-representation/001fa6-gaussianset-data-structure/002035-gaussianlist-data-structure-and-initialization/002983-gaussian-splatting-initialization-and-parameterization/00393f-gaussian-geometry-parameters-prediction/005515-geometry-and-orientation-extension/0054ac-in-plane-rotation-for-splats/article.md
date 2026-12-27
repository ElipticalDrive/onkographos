# In-Plane Rotation for Splats

Also called: 2D rotation on mesh face, In-plane rotation parameter

## Overview
In-Plane Rotation for Splats is a parameterization technique that introduces a scalar rotation angle to orient 3D Gaussian primitives within the local tangent plane of a surface mesh [S1]. It solves the limitation of standard mesh-aligned Gaussians, which are constrained to a fixed orientation relative to the face normal, by allowing independent rotation around that normal [S1]. It extends the standard mesh-aligned Gaussian parameterization by adding a rotational degree of freedom within the tangent plane [S1]. It sets itself apart from [Oriented Gaussian Splatting](9621-oriented-gaussian-splatting.md) by explicitly decoupling the in-plane orientation from the surface normal estimation [G], and from [Barycentric Splat Parameterization](15283-barycentric-splat-parameterization.md) by focusing on rotational degrees of freedom rather than positional constraints on the mesh surface [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Gaussian primitives associated with mesh faces, including relative scale coefficients $s_{rel}$ and an in-plane rotation parameter $\theta$ [S1].
*   **Output:** A final 3D rotation matrix $R$ and covariance matrix $\Sigma$ for rasterization [S1].

**Data Structures:**
The method extends the standard Gaussian parameter set [G]. For each Gaussian primitive $i$ associated with a mesh face:
*   $\mu_i$: Center position [G].
*   $s_{rel, i}$: Relative scale coefficients, bounded in $[s_{min}, s_{max}]$ [S1].
*   $\theta_i$: The in-plane rotation parameter (scalar angle) [S1].
*   $\alpha_i$: Opacity [G].
*   $c_i$: Color (SH coefficients) [G].

**Method Steps:**
1.  **Initialize Base Scale:** Compute the predefined base scale $s_0$ derived from the mesh face geometry [S1].
2.  **Compute Face Rotation Matrix ($R_s$):** For each Gaussian, retrieve $R_s$, the rotation matrix of the corresponding triangle face [S1].
3.  **Construct In-Plane Rotation Matrix ($R_{2d}$):** Create a 3x3 rotation matrix representing a rotation by angle $\theta_i$ around the local z-axis (aligned with the face normal):
    $$
    R_{2d} = \begin{bmatrix}
    \cos(\theta_i) & -\sin(\theta_i) & 0 \\
    \sin(\theta_i) & \cos(\theta_i) & 0 \\
    0 & 0 & 1
    \end{bmatrix}
    $$
    [G]
4.  **Compute Final Rotation Matrix ($R$):** Combine the face orientation and the in-plane rotation:
    $$
    R = R_s \cdot R_{2d}
    $$
    [S1]
5.  **Compute Scale Matrix ($S$):** Apply element-wise multiplication to obtain the final scale vector $s = s_{rel} \odot s_0$, then construct the diagonal scale matrix $S$ [S1].
6.  **Compute Covariance Matrix ($\Sigma$):** Compute the covariance matrix using the final rotation matrix $R$ and scale matrix $S$:
    $$
    \Sigma = R S S^\top R^\top
    $$
    [G]
7.  **Rasterization:** Project the 3D Gaussian to 2D using the view and projection matrices, compute the 2D covariance $\Sigma_{2D}$, and render the splat using standard alpha blending [G].
8.  **Optimization:** During training, optimize $\theta_i$ along with other parameters ($\mu_i, s_{rel, i}, \alpha_i, c_i$) using gradient descent to minimize photometric loss [S1].

**Parameters:**
*   $\theta_i$: In-plane rotation angle. Range: $[-\pi, \pi]$ [G].
*   $s_{min}, s_{max}$: Bounds for relative scale coefficients $s_{rel}$ [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Faces:** If mesh faces are degenerate (zero area), $R_s$ is undefined. Guard against this by filtering or merging degenerate faces during initialization [G].
*   **Precision:** Floating point precision issues in matrix multiplication $R_s \cdot R_{2d}$ can lead to non-orthogonal $R$. Re-orthogonalize $R$ if necessary [G].

## Subtopics

### Co-plane Rotation
Co-plane Rotation is a variant that explicitly rotates multiple coplanar Gaussian splats around their shared normal vector to maintain consistent orientation and enable the formation of complex shapes via truncated Gaussians [S2]. It differs from the basic in-plane rotation by applying Rodrigues' rotation formula to rotate the entire covariance structure within the tangent plane, specifically designed for Composite Truncated Gaussians (CTG) [S2]. It is chosen when modeling sharp edges or complex planar structures where multiple Gaussians must rotate in unison or relative to each other within the same plane [S2].

**Method Details:**
1.  **Rodrigues' Rotation Formula:** Given a unit rotation axis $n$ (the surface normal $r_3$) and angle $\theta$, compute the rotation matrix $\Delta R(n, \theta)$:
    $$
    \Delta R(n, \theta) = I + \sin(\theta)[n]_\times + (1 - \cos(\theta))[n]_\times^2
    $$
    where $I$ is the identity matrix and $[n]_\times$ is the skew-symmetric cross-product matrix of $n$ [S2].
2.  **Apply Rotation to Splat:** The rotated rotation matrix $\hat{R}(\theta_i)$ is computed as:
    $$
    \hat{R}(\theta_i) = \Delta R(r_3, \theta_i)R
    $$
    where $R = [r_1, r_2, r_3]$ is the base rotation matrix and $r_3$ is the normal vector. This rotates the splat within its tangent plane [S2].
3.  **Compute Rotated Covariance:**
    $$
    \Sigma_{rot} = \hat{R}(\theta_i) S \hat{R}(\theta_i)^T
    $$
    [S2]
4.  **Project to 2D:**
    $$
    \Sigma'_{rot} = (J_W \Sigma_{rot} W^T J^T)_{[:2, :2]}
    $$
    where $J_W$ and $W$ are Jacobian and projection matrices, and the result is the top-left 2x2 block [S2].
5.  **Truncated Gaussian Rendering:** Compute the Mahalanobis distance $d(p, \omega_i)$:
    $$
    d(p, \omega_i) = (p - \mu')^T \Sigma'_{rot}^{-1} (p - \mu')
    $$
    where $\mu'$ is the projected mean. The truncated Gaussian value is:
    $$
    G_{trunc}(p, \omega_i) = \begin{cases} \exp\left(-\frac{d(p, \omega_i)}{2\alpha}\right), & \text{if } d(p, \omega_i) \le \alpha, \\ 0, & \text{otherwise.} \end{cases}
    $$
    [S2]
6.  **Composite Truncated Gaussian (CTG):** For multiple coplanar Gaussians, the composite value is:
    $$
    \hat{G}(p) = \begin{cases} \frac{1}{N} \sum_{i=1}^N G_{trunc}(p; \omega_i), & \text{if } \sum_{i=1}^N \mathbb{I}_{\alpha}(p; \omega_i) = 1, \\ 0, & \text{otherwise.} \end{cases}
    $$
    [S2]

## Operating characteristics
*   **Time Complexity:** Adds $O(1)$ per Gaussian for computing $R_{2d}$ and multiplying with $R_s$ [G]. No significant change to rasterization complexity [G].
*   **Memory Complexity:** Adds 1 scalar ($\theta_i$) per Gaussian [G].
*   **Performance:** Improves reconstruction quality for surfaces with directional features or asymmetries [S1]. Reduces parameterization cost for coplanar Gaussians from $4N$ to $4 + (N-1)$ degrees of freedom in the Co-plane variant [S2].
*   **Strengths:** Enables modeling of directional asymmetry; simple parameterization; differentiable [S1].
*   **Limitations:** Requires a mesh or surface normal estimation; may introduce artifacts if rotation is not optimized correctly [G]; limited to planar or locally planar surfaces [G].
*   **When Not to Use:** For point clouds without surface structure; when computational budget is extremely tight and directional features are negligible [G].

## Background
The method originates from the OMeGa framework for joint optimization of explicit meshes and Gaussian splats for robust scene-level surface reconstruction [S1]. It addresses the need for better geometry reconstruction in Gaussian Splatting by allowing Gaussians to rotate within the tangent plane of a mesh, providing more flexibility than fixed orientation Gaussians [S1]. The Co-plane Rotation variant originates from TNT-GS, focusing on truncated Gaussians for sharp edges [S2].

## Sources
[S1] OMeGa: Joint Optimization of Explicit Meshes and Gaussian Splats for Robust Scene-Level Surface Reconstruction, https://doi.org/10.1109/WACV61042.2026.00427, fetched 2026-10-30
[S2] TNT-GS: Truncated and Tailored Gaussian Splatting, https://doi.org/10.1145/3746027.3755573, fetched 2026-11-08
