# Spherical Panoramic Gaussian Splatting (SPaGS)

Also called: Fast and Accurate 3D Gaussian Splatting for Spherical Panoramas, HTGS extended to spherical camera model, SPaGS (Spherical Panoramic Gaussian Splatting), SPaGS Ray-Plane Intersection, omnidirectional Ray-Splat Intersection

## Overview
SPaGS is a method for real-time rendering of 3D Gaussian splats on spherical panoramas, specifically equirectangular images, that replaces the local affine approximation-based rasterization of standard 3DGS with a numerically stable ray-splat intersection approach [S1]. It solves the problem of rendering artifacts and numerical instability in wide-field-of-view (FoV) views by supporting arbitrary spherical camera models and hybrid transparency blending [S1]. It sets itself apart from standard 3DGS by avoiding first-order affine projection errors, from ODGS by providing better rendering quality and speed through exact intersection rather than local tangent plane approximations, and from 3DGUT by using direct ray-splat intersection instead of the Unscented Transform [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussian splats representing the scene; an equirectangular image of width $W$ and height $H$; a world-to-camera transformation matrix $M \in \mathbb{R}^{4 \times 4}$ [S1].
*   **Output:** A rendered equirectangular image with per-pixel colors $C$ [S1].

**Data Structures:**
Each 3D Gaussian splat $i$ is defined by:
*   Position $\mu_i \in \mathbb{R}^3$ [S1].
*   Rotation $q_i \in \mathbb{R}^4$ (quaternion) [S1].
*   Scale $s_{u,i}, s_{v,i}, s_{w,i} \in \mathbb{R}$ [S1].
*   Opacity $o_i \in \mathbb{R}$ [S1].
*   Spherical Harmonics (SH) coefficients of degree 3 for view-dependent color [S1].

The transformation from local splat coordinates to world space $T_i \in \mathbb{R}^{4 \times 4}$ is defined using each 3D Gaussian's scaling, rotation, and position parameters [S1].

**Algorithm Steps:**

1.  **Ray Direction and Plane Normal Computation:**
    For each pixel at coordinates $(x, y)$ in the equirectangular image ($0 \le x < W, 0 \le y < H$), compute the ray direction $\mathbf{d}$ in camera space [S1]. The direction components are:
    $$
    d_x = \cos\left(\frac{2\pi x}{W}\right) \cos\left(\frac{\pi y}{H}\right), \quad
    d_y = \sin\left(\frac{\pi y}{H}\right), \quad
    d_z = \sin\left(\frac{2\pi x}{W}\right) \cos\left(\frac{\pi y}{H}\right)
    $$
    [S1]
    Compute the normals $\mathbf{n}_x$ and $\mathbf{n}_y$ of two perpendicular planes $\pi_x$ and $\pi_y$ that contain the ray direction $\mathbf{d}$ and the camera origin using Eqs. (6)–(10) of the source [S1]. Represent these planes in homogeneous coordinates in camera space [S1]. Since they contain the camera origin $(0,0,0)^\top$, the planes are:
    $$
    \pi_x = (\mathbf{n}_x, 0)^\top, \quad \pi_y = (\mathbf{n}_y, 0)^\top
    $$
    [S1]

2.  **Plane Transformation to Splat Local Space:**
    Transform the planes $\pi_x$ and $\pi_y$ from camera space into the local coordinate system of each 3D Gaussian splat $i$ [S1]. This avoids matrix inversion of the covariance and sidesteps numerical instability for degenerate Gaussians [S1].
    
    The combined transformation matrix from camera space to splat local space is $T_{\text{cam}\to\text{local}} = T_i^{-1} M$ [S1]. Apply the inverse-transpose rule to transform homogeneous planes:
    $$
    \pi_{x,\text{local}} = (T_{\text{cam}\to\text{local}}^{-1})^\top \pi_x, \quad
    \pi_{y,\text{local}} = (T_{\text{cam}\to\text{local}}^{-1})^\top \pi_y
    $$
    [S1]

3.  **Ray-Splat Intersection and Alpha Evaluation:**
    Perform the remaining computations in the splat-local coordinate system to obtain the squared Mahalanobis distance $\rho_i(\mathbf{x})^2$ for Eq. (3) and the per-pixel depth value for sorting, identical to the approach of Hahlbohm et al. [HFW*25] [S1]. The alpha value $\alpha_i$ is evaluated at the intersection point $\mathbf{x} \in \mathbb{R}^3$ using the Gaussian's covariance $\Sigma_i$ and opacity $o_i$ [S1]:
    $$
    \alpha_i = o_i \exp\left(-\frac{1}{2} \rho_i(\mathbf{x})^2\right)
    $$
    [S1]

4.  **Hybrid Transparency Blending:**
    Split the splats contributing to a pixel into a 'core' and a 'tail' [S1].
    *   **Core:** Sort the first $K$ splats by depth [S1]. Apply standard $\alpha$-blending to these splats to compute the core color $c_{\text{core}}$ and accumulated opacity $T_{\text{core}}$ [S1].
    *   **Tail:** Combine the remaining splats' colors $c_i$ and opacities $\alpha_i$ without sorting to compute the combined tail color $c_{\text{tail}}$ and remaining opacity $T_{\text{tail}}$ [S1].
    
    The final pixel color $C$ is computed as:
    $$
    C = c_{\text{tail}} + (1 - T_{\text{tail}}) c_{\text{background}}
    $$
    [S1]
    where $c_{\text{background}}$ is the background color [S1].

**Parameters:**
*   $K$: The number of depth-sorted splats included in the 'core' part of hybrid transparency blending [S1]. Typical value not specified in the sources.
*   SH Degree: Set to 3 for view-dependent color representation [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Gaussians:** Standard covariance-based rasterization can cause numerical instability for degenerate Gaussians [S1]. SPaGS handles this by using ray-splat intersection via perpendicular planes, which avoids matrix inversion of the covariance [S1].
*   **Wide FoV Artifacts:** Standard 3DGS uses a first-order affine approximation, leading to residual errors and artifacts in wide-FoV views [S1]. SPaGS avoids this by using exact ray-splat intersection [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spags_render(gaussians, W, H, M, c_background, K):
    image = np.zeros((H, W, 3))
    for y in range(H):
        for x in range(W):
            # 1. Ray direction and planes in camera space
            d_x = np.cos(2 * np.pi * x / W) * np.cos(np.pi * y / H)
            d_y = np.sin(np.pi * y / H)
            d_z = np.sin(2 * np.pi * x / W) * np.cos(np.pi * y / H)
            d = np.array([d_x, d_y, d_z])
            # Compute normals nx, ny using source Eqs. (6)-(10)
            nx, ny = compute_plane_normals(d)
            pi_x = np.append(nx, 0.0)
            pi_y = np.append(ny, 0.0)
            
            splats = []
            for g in gaussians:
                # 2. Transform planes to splat local space
                T = build_local_to_world(g.mu, g.q, g.scale)
                T_cam_to_local = np.linalg.inv(T) @ M
                inv_T_ct_l = np.linalg.inv(T_cam_to_local)
                pi_x_loc = inv_T_ct_l.T @ pi_x
                pi_y_loc = inv_T_ct_l.T @ pi_y
                
                # 3. Intersection & alpha (identical to Hahlbohm et al. [HFW*25])
                rho_sq, depth = compute_rho_and_depth(pi_x_loc, pi_y_loc, g)
                alpha = g.opacity * np.exp(-0.5 * rho_sq)
                splats.append((depth, alpha, g.color))
            
            # 4. Hybrid blending
            splats.sort(key=lambda s: s[0])
            core_color, core_opacity = np.zeros(3), 1.0
            for i in range(min(K, len(splats))):
                depth, alpha, color = splats[i]
                core_color += alpha * core_opacity * color
                core_opacity *= (1 - alpha)
            tail_color, tail_opacity = np.zeros(3), 1.0
            for i in range(K, len(splats)):
                depth, alpha, color = splats[i]
                tail_color += alpha * tail_opacity * color
                tail_opacity *= (1 - alpha)
            image[y, x] = tail_color + (1 - tail_opacity) * c_background
    return image
```

## Subtopics

### [Tangent Plane-Based Bounding Box Calculation](3425-tangent-plane-based-bounding-box-calculation.md)
A two-stage method to calculate an axis-aligned screen-space bounding box for 3D Gaussians in spherical panoramas, addressing deformation caused by omnidirectional pixel distribution and non-linear spherical projection. It sets itself apart from standard affine rasterization by projecting a tangent-space bounding box onto the equirectangular plane, ensuring validity despite spherical distortion. It is a core culling component of SPaGS.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** SPaGS achieves real-time rendering rates for spherical panoramas [S1]. It is faster than ODGS and provides better rendering quality than ODGS and 3DGUT [S1]. It is faster than 3D Gaussian Ray Tracing due to rasterization-like blending instead of full BVH-based ray tracing [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Numerical stability for degenerate Gaussians; exact intersection avoids affine approximation errors in wide FoV; supports arbitrary spherical camera models (e.g., equirectangular); real-time performance [S1].
*   **Limitations:** Requires hybrid transparency blending implementation; specific to spherical/equirectangular projections (though the plane intersection method is generalizable) [S1].
*   **When to use:** Real-time rendering of 3D Gaussian splats on spherical panoramas, specifically equirectangular images, supporting distorted panoramic inputs [S1].
*   **When not to use:** Standard perspective cameras without distortion where standard 3DGS is sufficient and faster; scenes requiring advanced lighting effects like shadows or global reflections (use 3D Gaussian Ray Tracing instead) [S1].

## Background
SPaGS was introduced by Huang et al. (2024) in the paper "SPaGS: Fast and Accurate 3D Gaussian Splatting for Spherical Panoramas" [S1]. It extends the HTGS approach to a spherical camera model [S1]. The method addresses the limitations of standard 3DGS, which only supports undistorted perspective camera models, by providing a fundamental approach for spherical projections [S1]. It builds on the work of Hahlbohm et al. regarding ray-splat intersection and hybrid transparency blending [S1].

## Sources
[S1] SPaGS: Fast and Accurate 3D Gaussian Splatting for Spherical Panoramas, https://doi.org/10.1111/cgf.70171, fetched 2026-11-01
