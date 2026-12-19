# Projection Geometry and Coordinate Systems
## Overview
This family defines the mathematical mapping from 3D Gaussian primitives in world or camera space to 2D screen-space (or detector-space) representations suitable for rasterization [G]. It solves the problem of efficiently rendering millions of anisotropic 3D Gaussians by approximating the perspective projection with a local affine transformation, resulting in a 2D Gaussian distribution characterized by a mean and a covariance matrix [G]. The standard approach [1198-2d-gaussian-projection-with-covariance-stabilization.md] projects onto a fixed image plane using a Jacobian linearization, while [3293-optimal-gaussian-splatting.md] minimizes projection error by projecting each Gaussian onto a unique tangent plane on the unit sphere. [3458-3d-gaussian-splatting-rasterization-cone-beam-scanner-space.md] adapts this geometry for cone-beam X-ray CT, summing densities rather than alpha-blending.

## Shared principles
All methods in this family rely on the local affine approximation of the perspective projection function [G]. A 3D Gaussian is defined by its mean $\boldsymbol{\mu}_{3D}$ and covariance $\boldsymbol{\Sigma}_{3D}$ [G]. Common steps:

1.  **Transformation to Camera/Scanner Space**: The 3D mean and covariance are transformed from world space to a coordinate system where the camera center is at the origin [G]. If $\mathbf{V}$ is the view matrix with rotation block $\mathbf{W}$ and translation $\mathbf{t}$:
    $$ \boldsymbol{\mu}_{cam} = \mathbf{W} \boldsymbol{\mu}_{3D} + \mathbf{t} $$
    $$ \boldsymbol{\Sigma}_{cam} = \mathbf{W} \boldsymbol{\Sigma}_{3D} \mathbf{W}^\top $$
    Let $\boldsymbol{\mu}_{cam} = (x_c, y_c, z_c)^\top$.

2.  **Jacobian Computation**: The projection from 3D camera space to 2D screen space is non-linear [G]. It is approximated by its Jacobian $\mathbf{J}$ evaluated at $\boldsymbol{\mu}_{cam}$ [G]. For a standard pinhole camera with focal lengths $f_x, f_y$ in pixels:
    $$ \mathbf{J} = \begin{bmatrix} \frac{f_x}{z_c} & 0 & -\frac{f_x x_c}{z_c^2} \\ 0 & \frac{f_y}{z_c} & -\frac{f_y y_c}{z_c^2} \end{bmatrix} $$

3.  **Covariance Projection**: The 2D covariance $\boldsymbol{\Sigma}_{2D}$ is computed by transforming the 3D covariance with the Jacobian:
    $$ \boldsymbol{\Sigma}_{2D} = \mathbf{J} \boldsymbol{\Sigma}_{cam} \mathbf{J}^\top $$
    This results in a symmetric $2 \times 2$ matrix.

4.  **Mean Projection**: The 2D mean $\boldsymbol{\mu}_{2D}$ is computed by applying the perspective projection formula to $\boldsymbol{\mu}_{cam}$:
    $$ \mu_{2D, x} = f_x \frac{x_c}{z_c} + c_x $$
    $$ \mu_{2D, y} = f_y \frac{y_c}{z_c} + c_y $$
    where $c_x, c_y$ are the principal point offsets.

5.  **Stabilization and Inversion**: To prevent singularities and aliasing, a small epsilon $\epsilon_{2d}$ is added to the diagonal of $\boldsymbol{\Sigma}_{2D}$:
    $$ \boldsymbol{\Sigma}_{2D}[0,0] \leftarrow \boldsymbol{\Sigma}_{2D}[0,0] + \epsilon_{2d} $$
    $$ \boldsymbol{\Sigma}_{2D}[1,1] \leftarrow \boldsymbol{\Sigma}_{2D}[1,1] + \epsilon_{2d} $$
    The inverse covariance (conic matrix) is then computed for rasterization:
    $$ \boldsymbol{\Sigma}_{2D}^{-1} = \frac{1}{\det} \begin{bmatrix} \boldsymbol{\Sigma}_{2D}[1,1] & -\boldsymbol{\Sigma}_{2D}[0,1] \\ -\boldsymbol{\Sigma}_{2D}[0,1] & \boldsymbol{\Sigma}_{2D}[0,0] \end{bmatrix} $$
    where $\det = \boldsymbol{\Sigma}_{2D}[0,0] \boldsymbol{\Sigma}_{2D}[1,1] - \boldsymbol{\Sigma}_{2D}[0,1]^2$. If $\det \le 0$, the splat is culled.

## Subtopics

### [2D Gaussian Projection with Covariance Stabilization](1198-2d-gaussian-projection-with-covariance-stabilization.md)
Projects an anisotropic 3D Gaussian onto a fixed image plane using a local affine Jacobian approximation. It preserves the Gaussian form in 2D, enabling efficient rasterization of millions of primitives. It is chosen for standard pinhole camera rendering and sets itself apart from [Optimal Gaussian Splatting](3293-optimal-gaussian-splatting.md) by using a fixed image plane rather than a per-primitive tangent plane, and from [3D Gaussian Splatting Rasterization (Cone-Beam/Scanner Space)](3458-3d-gaussian-splatting-rasterization-cone-beam-scanner-space.md) by operating in standard pinhole coordinates.

### [Optimal Gaussian Splatting](3293-optimal-gaussian-splatting.md)
Reduces projection error by radially projecting each 3D Gaussian onto a unique tangent plane perpendicular to the line connecting the Gaussian mean to the camera center, rather than a single plane $z=1$. It is chosen when minimizing projection distortion for large or highly anisotropic Gaussians is critical, setting itself apart from the fixed-plane approximation by ensuring the projected mean coincides with the geometric projection from the camera center.

### [3D Gaussian Splatting Rasterization (Cone-Beam/Scanner Space)](3458-3d-gaussian-splatting-rasterization-cone-beam-scanner-space.md)
Renders X-ray projections by integrating 3D Gaussians along cone-beam ray paths, resulting in a sum of 2D Gaussians rather than alpha-compositing. It is chosen for cone-beam CT simulation and medical imaging contexts, setting itself apart from standard alpha-blending by preserving actual 3D density through a covariance-dependent scaling factor that prevents integration bias during tomographic reconstruction.

#### Panorama Camera Adaptation
- [S1] A method to adapt the rasterization projection for panoramic images by mapping pixel coordinates to the unit sphere.
- [S1] For a pixel $(u, v)$ on the image, cast a ray and compute the 2D coordinate vector $\mathbf{x}_{2D}$ using the panoramic projection formula involving image height $H$ and width $W$.
- [S1] $\mathbf{x}_{2D} = \varphi_p \left( \begin{bmatrix} \sin \left( \frac{\pi(-W+2u)}{W} \right) \cos \left( \frac{\pi(-\frac{H}{2}+v)}{H} \right) \\ \sin \left( \frac{\pi(-\frac{H}{2}+v)}{H} \right) \\ \cos \left( \frac{\pi(-\frac{H}{2}+v)}{H} \right) \cos \left( \frac{\pi(-W+2u)}{W} \right) \end{bmatrix} \right)$
- [S1] $H$: height of the image. $W$: width of the image.

#### t-distribution truncation for splatting
- [S2] A projection truncation technique that replaces the fixed three-sigma rule used in vanilla 3DGS with a $\nu$-dependent critical value interpolation to handle fat-tailed Student's t-distributions.
- [S2] For t-distributions with thin tails (high $\nu$), apply the standard three-sigma rule directly. For fat-tailed distributions (low $\nu$), obtain critical values for different $\nu$ degrees from reference [9] and interpolate between them to compute the appropriate truncation threshold [S2].
- [S2] Using a fixed three-sigma threshold on fat-tailed t-distributions causes excessive truncation or leakage. Interpolation across $\nu$ degrees resolves this [S2].

## Background
The standard 2D Gaussian projection technique is foundational to 3D Gaussian Splatting [1198-2d-gaussian-projection-with-covariance-stabilization.md], enabling real-time differentiable rendering [G]. The "Optimal Gaussian Splatting" approach [3293-optimal-gaussian-splatting.md] was introduced to address projection errors inherent in the fixed-plane approximation, particularly for large or highly anisotropic Gaussians [S1]. The cone-beam adaptation [3458-3d-gaussian-splatting-rasterization-cone-beam-scanner-space.md] extends the geometry to medical imaging contexts [S1]. Panorama and t-distribution variants address specific edge cases in wide-field and heavy-tailed density representations [G].

## Sources
[S1] On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy, https://doi.org/10.1007/978-3-031-72643-9_15, fetched 2026-10-29
[S2] 3D Student Splatting and Scooping, https://doi.org/10.1109/cvpr52734.2025.01960, fetched 2026-10-29
