# Polynomial and Spline Kernels

Also called: Compact-support splat kernels, Piecewise polynomial splats

## Overview
Polynomial and Spline Kernels replace the infinite-support Gaussian radial basis function with compact-support functions (polynomials, splines, or trigonometric variants) to define the splat footprint [S6, unofficial]. This solves the problem of artifacts caused by Gaussian tails (such as blurred edges or missing small geometric features) and rigid shape control, offering smaller footprints, exact culling, and improved accuracy under perspective projection [S6, unofficial]. They are distinguished from [EWA Splatting](1069-ewa-splatting.md) by their specific functional forms and from [Separable Gaussian and Cosine Bell Filters](23848-separable-gaussian-and-cosine-bell-filters.md) by their compact support and specific covariance correction factors [G].

## Shared principles
All methods in this family share the following mechanism and mathematical properties:

1.  **Compact Support:** Unlike Gaussian kernels which theoretically extend to infinity, these kernels are defined to be exactly zero outside a finite radius $R$ (or support threshold). This allows for exact culling of pixels outside the footprint, improving performance and preventing distant artifacts [S6, unofficial].
2.  **Polynomial/Analytic Definition:** The weight $W$ at a distance $r$ (or normalized distance $x$) is defined by a closed-form analytic function, typically a piecewise polynomial, a Beta function, a raised cosine, or a Fourier polynomial. This avoids the need for lookup tables or expensive exponential calculations required by Gaussians [S6, unofficial].

## Subtopics

### [Quadratic Spline Splatting](8112-quadratic-spline-splatting.md)
Quadratic Spline Splatting replaces the standard Gaussian reconstruction kernel with a quadratic spline function to improve image accuracy, particularly under perspective projection. It uses a compact-support polynomial kernel optimized for specific conditions as an alternative to infinite-support Gaussian kernels[G]. It is chosen when perspective distortion is significant and higher-order continuity is not required.

### [Beta Function Splatting Kernel](8602-beta-function-splatting-kernel.md)
The Beta Function Splatting Kernel is a 2D volume rendering method that replaces the standard Normal (Gaussian) distribution with a Beta function to define the splat footprint. It solves the problem of large footprint sizes and rigid shape control inherent in Gaussian splatting, offering smaller footprints for equivalent visual quality and faster execution. Unlike Gaussian kernels, the Beta function allows independent tuning of openness, height, and width, making it easier to adjust visual parameters like opacity and zoom.

### [Raised Cosine Splatting](9916-raised-cosine-splatting.md)
Raised Cosine Splatting is a volume rendering technique that replaces the standard Gaussian radial basis function with a raised cosine function to project 3D ellipsoids onto the 2D image plane. It solves the problem of fine-detail reconstruction artifacts common in Gaussian splatting, such as blurred edges or missing small geometric features, by providing a kernel with compact support and specific frequency characteristics. It is distinguished from its parent [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md) by using a trigonometric definition rather than a piecewise polynomial, and from [Separable Gaussian and Cosine Bell Filters](23848-separable-gaussian-and-cosine-bell-filters.md) by its specific covariance correction factor and boundary constraints [G].

### [Ideal Reconstruction Function for 3D Splatting](14537-ideal-reconstruction-function-for-3d-splatting.md)
The Ideal Reconstruction Function for 3D Splatting is a rotationally symmetric, compact-support kernel designed to eliminate Mach bands and visible individual splats in volume rendering by ensuring smooth overlap from any viewing direction. It differs from Gaussian splats by having a known finite extent and from polygon approximations by providing a continuous, texture-mapped footprint that hides the structure of individual grid vertices.

### [SPH Kernel Implementation](16549-sph-kernel-implementation.md)
SPH Kernel Implementation provides a polymorphic interface for evaluating Smoothed Particle Hydrodynamics (SPH) kernels, supporting both CPU and GPU execution for density calculation and voxelization. It provides closed-form evaluations for compactly supported kernels (B-splines and Wendland functions) tailored for particle-based volume rendering.

### 3D Point Splatting with Dirichlet Kernel
A method that splats a collection of weighted 3D points onto a volumetric grid using a Dirichlet kernel (described in the text as Lanczos/sinc filtering) [S1, unofficial].
*   **Step:** Initialize the computation context with the output grid dimensions $(n_x, n_y, n_z)$ and the integer radius $ir = \lceil \text{radius} \rceil$ [S1, unofficial]. For each point $(x, y, z)$ with weight $w$, compute the integer floor coordinates $ix, iy, iz$ [S1, unofficial]. Compute the bounding box $[x_0, x_1), [y_0, y_1), [z_0, z_1)$ for the splat by clamping $[ix-ir, ix+ir]$ to the grid boundaries $[0, n_x], [0, n_y], [0, n_z]$ [S1, unofficial]. Iterate over the bounding box indices $i, j, k$ and add the computed weight $w_z$ to the grid cell at $(i, j, k)$ [S1, unofficial].
*   **Parameter:** `out` is a 3D ndarray representing the target volumetric grid; `points` is a $[n, 3]$ shape ndarray encoding the x/y/z grid coordinates of the points to splat; `weights` is a $[n]$ shape ndarray containing the weight for each point; `radius` is the radius of the point splat to draw, used to determine the bounding box of the kernel support [S1, unofficial].
*   **Comparison:** The text notes that if a different kernel is desired after splatting, a convolution via FFT can be applied [S1, unofficial].

### Beta-Splatting Rendering
*   **Step:** Load the Beta-Splatting model from `point_cloud/iteration_{iteration}/point_cloud.ply` or `point_cloud/iteration_{iteration}/png/` directory [S2, unofficial]. Iterate over held-out test cameras obtained via `scene.getTestCameras()` [S2, unofficial]. Render the scene for each camera using `beta_model.render(camera)` [S2, unofficial]. Clamp the rendered image and ground truth to $[0.0, 1.0]$ [S2, unofficial]. Save the render and ground truth images as PNGs in `renders/` and `gt/` directories [S2, unofficial].

### Parabolic Splatting
A splatting method based on a 3D parabolic function, defined as $1 - \frac{1}{\xi}(d_M)^2$ for $d_M \ge 0$ [S3].
*   **Step:** Forward pass culling: If $ellipse < 0$ or $ellipse > 9.f$, the splat is skipped [S3].
*   **Formula:** The 2D splat function is: $w = \left[ 1 - \frac{1}{\xi} (x - \boldsymbol{\mu}')^T (\Sigma'_{2 \times 2})^{-1} (x - \boldsymbol{\mu}') \right]$ [S3]. The parabolic value is calculated as: $parabola = 1. - \frac{ellipse}{9}$ [S3]. The alpha is $\alpha = \min(0.99f, con\_o.w \times parabola)$ [S3]. Backward pass gradients for mean: $\frac{\partial w}{\partial z} = -\frac{2}{\xi}(\Sigma'_{2 \times 2})^{-1}z$ [S3]. In code, $dP_{d\delta x} = (con\_o.x \times d.x + con\_o.y \times d.y) \times \frac{-2}{9}$ [S3]. Backward pass gradients for covariance: $\frac{\partial w}{\partial (\Sigma'_{2 \times 2})^{-1}} = -\frac{1}{\xi} z z^T$ [S3]. In code, gradients are scaled by $\frac{-1}{9}$ [S3].
*   **Parameter:** `correctionFactor`: Scalar multiplier for covariance matrices. Value: $1.3f$ [S3].

### Tree and Forest Modeling with KRS
Hierarchical modeling of trees and forests using KRS with specific kernel sets and reflection planes [S4].
*   **Step:** Define leaf geometry and thinnest twig with the first few kernels and reflections [S4]. Double geometry at every new expansion level with a reflection placed so that two main branches start from the same point [S4]. Add a new, thicker branch ending at the junction as the next kernel [S4]. Use toroidal capsules (torus segment and two capping spheres) for branch kernels [S4]. Compute distance function coefficients from intuitive modeling parameters: forking positions, control points for curvature, and branch width [S4]. Define the generating circle of the torus using two forking positions and a control point [S4]. Set branch width as the section radius [S4]. Place planes of reflection at forking positions with editable normals [S4]. Generate a forest by adding more reflections (identical to terrain reflections if present) with empty extra kernel sets [S4].

### Fourier Boundary Evaluation (Horner's Method)
*   **Step:** Compute tangent plane coordinates $(u_j, v_j)$ via ray-plane intersection. Compute polar coordinates: $\rho_j = \sqrt{u_j^2 + v_j^2}$ and $\theta_j = \arctan(v_j/u_j)$ [S5].
*   **Code:** Horner's method accumulation for Fourier polynomial: $z_{K-1} = c_{i,K-1}$, $z_{k} = z_{k+1} \cdot w + c_{i,k}$, yielding $r_i(\theta) = R_i |z_0|$ [S5].
*   **Complexity:** Time complexity: $K-1$ complex multiply-adds [S5].

### Optimized Piecewise Cubic Splat
A piecewise cubic splat function optimized to maintain a constant sum when tiled, ensuring that equal data values result in a constant output intensity, superior to Gaussians for this property [S6, unofficial].
*   **Step:** For each data point in back-to-front order, a small square polygon is oriented perpendicular to the viewing ray and composited into the image using hardware texture mapping [S6, unofficial].
*   **Formula:** The splat function $h(r)$ is defined with parameters $J = 0.889392$ and $t = 1.556228$ [S6, unofficial]. For $0 \le r \le s$: $h(r) = 0.557526 - 1.157743 r^2 + 0.671033 r^3$ [S6, unofficial]. For $s < r \le t$: $h(r) = 0.067599 (t - r)^2 - 0.282474 (t - r)^3$ [S6, unofficial].
*   **Number:** The sum of the splats deviates from the ideal constant value of 1.0 by only 0.25% [S6, unofficial].

## Background
The use of compact-support kernels in volume rendering and splatting emerged as an alternative to Gaussian kernels to address aliasing, computational cost, and visual artifacts. Early work by Westover [S6, unofficial] demonstrated the use of texture-mapped splats with piecewise cubic functions optimized for constant sum properties. The Dirichlet kernel approach for 3D point splatting was implemented in libraries like `splat-points-3d` for efficient voxelization [S1, unofficial]. Kernel-Reflection Sequences (KRS) extended these concepts to hierarchical modeling of natural structures like trees and forests [S4].

## Sources
[S1] mikolalysenko/splat-points-3d, https://github.com/mikolalysenko/splat-points-3d, fetched 2026-10-26 (unofficial)
[S2] 3DAgentWorld/Advanced3DGS, https://github.com/3DAgentWorld/Advanced3DGS, fetched 2026-10-27 (unofficial)
[S3] DARB-Splatting: Generalizing Splatting with Decaying Anisotropic Radial Basis Functions, https://doi.org/10.1109/WACV61042.2026.00438, fetched 2026-10-30
[S4] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26
[S5] Fourier Splatting: Generalized Fourier encoded primitives for scalable radiance fields, https://doi.org/10.48550/arXiv.2603.19834, fetched 2026-10-30
[S6] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
