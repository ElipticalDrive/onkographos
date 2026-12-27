# SDF Normal Estimation via Finite Differences

Also called: SDF Gradient, SDF Gradient Normal, SDF Gradient Normal Estimation via Finite Differences, SDF normals, Finite Difference Normal Estimation, Normal Computation via Finite Differences

## Overview

SDF Normal Estimation via Finite Differences computes the surface normal at a point on a Signed Distance Field (SDF) by numerically approximating the gradient of the distance function using finite differences [S1, unofficial][S3, unofficial][S5, unofficial][S6, unofficial]. It solves the problem of computing surface normals for implicit surfaces defined by SDFs, where analytic normals are unavailable [S1, unofficial][S37, unofficial]. Unlike sibling methods that may use analytic normals, tetrahedral interpolation, or regularization, this method relies on central finite differences along the coordinate axes to estimate the gradient vector, which is then normalized to obtain the normal [S3, unofficial][S17, unofficial]. It builds on [Distance-field ray marching](21-distance-field-ray-marching.md) by providing the geometric data required for shading after the hit point is determined [G].

## How it works

**Inputs and Outputs:**
*   **Input:** A point $\mathbf{p} = (x, y, z)$ on or near the implicit surface (typically where $f(\mathbf{p}) \approx 0$), and a step size $\epsilon$ (epsilon) [G].
*   **Output:** A unit normal vector $\mathbf{n}$.

**Data Structures:**
*   The SDF is accessed via a function or texture lookup `SDF(p)` or `texture(volume, p)` [G].
*   No persistent data structures are required; the method is stateless and computes the normal on-demand [G].

**Parameters:**
*   $\epsilon$: The finite difference step size. Typical values range from $0.0001$ to $0.01$ [S1, unofficial][S13, unofficial][S16, unofficial][S25, unofficial][S38, unofficial]. The value must be small enough to approximate the local gradient accurately but large enough to avoid floating-point precision noise [S36, unofficial][S64, unofficial].

**Steps:**

1.  **Sample Offsets:** Evaluate the SDF at six points surrounding $\mathbf{p}$, offset by $\pm \epsilon$ along each of the three coordinate axes ($\hat{x}, \hat{y}, \hat{z}$) [S2].
    *   $d_{x+} = f(\mathbf{p} + \epsilon \hat{x})$ [G]
    *   $d_{x-} = f(\mathbf{p} - \epsilon \hat{x})$ [G]
    *   $d_{y+} = f(\mathbf{p} + \epsilon \hat{y})$ [G]
    *   $d_{y-} = f(\mathbf{p} - \epsilon \hat{y})$ [G]
    *   $d_{z+} = f(\mathbf{p} + \epsilon \hat{z})$ [G]
    *   $d_{z-} = f(\mathbf{p} - \epsilon \hat{z})$ [G]

2.  **Compute Gradient Components:** Calculate the partial derivatives using central differences [S8, unofficial]. The gradient $\nabla f$ points in the direction of the greatest rate of increase of the SDF, which is perpendicular to the isosurface [S8, unofficial][S33, unofficial].
    $$
    \begin{aligned}
    g_x &= \frac{f(\mathbf{p} + \epsilon \hat{x}) - f(\mathbf{p} - \epsilon \hat{x})}{2\epsilon} \\
    g_y &= \frac{f(\mathbf{p} + \epsilon \hat{y}) - f(\mathbf{p} - \epsilon \hat{y})}{2\epsilon} \\
    g_z &= \frac{f(\mathbf{p} + \epsilon \hat{z}) - f(\mathbf{p} - \epsilon \hat{z})}{2\epsilon}
    \end{aligned}
    $$
    Note: Since the final normal is normalized, the division by $2\epsilon$ can be omitted for performance, as it is a constant scalar factor that cancels out during normalization [S51, unofficial].

3.  **Normalize:** Construct the gradient vector $\mathbf{g} = (g_x, g_y, g_z)$ and normalize it to obtain the surface normal $\mathbf{n}$ [S8, unofficial].
    $$
    \mathbf{n} = \frac{\mathbf{g}}{\|\mathbf{g}\|}
    $$
    Some implementations return the negative gradient $-\mathbf{n}$ to ensure the normal points outward from the object (assuming the SDF is positive outside and negative inside) [S39, unofficial][S64, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_sdf_normal(p, sdf_func, epsilon=0.001):
    """
    Estimates the surface normal at point p using central finite differences.
    
    Args:
        p (vec3): The query point on the SDF surface.
        sdf_func (function): The signed distance field function f(p).
        epsilon (float): The step size for finite differences.
        
    Returns:
        vec3: The normalized surface normal vector.
    """
    # Define unit vectors for axes
    ex = vec3(1.0, 0.0, 0.0)
    ey = vec3(0.0, 1.0, 0.0)
    ez = vec3(0.0, 0.0, 1.0)
    
    # Sample SDF at offset positions
    # Note: Division by 2*epsilon is omitted as it cancels during normalization
    grad_x = sdf_func(p + epsilon * ex) - sdf_func(p - epsilon * ex)
    grad_y = sdf_func(p + epsilon * ey) - sdf_func(p - epsilon * ey)
    grad_z = sdf_func(p + epsilon * ez) - sdf_func(p - epsilon * ez)
    
    # Construct gradient vector
    gradient = vec3(grad_x, grad_y, grad_z)
    
    # Handle degenerate case where gradient is zero (e.g., far from surface or flat region)
    length = length(gradient)
    if length < 1e-6:
        # Return a default normal, e.g., up vector, or handle as error
        return vec3(0.0, 1.0, 0.0)
        
    # Normalize and return
    # Convention: Normal usually points outward. 
    # If SDF is positive outside, gradient points outward. 
    # If SDF is negative inside, gradient points outward.
    # Some renderers prefer normals pointing towards the camera or light, 
    # but the geometric normal is the gradient direction.
    return normalize(gradient)
```

**Edge Cases and Pitfalls:**
*   **Precision:** If $\epsilon$ is too small, floating-point noise in the SDF evaluation can dominate the difference, leading to jittery normals [S36, unofficial][S64, unofficial]. If $\epsilon$ is too large, the approximation deviates from the true tangent plane, causing shading errors on curved surfaces [S50, unofficial].
*   **Non-differentiable Points:** At sharp edges or corners (where the SDF is not first-order differentiable), the gradient may be undefined or unstable [G].
*   **Binary Volumes:** If the input is a binary voxel grid (0 or 1) rather than a true SDF, the gradient will be sparse or zero almost everywhere [G].

## Subtopics

### [Lambertian Shading with Gradient Normals](1229-lambertian-shading-with-gradient-normals.md)
Lambertian Shading with Gradient Normals is a surface shading technique for ray-marched signed distance fields (SDFs) or scalar volumes that approximates the surface normal using the numerical gradient of the field, then applies the Lambertian reflectance model to compute diffuse illumination. It solves the problem of shading implicit surfaces that lack explicit mesh normals, allowing for realistic diffuse lighting without polygonization artifacts. Unlike sibling methods that may use analytic normals, tetrahedral interpolation, or regularization, this method relies on finite-difference or analytic gradient estimation of the scalar field $f$ (or $\phi$) at the hit point.

### [Tetrahedral Normal Estimation](1986-tetrahedral-normal-estimation.md)
Tetrahedral Normal Estimation approximates the surface normal of a Signed Distance Field (SDF) at a query point $p$ by evaluating the distance function at four vertices of a tetrahedron centered at $p$. It solves the problem of normal computation in ray marching by reducing the number of SDF queries from six (standard central difference) to four, lowering computational cost by approximately 33% while maintaining accuracy comparable to central differences. It is distinguished from its siblings by its reliance on the geometric symmetry of a regular tetrahedron rather than axis-aligned offsets.

### [Face Normal Computation](2042-face-normal-computation.md)
Face normal computation determines the geometric orientation of a surface element to enable correct lighting calculations and surface orientation detection in rendering pipelines. It solves the problem of defining a consistent vector perpendicular to a planar surface defined by discrete vertices [G]. The method exists in two primary forms depending on the rendering context: geometric face normal computation for explicit meshes and axis-aligned normal selection for signed distance field ray marching.

### [Normal Regularization](3704-normal-regularization.md)
Normal Regularization is a technique to alleviate numerical instability (jitter) of surface normals near the Unsigned Distance Function (UDF) zero-level set, specifically at cusps where the function is not first-order differentiable. It solves the problem of unreliable gradients leading to inaccurate surface reconstruction in differentiable volume rendering by replacing naively sampled normals with interpolated normals from the neighborhood. It builds on [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md) and is distinguished from siblings like [Lambertian Shading with Gradient Normals](1229-lambertian-shading-with-gradient-normals.md) and [Gradient-Based Surface Normal Estimation](4261-gradient-based-surface-normal-estimation.md) by its specific focus on stabilizing gradients for UDF-based open surface reconstruction during volume rendering.

### [Gradient-Based Surface Normal Estimation](4261-gradient-based-surface-normal-estimation.md)
Gradient-Based Surface Normal Estimation computes the surface normal at a query point by evaluating the spatial gradient of a scalar field and normalizing the resulting vector. It solves the problem of deriving shading information for volume-rendered scenes without storing explicit normal vectors in memory, relying instead on on-the-fly finite difference approximations. Unlike methods that rely on pre-computed normal maps or analytic derivatives of complex implicit surfaces, this approach samples adjacent values in the field to form a local gradient, making it particularly suited for voxelized or texture-based representations where analytic derivatives are unavailable or expensive. It differs from its sibling [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md) by being the foundational technique upon which that parent is built, specifically focusing on the general gradient computation mechanism rather than the specific application to SDF ray marching offsets [G].

### [Principal Curvature Direction Estimation](6492-principal-curvature-direction-estimation.md)
A method to compute principal curvature directions in 3D scalar fields faster than extremal value quadratic forms, by computing an orthonormal basis for the gradient and solving for the angle $\theta$.

### [Normal Estimation based on 4D Linear Regression](6622-normal-estimation-based-on-4d-linear-regression.md)
This method estimates surface normals for volume rendering by fitting a linear function to a local neighborhood of voxels, integrating filtering and gradient computation into a single process. It addresses staircase artifacts caused by low sampling rates in shear-warp projection, where standard trilinear interpolation is unsupported or insufficient. Unlike [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md), which relies on point-wise differences, this approach uses a least-squares fit over a neighborhood to produce a smooth approximated gradient function.

### [Scene-Space Normal Estimation](10497-scene-space-normal-estimation.md)
Scene-Space Normal Estimation is a surface rendering method that uses ray-casting and binary segmentation to determine object boundary locations and estimate normals in scene space. It is characterized by the expression $R_{bs}(S_{bl}, I_s)$. Volume-rendering methods that utilize scene space normals can be described by similar composite expressions.

### [Weighted Normal Accumulation](14234-weighted-normal-accumulation.md)
Weighted Normal Accumulation estimates surface normals for volume rendering by aggregating per-sample gradient normals along a ray, weighted by their transmittance contributions.

## Operating characteristics

*   **Time Complexity:** $O(1)$ per hit point, requiring exactly 6 SDF evaluations (or 4 for tetrahedral variants) and basic arithmetic operations [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory [G].
*   **Performance:** This method is computationally inexpensive and highly parallelizable, making it suitable for real-time rendering on GPUs [S3, unofficial][S17, unofficial].
*   **Strengths:**
    *   Simple to implement.
    *   Works with any differentiable SDF, including procedural and neural representations [S12, unofficial].
    *   Provides smooth normals for smooth primitives [S34, unofficial].
*   **Limitations:**
    *   Sensitive to the choice of $\epsilon$; poor choice leads to either noise (too small) or blurring (too large) [S36, unofficial][S50, unofficial].
    *   Does not work directly on binary voxel grids without converting them to a distance field first [S1, unofficial].
*   **When to use:** Use when shading implicit surfaces defined by SDFs and analytic normals are not available or too complex to compute [G].
*   **When not to use:** Avoid for binary voxel data without distance field conversion, or when high-fidelity normals at sharp creases are required without additional regularization [G].

## Background

The method originates from the fundamental property of Signed Distance Fields that the gradient of the distance function at a point on the isosurface is perpendicular to the surface [S8, unofficial][S33, unofficial]. It is widely used in demoscene productions, indie games, and educational tutorials on ray marching [S6, unofficial][S49, unofficial]. The specific use of central finite differences is a standard numerical analysis technique applied to the implicit surface representation [G].

## Sources

[S1] Ray-Marching: Rendering a Voxel Grid with Proper Normals, https://computergraphics.stackexchange.com/questions/12143/ray-marching-rendering-a-voxel-grid-with-proper-normals, fetched 2026-10-25 (unofficial)
[S2] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S3] Single-pass GPU Solid Voxelization and Applications, https://inria.hal.science/inria-00345291, fetched 2026-10-26 (unofficial)
[S4] Show HN: Volume rendering 3D data in Three.js and GLSL, https://github.com/SuboptimalEng/volume-rendering, fetched 2026-10-26 (unofficial)
[S5] Delyc/rayMarched-volumetric-rendering, https://github.com/Delyc/rayMarched-volumetric-rendering, fetched 2026-10-26 (unofficial)
[S6] Show HN: Iridescent crystal with raymarching and signed distance fields, https://varun.ca/ray-march-sdf/, fetched 2026-10-26 (unofficial)
[S7] Self-Supervised Dual Contouring, https://inria.hal.science/hal-04590906v1, fetched 2026-10-26
[S8] shalu-007-git/isosurface-ray-casting, https://github.com/shalu-007-git/isosurface-ray-casting, fetched 2026-10-26 (unofficial)
[S9] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S10] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S11] a1k0n/asciitracing, https://github.com/a1k0n/asciitracing, fetched 2026-10-26 (unofficial)
[S12] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S13] AlerianEmperor/SDF-Sphere-Tracing, https://github.com/AlerianEmperor/SDF-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S14] skmhrk1209/Sphere-Tracing-PyTorch3D, https://github.com/skmhrk1209/Sphere-Tracing-PyTorch3D, fetched 2026-10-26 (unofficial)
[S15] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
[S16] BorisTheBrave/mc-dc, https://github.com/BorisTheBrave/mc-dc, fetched 2026-10-26 (unofficial)
[S17] Ray Marching and Signed Distance Functions, http://jamie-wong.com/2016/07/15/ray-marching-signed-distance-functions/, fetched 2026-10-26 (unofficial)
[S18] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S19] vulekhanh/VolumeRendering, https://github.com/vulekhanh/VolumeRendering, fetched 2026-10-26 (unofficial)
[S20] jimpelton/subvol, https://github.com/jimpelton/subvol, fetched 2026-10-26 (unofficial)
[S21] Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, https://github.com/Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, fetched 2026-10-26 (unofficial)
[S22] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S23] Adam-Gleave/sdf-terrain, https://github.com/Adam-Gleave/sdf-terrain, fetched 2026-10-26 (unofficial)
[S24] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S25] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S26] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S27] ollituohenmaa/raymarching-pathtracer, https://github.com/ollituohenmaa/raymarching-pathtracer, fetched 2026-10-26 (unofficial)
[S28] ChadMcKinney/Dirac-Sea-Engine, https://github.com/ChadMcKinney/Dirac-Sea-Engine, fetched 2026-10-26 (unofficial)
[S29] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S30] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S31] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S32] OmerNYU/Kaboom_Diffusion, https://github.com/OmerNYU/Kaboom_Diffusion, fetched 2026-10-26 (unofficial)
[S33] Ray Marching and Signed Distance Functions, https://github.com/guevara/read-it-later/issues/4535, fetched 2026-10-26 (unofficial)
[S34] Possibility of assigning normals based on distance function?, https://github.com/libfive/libfive/issues/45, fetched 2026-10-26 (unofficial)
[S35] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S36] https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S37] Ray Marching: Signed Distance Fields, Sphere Tracing, and SDF Shading, https://tutorials.tektite.studio/ray-marching/, fetched 2026-10-27 (unofficial)
[S38] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S39] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
[S40] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S41] AJKKinney/Mandelbulb, https://github.com/AJKKinney/Mandelbulb, fetched 2026-10-27 (unofficial)
[S42] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S43] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S44] An Introduction to Raymarching - Maxime Garcia, https://typhomnt.github.io/teaching/ray_tracing/raymarching_intro/, fetched 2026-10-27 (unofficial)
[S45] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1920/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S46] samuelbigos/signed_distance_fields_in_unity, https://github.com/samuelbigos/signed_distance_fields_in_unity, fetched 2026-10-27 (unofficial)
[S47] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
[S48] Raymarching Distance Fields with CUDA, https://www.mdpi.com/2079-9292/10/22/2730, fetched 2026-10-27
[S49] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
[S50] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S51] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S52] 2JacT/Marching-Cubes-Terrain, https://github.com/2JacT/Marching-Cubes-Terrain, fetched 2026-10-27 (unofficial)
[S53] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
[S54] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
[S55] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S56] Sphere Tracing and Ray Marching, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5-sphere-tracing-and-ray-marching, fetched 2026-10-27 (unofficial)
[S57] GPU Ray Marching Techniques, https://www.scribd.com/document/814069988/5-GPU-Ray-Marching, fetched 2026-10-28 (unofficial)
[S58] Ray Marching with Three.js Guide, https://www.scribd.com/document/882338593/Ray-Marching-in-Three-js, fetched 2026-10-28 (unofficial)
[S59] GPU Ray Marching for Ambient Occlusion, https://www.scribd.com/document/520755804/imm6392, fetched 2026-10-28 (unofficial)
[S60] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S61] Ray Marching and Signed Distance Functions: Sphere Tracing..., https://www.mysimulator.uk/articles/ray-marching/, fetched 2026-10-29 (unofficial)
[S62] Imaging transforms for visualizing surfaces and volumes, https://doi.org/10.1007/bf03168529, fetched 2026-10-29
[S63] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
[S64] Raymarching with Fennel and LÖVE · Andrey Listopadov, https://andreyor.st/posts/2020-10-15-raymarching-with-fennel-and-love/, fetched 2026-10-30 (unofficial)
[S65] SatGeo-NeRF: Geometrically Regularized NeRF for Satellite Imagery, https://doi.org/10.5194/isprs-annals-xi-2-2026-367-2026, fetched 2026-10-27
[S66] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
[S67] TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2505.04590v2, fetched 2026-10-26
[S68] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
