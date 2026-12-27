# Procedural and Mathematical Surfaces


## Overview
Procedural and Mathematical Surfaces define scene geometry using analytical functions rather than polygonal meshes or voxel grids, enabling infinite detail and compact memory usage [G]. This family solves the problem of representing complex, organic, or fractal geometry in ray marching by providing a scalar field $f(\mathbf{p})$ that can be evaluated at any point in space [G]. It differs from [Distance-field ray marching](21-distance-field-ray-marching.md) by focusing on the *definition* of the geometry itself (the SDF primitives and operations) rather than the traversal algorithm, and from [Neural and Implicit Representations](15012-neural-and-implicit-representations.md) by relying on closed-form mathematical expressions rather than learned neural networks [G].

## Shared principles
The core mechanism is the evaluation of a scalar field $f: \mathbb{R}^3 \to \mathbb{R}$, where the zero-level set $f(\mathbf{p}) = 0$ defines the surface boundary. For sphere tracing to be valid, the function must satisfy the Lipschitz condition with constant 1, ensuring that $|f(\mathbf{p}_1) - f(\mathbf{p}_2)| \le \|\mathbf{p}_1 - \mathbf{p}_2\|$ [G]. This guarantees that $f(\mathbf{p})$ is a safe lower bound on the Euclidean distance to the nearest surface, allowing the ray marcher to step forward by exactly $f(\mathbf{p})$ without tunneling [G].

Complex scenes are constructed by composing primitive SDFs using Boolean operations:
*   **Union**: $f_{union}(\mathbf{p}) = \min(f_1(\mathbf{p}), f_2(\mathbf{p}))$ [G].
*   **Intersection**: $f_{intersect}(\mathbf{p}) = \max(f_1(\mathbf{p}), f_2(\mathbf{p}))$ [G].
*   **Subtraction**: $f_{sub}(\mathbf{p}) = \max(-f_1(\mathbf{p}), f_2(\mathbf{p}))$ [G].

Transformations are applied by mapping the query point $\mathbf{p}$ into the local coordinate space of the primitive using the inverse transformation matrix $M^{-1}$ before evaluation [G]. Procedural noise (e.g., Fractal Brownian Motion) is often used to perturb these analytical surfaces, creating hypertextures where the isosurface is defined by $SDF(\mathbf{p}) + B_n(\mathbf{p}) = 0$ [G].

## Subtopics

### [Terrain Raymarching](1357-terrain-raymarching.md)
Renders a 3D terrain surface defined by a heightmap (texture or procedural function) by casting rays and stepping until they intersect the height-defined surface. It treats the terrain as a continuous surface $y = h(x, z)$, solving the problem of visualizing scalar height fields as pseudo-3D geometry without polygonization. Choose this for infinite, procedural landscapes where memory footprint is critical.

### [Neon Raymarcher](4157-neon-raymarcher.md)
A real-time WebGL2 renderer generating an infinite procedural synthwave city using SDFs within a single fragment shader, requiring no meshes or textures. It distinguishes itself by employing a deterministic integer-hashing contract shared between CPU and GPU to generate building layouts, and an analytic sine-wave curve for the road centerline, ensuring perfect synchronization between the visual and camera path. Choose this for style-driven, infinite procedural environments with strict CPU/GPU consistency requirements.

### [Fractals and Mathematical Surfaces](10024-fractals-and-mathematical-surfaces.md)
Covers rendering techniques for procedural surfaces defined by mathematical functions, specifically fractals (Mandelbrot/Julia sets) and scale-invariant integral surfaces. It addresses the challenge of rendering infinitely detailed implicit surfaces without brute-force sampling. Choose this for self-similar, recursive geometry where analytical escape-time or integral surface algorithms are preferred over standard SDF composition.

### [Signed Distance Field Representations and Operations](13339-signed-distance-field-representations-and-operations.md)
Defines a scene as a scalar field $f(\mathbf{p})$ where the zero-level set represents the surface. This family solves the problem of representing complex geometry with low memory footprint and analytical continuity, enabling efficient ray marching [G]. It is distinguished from [Distance Field Representations and Sampling](8725-distance-field-representations-and-sampling.md) by focusing on the mathematical definition and composition of the field rather than its storage, and from [SDF Transformations](11027-sdf-transformations.md) by defining the base primitives rather than manipulating the coordinate space [G].

### [Infinite Floor Projection](13461-infinite-floor-projection.md)
Renders an infinite textured floor by projecting screen coordinates into world space using perspective division, then applying player rotation and a checkerboard pattern. It calculates world-space coordinates directly per pixel, allowing for seamless infinite tiling without UV wrapping artifacts. Choose this for simple, infinite ground planes where full 3D ray marching is unnecessary or too expensive.

### [Parametric Surface Density Model](14736-parametric-surface-density-model.md)
A 3D object representation defined by six scalar quantities: three separating surfaces and the density fields defined on these interfaces. It solves the problem of reconstructing a 3D volumetric field from density fields defined on these interfaces. The method separates geometric definition from volumetric definition, using an adaptive elliptic operator to fill the volume. Choose this for tomographic reconstruction or volumetric data defined by internal structural boundaries.

### [Swept Solid Envelope Calculation via Rank-Deficient Jacobians](24482-swept-solid-envelope-calculation-via-rank-deficient-jacobian.md)
Calculates the boundary surface (envelope) of a parametric solid swept along a trajectory in 3D space. It solves the problem of determining the implicit surface that forms the "side" of the swept volume, which cannot be represented by simple parametric boundary patches. It sets itself apart by constructing the surface geometry directly from the rank-deficiency condition of the sweeping function's Jacobian, using interval-based adaptive subdivision in 4D parameter space and an adapted marching tetrahedra algorithm on 4-simplices. Choose this for complex swept volumes where analytical envelope generation is required for precise collision or rendering.

### Sub-voxel displaced water rendering
Renders water with sub-voxel displaced geometry using bilinear patches over corner heights [S1, unofficial]. Each surface water voxel renders a bilinear patch over four per-corner heights [S1, unofficial]. A corner takes the mean fill level of up-to-4 water columns sharing it (ramps L1-L8 smoothly) [S1, unofficial]. Corners are displaced by a continuous four-wave Gerstner spectrum sampled at the corner's world position (swell $\lambda=26$, sea $\lambda=13$, chop $\lambda=7$ and $\lambda=3.5$ voxels) [S1, unofficial]. Any corner-sharing column with water one cell up pins the corner to the cell top, connecting water bodies that touch diagonally or at different heights into one surface [S1, unofficial]. Shared corners are computed identically from every sharing cell to ensure exact continuity [S1, unofficial]. Shading uses the carried terrace gradient plus the exact per-pixel field normal; the far LOD tier falls back to a centre-sampled facet [S1, unofficial]. Schlick Fresnel mixes a traced reflection with a Snell-refracted trace beneath the surface ($\eta = 1/1.33$) [S1, unofficial]. Applies Beer-Lambert per-channel absorption, shoreline foam from underwater hit distance gated by wave crests, a caustic approximation, specular sun glints, and a separate absorption post-effect when submerged [S1, unofficial].

### Span-Based Wing Un-bending
A technique to render thin, flapping sheets (like butterfly wings) by using the distance from the body's long axis (span) as an invariant coordinate [S2, unofficial]. Since rotation about the body axis preserves this distance, the wing can be 'un-bent' by rotating points back by the local flap angle to evaluate a simple flat 2D shape in that plane [S2, unofficial]. The span is defined as $\mathrm{span} = \lVert p_{xy} \rVert$, where $p_{xy}$ is the projection of the point $p$ onto the plane perpendicular to the body axis [S2, unofficial]. The flap angle is calculated as $\theta = \Theta\left(t - \lambda\,\mathrm{span}\right)$, where $\theta$ is the flap angle, $\Theta$ is the stroke function, $t$ is time, $\lambda$ is the tip lag coefficient (`TIP_LAG`), and $\mathrm{span}$ is the radial distance from the body [S2, unofficial]. This creates a delay where the wing tip lags behind the root [S2, unofficial]. The core loop for un-bending a point `p` given time `t` and phase is:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```glsl
float span = length(p.xy);
vec2  q    = rot(-flapAngle(span, t, phase)) * p.xy;
```
[S2, unofficial].

### MartiniGlassContour
A custom primitive for rendering glass objects modeled as surfaces of revolution, defined by 2D contours to accelerate intersection and improve shading accuracy compared to triangle meshes [S3, unofficial]. Define the glass geometry using three 2D contours: glass-air, glass-liquid, and liquid-air boundaries, specified as series of connected points [S3, unofficial]. Calculate intersection with the 3D surface by treating each adjacent pair of contour points as defining points for a hyperboloid centered about the vertical axis [S3, unofficial]. Arrange bounding boxes for these hyperboloid strips hierarchically to accelerate intersection tests [S3, unofficial]. Interpolate normals in both longitudinal and latitudinal directions to achieve smooth Phong shading and more accurate intersection behavior [S3, unofficial].

### Differentiable Procedural Materials
An inverse procedural material approach and library of differentiable procedural nodes used to optimize procedural node graph materials [S4]. Used in PSDR-Room to retrieve and optimize materials represented as procedural node graphs from a database [S4].

## Background
Not given in the sources.

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S2] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
[S3] 348B Project Report, http://www-graphics.stanford.edu/courses/cs348b-competition/cs348b-02/ong/, fetched 2026-10-30 (unofficial)
[S4] PSDR-Room: Single Photo to Scene using Differentiable Rendering, https://doi.org/10.1145/3610548.3618165, fetched 2026-11-08
