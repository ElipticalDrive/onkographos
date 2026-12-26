# Specific Implicit Primitives


## Overview
Specific Implicit Primitives are concrete scalar field functions that define geometric shapes by evaluating a distance or density value at query points, serving as the fundamental building blocks for procedural volume data [S1, unofficial][S4, unofficial]. They provide closed-form evaluations for specific topologies, distinguishing them from generic implicit evaluators, and contrast with bounded field functions like Soft Objects by their varying support ranges [S4, unofficial].

## Shared principles
See [Implicit Surface Primitives](1800-implicit-surface-primitives.md).

## Subtopics

### [Torus Implicit Function](1322-torus-implicit-function.md)
Evaluates a scalar field representing the signed distance from a query point to a torus surface, defined by a major radius and a minor radius. It is distinguished by its closed-form geometric solution that reduces the 3D distance calculation to a 2D problem in the radial plane [G]. Choose when precise torus geometry is required.

### [Soft Objects](20725-soft-objects.md)
Implicit surface primitives defined by a bounded field function attributed to the Wyvill brothers. They generate smooth, continuously changing surfaces by summing contributions from control primitives, differing from Meta balls by truncating influence at a fixed radius and avoiding square roots through squared-distance evaluation. Choose when bounded, smooth blending is needed.

### Gyroid Surface Evaluation
- **Definition**: Evaluates the scalar field for a Triply Periodic Minimal Surface (TPMS) Gyroid at point $(x,y,z)$ [S1, unofficial].
- **Formula**: $f(x,y,z) = \sin(sx)\cos(sy) + \sin(sy)\cos(sz) + \sin(sz)\cos(sx)$, where $sx = x \cdot scale, sy = y \cdot scale, sz = z \cdot scale$ [S1, unofficial].
- **Parameter**: `scale` is the scaling factor for the gyroid coordinates. Default value is 4.5 [S1, unofficial].

### Thin Shell Implicit Function
- **Definition**: Implicit function for a thin spherical shell: $f(p) = |x^2+y^2+z^2 - r^2| - \epsilon$ [S2, unofficial].
- **Parameter**: `radius` is the sphere radius for the shell, default 1.0 [S2, unofficial]. `epsilon` is the half-thickness of the shell, default 1e-3 [S2, unofficial].

### Rectangular Prism Generation
- **Definition**: Generates a rectangular prism centered at the origin [S3, unofficial].
- **Parameter**: `x, y, z` are prism dimensions. Default: 5x5x5 [S3, unofficial].
- **Layout**: Returns a data.frame of voxel coordinates [S3, unofficial].
- **Pitfall**: Only odd side lengths are generated. Even dimensions are rounded up to the next odd number due to integer coordinate quantization [S3, unofficial].

### Meta Balls
- **Definition**: A bounded field function where control primitives have no influence after a maximum distance 'b', solving the computational expense of infinite-range functions [S4, unofficial].
- **Step**: Osaka University graduate students implemented a piecewise quadratic approximation to the Gaussian for faster ray-surface intersection testing, avoiding iterative root finders by solving a quadratic equation [S4, unofficial].
- **Parameter**: 'a' is a scaling factor; 'b' is the maximum distance a control primitive contributes to the field [S4, unofficial].
- **History**: Term 'metaballs' (or misspelled 'meatballs') was used by people at Osaka University and Toyo Links in Japan [S4, unofficial].

### Blobby Molecules
- **Definition**: A field function attributed to Jim Blinn, modeled after electron density fields, using a Gaussian curve centered at the origin [S4, unofficial].
- **Pitfall**: The field function extends to infinity, requiring summation of contributions from all control primitives for any point calculation, which becomes computationally expensive as the number of primitives increases [S4, unofficial].
- **History**: Proposed by Jim Blinn for animating DNA for Carl Sagan's COSMOS TV Series, where each atom was approximated by a Gaussian potential [S4, unofficial].

## Background
Jim Blinn proposed using Gaussian potentials to approximate atoms for animating DNA in Carl Sagan's COSMOS TV Series, creating "blobby models" [S4, unofficial]. Shortly thereafter, researchers at Osaka University and Toyo Links in Japan adopted these techniques, coining the term "metaballs" (or "meatballs") and implementing piecewise quadratic approximations for efficient ray tracing [S4, unofficial]. The Wyvill brothers later introduced "Soft Objects," which used truncated series expansions of exponential functions to create bounded fields that avoided square root calculations [S4, unofficial].

## Sources
[S1] nff747/marching-cubes-wgsl, https://github.com/nff747/marching-cubes-wgsl, fetched 2026-10-27 (unofficial)
[S2] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S3] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
[S4] Implicit surfaces - Paul Bourke, https://paulbourke.net/geometry/implicitsurf/, fetched 2026-10-28 (unofficial)
