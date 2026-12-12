# Fractals and Mathematical Surfaces

## Overview
This family covers rendering techniques for procedural surfaces defined by mathematical functions, specifically focusing on fractals (such as Mandelbrot and Julia sets) and scale-invariant integral surfaces [S2][S4, unofficial]. It addresses the challenge of rendering complex, infinitely detailed, or computationally expensive implicit surfaces without relying on brute-force sampling [S1, S2]. It differs from its siblings by focusing on specific mathematical structures: [Scale-Invariant Integral Surface Rendering](4266-scale-invariant-integral-surface-rendering.md) optimizes field evaluation for skeleton-based surfaces, while fractal variants rely on escape-time algorithms or deterministic ray-tracing for self-similar structures [S3, S4, unofficial].

## Shared principles
This family builds on the shared principles of [Procedural and Mathematical Surfaces](13400-procedural-and-mathematical-surfaces.md).

## Subtopics

### [Scale-Invariant Integral Surface Rendering](4266-scale-invariant-integral-surface-rendering.md)
A rendering algorithm for scale-invariant integral surfaces that reduces computation time by up to 70% compared to revised previous work. It addresses the excessive step counts of sphere-tracing along grazing rays by employing an initial sampling strategy based on homothetic distance to segment primitives, combined with a field mapping using quadratic polynomial interpolation. Unlike sphere-tracing, which suffers from a well-known problem of maximal number of steps along grazing rays, SCALIS provides a reduction in the maximal number of steps required.

### [Menger Sponge Raymarching](4875-menger-sponge-raymarching.md)
A procedural distance-field technique that renders the Menger sponge fractal by iteratively applying a recursive modulo-based signed distance function (SDF). It distinguishes itself from general fractal raymarching by using a specific iterative construction that efficiently approximates the infinite-detail sponge geometry within a bounded volume, combined with a floor plane for grounding.

### Spatially Varying Threshold
A technique to use FBM for amplifying shapes (hypertextures) by defining an isosurface $SDF(\mathbf{p}) + B_n(\mathbf{p}) = 0$, which is equivalent to finding the root of $B_n(\mathbf{p}) = v(\mathbf{p})$ where $v(\mathbf{p}) = -SDF(\mathbf{p})$ [S1]. This allows using standard acceleration techniques designed for constant thresholds [S1]. To handle a spatially varying threshold $v(\mathbf{p})$, it approximates it non-safely using its first-order Taylor polynomial at the current ray position $t_0$: $v(t) = v(t_0) + v'(t_0) \cdot (t - t_0)$, which is then intersected with the forward inclusion functions of the noise [S1]. If the intersection with $v(\mathbf{p})$ is too hard to compute, the forward inclusion function $[v](\mathbf{p})$ is used instead to safely approximate $v(\mathbf{p})$ [S1].

### Ray Subdivision with Polynomial Interpolation for SCALIS Fields
A ray-tracing method for Scale-Invariant Integral Surfaces (SCALIS) that avoids expensive brute-force field evaluations by subdividing the ray into intervals based on local minima of homothetic distance fields, then using iterative quadratic polynomial interpolation to find isosurface crossings [S2]. It maps the SCALIS field value $f$ to a normalized field $g(f)$ using the inverse of the primitive field function followed by squaring, effectively approximating the squared homothetic distance [S2]. The normalized field $g(f)$ for an infinite line primitive with radius $\tau_0$ is defined as: $g(f) = \left( f_{line,1}^{-1}(f) \right)^2 = \left( \tilde{k}^{-1} \left( \frac{f}{\tilde{\lambda}} \right) \right)^2 = \left( \frac{d}{\tau_0} \right)^2$, where $\lambda = c/\tilde{k}(1)$ [S2].

### Ray Tracing Deterministic 3-D Fractals
A ray-tracing algorithm applied to 3-D deterministic fractals (such as Julia sets of quadratic functions in higher dimensions) that uses the storage facilities of a graphics workstation frame buffer, replacing the boundary-tracking algorithm which required large amounts of storage [S3, unofficial]. It requires only frame buffer storage, whereas the original boundary-tracking algorithm required a large amount of storage space [S3, unofficial].

### Mandelbrot Set
A fractal defined by an escape-time algorithm that renders a zoomable set with infinite detail at its boundary [S4, unofficial]. Increasing the iteration count from 128 to 512 reveals finer filaments but demands optimized early-exit logic to maintain performance [S4, unofficial].

### Julia Set Fractal Generation
A fractal offering complementary dynamics to the Mandelbrot set, where varying the constant parameter across animation frames creates morphing landscapes [S4, unofficial].

## Background
The rendering of mathematical surfaces has evolved from boundary-tracking algorithms, which required significant storage, to ray-tracing methods that leverage frame buffer storage [S3, unofficial]. Fractals, such as the Mandelbrot set popularized by Benoit Mandelbrot in 1980, remain a direct expression of mathematical art in procedural graphics [S4, unofficial]. Modern implementations often combine distance-estimated 3D fractals with ray marching to achieve high performance, such as 60 fps at 4K resolution [S4, unofficial]. Scale-Invariant Integral Surfaces (SCALIS) were developed to handle complex skeleton-based structures efficiently, addressing the computational costs of brute-force ray marching [S2].

## Sources
[S1] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
[S2] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
[S3] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S4] Procedural Graphics: Noise, Fractals and Mathematical Art, https://www.mattcurrent.org/procedural-graphics-guide/, fetched 2026-10-27 (unofficial)
