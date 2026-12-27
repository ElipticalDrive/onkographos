# Ray Marching with Adaptive Step Size
## Overview
Ray marching with adaptive step size varies the integration step length along the ray during volume rendering and isosurface extraction, rather than using a uniform grid [G]. It sets itself apart from [Cell-Based First-Hit Ray Casting](1039-cell-based-first-hit-ray-casting.md) and [Hybrid Strategy for Interactive High Resolution Isosurface Ray Tracing](3697-hybrid-strategy-for-interactive-high-resolution-isosurface-r.md) by dynamically adjusting $dt$ based on local features or distance, rather than fixed voxel traversal or hybrid acceleration structures [G].

## Shared principles
The family shares the core mechanism of [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md): constructing a ray per pixel and finding the first point where $f(\mathbf{p}) \ge \tau$ or a sign change occurs [G]. Upon detection, the intersection is refined (e.g., linear interpolation) and shaded using $\nabla f$ [G]. The key distinction is the traversal strategy: instead of marching voxel-by-voxel, rays are accelerated by hierarchical culling using min-max bounds in octrees or tiled grids to skip sub-volumes where $\tau \notin [\min, \max]$ [G], coherence exploitation by grouping rays into packets to traverse the acceleration structure together [G], and list-based restriction by pre-computing a short, front-to-back list of candidate blocks or pixels for each ray [G].

In the context of adaptive step size, the shared principle is the dynamic adjustment of the step parameter $dt$ (or $\Delta s$) during the integration loop [G]. The step size is typically a function of the local field gradient, the distance from the camera, or the remaining ray length [G]. The general integration loop follows:
1. Evaluate the field $f(\mathbf{p})$ and/or its gradient $\nabla f(\mathbf{p})$ at the current position $\mathbf{p}$ [G].
2. Compute the next step size $dt$ based on a heuristic (e.g., $dt \propto 1/\|\nabla f\|$ or $dt \propto t$) [G].
3. Advance the ray: $\mathbf{p}_{new} = \mathbf{p} + dt \cdot \mathbf{d}$ [G].
4. Accumulate color/opacity or check for surface intersection [G].
5. Terminate if the accumulated alpha exceeds a threshold or the ray exits the volume [G].

## Subtopics

### [Differential Sampling and Peak Finding](1533-differential-sampling-and-peak-finding.md)
A technique that combines adaptive step-size traversal with explicit root-finding to render sharp, Dirac-like features in transfer functions. Unlike standard postclassification (which misses narrow peaks) or preintegration (which skews opacity integrals and causes Moiré patterns due to piecewise summation assumptions), this method assumes the integral can be approximated by discrete impulses, solving directly for roots of the transfer function to render semi-transparent isosurfaces at local maxima. It builds on [Ray Marching with Adaptive Step Size](19509-ray-marching-with-adaptive-step-size.md) by using differential sampling to respect the Nyquist frequency of the image plane and peak finding to locate intersections precisely.

### [Front-to-Back Surface Extraction](12182-front-to-back-surface-extraction.md)
A ray marching technique that identifies and renders the first point along a ray where the volume density falls within user-defined thresholds, using gradient-based surface normal calculation for lighting. It differs from its siblings by explicitly enforcing a "first-hit" surface constraint via density thresholds and gradient magnitude checks, rather than accumulating transmittance (like standard volume rendering) or searching for local density peaks (like Differential Sampling and Peak Finding).

### [Isosurface Ray Marching with Blinn-Phong Shading](18068-isosurface-ray-marching-with-blinn-phong-shading.md)
This method renders a scalar volume as a solid isosurface by casting rays from the camera through each pixel, intersecting them with an axis-aligned bounding box (AABB) of the volume, marching along the ray to find the first voxel exceeding a threshold, and shading the hit point using a Blinn-Phong model.

### [Multiple Scattering via Spatial Spreading and Ray Marching](23629-multiple-scattering-via-spatial-spreading-and-ray-marching.md)
This method renders multiple scattering effects in volumetric media by approximating the spatial spreading of light via a point spread function (PSF) derived from path integral analysis, rather than simulating individual scattering events. It sets itself apart from Monte Carlo ray marching by trading quantitative accuracy for significant speedups, capturing qualitative features like spatial blurring and shadowing efficiently. Unlike its siblings, which focus on single-scattering dominance or surface extraction, this method specifically addresses the cumulative blur of multiply scattered light using adaptive step sizes that increase with distance from the camera.

### Volumetric Rendering with External Lighting
- **Definition**: Extends ray integration to include the contribution of external light, combining the object’s own color with the color of external light [S1, unofficial].
- **Formula**: The color is computed as $C(t) = \int_{t_{\text{near}}}^{t_{\text{far}}} T(t) \cdot \sigma(t) \cdot \left[c(t) + L_{\text{ext}}(t)\right] \, dt$, where $L_{\text{ext}}$ is the external light contribution [S1, unofficial]. To reduce cost, $L_{\text{ext}}$ is approximated using a single direction $\omega_d$ instead of integrating over the hemisphere: $L_{\text{ext}}(t) \approx \Delta s \cdot \sum_{k=0}^{M-1} T(s_k) \cdot \sigma(s_k) \cdot I(\omega_d) \cdot p(\omega_d, s_k)$, where $M$ is the number of samples, $\Delta s$ is the sample interval, $s_k$ is the sampling point, $T(s_k)$ is the transmittance, $\sigma(s_k)$ is the sum of absorption and scattering, $I(\omega_d)$ is the intensity of the light coming from direction $\omega_d$, and $p(\omega_d, s_k)$ is the phase function [S1, unofficial].

### Early exit Sphere Marching
- **Definition**: A narrow band strategy that combines basic Sphere Marching with the early exit condition based on Affine Arithmetics [S2]. It is only tested with tricubic polynomials [S2].
- **Step**: Use the intersection polynomial coefficients, already calculated for the early exit test, to evaluate the field faster during Sphere Marching [S2].
- **Pitfall**: Evaluating the intersection polynomial coefficients requires a costly initial operation, but reduces the cost per step [S2].
- **Comparison**: ESM is 63% faster than basic SM on average for tricubic interpolation. The speedup comes from the early skip test and the reduced cost per iteration due to reusing intersection polynomial coefficients [S2].

### Unstructured Grid Ray Casting with Adaptive Step Size
- **Step**: Initialize ray origin and direction. Determine the entry and exit points of the ray into the unstructured volume domain [S3, unofficial]. Loop along the ray: Calculate the current position [S3, unofficial]. Identify the cell containing the current position [S3, unofficial]. Determine the step size based on cell size and desired accuracy [S3, unofficial]. Update the accumulated color and opacity using the volume rendering integral equation: $C = \bar{C} + c \tau \bar{A}$, where $\bar{A}$ is the accumulated opacity, $c$ is the emitted color, $\tau$ is the transmittance, and $\bar{C}$ is the accumulated color [S3, unofficial]. Advance the ray position by the calculated step size [S3, unofficial]. Check if the ray has exited the volume or if the accumulated opacity is 1.0 (fully opaque) [S3, unofficial]. If so, terminate the ray [S3, unofficial].

## Background
Ray marching with adaptive step sizes originated as a method to optimize the computational cost of volume rendering and isosurface extraction, where uniform sampling leads to excessive evaluations in homogeneous regions or insufficient resolution near complex features [G].

## Sources
[S1] GLSL Volumetric Rendering (The Rigorous, Harder Version) · Okdalto, https://okdalto.github.io/en/glsl-volumetric-rendering-rigorous/, fetched 2026-10-30 (unofficial)
[S2] Rendering piecewise approximations of SDFs through analytic intersections, https://doi.org/10.1016/j.cag.2024.103981, fetched 2026-10-27
[S3] The LLNL High Accuracy Volume Renderer for Unstructured Data: Capabilities, Current Limits, and Potential for ASCI/VIEWS Deployment, https://digital.library.unt.edu/ark:/67531/metadc1418933/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
