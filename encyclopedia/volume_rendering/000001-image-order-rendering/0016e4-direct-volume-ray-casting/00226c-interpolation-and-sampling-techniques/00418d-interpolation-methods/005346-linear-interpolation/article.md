# Linear Interpolation
## Overview
Linear interpolation connects discrete noise values and scalar fields by computing a weighted average of the nearest grid points, providing $C^0$ continuity (continuous values but discontinuous derivatives) [S1, unofficial]. It is computationally cheap but yields inferior visual appearance compared to polynomial or trigonometric interpolation methods [S1, unofficial].

## Shared principles
All methods in this family approximate a continuous scalar field $V(\mathbf{p})$ from discrete samples $V_i$ at grid positions $\mathbf{p}_i$ [G]. The core mechanism involves:
1. **Query Positioning**: Determining the 3D coordinate $\mathbf{p}$ along the ray $r(t) = \mathbf{o} + t\mathbf{d}$ where a value is needed [G].
2. **Kernel/Weight Application**: Computing weights $w_i(\mathbf{p})$ based on the distance between $\mathbf{p}$ and sample centers $\mathbf{p}_i$ to calculate $V(\mathbf{p}) = \sum_i w_i(\mathbf{p}) V_i$ [G].
3. **Coordinate Transformation**: Mapping world-space or camera-space coordinates to the volume's local coordinate system before interpolation [G].

## Subtopics

### [Joseph's Method](10586-joseph-s-method.md)
A forward projection algorithm for computing line integrals through a voxel grid using a skewed bilinear kernel. Choose it for CT reconstruction or when projecting rays through a grid with axis-aligned dominance.

### [Volumetric Ray Casting with Trilinear Interpolation](13406-volumetric-ray-casting-with-trilinear-interpolation.md)
Direct volume rendering using trilinear interpolation within voxel cells. Choose it for general-purpose volume visualization where performance is prioritized over high-frequency fidelity.

### Linear Interpolation Kernel
A method used in tomographic backprojection to define the contribution of a projection line to a pixel not directly traversed by the ray, by interpolating between adjacent projection lines [S2, unofficial]. It is effective in standard sampling when the radial sampling step $d_\rho > \Delta_p$ (pixel size) and optimal when $d_\rho < \Delta_p$ (oversampling) [S2, unofficial].
**Formula:**
The contribution of projection $\theta$ to pixel $(i,j)$ is:
$$ Contrib_{\theta \to (i,j)} = \frac{\rho(i,j) - \rho_r}{d_\rho} R_\theta(\rho_r) + \frac{\rho_{r+1} - \rho(i,j)}{d_\rho} R_\theta(\rho_{r+1}) $$
where $\rho(i,j) = (i - \frac{H}{2})\cos\theta - (j - \frac{W}{2})\sin\theta$ is the radial coordinate of the pixel center, $\rho_r \le \rho(i,j) \le \rho_{r+1}$ are the indices of the two closest projection lines, and $d_\rho$ is the radial sampling step [S2, unofficial].
**Parameters:**
- $d_\rho$: Radial sampling step [S2, unofficial].
- $\rho(i,j)$: Radial coordinate of pixel $(i,j)$ [S2, unofficial].
**Pitfalls:**
- In oversampling ($d_\rho < \Delta_p$), using all available data is inefficient; only the two closest projection lines should be used [S2, unofficial].
- If a pixel is not traversed by any line (possible when $d_\rho > \Delta_p$), standard backprojection kernels return 0; linear interpolation fills these gaps [S2, unofficial].

## Background
Linear interpolation is a fundamental technique for connecting discrete noise values and scalar fields [S1, unofficial]. In volumetric rendering and noise generation, it is noted for being computationally cheap but resulting in $C^0$ continuity, meaning derivatives are discontinuous [S1, unofficial].

## Sources
[S1] PDF Real-Time Volumetric Rendering of Fire in a Production System ..., https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)
[S2] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
