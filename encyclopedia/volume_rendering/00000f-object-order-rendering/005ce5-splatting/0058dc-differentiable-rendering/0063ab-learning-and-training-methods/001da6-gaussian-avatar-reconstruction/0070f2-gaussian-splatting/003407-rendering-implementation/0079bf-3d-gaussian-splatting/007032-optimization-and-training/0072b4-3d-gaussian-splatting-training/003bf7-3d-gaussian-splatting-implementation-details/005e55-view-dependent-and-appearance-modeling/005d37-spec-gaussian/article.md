# Spec-Gaussian
## Overview
Spec-Gaussian is a method for modeling complex view-dependent shading, specifically specular highlights and anisotropic reflections, within the 3D Gaussian Splatting framework [S1][S2, unofficial]. It addresses the limitation of standard 3D Gaussian Splatting in handling complex shading by utilizing anisotropic spherical Gaussians to approximate scene appearance [S1][S2, unofficial]. Builds on [View-Dependent and Appearance Modeling](17617-view-dependent-and-appearance-modeling.md).
## How it works
**Inputs:** A set of 3D Gaussians with geometric attributes (position $\mu$, covariance $\Sigma$, opacity $\alpha$) and a view direction $v$ [G].
**Outputs:** View-dependent color $c(v)$ for each Gaussian [G].
**Data Structures:** Each Gaussian $j$ stores geometric attributes and appearance parameters for the anisotropic spherical Gaussian model [G]. Not given in the sources. [G]
**Method:**
1. **View Direction Calculation:** For each pixel, compute the view direction $v$ from the camera origin to the Gaussian center $\mu_j$ [G].
2. **Anisotropic Spherical Gaussian Evaluation:** Compute the view-dependent color using the Anisotropic Spherical Gaussian (ASG) function to approximate scene appearance and handle specular and anisotropic components [S1][S2, unofficial].
3. **Rendering Integration:** The computed color $c_j(v)$ is used in the standard alpha-compositing equation during rasterization [G].
4. **Optimization:** The appearance parameters are optimized via gradient descent to minimize the difference between rendered images and ground truth [G].
**Formulas:** Not given in the sources. [G]
**Parameters:** Not given in the sources. [G]
**Edge Cases:** Not given in the sources. [G]
## Subtopics

### [Deferred Reflection in 3D Gaussian Splatting](10039-deferred-reflection-in-3d-gaussian-splatting.md)
A two-pass rendering technique that computes specular reflections per-pixel in screen space rather than per-Gaussian. It separates Gaussian splatting from reflection shading to allow pixel-precise normal maps to guide gradient propagation, addressing stability issues with high-frequency radiance fields and normal estimation bottlenecks in forward shading. Choose when pixel-accurate reflections are needed without per-Gaussian shading overhead.

## Operating characteristics
**Time Complexity:** Not given in the sources. [G]
**Memory Complexity:** Not given in the sources. [G]
**Strengths:** Accurately models specular and anisotropic reflections using anisotropic spherical Gaussians [S1][S2, unofficial].
**Limitations:** Not given in the sources. [G]
## Background
Spec-Gaussian was introduced to handle complex shading like specular and anisotropic components in 3D Gaussian Splatting by utilizing anisotropic spherical Gaussians to approximate 3D scene appearance [S1][S2, unofficial].
## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
