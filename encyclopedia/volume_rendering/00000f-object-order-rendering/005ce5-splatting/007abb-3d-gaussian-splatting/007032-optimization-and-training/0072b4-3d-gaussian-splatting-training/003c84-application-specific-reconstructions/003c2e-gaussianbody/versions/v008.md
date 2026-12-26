# GaussianBody


## Overview
GaussianBody is a method for dynamic digital human modeling from monocular video that leverages physically-based priors to regularize 3D Gaussians in canonical space [S1][S2, unofficial]. It avoids visual artifacts in dynamic cloth reconstruction by enforcing physical constraints on deformation [S1][S2, unofficial]. It sets itself apart from siblings like [GauHuman](9198-gauhuman.md) by focusing on physical regularization of deformation rather than redesigning the prune/split/clone primitives for efficiency [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Monocular video sequence of a dynamic human; canonical space representation of the human body [S1][S2, unofficial].
- **Outputs:** A set of 3D Gaussians with optimized position, scale, rotation, opacity, and color, regularized by physical priors [S1][S2, unofficial].

**Data Structures:**
- **Gaussians:** Standard 3D Gaussian attributes (mean $\mu$, covariance $\Sigma$ or quaternion $q$ and scale $s$, opacity $\alpha$, spherical harmonics coefficients for color) [S1][S2, unofficial].
- **Canonical Space:** A reference pose representation where deformation is applied [S1][S2, unofficial].
- Exact layouts and bit packing: Not given in the sources.

**Steps:**
1. **Initialization:** Initialize 3D Gaussians in the canonical space [S1][S2, unofficial].
2. **Physical Regularization:** Apply physically-based priors to regularize the deformation of Gaussians in the canonical space [S1][S2, unofficial]. This ensures that the deformation of the cloth follows physical constraints, avoiding artifacts [S1][S2, unofficial].
3. **Rendering:** Render the Gaussians from novel viewpoints using differentiable rasterization [S1][S2, unofficial].
4. **Optimization:** Optimize Gaussian parameters guided by the physical priors to regularize deformation [S1][S2, unofficial].

**Formulas:**
- Not given in the sources. The specific mathematical formulation of the physically-based priors is not detailed [S1][S2, unofficial].

**Parameters:**
- Not given in the sources [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
- Monocular video ambiguity can lead to artifacts in dynamic cloth if not properly regularized [S1][S2, unofficial].

## Subtopics

### HAHA
HAHA attaches Gaussians to the surface of a mesh [S2, unofficial]. It combines rendered results from a textured human body mesh and Gaussians to reduce the number of Gaussians required [S2, unofficial].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources [S1][S2, unofficial].
- **Measured Performance:** Not given in the sources [S1][S2, unofficial].
- **Scaling:** Not given in the sources [S1][S2, unofficial].
- **Strengths and Limitations:** Effectively avoids artifacts in dynamic cloth from monocular video by leveraging physically-based priors [S1][S2, unofficial]. Limitations: Not given in the sources.
- **When to Use:** Suitable for dynamic digital human modeling from monocular video where cloth deformation artifacts are a concern [S1][S2, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
GaussianBody was introduced in the context of dynamic digital human modeling based on monocular video [S1][S2, unofficial]. It builds on the standard 3D Gaussian Splatting framework [S1][S2, unofficial]. The method was developed to address the specific challenges of reconstructing dynamic cloth from limited visual input [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
