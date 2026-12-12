# Exact Half-Space Clipping

Also called: Exact Clipping, Ours, XClipGS (eXact Clipping), XClipGS Exact Half-Space Clipping

## Overview
Exact Half-Space Clipping (implemented as the XClipGS operator) solves the problem of rendering volumetric data with arbitrary clipping planes that expose hidden interior anatomy, which conventional splatting cannot handle without binary keep/drop decisions or approximation errors [S1, unofficial]. It sets itself apart from prior methods like ClipGS and RaRa by computing the exact retained ray integral for half-space-restricted Gaussians under the local affine model, using a conditional Gaussian CDF rather than binary masks or chord-fraction scaling [S1, unofficial].

## How it works
**Inputs:** A 3D Gaussian primitive defined by mean $\boldsymbol{\mu} \in \mathbb{R}^3$, covariance $\boldsymbol{\Sigma} \in \mathbb{R}^{3 \times 3}$ (positive definite), and opacity $\alpha \in [0, 1]$; a camera defined by the local affine projection model; and a clipping plane defined by unit normal $\mathbf{n}$ and offset $\tau$, keeping the half-space $H_\tau = \{\mathbf{x} : \mathbf{n}^\top \mathbf{x} \le \tau\}$ [S1, unofficial].
**Outputs:** The clipped per-pixel contribution factor for rasterization, and gradients for training [S1, unofficial].

**Data Structures:**
*   Primitive: $(\boldsymbol{\mu}, \boldsymbol{\Sigma}, \alpha)$ [S1, unofficial].
*   Camera Local Affine Model: $\mathbf{u}(\mathbf{x}) \approx \hat{\boldsymbol{p}} + \mathbf{M}(\mathbf{x} - \boldsymbol{\mu})$, where $\mathbf{M} \in \mathbb{R}^{2 \times 3}$ is the projection Jacobian times world-to-camera rotation, and $\hat{\boldsymbol{p}}$ is the projected center [S1, unofficial].
*   Clip Coefficients (precomputed per primitive): $\mathbf{k} \in \mathbb{R}^2$ and $h \in \mathbb{R}$ [S1, unofficial].
*   Transient Buffer: 16 bytes per primitive per view [S1, unofficial].

**Steps:**

1.  **Preprocessing (Culling):**
    Compute the variance along the plane normal: $\sigma_n^2 = \mathbf{n}^\top \boldsymbol{\Sigma} \mathbf{n}$ [S1, unofficial].
    Compute the standardized signed distance to the plane: $a = \frac{\tau - \mathbf{n}^\top \boldsymbol{\mu}}{\sigma_n}$ [S1, unofficial].
    Compute the fraction of mass on the kept side: $\Phi(a)$, where $\Phi$ is the standard normal CDF [S1, unofficial].
    If $\Phi(a) \le 10^{-6}$, discard the primitive [S1, unofficial].

2.  **Compute Clip Coefficients (for straddling primitives):**
    Compute the screenspace covariance: $\mathbf{A} = \mathbf{M} \boldsymbol{\Sigma} \mathbf{M}^\top$ [S1, unofficial].
    Compute the cross-covariance vector: $\mathbf{b} = \mathbf{M} \boldsymbol{\Sigma} \mathbf{n}$ [S1, unofficial].
    Compute the conditional variance (Schur complement): $s^2 = \sigma_n^2 - \mathbf{b}^\top \mathbf{A}^{-1} \mathbf{b}$ [S1, unofficial].
    Apply variance floor for numerical stability: $s^2_{\text{impl}} = \max(s^2, 10^{-8})$ [S1, unofficial].
    Compute the coefficients $\mathbf{k}$ and $h$: $\mathbf{k} = \frac{\mathbf{A}^{-1} \mathbf{b}}{s_{\text{impl}}}$ and $h = \frac{\tau - \mathbf{n}^\top \boldsymbol{\mu}}{s_{\text{impl}}}$ [S1, unofficial].
    Store coefficients in the transient buffer [S1, unofficial].

3.  **Rasterization (Forward Pass):**
    For each pixel $\mathbf{p}$ covered by the primitive's footprint:
    Compute the offset vector: $\boldsymbol{\delta} = \hat{\boldsymbol{p}} - \mathbf{p}$ [S1, unofficial].
    Compute the unclipped EWA contribution: $C_{\text{full}} = \alpha \exp(-\boldsymbol{\delta}^\top \mathbf{A}^{-1} \boldsymbol{\delta})$ [S1, unofficial].
    Compute the clipping probability: $\ell = \mathbf{k}^\top \boldsymbol{\delta} + h$, then $P_{\text{clip}} = \Phi(\ell)$ [S1, unofficial].
    Compute the final clipped contribution: $C_{\text{clip}} = C_{\text{full}} \cdot P_{\text{clip}}$ [S1, unofficial].
    Composite $C_{\text{clip}}$ front-to-back with other primitives [S1, unofficial].

4.  **Backward Pass (Training):**
    Compute gradients for $\mathbf{k}$ and $h$ from the loss [S1, unofficial].
    Chain gradients through $\ell$ to $\boldsymbol{\delta}$ and then to $\hat{\boldsymbol{p}}$ and $\mathbf{A}$ [S1, unofficial].
    Chain gradients through $\mathbf{k}$ and $h$ to $\boldsymbol{\mu}, \boldsymbol{\Sigma}, \mathbf{n}, \tau$ [S1, unofficial].
    If $s^2_{\text{impl}}$ is active (i.e., $s^2 < 10^{-8}$), set the derivative through $s^2$ to zero [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def standard_normal_cdf(x):
    """Approximation of the standard normal CDF using the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def exact_half_space_clipping_forward(mu, Sigma, alpha, p_hat, M, n, tau, p_pixel):
    """
    Computes the clipped contribution of a single Gaussian primitive to a single pixel.
    """
    # 1. Precompute constants for the primitive
    sigma_n_sq = np.dot(n, np.dot(Sigma, n))
    a = (tau - np.dot(n, mu)) / math.sqrt(sigma_n_sq)
    
    if standard_normal_cdf(a) <= 1e-6:
        return 0.0
    
    A = np.dot(M, np.dot(Sigma, M.T))
    b = np.dot(M, np.dot(Sigma, n))
    A_inv = np.linalg.inv(A)
    
    s_sq = sigma_n_sq - np.dot(b, np.dot(A_inv, b))
    s_sq_impl = max(s_sq, 1e-8)
    s_impl = math.sqrt(s_sq_impl)
    
    k = np.dot(A_inv, b) / s_impl
    h = (tau - np.dot(n, mu)) / s_impl
    
    # 2. Pixel-specific computation
    delta = p_hat - p_pixel
    exponent = -np.dot(delta, np.dot(A_inv, delta))
    c_full = alpha * math.exp(exponent)
    
    l = np.dot(k, delta) + h
    p_clip = standard_normal_cdf(l)
    
    return c_full * p_clip

# The backward pass emits gradients for clip coefficients and projected center,
# chaining through conic and projection Jacobian to (mu, Sigma).
# When variance floor is active, derivative through s^2 is set to zero.
```

**Parameters:**
*   Retained-mass cutoff: $10^{-6}$ [S1, unofficial].
*   Variance floor: $10^{-8}$ [S1, unofficial].
*   Typical Performance: On an A100 at 800x800 with 300k Gaussians and active oblique clip, the forward-backward step is 3.50 ms (1.6x speedup relative to legacy per-pixel backward) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Case ($s^2 = 0$):** Occurs when the clip coordinate is an affine function of the pixel coordinate (plane contains viewing-ray direction). The conditional law collapses to a point mass. Handled by the variance floor $10^{-8}$ and setting the derivative through $s^2$ to zero [S1, unofficial].
*   **Precision:** The CDF is evaluated in fp32. Gradients are validated against float64 autograd to $\approx 10^{-6}$ relative error [S1, unofficial].
*   **Global Metrics Dilution:** Global image metrics dilute errors near the clipping plane. Use paired clipped/unclipped cut-face protocols (CDE, Leak) for evaluation [S1, unofficial].

## Subtopics

### [Camera-independent geometric cut error (CErr3D)](3838-camera-independent-geometric-cut-error-cerr3d.md)
CErr3D is a closed-form diagnostic metric that quantifies the error introduced by approximate half-space clipping operators in Gaussian Splatting by computing the misplaced opacity mass directly from primitive geometry and plane parameters, independent of camera projection or rendering pipeline. It sets itself apart from image-space metrics by evaluating the operator's geometric fidelity against the exact analytic solution, allowing for hardware-agnostic comparison of clipping strategies without the noise of reconstruction artifacts or renderer mismatches.

### [N-Dimensional Slice Membership and Geometry Resolution](4636-n-dimensional-slice-membership-and-geometry-resolution.md)
N-Dimensional Slice Membership and Geometry Resolution renders $N$-dimensional data by intersecting primitives with a 3D display hyperplane, allowing users to navigate non-displayed dimensions via sliders or toggles. It solves the problem of visualizing higher-dimensional spatial data by computing the geometric intersection and attribute attenuation of primitives relative to the slice, differing from standard 3D rendering by handling the hidden dimensions explicitly rather than ignoring them.

### [Adaptive Volumetric Clipping by CSG Culling](7226-adaptive-volumetric-clipping-by-csg-culling.md)
Adaptive Volumetric Clipping by CSG Culling is a hierarchical culling and projection technique for volume Gaussian Splatting that integrates a virtual Constructive Solid Geometry (CSG) probe into the tree traversal process. It solves the problem of rendering sharp volumetric intersections between a Shell (surface) and a Solid (volume) by dynamically adjusting splat resolution and projecting centers to the probe surface, thereby eliminating popping artifacts and silhouette errors that occur with binary keep/drop projections. It sets itself apart from Exact Half-Space Clipping by using hierarchical bounding sphere tests against an implicit probe rather than computing conditional Gaussian CDFs relative to affine-EWA footprints, and from Camera-independent geometric cut error (CErr3D) by actively modifying splat positions and sizes rather than just estimating error [G].

### Sharp Feature Rendering via Clip Lines
Sharp Feature Rendering via Clip Lines is a technique to render sharp features (edges, corners) in point-sampled surfaces by explicitly representing features as clip lines in local tangent planes, which discard parts of reconstruction kernels to prevent blurring [S2, unofficial]. It computes clip lines by intersecting the tangent planes of adjacent reconstruction kernels on either side of a feature [S2, unofficial]. A clip line is represented using two homogeneous points in the local tangent plane, projected to image space, and used to discard reconstruction kernel evaluations on one side of the line [S2, unofficial]. It ensures pairs of reconstruction kernels share the same clip line to prevent holes [S2, unofficial]. It uses a cutoff value $F_g$ (e.g., 0.5) for splat clipping to emphasize sharp edges [S2, unofficial].

## Operating characteristics
**Time Complexity:** $O(1)$ per primitive per pixel for the clipping factor evaluation (one CDF call). Preprocessing is $O(1)$ per primitive [S1, unofficial].
**Memory Complexity:** $O(1)$ transient memory per primitive per view (16 bytes) [S1, unofficial].
**Measured Performance:** On eight CT and MRI volumes, XClipGS attains 33.56 dB PSNR (vs 32.34 dB for ClipGS) and renders at over 650 FPS (vs 278 FPS for ClipGS) [S1, unofficial]. On voxel-axis cut-face views, it raises average band SSIM from 0.809 to 0.860 and leaks roughly 41× less than ClipGS [S1, unofficial].
**Strengths:** Exact closed-form operator; no learned clipping parameters or auxiliary networks; differentiable for training; handles arbitrary clipping planes without retraining; high performance [S1, unofficial].
**Limitations:** Relies on the local affine approximation of the projection; requires careful handling of degenerate cases ($s^2=0$); global image metrics are not suitable for evaluating clipping accuracy near the plane [S1, unofficial].
**When to use:** Interactive rendering of volumetric medical scans or other volumes where arbitrary clipping planes are needed to expose hidden interior anatomy, and high fidelity is required without the artifacts of binary culling or moment-matching approximations [S1, unofficial].

## Background
XClipGS was introduced by Gao et al. [S1, unofficial]. It addresses the limitations of prior methods like ClipGS (which uses trainable binary decisions and MLP deformation) and RaRa (which scales primitives by chord fraction but lacks backward pass for clip-aware training) [S1, unofficial]. The method builds on the EWA splatting formulation [Zwicker et al. 2001] and the local affine approximation [Kerbl et al. 2023]. It is used as the primary operator in the XClipGS method, which uses the N-DGS backbone [S1, unofficial].

## Sources
[S1] XClipGS: Exact Half-Space Clipping for Medical Volume Gaussian Splatting, https://doi.org/10.48550/arxiv.2608.07760, fetched 2026-10-26 (unofficial)
[S2] Perspective Accurate Splatting, http://infoscience.epfl.ch/record/149345, fetched 2026-10-26 (unofficial)
