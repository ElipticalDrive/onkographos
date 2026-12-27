# Spacetime Gaussians (STG)
## Overview
Spacetime Gaussians (STG) is a 4D Gaussian Splatting method that models dynamic scenes using explicit temporal primitives, enabling real-time rendering of any time slice from discrete inputs [S1, unofficial]. It distinguishes itself from implicit deformation networks by using polynomial trajectories and explicit opacity envelopes rather than learned fields [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\{G_i\}$ reconstructed from video frames at discrete time steps $t_k$ [S1, unofficial].
*   **Output:** A continuous 4D representation allowing real-time rendering of color and geometry at any arbitrary time $t$ [S1, unofficial].

**Data Structures:**
Each Gaussian $G_i$ extends the static 3DGS layout with temporal parameters:
1.  **Spatial State:** Mean $\mu \in \mathbb{R}^3$, Covariance $\Sigma \in \mathbb{R}^{3 \times 3}$, base opacity $\alpha$ [G].
2.  **Appearance:** Per-band spherical harmonic coefficients $c_{l,m}$ [S1, unofficial].
3.  **Temporal Trajectory:** Polynomial coefficients for position $p(t)$ [S1, unofficial].
4.  **Temporal Opacity Envelope:** Parameters defining birth, death, and peak times to modulate visibility [S1, unofficial].

**Method Steps:**
1.  **Initialization:** Initialize Gaussians from static reconstruction or multi-view stereo at keyframes [G].
2.  **Trajectory Modeling:** Fit a polynomial trajectory $p_i(t)$ for each Gaussian [S1, unofficial].
3.  **Opacity Envelope:** Define a temporal opacity function $e_i(t)$ controlled by birth, peak, and death parameters [S1, unofficial].
4.  **SH Interpolation:** Interpolate SH coefficients over time to handle temporal color changes [S1, unofficial].
5.  **Rendering:** For a target time $t$, evaluate position, opacity, and SH, then project and splat [S1, unofficial].

**Formulas:**
*   Position: $p_i(t) = \mu_i + \sum_{k=1}^{d} a_{i,k} t^k$ [S1, unofficial].
*   Opacity: $\alpha_i(t) = \alpha_i \cdot e_i(t)$, where $e_i(t)$ is defined by birth, peak, and death parameters [S1, unofficial].

**Parameters:**
*   Polynomial degree: Typically 1 or 2 [G].
*   SH bands: Matches static 3DGS configuration [G].

**Edge Cases:**
*   **Extrapolation:** Quality degrades outside the training time range [G].
*   **Precision:** Polynomial fitting is sensitive to time normalization [G].
*   **Degenerate Input:** Single-frame visibility makes trajectory estimation ill-posed [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_stg(gaussians, time_t, camera):
    projected = []
    for g in gaussians:
        # 1. Evaluate polynomial trajectory
        pos = g.mu
        for k, coeff in enumerate(g.poly_coeffs, 1):
            pos += coeff * (time_t ** k)
        # 2. Evaluate opacity envelope
        birth, peak, death = g.envelope_params
        if time_t < birth or time_t > death:
            alpha_t = 0.0
        elif time_t <= peak:
            alpha_t = g.alpha * (time_t - birth) / max(peak - birth, 1e-6)
        else:
            alpha_t = g.alpha * (death - time_t) / max(death - peak, 1e-6)
        # 3. Interpolate SH coefficients
        sh_t = g.sh_base + g.sh_delta * time_t
        # 4. Project to 2D and prepare for splatting [G]
        proj = project_gaussian(pos, g.covariance, camera)
        proj.alpha = alpha_t
        proj.sh = sh_t
        projected.append(proj)
    # 5. Alpha blending [G]
    return composite(projected, camera)

def project_gaussian(pos, cov, camera):
    # Standard 3DGS view/projection and 2D covariance computation [G]
    return {'pos': pos, 'cov2d': cov, 'alpha': 1.0, 'sh': None}

def composite(projected, camera):
    # Standard alpha blending rasterization [G]
    img = zeros(camera.resolution)
    for p in sorted(projected, key=lambda x: x['pos'].z):
        img += splat_pixel(p, camera)
    return img
```
## Subtopics

### [Spacetime](7334-spacetime.md)
Spacetime adds a temporal dimension to the feature field of 3D Gaussians, enabling real-time interpolation of both color and geometry between keyframes. It solves the problem of rendering dynamic scenes from discrete temporal samples by conditioning the feature representation on time, distinguishing itself from explicit particle tracking or optical flow methods. Unlike STG, which uses explicit polynomial trajectories and opacity envelopes, Spacetime relies on learned feature fields conditioned on time.

## Operating characteristics
*   **Real-time Rendering:** Achieved by evaluating polynomial trajectories and opacity envelopes per frame [S1, unofficial].
*   **Strengths:** Explicit control over motion; no MLP inference required at render time [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** When real-time rendering of smooth, continuous dynamic scenes is required [S1, unofficial].
*   **When not to use:** Not given in the sources.
## Background
Spacetime Gaussians (STG) was introduced by Li et al. in CVPR'24 [S1, unofficial]. It is part of the broader family of 4D Gaussian Splatting methods, alongside 4D-Rotor GS and Real-time 4DGS [S1, unofficial].
## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
