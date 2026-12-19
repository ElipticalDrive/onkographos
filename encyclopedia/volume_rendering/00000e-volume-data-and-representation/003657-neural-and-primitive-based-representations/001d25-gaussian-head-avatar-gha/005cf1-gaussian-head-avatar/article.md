# Gaussian Head Avatar

Also called: GHA

## Overview
Gaussian Head Avatar (GHA) is a neural rendering method for high-fidelity head avatars that represents the face using a parametric 3D Gaussian field embedded within a parametric face model [S1, unofficial]. It solves the problem of synthesizing high-resolution, dynamic head views by learning spatial offsets to capture fine facial details, achieving rendering speeds up to 300 FPS [S1, unofficial]. It builds on the base Gaussian Head Avatar method [1478-gaussian-head-avatar-gha.md], which uses two MLPs and a deformation module to predict 3D Gaussian positions based on facial expression and head pose alongside a color MLP, and distinguishes itself by integrating a super-resolution network to enhance fidelity rather than relying solely on direct attribute optimization [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Parametric face model parameters (expression, pose), input images (typically multi-view or video) [S1, unofficial].
*   **Outputs:** Rendered high-fidelity head avatar images [G].

**Data Structures:**
*   **3D Gaussian Field:** A set of Gaussians embedded in the parametric face space [S1, unofficial]. Each Gaussian is defined by position, covariance, opacity, and color [G].
*   **Spatial Offsets:** Learnable parameters that adjust the canonical positions of the Gaussians to capture non-rigid facial details [S1, unofficial].
*   **Super-Resolution Network:** A neural network component that upscales the rendered output to achieve high resolution [S1, unofficial].

**Method Steps:**
1.  **Initialization:** Initialize a uniform 3D Gaussian field within the parametric face model [S1, unofficial].
2.  **Offset Learning:** Learn additional spatial offsets for the Gaussians to capture detailed facial geometry and expression changes [S1, unofficial].
3.  **Rendering:** Render the scene using 3D Gaussian Splatting techniques based on the current pose and expression parameters [G].
4.  **Super-Resolution:** Pass the rendered low-resolution output through a super-resolution network to produce the final high-fidelity image [S1, unofficial].

**Formulas:**
*   Not given in the sources [G].

**Parameters:**
*   **Rendering Speed:** Up to 300 FPS [S1, unofficial].
*   **Resolution:** High-resolution (specific resolution not given in sources, but enhanced via super-resolution) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Not given in the sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_gaussian_head_avatar(face_params, gaussian_field, sr_network, camera):
    # Parent method uses two MLPs and a deformation module [1478-gaussian-head-avatar-gha.md]
    deformed = []
    for g in gaussian_field:
        Δμ = face_params.offset_mlp(g.pos, face_params.expr, face_params.pose)
        q = face_params.rot_mlp(g.pos, face_params.expr, face_params.pose)
        deformed.append(Gaussian(pos=g.pos + Δμ, rot=q, scale=g.scale, opacity=g.opacity, color=g.color))
    
    # [G] Standard 3DGS rasterization: project to screen, sort by depth, alpha-blend over tiles
    image = zeros(camera.resolution)
    for g in sorted(deformed, key=lambda x: x.depth):
        screen_pos = project_to_screen(g.pos, camera)
        cov2d = compute_cov2d(g.cov, camera)
        alpha = g.opacity * exp(-0.5 * (screen_pos - g.pos_2d).T @ inv(cov2d) @ (screen_pos - g.pos_2d))
        image = alpha_blend(image, screen_pos, cov2d, alpha, g.color)
        
    # Super-resolution pass [S1, unofficial]
    return sr_network(image)
```

## Subtopics

### [HeadGaS change all](19012-headgas-change-all.md)
HeadGaS change all (also called "Ours change all") is an ablation variant of the HeadGaS method. It modifies the parameter prediction strategy by using the learned feature basis $F$ to predict color, opacity, position shifts $\Delta \boldsymbol{\mu}$, and rotation quaternions $\boldsymbol{q}$ directly from a blended feature $\boldsymbol{f}_i$, rather than relying on a fixed basis with only positional and rotational shifts. It serves as a baseline to verify the efficacy of the full blending mechanism compared to simpler conditioning or no blending.

### SA-ResGS
SA-ResGS (Self-augmented Residual 3D Gaussian Splatting) is a variant focused on next-best-view selection and computational efficiency [S2]. It replaces exhaustive Fisher information computation with a more efficient approach to reduce the bottleneck in large-scale datasets [S2]. A key aspect of SA-ResGS is the use of a "Full Loss" ($L_{full} + L_{sub}$) which prevents under-updated Gaussians from collapsing and preserves global structure and fine details, contrasting with a "w/o Full Loss" variant that uses only the guided subset term ($L_{sub}$) and tends to oversmooth low-confidence regions [S2]. Without $L_{full}$ reinforcement, the subset-only variant cannot preserve or reactivate Gaussians that require continued refinement [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   **Speed:** Achieves rendering speeds up to 300 FPS [S1, unofficial].
*   **Computational Cost:** The sources note that active view selection (as in SA-ResGS) can create a bottleneck due to per-Gaussian Fisher information computation via backpropagation, which SA-ResGS aims to mitigate [S2]. Specific time/memory complexity formulas for GHA itself are not given in the sources [G].

**Measured Performance:**
*   Rendering speed of 300 FPS is reported [S1, unofficial].
*   Performance on specific hardware/resolution for GHA is not given in the sources [G]. SA-ResGS runtime analysis was conducted on a mid-range GPU (38 TFLOPS fp32) using the Bonsai scene [S2].

**Scaling:**
*   Not given in the sources [G].

**Strengths and Limitations:**
*   **Strengths:** High rendering speed (300 FPS), high-fidelity results via super-resolution, effective capture of facial details through spatial offsets [S1, unofficial].
*   **Limitations:** Not given in the sources [G].

**When to use it and when not:**
*   Use when high-speed, high-fidelity head avatar rendering is required [S1, unofficial]. Not given in the sources for when *not* to use it [G].

## Background
Gaussian Head Avatar (GHA) was introduced as part of the recent advances in 3D Gaussian Splatting applications for human head avatars [S1, unofficial]. It builds upon parametric face models by embedding a uniform 3D Gaussian field and learning spatial offsets to capture facial details [S1, unofficial]. The method is cited in the context of pushing rendering speed to 300 FPS and achieving high-fidelity learning through super-resolution [S1, unofficial].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
