# Multi-Stage Albedo Optimization
## Overview
Multi-stage albedo optimization is a staged training procedure for differentiable rendering that decouples albedo optimization from geometry and lighting parameters [S1, S2]. It optimizes albedo at a base resolution, prunes weak emitters, and refines the texture through two additional stages to reach a final resolution, freezing non-albedo parameters throughout [S1]. It differs from simultaneous optimization by isolating texture recovery, and variants may use diffusion models to extract initial albedo priors instead of optimizing from scratch [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Input images or video frames, camera poses, initial scene representation, and initial albedo estimates [S1, S2].
*   **Outputs:** Optimized albedo texture and refined scene representation [S1, S2].

**Data Structures:**
*   **Albedo Texture:** A 2D RGB texture map that scales dynamically from $1024 \times 1024$ to $4096 \times 4096$ [S1].
*   **Scene Representation:** Underlying primitives or voxels (e.g., 3D Gaussian Splatting or volume grid) [S1, S2].
*   **Emitter Contributions:** Scalar or vector values tracking radiance contribution per emissive element [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize the albedo texture at $1024 \times 1024$ resolution [S1].
2.  **Stage 1: Low-Resolution Albedo Optimization:** Optimize the albedo texture at $1024 \times 1024$ using pixel-wise mean squared error loss, freezing all non-albedo parameters [S1].
3.  **Stage 2: Emissive Pruning:** After Stage 1, identify emitters contributing a small fraction of the total scene radiance and round their contributions to zero [S1].
4.  **Stage 3 & 4: High-Resolution Refinement:** Refine the albedo texture in two subsequent stages, progressively upsampling to reach $4096 \times 4096$ resolution, while keeping non-albedo parameters frozen [S1].
5.  **Iteration:** Any subset of steps may be repeated by restarting optimization from the previous stage's results, though a single sequential run typically yields good convergence [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_stage_albedo_optimization(scene, images, poses, base_res=1024, final_res=4096, max_iterations=1000):
    # Initialize albedo texture at base resolution [S1]
    albedo = torch.zeros(3, base_res, base_res)

    # Stage 1: Low-resolution albedo optimization
    # Freeze non-albedo parameters [G]
    for _ in range(max_iterations):
        rendered = scene.render(images, poses, albedo)
        loss = torch.mean((rendered - images) ** 2)
        loss.backward()
        # Update albedo with simple gradient descent [G]
        albedo -= 0.01 * albedo.grad
        albedo.grad.zero_()

    # Stage 2: Emissive pruning
    total_radiance = sum(e.contribution for e in scene.emitters)
    threshold = 0.01 * total_radiance
    for e in scene.emitters:
        if e.contribution < threshold:
            e.contribution = 0.0

    # Stage 3 & 4: High-resolution refinement (two stages)
    current_res = base_res
    for stage in range(2):
        # Progressively upsample to final_res [G]
        current_res = final_res if stage == 1 else int(current_res * (final_res / base_res) ** 0.5)
        albedo = torch.nn.functional.interpolate(albedo, size=(current_res, current_res), mode='bilinear')
        # Freeze non-albedo parameters [G]
        for _ in range(max_iterations):
            rendered = scene.render(images, poses, albedo)
            loss = torch.mean((rendered - images) ** 2)
            loss.backward()
            albedo -= 0.01 * albedo.grad
            albedo.grad.zero_()

    return albedo, scene
```

**Parameters:**
*   **Base Resolution:** $1024 \times 1024$ [S1].
*   **Final Resolution:** $4096 \times 4096$ [S1].
*   **Loss Function:** Pixel-wise Mean Squared Error (MSE) [S1].
*   **Emitter Pruning Threshold:** Defined as a small fraction of total scene radiance; exact numerical value not specified in sources [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Upsampling requires interpolation; exact method not specified [G].
*   **Boundaries:** The method assumes the scene representation handles resolution changes without breaking geometry-lighting coupling [G].
*   **Degenerate Input:** Sparse or unevenly distributed input views cause uneven convergence and artifacts [S1]. Diffusion-based variants produce non-linear, blurry outputs; gamma inversion approximates linearity but may leave color shifts, and blurriness forces high-frequency details into the shading field instead of albedo [S2].

## Subtopics

### Intrinsic Decomposition with DiffusionRenderer
A pipeline variant using DiffusionRenderer to extract albedo from dense video frames for intrinsic decomposition (albedo, shading, residual) in 3D Gaussian Splatting [S2]. Chosen when a robust diffusion prior is available [G]. Pitfalls include non-linear outputs requiring gamma inversion (approximate, causing color shifts) and blurry predictions that shift high-frequency details to the shading field [S2].

## Operating characteristics
*   **Time Complexity:** Higher than single-stage optimization due to multiple stages and resolution upsampling [S1]. On H100 GPUs, each layer reconstruction requires additional render calls (two for diffuse, three with residual), increasing training time compared to vanilla 3DGS [S2].
*   **Memory Complexity:** Scales with albedo resolution ($4096 \times 4096$ RGB) [S1].
*   **Strengths:** Handles complex indoor scenes and decouples texture from shading [S1, S2].
*   **Limitations:** Sensitive to input density, uneven convergence with sparse views, and potential color shifts from diffusion variants [S1, S2].
*   **When to Use:** When high-fidelity texture reconstruction is critical and computational resources allow for staged optimization [G].
*   **When Not to Use:** When real-time training is required or input data is very sparse [G].

## Background
Introduced by Nimier-David et al. in 2021 for material and lighting reconstruction from unstructured handheld video captures [S1]. Addresses uneven observation density in inverse rendering [S1]. Later adapted to 3D Gaussian Splatting with diffusion-based albedo priors [S2].

## Sources
[S1] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
[S2] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
