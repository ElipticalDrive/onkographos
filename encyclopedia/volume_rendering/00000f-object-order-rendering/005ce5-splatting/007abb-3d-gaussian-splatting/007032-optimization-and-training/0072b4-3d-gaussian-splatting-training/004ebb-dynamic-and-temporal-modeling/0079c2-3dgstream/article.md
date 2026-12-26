# 3DGStream
## Overview
3DGStream is a method for the on-the-fly construction of photo-realistic, real-time renderable Free-Viewpoint Videos (FVVs) from video streams, eliminating the need for lengthy offline training on entire video sequences [S1]. It solves the problem of dynamic scene reconstruction by modeling state transitions between frames using a Neural Transformation Cache (NTC) and an adaptive addition strategy for emerging content [S2, S3]. Unlike static reconstruction methods that train from scratch per-frame, or dynamic methods requiring offline training on complete sequences, 3DGStream uses previous frame initialization for faster training and streams on-the-fly [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of multi-view video streams (images) for dynamic scenes.
*   **Output:** A rendered Free-Viewpoint Video (FVV) at real-time speeds, with a compact model representation.

**Data Structures:**
The scene is represented as a set of 3D Gaussians ($G$). The state at timestep $t$ is defined as:
$$ G_t = T_t(G_{t-1}) \cup A_t $$
where $G_t$ is the current Gaussian state, $T_t$ is the transformation predicted by the Neural Transformation Cache, and $A_t$ is the set of new Gaussians for appearing content [S3].

1.  **Neural Transformation Cache (NTC):** A shallow, fully fused Multi-Layer Perceptron (MLP) utilizing multi-resolution hash encoding [S1][S5, unofficial]. It predicts the translation and rotation transformations for existing Gaussians [S1][S5, unofficial].
2.  **Adaptive 3D Gaussian Addition:** A strategy to spawn frame-specific additional 3D Gaussians ($A_t$) at potential locations of emerging objects [S1][S4, unofficial]. These are optimized along with periodic splitting and pruning [S1].

**Algorithm Steps:**
1.  **Initialization (Timestep 0):** Train a set of 3D Gaussians ($G_0$) to represent the scene at the first timestamp using multi-view frames [S1][S5, unofficial].
2.  **Per-Timestep Processing (for $i = 1, 2, \dots$):**
    a.  **Initialization:** Use the 3D Gaussians from timestep $i-1$ ($G_{i-1}$) as the initialization for the current frame [S1].
    b.  **Stage 1 (NTC Training):** Train the NTC to model the translations and rotations of the initialized 3D Gaussians [S1]. The NTC outputs the transformation parameters $T_i$ [S3].
    c.  **Transformation:** Apply $T_i$ to $G_{i-1}$ to obtain transformed Gaussians [S1].
    d.  **Stage 2 (Addition):** Spawn additional 3D Gaussians ($A_i$) at potential locations of emerging objects [S1]. Optimize these new Gaussians along with the transformed ones, including periodic splitting and pruning [S1].
    e.  **Rendering:** Render the current timestep $i$ using both the transformed 3D Gaussians and the additional 3D Gaussians ($A_i$) [S1].
    f.  **State Update for Next Frame:** Carry over only the transformed 3D Gaussians (those modified by the NTC) to serve as initialization for the subsequent timestep $i+1$ [S1]. Discard the additional 3D Gaussians ($A_i$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization: Optimize 3D Gaussians G_prev at timestep 0 using multi-view frames
G_prev = optimize_3d_gaussians(initial_multi_view_frames)

for t in range(1, num_timesteps):
    # Stage 1: Train Neural Transformation Cache (NTC)
    # NTC is a shallow MLP with multi-resolution hash encoding predicting translation and rotation
    ntc = train_mlp_hash_network(G_prev, current_frames[t])

    # Apply predicted transformation to existing Gaussians
    G_transformed = apply_transformation(ntc, G_prev)

    # Stage 2: Spawn additional Gaussians for emerging objects
    A_t = spawn_gaussians_for_new_content(current_frames[t], G_transformed)

    # Optimize transformed and new Gaussians with periodic splitting and pruning
    G_transformed, A_t = optimize_split_prune(G_transformed, A_t, current_frames[t])

    # Render current frame using both transformed and additional Gaussians
    render_image = rasterize_3d_gaussians(G_transformed + A_t, camera_params[t])

    # Carry over only transformed Gaussians to next timestep
    G_prev = G_transformed
```

**Parameters:**
*   Per-frame training time: approximately 12 seconds [S1].
*   Rendering speed: 200 FPS [S1].

**Edge Cases and Pitfalls:**
*   **Emerging Objects:** The adaptive addition strategy is critical for handling objects that appear in the scene, which standard deformation methods might miss [S1][S4, unofficial].
*   **Storage:** The method aims for limited model storage requirements by using the compact NTC and discarding frame-specific additions [S1].

## Subtopics

### Dynamic 3D-GS
A per-frame training method that initializes 3D Gaussians at the first timestamp and conducts static reconstruction of them. The 3D Gaussians have fixed parameters except for their position and rotation, which enables tracking of points across frames. The optimization is conducted by regularization without leveraging a neural network [S5, unofficial]. Unlike 3DGStream, Dynamic 3D-GS does not use a Neural Transformation Cache [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Per-frame training time is approximately 12 seconds [S1]. This is significantly faster than offline training methods [S1].
*   **Memory Complexity:** Limited model storage requirements due to the compact NTC and the discarding of frame-specific additional Gaussians [S1].
*   **Performance:** Achieves real-time rendering at 200 FPS [S1]. On the N3DV flame_steak dataset, it achieves 0.079 transitions/s with PSNR 27.34/28.18 dB (stage 1/2) [S3].
*   **Strengths:** Fast on-the-fly per-frame reconstruction, real-time rendering, competitive image quality, and limited storage [S1]. Outperforms StreamRF [29] in relevant aspects [S1].
*   **Limitations:** Requires multi-view cameras for 3D information [S5, unofficial]. Performance on emerging objects depends on the adaptive addition strategy's effectiveness [S1].

## Background
3DGStream was introduced to address the constraints of current neural rendering techniques, which generally require complete video sequences for offline training and are not capable of real-time rendering [S1]. It was proposed as a solution for efficient FVV streaming of real-world dynamic scenes [S1]. The method builds on the success of 3D Gaussian Splatting (3DGS) for static scenes and extends it to dynamic scenarios by introducing the Neural Transformation Cache and adaptive addition strategies [S1][S5, unofficial].

## Sources
[S1] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S5] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
