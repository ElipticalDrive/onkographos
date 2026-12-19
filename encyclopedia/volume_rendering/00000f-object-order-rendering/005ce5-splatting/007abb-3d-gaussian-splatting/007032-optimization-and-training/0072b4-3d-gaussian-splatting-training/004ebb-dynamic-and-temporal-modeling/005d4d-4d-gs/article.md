# 4D-GS
## Overview
4D-GS extends 3D Gaussian Splatting to dynamic scenes by parameterizing Gaussian attributes as functions of time, enabling reconstruction and rendering of non-rigidly deforming objects from multi-view video [S1, unofficial]. It distinguishes itself from sibling methods by replacing standard positional encoding with multi-resolution hexplane voxels for spatiotemporal information and employing a two-stage optimization process that stabilizes the static scene before learning the deformation field [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images with known camera poses and timestamps [S1, unofficial].
*   **Outputs:** A set of 4D Gaussians with base static attributes and a time-dependent deformation field [S1, unofficial].
**Data Structures:**
1.  **Static Gaussians:** Each Gaussian stores base attributes: position $\mathbf{c}$, rotation quaternion $\mathbf{q}$, scale $\mathbf{s}$, opacity $\alpha$, and spherical harmonic coefficients $\mathbf{c}_{SH}$ [G].
2.  **Hexplane Voxels:** A multi-resolution structure encoding spatiotemporal information, replacing positional encoding [S1, unofficial].
3.  **Attribute MLPs:** Compact multi-layer perceptrons predicting delta values for specific attributes based on hexplane features and query time $t$ [S1, unofficial].
**Algorithm Steps:**
1.  **Initialization:** Initialize a static 3D Gaussian point cloud from SfM points [G].
2.  **Stage 1: Static Optimization:** Optimize static Gaussian attributes using standard 3DGS rendering until convergence [S1, unofficial].
3.  **Stage 2: Deformation Field Learning:**
    *   **Voxel Encoding:** Encode each Gaussian's spatial position $\mathbf{c}$ and query time $t$ into the multi-resolution hexplane voxels [S1, unofficial].
    *   **Temporal Smoothing:** Add linearly decaying Gaussian noise to the encoded time vector to improve temporal smoothing without additional computational overhead [S1, unofficial].
    *   **Delta Prediction:** Pass encoded features through attribute-specific compact MLPs to predict deltas $\Delta \mathbf{c}, \Delta \mathbf{q}, \Delta \mathbf{s}$ [S1, unofficial].
    *   **Attribute Update:** Compute dynamic attributes as $\mathbf{a}(t) = \mathbf{a} + \Delta \mathbf{a}(t)$, normalizing rotation quaternions after delta application [G].
    *   **Rendering:** Rasterize Gaussians using time-dependent attributes for the camera timestamp [S1, unofficial].
    *   **Optimization:** Update MLP weights and hexplane features to minimize rendering error [S1, unofficial].
**Formulas:**
*   Attribute update: $\mathbf{a}_i(t) = \mathbf{a}_i + \Delta \mathbf{a}_i(t)$, where $\Delta \mathbf{a}_i(t)$ is predicted by the attribute-specific MLP [S1, unofficial].
*   Rotation normalization: $\mathbf{q}_i(t) \leftarrow \mathbf{q}_i(t) / \|\mathbf{q}_i(t)\|$ [G].
**Parameters:**
*   Hexplane resolution: Not given in the sources.
*   MLP architecture: Compact MLPs; specific layer sizes not given in the sources.
*   Noise schedule: Linearly decaying Gaussian noise on the time vector; decay rate not given in the sources.
**Edge Cases and Pitfalls:**
*   Temporal artifacts: Time interpolation can amplify artifacts without noise injection [S1, unofficial].
*   Optimization stability: Jointly optimizing static and dynamic attributes from scratch is unstable; the two-stage approach mitigates this [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_4d_gaussians(gaussians, hexplanes, mlp_pos, mlp_rot, mlp_scale, time, camera):
    # 1. Encode spatiotemporal information using multi-resolution hexplane voxels
    spatiotemporal_features = hexplanes.encode(gaussians.position, time)
    # 2. Add linearly decaying Gaussian noise to the encoded time vector
    time_component = spatiotemporal_features.time
    noise_scale = max(0.0, 1.0 - time / max_time)
    spatiotemporal_features.time += torch.randn_like(time_component) * noise_scale
    # 3. Predict attribute deltas using compact MLPs
    delta_pos = mlp_pos(spatiotemporal_features)
    delta_rot = mlp_rot(spatiotemporal_features)
    delta_scale = mlp_scale(spatiotemporal_features)
    # 4. Compute dynamic attributes
    pos_t = gaussians.position + delta_pos
    rot_t = normalize(gaussians.rotation + delta_rot)
    scale_t = gaussians.scale + delta_scale
    # 5. Rasterize and return image
    return rasterize(pos_t, rot_t, scale_t, gaussians.opacity, gaussians.sh, camera)
```
## Subtopics
Not given in the sources.
## Operating characteristics
*   **Complexity:** Rendering complexity matches 3DGS, but training adds hexplane lookups and MLP inference per Gaussian per frame [G].
*   **Performance:** Not given in the sources.
*   **Strengths:** Stable two-stage optimization; efficient hexplane encoding; temporal smoothing via noise injection [S1, unofficial].
*   **Limitations:** Requires initial static optimization phase [S1, unofficial].
## Background
4D-GS extends 3D Gaussian Splatting to dynamic scenes by replacing positional encoding with multi-resolution hexplane voxels and utilizing compact MLPs for attribute deformation [S1, unofficial].
## Sources
[S1] Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
