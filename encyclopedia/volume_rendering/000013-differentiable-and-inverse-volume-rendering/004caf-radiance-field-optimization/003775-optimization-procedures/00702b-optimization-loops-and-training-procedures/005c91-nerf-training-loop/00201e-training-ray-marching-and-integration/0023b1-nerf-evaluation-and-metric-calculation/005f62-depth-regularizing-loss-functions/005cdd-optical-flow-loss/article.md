# Optical Flow Loss

Also called: Flow-guided shape reconstruction, Forward Optical Flow Loss, Optical Flow Weak Supervision

## Overview
Optical Flow Loss supervises the temporal consistency of dynamic radiance fields by comparing estimated inter-frame flow against ground truth or pseudo-ground truth flow [S1, S3]. Unlike static depth regularization, it enforces geometric coherence across time by projecting 3D surface points between timesteps using relative camera poses [S1, S3]. It differs from siblings like Depth-Supervised EndoNeRF Loss, which compares depth directly, by using flow-induced displacement errors to jointly optimize scene geometry and camera poses [S1, S2].

## How it works
The method computes a loss by rendering depth from the NeRF, deprojecting rays to 3D, transforming these points between timesteps using camera poses, and comparing the resulting 2D displacement (flow) with a target flow field [S1, S3].

**Inputs and Outputs:**
*   **Inputs:**
    *   $\mathcal{R}$: Set of training rays [S1, S3].
    *   $\hat{z}(\mathbf{r})$ or $\hat{D}(\mathbf{r})$: Rendered depth for ray $\mathbf{r}$ at current timestep $k$ [S1, S2, S3].
    *   $\mathbf{r} = (\mathbf{o}, \mathbf{d})$: Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S2].
    *   $[R|T]_{k \rightarrow k \pm 1}$: Relative camera transformation (rotation $R$, translation $T$) from timestep $k$ to adjacent timestep $k \pm 1$ [S1, S3].
    *   $\mathbf{K}$: Camera intrinsic matrix [S1, S3].
    *   $\mathcal{F}_{k \rightarrow k \pm 1}$: Ground truth or pseudo-ground truth optical flow field between frames $k$ and $k \pm 1$ [S1, S3].
    *   $\mathbf{p}(\mathbf{r})$: Initial 2D pixel coordinates of ray $\mathbf{r}$ in frame $k$ [S1, S3].
*   **Outputs:**
    *   $\mathcal{L}_f$: Scalar optical flow loss value [S1, S3].

**Data Structures:**
*   **Ray:** Defined by origin $\mathbf{o} \in \mathbb{R}^3$ and direction $\mathbf{d} \in \mathbb{R}^3$ [S2].
*   **Camera Pose:** $4 \times 4$ homogeneous transformation matrix $[R|T]$ or separate $R \in \mathbb{R}^{3 \times 3}, T \in \mathbb{R}^3$ [S1, S3].
*   **Intrinsics:** $3 \times 3$ matrix $\mathbf{K}$ [S1, S3].
*   **Flow Field:** 2D vector field $\mathcal{F} \in \mathbb{R}^{H \times W \times 2}$ [S1, S3].

**Numbered Steps:**

1.  **Deprojection to 3D:** For each ray $\mathbf{r} = (\mathbf{o}, \mathbf{d})$ at timestep $k$, compute the 3D surface point $\mathbf{X}_k$ using the rendered depth $\hat{z}$ (or $\hat{D}$) [S1, S2, S3]:
    $$
    \mathbf{X}_k = \mathbf{o} + \hat{z} \cdot \mathbf{d}
    $$
    Alternatively, using pixel coordinates $(u, v)$ and depth $\hat{D}$:
    $$
    \mathbf{X}_k = \Pi^{-1}(u, v, \hat{D})
    $$
    where $\Pi^{-1}$ is the back-projection function [S3].

2.  **Temporal Transformation:** Transform the 3D point $\mathbf{X}_k$ to the coordinate system of the adjacent timestep $k \pm 1$ using the relative camera pose $[R|T]_{k \rightarrow k \pm 1}$ [S1, S3]:
    $$
    \mathbf{X}_{k \pm 1} = [R|T]_{k \rightarrow k \pm 1} \cdot \mathbf{X}_k
    $$
    Note: In homogeneous coordinates, $\mathbf{X}_k$ is treated as $[x, y, z, 1]^T$ [S1, S3].

3.  **Re-projection to 2D:** Project the transformed 3D point $\mathbf{X}_{k \pm 1}$ back to the 2D image plane of frame $k \pm 1$ using the camera intrinsics $\mathbf{K}$ [S1, S3]:
    $$
    \mathbf{p}_{proj} = \pi_{2D}(\mathbf{X}_{k \pm 1}) = \text{project}(\mathbf{K}, \mathbf{X}_{k \pm 1})
    $$
    Specifically, if $\mathbf{X}_{k \pm 1} = [X, Y, Z, W]^T$, the pixel coordinates are:
    $$
    u_{proj} = \frac{K_{00} X + K_{01} Y + K_{02} W}{K_{20} X + K_{21} Y + K_{22} W}, \quad v_{proj} = \frac{K_{10} X + K_{11} Y + K_{12} W}{K_{20} X + K_{21} Y + K_{22} W}
    $$
    [S1, S3].

4.  **Estimate Optical Flow:** Calculate the estimated optical flow $\hat{\mathcal{F}}_{k \rightarrow k \pm 1}(\mathbf{r})$ as the difference between the initial pixel location $\mathbf{p}(\mathbf{r}) = (u, v)$ and the projected location $\mathbf{p}_{proj} = (u_{proj}, v_{proj})$ [S1, S3]:
    $$
    \hat{\mathcal{F}}_{k \rightarrow k \pm 1}(\mathbf{r}) = \mathbf{p}(\mathbf{r}) - \mathbf{p}_{proj}
    $$
    Or explicitly:
    $$
    \hat{\mathcal{F}}_{k \rightarrow k \pm 1} = (u - u_{proj}, v - v_{proj})
    $$
    [S1, S3].

5.  **Compute Loss:** Compute the loss by comparing the estimated flow $\hat{\mathcal{F}}$ with the target flow $\mathcal{F}$ using the L1 norm [S1, S3]:
    $$
    \mathcal{L}_f = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|\hat{\mathcal{F}}_{k \rightarrow k \pm 1}(\mathbf{r}) - \mathcal{F}_{k \rightarrow k \pm 1}(\mathbf{r})\|_1
    $$
    [S1, S3]. Sources [S1, S3] use the L1 norm, while [S2] uses the squared L2 norm: $L_{flow} = \sum ||w_0 - w_{g.t.}||^2 + ||h_0 - h_{g.t.}||^2$, where $w_0, h_0$ represent the flow components $(u - u_{proj}, v - v_{proj})$ [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_optical_flow_loss(rays, rendered_depth, camera_intrinsics, relative_pose, target_flow):
    """
    Computes the Optical Flow Loss for a batch of rays.
    
    Args:
        rays: List of dicts, each with 'origin' (3,), 'direction' (3,), 'u' (float), 'v' (float).
        rendered_depth: List of depth values corresponding to each ray.
        camera_intrinsics: 3x3 list of lists K.
        relative_pose: 4x4 list of lists [R|T] transforming from source frame k to target frame k+1.
        target_flow: List of 2D flow vectors [u_flow, v_flow] corresponding to each ray.
        
    Returns:
        loss: Scalar float value of the optical flow loss.
    """
    total_l1 = 0.0
    count = len(rays)
    
    for i in range(count):
        ray = rays[i]
        # Step 1: Deproject ray to 3D point in source frame k
        X_k = [ray['origin'][0] + rendered_depth[i] * ray['direction'][0],
               ray['origin'][1] + rendered_depth[i] * ray['direction'][1],
               ray['origin'][2] + rendered_depth[i] * ray['direction'][2]]
        
        # Step 2: Transform 3D point to target frame k+1 (homogeneous)
        X_k1 = [0.0, 0.0, 0.0, 1.0]
        for r in range(4):
            for c in range(4):
                X_k1[r] += relative_pose[r][c] * (X_k[c] if c < 3 else 1.0)
        
        # Step 3: Project 3D point back to 2D in target frame
        K = camera_intrinsics
        p_proj_hom = [0.0, 0.0, 0.0]
        for r in range(3):
            for c in range(3):
                p_proj_hom[r] += K[r][c] * X_k1[c]
        
        z_proj = p_proj_hom[2]
        if z_proj == 0.0:
            z_proj = 1e-6  # Guard against division by zero [G]
            
        u_proj = p_proj_hom[0] / z_proj
        v_proj = p_proj_hom[1] / z_proj
        
        # Step 4: Calculate estimated flow
        u_src, v_src = ray['u'], ray['v']
        flow_u = u_src - u_proj
        flow_v = v_src - v_proj
        
        # Step 5: Accumulate L1 norm
        total_l1 += math.fabs(flow_u) + math.fabs(flow_v)
        
    loss = total_l1 / count
    return loss
```

**Parameters:**
*   **$\lambda_{z,f}$**: Weight for the optical flow loss in the total loss function. Specific values are not given in the sources, but it is used to balance absolute values of loss terms [S1].
*   **M**: Optical flow mask used to weight the optical flow loss in the final loss function (e.g., $L = L_{color} + M * L_{flow}$) [S2].
*   **RAFT**: Used for estimating optical flow $\mathcal{F}_{k \rightarrow k \pm 1}$ and stereo depth $z(\mathbf{r})$ as pseudo-ground truth [S1].

**Edge Cases and Pitfalls:**
*   **Occlusions:** Points visible in frame $k$ may be occluded in $k \pm 1$. The sources do not explicitly detail occlusion handling in the flow calculation, but standard flow estimation (like RAFT) may produce unreliable pseudo-ground truth in occluded regions [S1].
*   **Depth Ambiguity:** The method relies on accurate rendered depth $\hat{z}$. Errors in depth directly propagate to flow errors [S1, S3].
*   **Camera Pose Optimization:** The optical flow loss is essential for optimizing camera poses, which are not optimized by other losses like photometric loss alone [S1].
*   **Removal:** The optical flow loss is entirely removed after 20% of the refinement phase in some implementations (e.g., FLex) [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays $|\mathcal{R}|$ and the cost of the flow estimator (if used for pseudo-GT) [S1, S3]. The projection steps are $O(1)$ per ray [S1, S3].
*   **Strengths:** Improves accuracy and robustness in challenging scenarios (e.g., dynamic scenes, endoscopy) by enforcing temporal consistency [S3]. Optimizes camera poses jointly with scene representation [S1].
*   **Limitations:** Depends on the quality of pseudo-ground truth flow (if not using GT). Requires accurate relative camera poses for transformation [S1, S3].
*   **When to use:** When temporal consistency is critical, such as in dynamic scene reconstruction or video-based NeRF training [S1, S3].

## Background
The Optical Flow Loss was introduced in the context of dynamic radiance fields and endoscopic video reconstruction [S1]. It was proposed in "FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos" (2025) [S1], "Bidirectional Optical Flow NeRF: High Accuracy and High Quality under Fewer Views" (2023) [S2], and "Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes" (2025) [S3]. It builds upon the principle of using geometric constraints (depth) to supervise view synthesis, extending it to temporal domains via optical flow [S1, S2, S3].

## Sources
[S1] FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos, https://doi.org/10.1007/s11548-025-03446-6, fetched 2026-10-26
[S2] Bidirectional Optical Flow NeRF: High Accuracy and High Quality under Fewer Views, https://doi.org/10.1609/aaai.v37i1.25109, fetched 2026-10-29
[S3] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
