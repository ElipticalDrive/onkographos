# Frequency-Aware Adaptive Splat Spawning

Also called: Adaptive Frequency-Aware Cell Division, adaptive strategy, frequency-aware spawning

## Overview
Frequency-Aware Adaptive Splat Spawning is a densification strategy that spawns new splats in regions of high-frequency content or low opacity ("holes") by scoring pixels based on frequency gaps and alpha gaps, then sampling new splats from the nearest existing cloud points [S1, unofficial]. It is performed every 50 steps during the first 85% of training [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Current set of 3D Gaussians $\mathcal{G}$ with attributes (means, scales, quaternions, colors, opacities), camera parameters (world-to-camera matrix $W2C$ with rotation $R$ and translation $t$, intrinsic matrix $K$ with focal lengths $f_x, f_y$ and principal points $c_x, c_y$), rendered image $I_{pred}$, rendered alpha map $\alpha_{pred}$, current training step $t$, total iterations $T$, target splat count $N_{target}$, and a set of existing cloud points [S1, unofficial].
- **Outputs:** Updated set of 3D Gaussians $\mathcal{G}'$ with new splats added and existing Gaussians split [S1, unofficial].

**Data Structures:**
- **Gaussian Attributes:** Stored in tensors. `means`: $(N, 3)$, `scales`: $(N, 3)$, `quats`: $(N, 4)$, `colors`: $(N, 3)$, `opacities`: $(N, 1)$ [S1, unofficial].
- **Score Map:** A 2D tensor of size $H \times W$ initialized to zeros, representing the spawn probability score for each pixel [S1, unofficial].

**Numbered Steps:**

1.  **Check Spawning Conditions:**
    Proceed with spawning only if:
    - $t > 100$
    - $t \pmod{50} == 0$
    - Current splat count $< N_{target}$
    - $t < T \times 85 // 100$ [S1, unofficial]

2.  **Compute Spawn Scores:**
    Initialize a score map $S_{spawn} \in \mathbb{R}^{H \times W}$ to zeros [S1, unofficial].
    
    a. **Frequency Gap:** Compute the frequency gap map $F_{gap}$ from the rendered image [S1, unofficial].
    
    b. **Alpha Gap:** Compute the alpha gap map $A_{gap}$ to identify holes (regions with low opacity):
       $$ A_{gap} = \max(0, 0.5 - \alpha_{pred}.squeeze(-1)) $$
       where $\alpha_{pred}$ is squeezed to 2D [S1, unofficial].
    
    c. **Combine Scores:** Calculate the final spawn score for each pixel:
       $$ S_{spawn} = F_{gap} + 2.0 \times A_{gap} $$
       [S1, unofficial]

3.  **Determine Number of Splats to Spawn:**
    Flatten the score map to $S_{flat}$. If $\sum S_{flat} \approx 0$, return without spawning [S1, unofficial].
    Calculate the number of splats to spawn $N_{spawn}$:
    $$ N_{spawn} = \min(N_{spawn}, \text{count}(S_{flat} > 0), N_{cloud}) $$
    where $N_{cloud}$ is the number of valid cloud points [S1, unofficial].

4.  **Sample Pixel Indices:**
    Compute probabilities $P$ for each pixel:
    $$ P = \frac{S_{flat}}{\sum S_{flat}} $$
    Sample $N_{spawn}$ unique pixel indices using multinomial distribution without replacement:
    $$ \text{pixel\_idx} = \text{multinomial}(P, N_{spawn}, \text{replacement=False}) $$
    [S1, unofficial]

5.  **Unproject Pixels to World Space Rays:**
    Convert pixel indices to coordinates $(p_x, p_y)$:
    $$ p_y = \lfloor \text{pixel\_idx} / W \rfloor, \quad p_x = \text{pixel\_idx} \pmod W $$
    Compute camera-space ray directions $d_{cam}$:
    $$ d_{cam} = \begin{bmatrix} \frac{p_x - c_x}{f_x} \\ \frac{p_y - c_y}{f_y} \\ 1 \end{bmatrix} $$
    Compute camera position in world space $C_{world}$:
    $$ C_{world} = -R^T t $$
    Transform ray directions to world space $d_{world}$:
    $$ d_{world} = \text{normalize}(R^T d_{cam}) $$
    [S1, unofficial]

6.  **Find Nearest Cloud Points:**
    Project existing cloud points $\mathcal{G}$ into camera space:
    $$ \mu_{cam} = \mu R^T + t $$
    Filter valid points with depth $z > 0.1$:
    $$ \text{valid} = \{ i \mid \mu_{cam, i, z} > 0.1 \} $$
    Project valid points to 2D UV coordinates:
    $$ u_i = \frac{\mu_{cam, i, x}}{\mu_{cam, i, z}} f_x + c_x, \quad v_i = \frac{\mu_{cam, i, y}}{\mu_{cam, i, z}} f_y + c_y $$
    Build a 2D KD-tree from the valid projected points [S1, unofficial].
    For each sampled pixel, retrieve the attributes of the nearest parent cloud point [S1, unofficial].

7.  **Assign Scores to Splats and Split:**
    Initialize splat scores to zeros. For valid splats (projected coordinates in bounds and $z > 0.1$), set the score to $F_{gap}$ at the projected pixel coordinates [S1, unofficial].
    Boost scores for splats covering alpha holes by adding $2.0 \times A_{gap}$ at projected pixel coordinates to splat scores [S1, unofficial].
    Calculate the number of splats to split: $N_{split} = \min(\lfloor N_{current} / 10 \rfloor, N_{target} - N_{current}, 5000)$ [S1, unofficial].
    Select the top $N_{split}$ splats by score [S1, unofficial].
    For each selected parent splat, find the longest axis: $a_{long} = \text{argmax}(\text{scales})$ [S1, unofficial].
    Compute world-space direction of the longest axis: $d_{ax} = R_{splat}[:, :, a_{long}]$ [S1, unofficial].
    Compute offset distance: $d_{off} = \exp(\text{scales}[a_{long}]) \times 0.5$ [S1, unofficial].
    Compute offset vector: $v_{off} = d_{ax} \times d_{off}$ [S1, unofficial].
    Clone parent attributes. Update means: parent mean $+= v_{off}$, child mean $-= v_{off}$ [S1, unofficial].
    Halve the longest axis in log space by subtracting $0.693$ ($\ln 2$) from the scale value at $a_{long}$ for both parent and child [S1, unofficial].
    Concatenate updated parent and child data along the batch dimension to replace the original splats [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
from scipy.spatial import KDTree

def frequency_aware_spawn(
    splats,      # Dict of tensors: means (N,3), scales (N,3), quats (N,4), colors (N,3), opacities (N,1)
    w2c,         # (3, 4) world-to-camera matrix [R | t]
    K,           # (3, 3) intrinsic matrix
    I_pred,      # (H, W, 3) predicted image
    alpha_pred,  # (H, W, 1) predicted alpha
    step,        # Current training step
    T,           # Total iterations
    N_target,    # Target number of splats
    cloud_pts,   # (M, 3) existing cloud points
    max_spawn=5000 # Max splats to spawn per step
):
    R_cam = w2c[:3, :3]
    t_cam = w2c[:3, 3]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    H, W = I_pred.shape[:2]
    N = splats['means'].shape[0]

    # 1. Check conditions
    if step <= 100 or step % 50 != 0 or step >= T * 85 // 100:
        return splats
    if N >= N_target:
        return splats
    if N_target <= 0:
        N_target = 500000

    # 2. Compute Spawn Scores (for splitting existing splats)
    means_cam = splats['means'] @ R_cam.T + t_cam
    z_cam = means_cam[:, 2]
    valid_mask = z_cam > 0.1
    u = ((means_cam[:, 0] / z_cam) * fx + cx).long()
    v = ((means_cam[:, 1] / z_cam) * fy + cy).long()
    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    valid_idx = torch.where(valid_mask & in_bounds)[0]

    # Frequency gap (standard high-pass filter [G])
    # Source does not specify exact computation [S1, unofficial]
    I_gray = torch.mean(I_pred, dim=-1)
    freq_gap = torch.abs(torch.diff(I_gray, dim=0)) + torch.abs(torch.diff(I_gray, dim=1))
    freq_gap = freq_gap / (freq_gap.max() + 1e-6)

    alpha_gap = torch.relu(0.5 - alpha_pred.squeeze(-1))

    splat_scores = torch.zeros(N, device=I_pred.device)
    splat_scores[valid_idx] = freq_gap[v[valid_idx], u[valid_idx]]
    splat_scores[valid_idx] += 2.0 * alpha_gap[v[valid_idx], u[valid_idx]]

    # 3. Split Top Splats
    cur_n = splats['means'].shape[0]
    n_split = min(cur_n // 10, N_target - cur_n, 5000)
    if n_split > 0:
        split_idx = torch.topk(splat_scores, n_split, largest=True)[1]
        parent_means = splats['means'][split_idx]
        parent_scales = splats['scales'][split_idx]
        parent_quats = splats['quats'][split_idx]
        parent_colors = splats['colors'][split_idx]
        parent_opacities = splats['opacities'][split_idx]

        R_splat = _quat_to_rotmat(parent_quats)
        longest_ax = parent_scales.argmax(dim=-1)
        ax_dir = R_splat[torch.arange(n_split), :, longest_ax]
        offset_dist = torch.exp(parent_scales[torch.arange(n_split), longest_ax]) * 0.5
        offset = ax_dir * offset_dist.unsqueeze(-1)

        new_means = torch.cat([parent_means + offset, parent_means - offset], dim=0)
        new_scales = torch.cat([parent_scales - 0.693, parent_scales - 0.693], dim=0)
        new_quats = torch.cat([parent_quats, parent_quats], dim=0)
        new_colors = torch.cat([parent_colors, parent_colors], dim=0)
        new_opacities = torch.cat([parent_opacities, parent_opacities], dim=0)

        # Replace parents with two children
        keep_mask = torch.ones(N, dtype=torch.bool)
        keep_mask[split_idx] = False
        splats['means'] = torch.cat([splats['means'][keep_mask], new_means], dim=0)
        splats['scales'] = torch.cat([splats['scales'][keep_mask], new_scales], dim=0)
        splats['quats'] = torch.cat([splats['quats'][keep_mask], new_quats], dim=0)
        splats['colors'] = torch.cat([splats['colors'][keep_mask], new_colors], dim=0)
        splats['opacities'] = torch.cat([splats['opacities'][keep_mask], new_opacities], dim=0)

    # 4. Spawn New Splats from Cloud Points
    S_spawn = freq_gap.unsqueeze(0).expand(H, W) + 2.0 * alpha_gap
    S_flat = S_spawn.view(-1)
    if S_flat.sum().item() < 1e-6:
        return splats

    n_spawn = min(max_spawn, (S_flat > 0).sum().item(), len(cloud_pts))
    if n_spawn == 0:
        return splats

    probs = S_flat / S_flat.sum()
    pixel_idx = torch.multinomial(probs, n_spawn, replacement=False)

    py = (pixel_idx // W).float()
    px = (pixel_idx % W).float()
    
    dirs_cam = torch.stack([
        (px - cx) / fx,
        (py - cy) / fy,
        torch.ones_like(px)
    ], dim=-1)
    
    cam_pos = -R_cam.T @ t_cam
    dirs_world = (R_cam.T @ dirs_cam.T).T
    dirs_world = torch.nn.functional.normalize(dirs_world, dim=-1)

    cloud_cam = cloud_pts @ R_cam.T + t_cam
    valid_mask = cloud_cam[:, 2] > 0.1
    valid_indices = torch.where(valid_mask)[0]
    cloud_cam_valid = cloud_cam[valid_mask]

    if cloud_cam_valid.shape[0] == 0:
        return splats

    cloud_u = cloud_cam_valid[:, 0] / cloud_cam_valid[:, 2] * fx + cx
    cloud_v = cloud_cam_valid[:, 1] / cloud_cam_valid[:, 2] * fy + cy
    cloud_uv = torch.stack([cloud_u, cloud_v], dim=-1).cpu().numpy()

    tree = KDTree(cloud_uv)
    spawn_uv = torch.stack([px, py], dim=-1).cpu().numpy()
    _, nn_idx = tree.query(spawn_uv)
    orig_idx = valid_indices[nn_idx]

    new_means = splats['means'][orig_idx].clone()
    new_scales = splats['scales'][orig_idx].clone()
    new_quats = splats['quats'][orig_idx].clone()
    new_colors = splats['colors'][orig_idx].clone()
    new_opacities = splats['opacities'][orig_idx].clone()

    splats['means'] = torch.cat([splats['means'], new_means], dim=0)
    splats['scales'] = torch.cat([splats['scales'], new_scales], dim=0)
    splats['quats'] = torch.cat([splats['quats'], new_quats], dim=0)
    splats['colors'] = torch.cat([splats['colors'], new_colors], dim=0)
    splats['opacities'] = torch.cat([splats['opacities'], new_opacities], dim=0)

    return splats

def _quat_to_rotmat(q):
    # Standard quaternion-to-rotation-matrix conversion [G]
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.zeros(q.shape[0], 3, 3, device=q.device)
    R[:, 0, 0] = 1 - 2 * (y**2 + z**2)
    R[:, 0, 1] = 2 * (x*y - w*z)
    R[:, 0, 2] = 2 * (x*z + w*y)
    R[:, 1, 0] = 2 * (x*y + w*z)
    R[:, 1, 1] = 1 - 2 * (x**2 + z**2)
    R[:, 1, 2] = 2 * (y*z - w*x)
    R[:, 2, 0] = 2 * (x*z - w*y)
    R[:, 2, 1] = 2 * (y*z + w*x)
    R[:, 2, 2] = 1 - 2 * (x**2 + y**2)
    return R
```

**Parameters:**
- `N_target`: Target number of splats. Defaults to 500,000 if $\le 0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Score:** If the sum of spawn scores is near zero, no splats are spawned [S1, unofficial].
- **No Valid Cloud Points:** If no cloud points have depth $> 0.1$, spawning fails [S1, unofficial].
- **Precision:** Depth clamping at 0.1 prevents division by zero or numerical instability in projection [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Effective at filling holes (low opacity regions) and adding detail in high-frequency areas [S1, unofficial].
- **Limitations:** Relies on single-view information [S1, unofficial].
- **When to Use:** When the reconstruction has visible holes or lacks fine detail [S1, unofficial].

## Background
Frequency-Aware Adaptive Splat Spawning is described in the context of the `dust3r-3dgs` project, an unofficial implementation combining DUSt3R/Mast3R with 3D Gaussian Splatting [S1, unofficial]. It is designed to improve the quality of reconstructions by dynamically adjusting the density of Gaussians based on image content [S1, unofficial]. The method is part of a broader family of adaptive density control strategies in 3D Gaussian Splatting training [S1, unofficial].

## Sources
[S1] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
