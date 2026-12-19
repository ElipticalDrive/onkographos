# Depth-guided Voxel Pre-pruning

Also called: Depth prior voxel pruning, Free space pruning via depth prior

## Overview
Depth-guided voxel pre-pruning is a preprocessing strategy that removes voxels located in free space using a dense depth prior before the optimization phase begins [S1]. It reduces the number of samples in free space and the parameters to be optimized, thereby accelerating training and implicitly regularizing scene geometry without requiring explicit depth supervision [S1]. Unlike methods that rely on explicit depth supervision using SfM or monocular estimators, this approach uses a 3D vision foundation model to provide dense, multi-view consistent depth priors, avoiding the computational burden and data imperfections associated with those sources [S1].

## How it works
**Inputs:**
*   Sparse multi-view images $I = \{I_n\}_{n=1}^S$ [S1].
*   Camera intrinsics $K = \{K_n\}_{n=1}^S$ and extrinsics $P = \{P_n\}_{n=1}^S$ [S1].
*   Voxel grid $V$ (either density $V_D$ or spherical harmonics $V_{SH}$) with resolution $[N_x, N_y, N_z]$ [S1].
*   Scene bounding box $(x_a, x_b) \times (y_a, y_b) \times (z_a, z_b)$ [S1].
*   Ray marching step size $s$ [S1].
*   Threshold $\tau$ for confidence filtering [S1].

**Outputs:**
*   Pruned voxel grid $V$ [S1].

**Data Structures:**
*   **Grid Mask ($M_g$):** A boolean array of shape $[N_x, N_y, N_z]$. Initialized to all `True`. Occupied voxels are set to `False` during marching [S1].
*   **Ray Sets:**
    *   $R_w$: Set of rays in world frame, consisting of origin set $O_w$ and direction set $Q_w$ [S1].
    *   $R_g$: Set of rays in grid frame, consisting of origin set $O_g$ and direction set $Q_g$ [S1].
    *   $D$: Depth prior values associated with each ray [S1].
    *   $T_n, T_f$: Near-bound and far-bound intersection distances of rays with the grid [S1].
    *   $T$: Current marching distance for each ray [S1].
*   **Ray Mask ($M_r$):** A boolean array with the same shape as the active ray sets. Initialized to all `True`. `True` indicates the ray is still active (has not reached the depth prior); `False` indicates it is pruned [S1].

**Steps:**

1.  **Depth Prior Acquisition:** Input images $I$ into a 3D vision foundation model (e.g., VGGT) to obtain dense depth maps $D_{raw} = \{D_n\}_{n=1}^S$ and confidence maps $E = \{E_n\}_{n=1}^S$ [S1].
2.  **Confidence Filtering:** Filter low-confidence depths using threshold $\tau$ to generate binary masks $M = \{M_n\}_{n=1}^S$ [S1]. For each pixel, if confidence $e < \tau$, the mask value is `False`; otherwise `True` [S1].
    $$m = \begin{cases} \text{True} & e \geq \tau \\ \text{False} & e < \tau \end{cases}$$
3.  **Ray Generation:** Generate the ray set $R_w = \{R_{w_n}\}_{n=1}^S$ from cameras using $K$ and $P$, consisting of origin set $O_w$ and direction set $Q_w$ in the world frame [S1].
4.  **Mask Application:** Filter the depth priors and rays using the masks $M$ [S1]:
    $$D \leftarrow \bigcup_{n=1}^S D_n[M_n], \quad R_w \leftarrow \bigcup_{n=1}^S R_{w_n}[M_n]$$
    This unions the valid rays and their corresponding depth values across all views [S1].
5.  **Frame Transformation:** Transform $D$ and $R_w$ into the grid frame to obtain $D_g$ and $R_g$ (with origin $O_g$ and direction $Q_g$) based on the grid resolution and scene bounding box [S1].
6.  **Intersection Computation:** Compute the near-bound set $T_n$ and far-bound set $T_f$ of rays $R_g$ intersected with the grid $V$ [S1].
7.  **Non-intersecting Ray Filter:** Filter out rays that do not intersect the grid (where $T_n > T_f$) [S1]:
    $$R_g \leftarrow R_g[T_n \leq T_f], \quad D_g \leftarrow D_g[T_n \leq T_f], \quad T_n \leftarrow T_n[T_n \leq T_f], \quad T_f \leftarrow T_f[T_n \leq T_f]$$
8.  **Initialization:** Initialize the grid mask $M_g$ with resolution $[N_x, N_y, N_z]$ where all values are `True` [S1]. Initialize the ray mask $M_r$ with the same shape as $R_g$ where all values are `True` [S1]. Set current marching distance $T \leftarrow T_n$ [S1].
9.  **Iterative Pruning:** While there exist elements in $M_r$ (i.e., $M_r$ is not all `False`):
    a. Compute positions $P = O_g + T \times Q_g$ where all rays reach during marching forward [S1].
    b. Determine voxel indexes $I, J, K$ occupied by positions $P$ [S1].
    c. Mark these voxels as occupied in the grid mask: $M_g[I, J, K] = \text{False}$ [S1].
    d. Advance marching distance: $T \leftarrow T + s$ [S1].
    e. Mark rays that have reached or passed the depth prior: $M_r[T \geq D_g] = \text{False}$ [S1].
    f. Filter active rays and associated data using $M_r$:
       $$O_g \leftarrow O_g[M_r], \quad Q_g \leftarrow Q_g[M_r], \quad T \leftarrow T[M_r], \quad D_g \leftarrow D_g[M_r], \quad M_r \leftarrow M_r[M_r]$$
10. **Grid Pruning:** Update the voxel grid $V$ by indexing it with $M_g$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def depth_guided_voxel_pruning(V, V_shape, bbox, K_list, P_list, images, tau, step_size):
    """
    V: Voxel grid object (supports boolean indexing)
    V_shape: [Nx, Ny, Nz]
    bbox: (xa, xb, ya, yb, za, zb)
    K_list: List of camera intrinsics (3x3 matrices)
    P_list: List of camera extrinsics (3x4 matrices)
    images: List of input images (used for resolution)
    tau: Confidence threshold
    step_size: Ray marching step s
    """
    # 1. Get depth priors and confidences from foundation model (e.g., VGGT)
    # D_raw: list of depth maps, E: list of confidence maps
    D_raw, E = get_depth_prior_from_model(images)
    
    # 2. Filter low-confidence depths
    M_list = []
    for e_map in E:
        mask = e_map >= tau
        M_list.append(mask)
        
    # 3. Generate rays in world frame
    O_w_list, Q_w_list = [], []
    for n in range(len(images)):
        Kn = K_list[n]
        Pn = P_list[n]
        H, W = images[n].shape[:2]
        # Generate per-pixel rays
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        # Camera coordinates
        cx, cy = Kn[0, 2], Kn[1, 2]
        fx, fy = Kn[0, 0], Kn[1, 1]
        cam_coords = np.stack([x - cx, y - cy, np.ones_like(x)], axis=-1)
        # World coordinates
        origins = np.einsum('ij, nj -> ni', Pn[:, :3], cam_coords) + Pn[:, 3]
        dirs = np.einsum('ij, nj -> ni', Pn[:, :3], cam_coords)
        dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
        O_w_list.append(origins.reshape(-1, 3))
        Q_w_list.append(dirs.reshape(-1, 3))
        
    O_w = np.concatenate(O_w_list, axis=0)
    Q_w = np.concatenate(Q_w_list, axis=0)
    
    # 4. Filter rays and depths using masks
    valid_O, valid_Q, valid_D = [], [], []
    for n in range(len(images)):
        Mn = M_list[n]
        valid_O.append(O_w_list[n][Mn])
        valid_Q.append(Q_w_list[n][Mn])
        valid_D.append(D_raw[n][Mn])
        
    O_w = np.concatenate(valid_O, axis=0)
    Q_w = np.concatenate(valid_Q, axis=0)
    D = np.concatenate(valid_D, axis=0)
    
    # 5. Transform to grid frame
    xa, xb, ya, yb, za, zb = bbox
    Nx, Ny, Nz = V_shape
    bbox_size = np.array([xb - xa, yb - ya, zb - za])
    # Affine transform: world -> grid coordinates (0 to resolution)
    O_g = (O_w - np.array([xa, ya, za])) / bbox_size * np.array([Nx, Ny, Nz])
    Q_g = Q_w # Directions remain unchanged under translation/scaling
    D_g = D / bbox_size[0] * Nx # Scale depth to grid units
    
    # 6. Compute intersections (Ray-AABB slab method)
    T_n, T_f = compute_ray_grid_intersection(O_g, Q_g, np.array([0, 0, 0]), np.array([Nx, Ny, Nz]))
    
    # 7. Filter non-intersecting rays
    intersect_mask = T_n <= T_f
    O_g = O_g[intersect_mask]
    Q_g = Q_g[intersect_mask]
    D_g = D_g[intersect_mask]
    T_n = T_n[intersect_mask]
    T_f = T_f[intersect_mask]
    
    # 8. Initialize masks
    M_g = np.ones(V_shape, dtype=bool)
    M_r = np.ones(len(O_g), dtype=bool)
    T = T_n.copy()
    
    # 9. Iterative pruning
    while np.any(M_r):
        # Compute positions
        P = O_g + T[:, np.newaxis] * Q_g
        
        # Determine voxel indices
        I = np.clip(np.floor(P[:, 0]).astype(int), 0, V_shape[0] - 1)
        J = np.clip(np.floor(P[:, 1]).astype(int), 0, V_shape[1] - 1)
        K = np.clip(np.floor(P[:, 2]).astype(int), 0, V_shape[2] - 1)
        
        # Mark voxels as occupied (False)
        M_g[I, J, K] = False
        
        # Advance
        T = T + step_size
        
        # Mark rays that reached depth
        M_r[T >= D_g] = False
        
        # Filter active rays
        O_g = O_g[M_r]
        Q_g = Q_g[M_r]
        T = T[M_r]
        D_g = D_g[M_r]
        M_r = M_r[M_r]
        
    # 10. Return pruned grid
    return V[M_g]

def get_depth_prior_from_model(images):
    """Placeholder for VGGT or similar foundation model inference."""
    # Returns list of depth maps and confidence maps aligned with input images
    pass

def compute_ray_grid_intersection(origins, directions, grid_min, grid_max):
    """Standard slab method for ray-AABB intersection."""
    inv_dirs = 1.0 / directions
    t1 = (grid_min - origins) * inv_dirs
    t2 = (grid_max - origins) * inv_dirs
    t_n = np.maximum(t1, t2, axis=1)
    t_f = np.minimum(t1, t2, axis=1)
    T_n = np.max(t_n, axis=1)
    T_f = np.min(t_f, axis=1)
    return T_n, T_f
```

**Parameters:**
*   $\tau$: Manually set threshold for filtering low-confidence depths. If confidence $e < \tau$, the depth is discarded [S1].
*   $s$: Ray marching step size used in the iterative voxel marking process [S1].

**Pitfalls:**
*   **Overpruning:** If depth priors are larger than ground truth, scene voxels may be incorrectly removed [S1].
*   **Discreteness Error:** Voxels occupied by the scene surface might be pruned even with high-accuracy depths due to the discreteness of the voxel grid representation [S1].

## Subtopics

### Voxel Dilation
A morphological operation applied to a pruned voxel grid to restore voxels that were incorrectly removed due to artifacts in the depth prior [S1]. It is executed immediately after the depth-guided pre-pruning step to alleviate overpruning resulting from inevitable artifacts in the depth prior [S1].

### Depth-aware quantile pruning
A pruning method that groups voxels by a depth proxy and prunes based on per-bin quantiles of maximum blending weight to balance sparsity across depth [S2, unofficial]. It uses per-voxel maximum blending weights as a proxy to group voxels into bins $V_b$. The empirical CDF is $F_b(t) = \frac{1}{|V_b|} \sum_{v \in V_b} 1\{v_v^{\max} \leq t\}$, and the bin-wise threshold is the $q_b$-quantile, $\tau_b = F_b^{-1}(q_b)$, where $q_b \in (0, 1)$ is a per-bin quantile annealed over training with a mild near/far relaxation [S2, unofficial]. Voxels $v \in V_b$ are pruned when $w_{max}^v \leq \tau_b$ [S2, unofficial]. It adds an EMA + hysteresis for inside labels ($m_t = (1 - \alpha)m_{t-1} + \alpha x_t$; $s_t = \text{out}$ if $m_t < m_{low}$, $\text{in}$ if $m_t > m_{high}$, otherwise $s_t = s_{t-1}$) to prevent flip-flops [S2, unofficial]. It also adds contour/detail dilation ("keep-halo") to protect voxels small relative to the local ray footprint or with high $w_{max}^v$ near edges, and a per-step cap to limit the removable fraction at each adapt step [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The pruning process is highly efficient, completing in a matter of seconds using parallel computing [S1].
*   **Memory Complexity:** Reduces the number of voxels to be optimized, thereby reducing memory usage for the voxel grid [S1].
*   **Strengths:** Reduces samples in free space and parameters to be optimized, accelerating training [S1]. Implicitly imposes geometric constraints without extra computational cost during training [S1]. Avoids the computational burden and imperfect data issues of explicit depth supervision [S1].
*   **Limitations:** Relies on the accuracy of the depth prior. Overpruning can occur if depth priors are inaccurate or larger than ground truth [S1]. Discreteness errors can lead to incorrect pruning of surface voxels [S1].
*   **When to use:** When fast few-shot view synthesis is required and a 3D vision foundation model (like VGGT) is available to provide dense, multi-view consistent depth priors [S1].

## Background
Depth-guided voxel pre-pruning was proposed in the F2Plenoxels framework for fast few-shot view synthesis based on explicit voxel radiance field representation [S1]. It differs from previous methods that use depth supervision by acquiring depth priors from 3D vision foundation models (like VGGT) and using them to prune voxel grids before training, rather than supervising geometry during training [S1]. VGGT is chosen for its feedforward nature, support for variable input views, and balance in density and multi-view consistency [S1]. The method builds on the concept of empty space filtering but specifically leverages dense depth priors for pre-pruning [S1].

## Sources
[S1] F2Plenoxels: fast voxel radiance fields without neural networks for few-shot view synthesis, https://doi.org/10.1007/s44443-026-00491-2, fetched 2026-10-26
[S2] LiteVoxel: Low-memory Intelligent Thresholding for Efficient Voxel Rasterization, https://doi.org/10.48550/arxiv.2511.02510, fetched 2026-10-26 (unofficial)
