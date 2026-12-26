# Scale-Consistent Volume Rescaling (SCVR)
Also called: DPV rescaling, Disparity Plane Volume rescaling

## Overview
Scale-Consistent Volume Rescaling (SCVR) is an iterative algorithm that rescales Disparity Probability Volumes (DPVs) from multiple source views to ensure cross-view scale consistency before fusion [S1]. It solves the problem where disparity intervals correspond to different object-space distances across captures due to varying camera settings (e.g., focal length), by aligning DPVs to sparse 3D anchors derived from COLMAP [S1]. Unlike one-off rescaling, SCVR iteratively refines the alignment, trimming, and interpolation to produce a compact, high-resolution volume suitable for coherent fusion into a target frustum [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   Sparse 3D anchors $P$: A set of reliable 3D points $P(x, y, z)$ in world coordinates established by COLMAP [S1].
    *   DPV $V_t$: The initial Disparity Probability Volume for source view $t$, with layout $V_t(x, y, d) \in \mathbb{R}^{H_t \times W_t \times N_{dp}}$, where $H_t, W_t$ are spatial dimensions and $N_{dp}$ is the number of disparity planes [S1].
    *   COLMAP depth range $\kappa$: The maximum valid depth range for discarding out-of-bounds planes [S1].
    *   Iterative times $N$: The number of iterations for the rescaling process [S1].
    *   Initial disparity map $D_{init}$: Calculated from $V_t$ [S1].
    *   Disparity grid $d_{vals}$: A list of $N_{dp}$ disparity values corresponding to the planes in $V_t$ [S1].
*   **Outputs:**
    *   Rescaled DPV $\bar{U}_t$: A scale-consistent probability volume with layout $\bar{U}_t \in \mathbb{R}^{H \times W \times N_{dp}}$ [S1].

**Data Structures**
*   **3D Anchors $P$**: Represented as a list or array of 3D points. For a point $P$, $P_t(x, y)$ denotes its 2D projection in source view $t$'s image, and $P_t(z)$ denotes its depth relative to view $t$'s image plane [S1].
*   **DPV $V_t$**: A 3D tensor where the third dimension represents disparity planes. Each voxel $(x, y, d)$ holds the probability that the pixel at $(x, y)$ has disparity $d$ [S1].

**Parameters**
*   $\alpha$: A parameter related to focal length and camera baseline, governing the inverse-proportional scaling [S1].
*   $\beta$: A bias parameter for the depth-disparity mapping [S1].
*   $N$: Number of iterations. Typical value: 7 [S1].

**Algorithm Steps**
1.  **Preprocessing**: Use COLMAP to analyze scene geometry based on central views of source Light Field Images (LFIs) and the target view image [S1]. COLMAP outputs camera parameters and sparse reliable 3D points $P(x, y, z)$ [S1].
2.  **Initialization**: Initialize parameters $\alpha$ and $\beta$ by minimizing the alignment error between the transformed initial disparity and the anchor depths (see Formula 3 below) [S1].
3.  **Iteration Loop** (for $n = 1$ to $N$):
    a.  **Update Mapping**: Update the mapping function $\Psi_{\alpha, \beta}$ and parameters $\{\alpha, \beta\}$ by minimizing the error between the mapped initial disparity and the 3D anchor depths [S1].
    b.  **Rescale Volume**: Transform the DPV $V_t$ using $\Psi_{\alpha, \beta}$ to produce the intermediate volume $U_t$ [S1].
    c.  **Trim Planes**: Discard disparity planes in $U_t$ that exceed the COLMAP depth range $\kappa$ to produce $U^\gamma_t$ [S1].
    d.  **Interpolate**: Perform linear interpolation along the depth dimension of $U^\gamma_t$ to restore the original disparity plane resolution $N_{dp}$, producing $\bar{U}_t$ [S1].
    e.  **Increment**: $n = n + 1$ [S1].
4.  **Convergence**: The process repeats $N$ times [S1]. In experiments, $N=7$ yields satisfactory results [S1].

**Formulas**
The mapping function $\Psi_{\alpha, \beta}$ transforms initial disparity $D_{init}$ to depth:
$$ \Psi_{\alpha, \beta}(D_{init}(P_t(x, y))) = \frac{\alpha}{D_{init}(P_t(x, y))} + \beta \quad (2) $$
where $P_t(x, y)$ is the 2D coordinate in view $t$ and $P_t(z)$ is the depth of the 3D anchor [S1].

The parameters $\{\alpha, \beta\}$ are determined by minimizing the squared error:
$$ \{\hat{\alpha}, \hat{\beta}\} = \arg \min_{\hat{\alpha}, \hat{\beta}} \| \Psi_{\hat{\alpha}, \hat{\beta}}(D_{init}(P_t(x, y))) - P_t(z) \|_2^2 \quad (3) $$
This minimization is performed over the set of 3D anchors $P$ [S1].

The volume transformation is applied element-wise:
$$ U_t = \Psi_{\alpha, \beta}(V_t) \quad (4) $$
This stretches or compresses the DPVs to be scale-consistent [S1].

Trimming discards planes exceeding $\kappa$:
$$ U^\gamma_t = \Gamma_{trim}(U_t) : \mathbb{R}^{H \times W \times N_{dp}} \mapsto \mathbb{R}^{H \times W \times N^\gamma_{dp}} \quad (5) $$
where $N^\gamma_{dp}$ is the remaining number of planes after trimming [S1].

Interpolation restores the resolution:
$$ \bar{U}_t = \Gamma_{interp}(U^\gamma_t) : \mathbb{R}^{H \times W \times N^\gamma_{dp}} \mapsto \mathbb{R}^{H \times W \times N_{dp}} \quad (6) $$
Linear interpolation is used along the depth dimension to preserve the original disparity plane resolution $N_{dp}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scale_consistent_volume_rescaling(P, V_t, kappa, N, D_init, d_vals):
    """
    Rescales Disparity Probability Volume V_t to be scale-consistent.
    
    Args:
        P: List of tuples (proj_x, proj_y, depth_z) representing 3D anchors projected to view t.
        V_t: 3D array of shape (H, W, N_dp).
        kappa: COLMAP depth range threshold.
        N: Number of iterations (default 7).
        D_init: 2D array of shape (H, W).
        d_vals: List of N_dp floats, disparity values for each plane in V_t.
        
    Returns:
        V_t: Rescaled DPV of shape (H, W, N_dp).
    """
    H, W, N_dp = V_t.shape

    def solve_alpha_beta(D_init, P):
        D_list = []
        Z_list = []
        for proj_x, proj_y, depth_z in P:
            d = D_init[proj_y][proj_x]
            if d > 0:
                D_list.append(d)
                Z_list.append(depth_z)
        if len(D_list) < 2:
            return 1.0, 0.0
        inv_D = [1.0 / d for d in D_list]
        n = len(inv_D)
        sum_x = sum(inv_D)
        sum_y = sum(Z_list)
        sum_xy = sum(x * y for x, y in zip(inv_D, Z_list))
        sum_x2 = sum(x * x for x in inv_D)
        denom = n * sum_x2 - sum_x * sum_x
        if denom == 0:
            return 1.0, 0.0
        alpha = (n * sum_xy - sum_x * sum_y) / denom
        beta = (sum_y - alpha * sum_x) / n
        return alpha, beta

    alpha, beta = solve_alpha_beta(D_init, P)
    V_t = [[[V_t[h][w][d] for d in range(N_dp)] for w in range(W)] for h in range(H)]

    for n in range(N):
        alpha, beta = solve_alpha_beta(D_init, P)
        z_vals = [alpha / d + beta for d in d_vals]

        U_t = resample_volume(V_t, d_vals, z_vals)

        valid_indices = [i for i, z in enumerate(z_vals) if z <= kappa]
        if not valid_indices:
            U_gamma_t = [[[0.0 for _ in range(N_dp)] for _ in range(W)] for _ in range(H)]
            z_gamma_vals = d_vals
        else:
            U_gamma_t = [[[U_t[h][w][i] for i in valid_indices] for w in range(W)] for h in range(H)]
            z_gamma_vals = [z_vals[i] for i in valid_indices]

        if len(z_gamma_vals) == 0:
            z_target = d_vals
        else:
            z_min, z_max = min(z_gamma_vals), max(z_gamma_vals)
            z_target = [z_min + i * (z_max - z_min) / (N_dp - 1) for i in range(N_dp)]
        
        V_t = resample_volume(U_gamma_t, z_gamma_vals, z_target)

    return V_t

def resample_volume(V, old_grid, new_grid):
    H, W, _ = V.shape
    result = [[[0.0 for _ in range(len(new_grid))] for _ in range(W)] for _ in range(H)]
    for h in range(H):
        for w in range(W):
            for i, z in enumerate(new_grid):
                if z <= old_grid[0]:
                    result[h][w][i] = V[h][w][0]
                elif z >= old_grid[-1]:
                    result[h][w][i] = V[h][w][-1]
                else:
                    for j in range(len(old_grid) - 1):
                        if old_grid[j] <= z <= old_grid[j+1]:
                            t = (z - old_grid[j]) / (old_grid[j+1] - old_grid[j])
                            result[h][w][i] = V[h][w][j] * (1 - t) + V[h][w][j+1] * t
                            break
    return result
```

**Edge Cases and Pitfalls**
*   **Scale Inconsistency**: If not rescaled, disparity intervals correspond to different object-space distances across captures, preventing coherent fusion [S1].
*   **Precision**: Iterative refinement helps progressively remove redundant planes and ensure higher alignment accuracy than one-off rescaling [S1].
*   **Boundaries**: Planes exceeding the COLMAP depth range $\kappa$ are discarded, which may lead to loss of information if $\kappa$ is too small [S1].
*   **Degenerate Input**: If COLMAP fails to produce reliable 3D anchors $P$, the parameter estimation for $\alpha$ and $\beta$ will fail [S1].

## Operating characteristics
*   **Time Complexity**: The algorithm runs for $N$ iterations (typically 7) [S1]. Each iteration involves parameter estimation (linear least squares), volume resampling, trimming, and interpolation [S1]. The complexity is $O(N \cdot H \cdot W \cdot N_{dp})$ [S1].
*   **Memory Complexity**: Requires storing the DPV $V_t$ and intermediate volumes $U_t, U^\gamma_t, \bar{U}_t$ [S1]. Memory usage is $O(H \cdot W \cdot N_{dp})$ [S1].
*   **Measured Performance**: In experiments, $N=7$ gives satisfactory results [S1].
*   **Strengths**: Ensures scale consistency among source views, enabling coherent fusion [S1]. Iterative process improves alignment accuracy [S1].
*   **Limitations**: Relies on COLMAP for sparse 3D anchors [S1]. Computationally intensive due to iterative resampling [S1].
*   **When to Use**: When fusing DPVs from multiple source views with different camera settings (e.g., focal length) into a target frustum [S1].

## Background
*   **Origin**: Proposed in "Scale-Consistent Fusion: From Heterogeneous Local Sampling to Global Immersive Rendering" (2022) [S1].
*   **History**: The method addresses the issue of scale inconsistency in Disparity Probability Volumes (DPVs) derived from Light Field Images (LFIs) [S1].
*   **Usage**: Used in immersive rendering pipelines to fuse heterogeneous local sampling data into a global volume [S1].

## Sources
[S1] Scale-Consistent Fusion: From Heterogeneous Local Sampling to Global Immersive Rendering, https://doi.org/10.1109/tip.2022.3205745, fetched 2026-10-26
