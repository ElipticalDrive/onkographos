# GroupFlow


## Overview
GroupFlow is a motion compression technique for dynamic 3D Gaussian Splatting that replaces per-Gaussian neural deformation fields with shared SE(3) transformations for groups of Gaussians [S1, unofficial]. It solves the computational bottleneck of evaluating individual deformation networks for every primitive at every timestep, accelerating rendering by up to 13.71× and reducing training time by 2.53× while maintaining high-quality temporal coherence [S1, unofficial]. Unlike methods that retain per-Gaussian neural fields or use global rigid transforms, GroupFlow captures locally coherent motion by clustering Gaussians based on trajectory similarity and fitting a distinct rigid-body trajectory to each cluster [S1, unofficial].

## How it works
GroupFlow operates within the training loop of a dynamic Gaussian Splatting system [S1, unofficial]. It assumes a base set of 3D Gaussians $\mathcal{G}$ and a set of $F$ timesteps (frames) $t \in \{0, \dots, F-1\}$ [S1, unofficial].

### Inputs and Outputs
*   **Input:** A set of $N$ Gaussians, each represented by a sequence of mean positions $\mathcal{M}_i = \{\mu_i^t\}_{t=0}^{F-1}$ across $F$ timesteps [S1, unofficial]. These positions are typically obtained from a preliminary deformation network or tracked over time [G].
*   **Output:** A set of $J$ control trajectories $\{h_j^t\}_{j=0}^{J-1}$, where each control trajectory $j$ is defined by an initial position $h_j^0$, a rotation sequence $R_j^t$, and a translation sequence $T_j^t$ [S1, unofficial]. Each Gaussian $i$ is assigned to a group $j$ via an assignment map [S1, unofficial].

### Data Structures
1.  **Gaussian Trajectories:** A list of $N$ sequences, where each sequence contains $F$ 3D vectors $\mu_i^t \in \mathbb{R}^3$ [S1, unofficial].
2.  **Control Trajectories:** A list of $J$ control points. Each control point $j$ stores $h_j^0 \in \mathbb{R}^3$, $R_j^t \in \mathbb{R}^{3 \times 3}$, and $T_j^t \in \mathbb{R}^3$ [S1, unofficial].
3.  **Group Assignment:** A mapping array `group_id` of size $N$, where `group_id[i]` indicates the index $j$ of the control trajectory governing Gaussian $i$ [S1, unofficial].

### Parameters
*   $F$: Number of timesteps (frames) used for trajectory estimation [S1, unofficial].
*   $J$: Number of control trajectories (groups). This is a hyperparameter, typically $J \ll N$ [G].
*   $\lambda_r$: Weighting factor for the trajectory similarity score, balancing rotation (variance) and translation (mean) components [S1, unofficial].

### Algorithm Steps

1.  **Initialization:** Initialize $J$ control trajectories $\{h_j^0\}_{j=0}^{J-1}$ using Farthest Point Sampling (FPS) on the initial mean positions $\{\mu_i^0\}_{i=0}^{N-1}$ at $t=0$ [S1, unofficial]. Initialize $R_j^0 = I$ (identity) and $T_j^0 = 0$ for all $j$ [G].
2.  **Trajectory Similarity Scoring:** For each Gaussian $i$ and each control trajectory $j$, compute the similarity score $S_{i,j}$ based on the deviation of the Gaussian's trajectory from the control trajectory's trajectory [S1, unofficial]:
    $$
    S_{i,j} = \lambda_r \, \mathrm{std}_t(\| \mu_i^t - h_j^t \|) + (1-\lambda_r) \, \mathrm{mean}_t(\| \mu_i^t - h_j^t \|)
    $$
    where $\mu_i^t$ is the mean position of Gaussian $i$ at time $t$, $h_j^t$ is the position of control trajectory $j$ at time $t$, $\mathrm{mean}_t(\cdot)$ computes the mean over $t \in \{0, \dots, F-1\}$, $\mathrm{std}_t(\cdot)$ computes the standard deviation over $t \in \{0, \dots, F-1\}$, and $\lambda_r \in [0, 1]$ is a weighting factor [S1, unofficial].
3.  **Group Assignment:** Assign each Gaussian $i$ to the control trajectory $j$ that minimizes the similarity score:
    $$
    \text{group\_id}[i] = \arg\min_j S_{i,j}
    $$
    This partitions the Gaussians into $J$ groups $\mathcal{M}^j$ [S1, unofficial].
4.  **SE(3) Trajectory Fitting:** For each group $j$, fit a time-varying SE(3) transformation $\{R_j^t, T_j^t\}$ that best aligns the Gaussians in the group to their control point $h_j^0$ [S1, unofficial]. The predicted position $\mu_i^t$ for any Gaussian $i \in \mathcal{M}^j$ is given by:
    $$
    \mu_i^t = R_j^t (\mu_i^0 - h_j^0) + h_j^0 + T_j^t
    $$
    The parameters $\{h_j^0, R_j^t, T_j^t\}$ are optimized jointly with the scene representation during training to minimize the reconstruction loss [S1, unofficial].
5.  **Rendering:** During rendering at timestep $t$, for each Gaussian $i$: retrieve its group ID $j = \text{group\_id}[i]$, compute the transformed mean $\mu_i^t$ using the shared SE(3) parameters $R_j^t, T_j^t$ and the control point $h_j^0$, and splat the Gaussian using the transformed mean and its original/learned scale and rotation [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def farthest_point_sampling(points, k):
    """Greedy farthest-point sampling. Returns indices of k points."""
    N = points.shape[0]
    indices = np.zeros(k, dtype=int)
    distances = np.full(N, np.inf)
    center = points[0]
    for i in range(k):
        indices[i] = np.argmax(distances)
        center = points[indices[i]]
        dist = np.sum((points - center) ** 2, axis=1)
        distances = np.minimum(distances, dist)
    return indices

def groupflow_assign_and_fit(mu_all, J, lambda_r):
    """
    mu_all: np.array of shape (N, F, 3)
    J: number of control trajectories (groups)
    lambda_r: weighting factor for std vs mean in similarity score
    Returns: group_ids (N,), control_params dict
    """
    N, F, _ = mu_all.shape
    
    # Step 1: Initialize control trajectories using FPS on t=0
    init_indices = farthest_point_sampling(mu_all[:, 0, :], J)
    h0 = mu_all[init_indices, 0, :]  # Shape (J, 3)
    
    # Initialize R as identity, T as zero
    R = np.tile(np.eye(3), (J, F, 1, 1))  # Shape (J, F, 3, 3)
    T = np.zeros((J, F, 3))              # Shape (J, F, 3)
    
    # Initialize h_t as h0 for all t for the first assignment pass
    h_t = np.tile(h0[:, np.newaxis, :], (1, F, 1))  # Shape (J, F, 3)
    
    # Step 2 & 3: Compute similarity scores and assign groups
    # diff[i, j, t] = || mu_i^t - h_j^t ||
    diff = np.linalg.norm(mu_all[:, np.newaxis, :, :] - h_t[np.newaxis, :, :, :], axis=3)
    
    # Mean and Std over t
    mean_diff = np.mean(diff, axis=2)  # Shape (N, J)
    std_diff = np.std(diff, axis=2)    # Shape (N, J)
    
    # Similarity score
    S = lambda_r * std_diff + (1 - lambda_r) * mean_diff
    
    # Assign to best group
    group_ids = np.argmin(S, axis=1)
    
    # Step 4: SE(3) fitting is handled by the joint optimization loop during training.
    # The source does not specify a closed-form fitting algorithm; parameters are 
    # optimized jointly with the scene representation [G].
    
    control_params = {'h0': h0, 'R': R, 'T': T}
    return group_ids, control_params

def groupflow_predict(mu0, group_ids, control_params, t):
    """Predict mean position at timestep t for all Gaussians."""
    h0 = control_params['h0']
    R = control_params['R']
    T = control_params['T']
    
    # Get group-specific parameters
    h0_groups = h0[group_ids]       # (N, 3)
    R_groups = R[group_ids, t]      # (N, 3, 3)
    T_groups = T[group_ids, t]      # (N, 3)
    
    # Apply SE(3) transformation: mu_i^t = R_j^t (mu_i^0 - h_j^0) + h_j^0 + T_j^t
    diff = mu0 - h0_groups          # (N, 3)
    rotated = np.einsum('nij,nj->ni', R_groups, diff) # (N, 3)
    mu_t = rotated + h0_groups + T_groups
    
    return mu_t
```

### Edge Cases and Pitfalls
*   **Temporal Coherence:** The SE(3) fit must be smooth over time [S1, unofficial]. Discontinuous jumps in $R_j^t$ or $T_j^t$ can cause flickering [S1, unofficial]. The joint optimization with the scene helps regularize this [S1, unofficial].
*   **Initialization:** Farthest Point Sampling ensures diverse initial control points, preventing all Gaussians from being assigned to a single cluster initially [S1, unofficial].
*   **Precision:** The similarity score involves both mean and standard deviation. If the trajectory is nearly rigid, the std term is small, and the mean term dominates [S1, unofficial]. If the trajectory is noisy, the std term penalizes outliers. $\lambda_r$ should be tuned to balance these [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering complexity is reduced from $O(N)$ deformation network evaluations per frame to $O(J)$ SE(3) evaluations per frame, where $J \ll N$ [S1, unofficial]. The assignment step is $O(N \cdot J \cdot F)$, which is done periodically during training, not per frame [S1, unofficial].
*   **Performance:** On the MonoDyGauBench dataset, GroupFlow accelerates rendering by 13.71× and reduces training time by 2.53× compared to baselines with neural deformation fields [S1, unofficial].
*   **Strengths:** High rendering speed, reduced training time, temporal coherence, robustness to noise [S1, unofficial].
*   **Limitations:** Assumes locally rigid motion within groups. May struggle with highly non-rigid or complex local deformations if $J$ is insufficient [G].

## Background
GroupFlow was introduced in the paper "SpeeDe3DGS: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping" [S1, unofficial]. It addresses the high computational cost of dynamic 3D Gaussian Splatting, which typically relies on per-Gaussian neural deformation networks [S1, unofficial]. By distilling these deformations into grouped SE(3) transformations, it enables efficient real-time rendering of dynamic scenes [S1, unofficial].

## Sources
[S1] SpeeDe3DGS: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping, https://speede3dgs.github.io/, fetched 2026-10-29 (unofficial)
