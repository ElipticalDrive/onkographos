# Temporal Point Cloud Initialization via Chamfer Distance Minimization

Also called: Temporal Chamfer Initialization

## Overview
This method reduces training time for dynamic video scenes by initializing the point cloud of the current frame using the learned model from the previous frame, leveraging temporal correlation between nearby frames [S1]. It sets itself apart from static initialization methods by explicitly optimizing geometric alignment between consecutive frames via Chamfer distance minimization before refining radiance parameters [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An accurate point cloud $S_1$ with learned spherical harmonics (SH) parameters from the previous frame (frame 1) [S1]. An initial point cloud $S_2$ for frame 2, computed using the scheme discussed in Sec. 3.3 of the source [S1].
*   **Output:** A refined initial point cloud for frame 2 with optimized positions and initialized radiance field parameters [S1].

**Data Structures:**
*   $S_1$: Set of points $\{x\}$ with associated spherical harmonics coefficients [S1].
*   $S_2$: Initial set of points $\{y\}$ whose positions $p_i$ are optimized via gradient descent [S1].

**Steps:**
1.  **Generate Initial Cloud:** Compute an initial point cloud $S_2$ for frame 2 using the scheme discussed in Sec. 3.3 of the source [S1].
2.  **Compute Chamfer Distance:** Calculate the Chamfer distance $CD(S_1, S_2)$ between the previous frame's cloud $S_1$ and the current frame's initial cloud $S_2$ [S1].
3.  **Optimize Positions:** Minimize the Chamfer distance via gradient descent using the Adam optimizer applied to the point positions in $S_2$ [S1]. This yields a more accurate initial point cloud for frame 2 in terms of geometry [S1].
4.  **Initialize Radiance Parameters:** After refining the positions $p_i$ in $S_2$, compute the top-$k$ closest points in $S_1$ for each point in $S_2$ [S1]. Choose the average of their corresponding spherical harmonics parameters as the initial radiance field parameter for the refined point $p_i$ [S1].

**Formula:**
The Chamfer distance $CD(S_1, S_2)$ is defined as [S1]:

$$
CD(S_1, S_2) = \frac{1}{|S_1|} \sum_{x \in S_1} \min_{y \in S_2} \|x - y\|_2^2 + \frac{1}{|S_2|} \sum_{y \in S_2} \min_{x \in S_1} \|x - y\|_2^2
$$

Where:
*   $|S_1|$ and $|S_2|$ are the number of points in clouds $S_1$ and $S_2$ respectively [S1].
*   $\| \cdot \|_2$ denotes the Euclidean distance [G].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Top-k:** The number of closest neighbors to average SH parameters. Not given in the sources.
*   **Learning Rate:** Not given in the sources.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def temporal_chamfer_initialization(S1_points, S1_sh_params, S2_points_init):
    # S1_points: list of 3D coordinates for frame 1
    # S1_sh_params: list of SH coefficient vectors for frame 1
    # S2_points_init: list of 3D coordinates for frame 2
    # Returns: refined S2 positions, initialized SH params for S2

    # Step 1: S2_points_init is provided as input [S1]
    s2_points = [list(p) for p in S2_points_init] # Copy to allow modification [G]

    # Step 2 & 3: Minimize Chamfer Distance via Gradient Descent (Adam)
    # Note: Learning rate and number of optimization steps are not given in the sources [G]
    for step in range(10):
        cd = compute_chamfer_distance(S1_points, s2_points)
        # Compute gradients of cd w.r.t. s2_points
        grads = compute_chamfer_gradients(S1_points, s2_points)
        # Apply Adam optimizer update to s2_points [G]
        s2_points = [p - g for p, g in zip(s2_points, grads)] # Simplified update [G]

    S2_points_refined = s2_points

    # Step 4: Initialize Radiance Parameters (SH)
    S2_sh_params_init = []
    for p2 in S2_points_refined:
        # Compute squared Euclidean distances to all points in S1
        dists = [sum((a - b) ** 2 for a, b in zip(p2, p1)) for p1 in S1_points]
        # Find indices of top-k closest points in S1
        # k is not given in the sources [G]
        k = 1
        top_k_indices = sorted(range(len(dists)), key=lambda i: dists[i])[:k]
        # Average SH parameters of top-k neighbors
        avg_sh = [sum(sh[j] for sh in [S1_sh_params[i] for i in top_k_indices]) / k for j in range(len(S1_sh_params[0]))]
        S2_sh_params_init.append(avg_sh)

    return S2_points_refined, S2_sh_params_init

def compute_chamfer_distance(S1, S2):
    # Distances from S1 to S2
    min_dists_s1 = [min(sum((x - y) ** 2 for x, y in zip(point1, point2)) for point2 in S2) for point1 in S1]
    # Distances from S2 to S1
    min_dists_s2 = [min(sum((y - x) ** 2 for x, y in zip(point2, point1)) for point2 in S2) for point1 in S1]
    # Average squared distances per the formula [S1]
    cd = sum(min_dists_s1) / len(S1) + sum(min_dists_s2) / len(S2)
    return cd

def compute_chamfer_gradients(S1, S2):
    # Compute gradients of Chamfer distance w.r.t. S2 positions [G]
    # Standard implementation differentiates the min operations
    pass
```

## Subtopics

### Gaussian Point Constraint (GPC)
An inter-frame point constraint that uses a Gaussian kernel function to measure distances between inter-frame point clouds, enhancing robustness against depth noise [S2]. It replaces Chamfer distance to be less sensitive to noise [S2]. The weight $w_{ij}$ between points $p_i^m$ and $p_j^{m+1}$ is calculated as $w_{ij} = \exp\left(-\frac{\|p_i^m - p_j^{m+1}\|^2}{2\sigma_{pc}^2}\right)$, where $\sigma_{pc}$ is the standard deviation of the Gaussian kernel function [S2]. The standard deviation $\sigma_{pc}$ is empirically set to 1 [S2]. This constraint is incorporated to provide constraints for inter-frame pose optimization and refinement [S2].

## Operating characteristics
*   **Time Complexity:** The method achieves a 4x improvement in training runtime compared to training each frame from scratch [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Reduces training time significantly by leveraging temporal correlation [S1]. Produces cleaner object boundaries and finer detail, especially with significant object motion [S1].
*   **Limitations:** Chamfer distance can be sensitive to noise in estimated depth maps, as it imposes a strong constraint on point clouds and penalizes small deviations [S2]. This is addressed by variants like GPC [S2].
*   **When to use:** Dynamic video scenes where nearby frames are temporally correlated [S1].
*   **When not to use:** Static scenes where temporal correlation is not applicable, or scenes where depth estimation noise requires robust inter-frame constraints [S2].

## Background
This method was proposed by Zhang et al. in the paper "Differentiable Point-Based Radiance Fields for Efficient View Synthesis" [S1]. It was presented at the SA ’22 Conference Papers, December 6–9, 2022, Daegu, Republic of Korea [S1]. The method is part of the broader effort to improve computational efficiency in point-based radiance representations for novel view synthesis [S1].

## Sources
[S1] Differentiable Point-Based Radiance Fields for Efficient View Synthesis, https://doi.org/10.1145/3550469.3555413, fetched 2026-10-26
[S2] TD-NeRF: Novel Truncated Depth Prior for Joint Camera Pose and Neural Radiance Field Optimization, https://doi.org/10.1109/iros58592.2024.10802634, fetched 2026-10-26
