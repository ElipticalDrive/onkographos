# Hierarchical Submap Alignment


## Overview
Hierarchical Submap Alignment is a global alignment and fusion method that eliminates estimation drift across locally optimized submaps to produce globally consistent neural fields [S1, unofficial]. It distinguishes itself from sibling methods like iMAP and RNR-Map Construction by progressively aligning submaps from coarse to fine feature levels, which maintains robustness under severe initial misalignments where SDF-only prediction methods fail [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of $n_s$ locally optimized submaps, each represented as a hierarchical feature grid [S1, unofficial]. Initial noisy base poses $\{T^{bu}_w\}_u$ for each submap in the world frame [S1, unofficial].
- **Outputs:** Optimized global base poses $\{T^{uw}_u\}_u$ for all submaps [S1, unofficial].

**Data Structures:**
- **Hierarchical Feature Grid:** Each submap $u$ stores features at multiple resolution levels $l=1, \dots, L$ [S1, unofficial]. The feature vector $f_{1:l}^u$ concatenates features from level 1 up to level $l$ [S1, unofficial].
- **Overlap Indices:** For each overlapping submap pair $(u, v)$, the set $I_{luv}$ contains indices of level-$l$ vertices in submap $u$ that fall within the overlap region with submap $v$ [S1, unofficial].
- **Vertex Positions:** $z_{l,i}$ denotes the 3D coordinate of the $i$-th vertex at level $l$ [S1, unofficial].

**Parameters:**
- **Iteration Allocation:** $k_{f,l}$ iterations for feature alignment at level $l$, and $k_s$ iterations for final prediction-based alignment [S1, unofficial]. Typical values are $k_{f,1}=45$, $k_{f,2}=45$, and $k_s=10$, summing to 100 total iterations [S1, unofficial].
- **Trust-Region Radius ($\tau$):** A scalar that scales the pose regularization penalty based on the magnitude of the initial submap alignment error [S1, unofficial].
- **Feature Levels ($L$):** Determined by the grid resolution and feature dimension settings specified in the implementation [S1, unofficial].

**Algorithm Steps:**
1. **Initialize:** Set the working poses $\{T^{uw}_u\}_u$ to the noisy base poses $\{T^{bu}_w\}_u$ [S1, unofficial].
2. **Hierarchical Feature Alignment:** For each level $l$ from 1 to $L$:
   - Update $\{T^{uw}_u\}_u$ by minimizing the feature-based alignment cost for $k_{f,l}$ iterations [S1, unofficial].
   - The optimization solves:
     $$ \min_{\{T_u\}_u \subset SE(3)} \sum_{(u,v) \in E} w_{uv} c_{\text{feat}_l}(T_u, T_v) + \sum_{u=1}^{n_s} \rho(T^{bu}_w, T_u) $$
     where $E$ is the set of edges between overlapping submaps, $w_{uv}$ are alignment weights, and $\rho$ is the trust-region regularization term [S1, unofficial].
   - The feature cost function is defined as:
     $$ c_{\text{feat}_l}(T_u, T_v) = \sum_{i \in I_{luv}} d(f_{1:l}^u(z_{l,i}), f_{1:l}^v((T_{vw})^{-1} T_{uw} z_{l,i})) $$
     where $d$ is a distance metric (e.g., L1 or cosine distance), $T_{uw}$ is the pose of submap $u$, and $T_{vw}$ is the relative transformation between submaps $v$ and $w$ [S1, unofficial].
3. **Final Prediction-Based Alignment:** After processing all feature levels, update $\{T^{uw}_u\}_u$ by minimizing a prediction-based cost for $k_s$ iterations [S1, unofficial]. This step refines alignment using SDF or vision-language feature predictions [S1, unofficial].
4. **Return:** The optimized global poses $\{T^{uw}_u\}_u$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_submap_alignment(submaps, initial_poses, levels, k_f, k_s, tau):
    # submaps: list of objects with .features[level], .vertices[level], .overlap_indices[v][level]
    # initial_poses: list of 4x4 SE(3) matrices
    # levels: list of integers [1, 2, ..., L]
    # k_f: list of ints for feature alignment iterations per level
    # k_s: int for final prediction alignment iterations
    # tau: float, trust-region radius
    poses = [pose.copy() for pose in initial_poses]
    n_submaps = len(submaps)
    edges = [(u, v) for u in range(n_submaps) for v in range(u + 1, n_submaps)]

    def distance_metric(a, b):
        return sum(abs(a_i - b_i) for a_i, b_i in zip(a, b))  # [G] L1 distance

    def interpolate_features(grid, point):
        return grid.sample_trilinear(point)  # [G] standard trilinear interpolation

    def trust_region_penalty(pose, init_pose, tau):
        return sum(abs(p - q) for p, q in zip(pose.flatten(), init_pose.flatten())) / tau  # [G] L1 trust-region regularization

    def project_to_SE3(pose):
        # Standard QR decomposition to enforce orthonormal rotation and translation
        R, T = pose[:3, :3], pose[:3, 3]
        Q, _ = qr_decomposition(R)  # [G] standard QR decomposition
        return assemble_matrix(Q, T)  # [G] standard matrix assembly

    def gradient_descent_step(poses, loss, lr):
        return [pose - lr * compute_gradient(pose, loss) for pose in poses]  # [G] standard gradient descent

    # Step 1: Hierarchical Feature Alignment
    for l, level in enumerate(levels):
        for _ in range(k_f[l]):
            total_loss = 0.0
            for u, v in edges:
                loss_feat = 0.0
                for i in submaps[u].overlap_indices[v][level]:
                    z = submaps[u].vertices[level][i]
                    f_u = submaps[u].features[level][i]
                    z_v = poses[v].inverse() @ poses[u] @ z
                    f_v = interpolate_features(submaps[v].features[level], z_v)
                    loss_feat += distance_metric(f_u, f_v)
                total_loss += loss_feat
            for u in range(n_submaps):
                total_loss += trust_region_penalty(poses[u], initial_poses[u], tau)
            poses = gradient_descent_step(poses, total_loss, lr=1e-3)
            poses = [project_to_SE3(p) for p in poses]

    # Step 2: Final Prediction-Based Alignment
    for _ in range(k_s):
        total_loss = 0.0
        for u, v in edges:
            loss_pred = compute_prediction_distance(submaps[u], submaps[v], poses[u], poses[v])  # [G] standard SDF/CLIP prediction loss
            total_loss += loss_pred
        for u in range(n_submaps):
            total_loss += trust_region_penalty(poses[u], initial_poses[u], tau)
        poses = gradient_descent_step(poses, total_loss, lr=1e-3)
        poses = [project_to_SE3(p) for p in poses]

    return poses
```

**Edge Cases and Pitfalls:**
- **Initial Error Sensitivity:** SDF-only prediction methods (like MIPS) are highly sensitive to initial guess errors and fail quickly as misalignment increases [S1, unofficial].
- **Trust-Region Scaling:** The trust-region radius $\tau$ must be scaled proportionally to the initial submap alignment error to ensure stable convergence [S1, unofficial].
- **Overlap Detection:** Accurate identification of overlap regions ($I_{luv}$) is critical for correct feature cost calculation and must handle degenerate or empty overlaps gracefully [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Scales linearly with the number of submaps, overlap size, and feature levels [G]. On ScanNet scene 0011 (159 poses, 5 submaps), HIGS(SDF) required 12.15s, HIGS(CLIP) required 6.29s, and HIGS(SDF+CLIP) required 21.22s [S1, unofficial].
- **Memory Complexity:** Requires storing hierarchical feature grids for all submaps along with overlap indices and vertex positions [G].
- **Strengths:** Maintains robust alignment under severe initial misalignments where baseline methods like MIPS and VFPP fail rapidly [S1, unofficial].
- **Limitations:** Computationally heavier than single-level alignment due to multi-level optimization and prediction steps [S1, unofficial].
- **When to Use:** When local SLAM produces submaps with significant drift or misalignment, and global consistency is required for neural field fusion [S1, unofficial].
- **When Not to Use:** If computational resources are extremely constrained and initial alignment is already highly accurate [G].

## Background
Hierarchical Submap Alignment was introduced in the HIGS (Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding) paper by Cao et al. [S1, unofficial]. It addresses the problem of global alignment and fusion of local submaps to eliminate estimation drift and achieve globally consistent neural fields [S1, unofficial]. The method builds on the MIPS-Fusion approach for initial submap splitting and uses iterative feature-level and SDF/vision-language feature alignment [S1, unofficial].

## Sources
[S1] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
