# Sim(3) Alignment via Procrustes Analysis

Also called: Camera Pose Alignment, Pose Accuracy Measurement, Procrustes alignment, Sim(3) BARF

## Overview
Sim(3) Alignment via Procrustes Analysis estimates a 7-DoF similarity transformation (scale $s$, rotation $R$, translation $t$) to align predicted camera parameters with ground-truth world coordinates [S1, unofficial][S2, unofficial]. It solves the problem of coordinate system inconsistency between model predictions and prior ground-truth assumptions by computing the transformation that minimizes the distance between corresponding camera centers [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- Set of $N$ predicted camera poses, each defined by rotation matrix $R_i \in \mathbb{R}^{3 \times 3}$ and translation vector $t_i \in \mathbb{R}^3$ [S1, unofficial].
- Set of $N$ ground-truth camera poses, each defined by $R_i^{gt} \in \mathbb{R}^{3 \times 3}$ and $t_i^{gt} \in \mathbb{R}^3$ [S1, unofficial].

**Outputs:**
- Optimized similarity parameters: scale $s \in \mathbb{R}$, rotation $R \in \mathbb{R}^{3 \times 3}$, translation $t \in \mathbb{R}^3$ [S1, unofficial].
- Warped point maps in the ground-truth world coordinate system [S1, unofficial].

**Data Structures:**
- Camera centers are represented as 3D vectors $C_i \in \mathbb{R}^3$ derived from extrinsic parameters [S1, unofficial].

**Steps:**
1. **Compute Camera Centers:** Convert the extrinsic parameters $(R_i, t_i)$ into world-space camera center positions $C_i$ using $C_i = -R_i^\top t_i$ [S1, unofficial]. Similarly, compute ground-truth centers $C_i^{gt} = -(R_i^{gt})^\top t_i^{gt}$ [S1, unofficial].
2. **Optimize Similarity Parameters:** Find the optimal similarity transform $(s, R, t)$ by minimizing the alignment error $\arg \min_{s, R, t} \sum_{i=1}^{N} \| s R C_i + t - C_i^{gt} \|^2$ using Procrustes analysis [S1, unofficial][S2, unofficial].
3. **Warp Point Maps:** Apply the optimized transformation to any point $p$ in the predicted coordinate system to obtain its position $p_{world}$ in the ground-truth world coordinate system using $p_{world} = s R p + t$ [S1, unofficial].

**Parameters:**
- $N$: Number of camera poses.
- $s$: Scale factor.
- $R$: Rotation matrix.
- $t$: Translation vector.

**Edge Cases and Pitfalls:**
- **Degenerate Configurations:** Procrustes analysis is unreliable when all camera centers lie on a line or when camera translation contains significant noise [S2, unofficial].
- **Precision:** Ensure that $R$ remains a valid rotation matrix (orthogonal with determinant +1) after SVD; if the determinant is -1, flip the sign of the last column of $V$ from the SVD result to enforce proper rotation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_camera_center(R, t):
    return -R.T @ t

def procrustes_alignment(points_source, points_target):
    mu_s = np.mean(points_source, axis=0)
    mu_t = np.mean(points_target, axis=0)
    X = points_source - mu_s
    Y = points_target - mu_t
    H = X.T @ Y
    U, S, Vt = np.linalg.svd(H)
    V = Vt.T
    d = 1 if np.linalg.det(V @ U.T) >= 0 else -1
    if d == -1:
        V[:, -1] *= -1
    R = V @ np.diag([1, 1, d]) @ U.T
    sum_X_sq = np.sum(X**2)
    s = np.sum(S) / sum_X_sq if sum_X_sq > 0 else 1.0
    t = mu_t - s * R @ mu_s
    return s, R, t

def align_poses(R_pred, t_pred, R_gt, t_gt):
    N = R_pred.shape[0]
    C_pred = np.zeros((N, 3))
    C_gt = np.zeros((N, 3))
    for i in range(N):
        C_pred[i] = compute_camera_center(R_pred[i], t_pred[i])
        C_gt[i] = compute_camera_center(R_gt[i], t_gt[i])
    s, R, t = procrustes_alignment(C_pred, C_gt)
    return s, R, t

def warp_point(p, s, R, t):
    return s * (R @ p) + t
```

## Subtopics

### [Test-time Optimization with Sim(3) Initialization](8565-test-time-optimization-with-sim-3-initialization.md)
A testing procedure that initializes test camera poses using a Sim(3) alignment derived from training data, followed by additional test-time optimization to refine those poses for novel view synthesis. It sets itself apart from sibling methods by decoupling the frozen scene representation from the camera parameters, using a global similarity transformation to bootstrap poses rather than relying on local neighbor proximity or unoptimized estimated poses. Choose it when robust initialization is required before fine-tuning camera parameters for novel view synthesis.

### [Rigid Parametric Alignment](8609-rigid-parametric-alignment.md)
Rigid Parametric Alignment estimates a 3D rigid transformation $T \in SE(3)$ from point correspondences by minimizing alignment error in a closed form using Singular Value Decomposition (SVD). It solves the absolute orientation problem in a single deterministic step, distinguishing it from iterative registration methods that require repeated correspondence matching or gradient descent [G]. Unlike [Homography Parametric Alignment](8618-homography-parametric-alignment.md), which estimates a 2D projective transformation for planar distortions, this method operates in 3D Euclidean space to preserve metric distances and angles. Choose it when metric preservation is required and the scene does not exhibit scale ambiguity.

### [Pose Registration Metrics](12703-pose-registration-metrics.md)
Pose registration metrics quantify the discrepancy between estimated camera poses and ground-truth poses to evaluate the accuracy of localization or pose estimation systems. They primarily consist of translation error and rotation error, which measure the spatial and orientational deviations, respectively. Unlike sibling methods that focus on alignment or optimization, these metrics serve as the final evaluation step to assess the quality of the pose estimates. Choose them when benchmarking or validating pose estimation pipelines.

### Sim(3) with Rotation Alignment
A variant of Sim(3) alignment that adds a virtual point to mitigate Procrustes analysis failures in degenerate cases, using camera rotation during alignment [S2, unofficial]. It sets itself apart by incorporating rotational constraints via a virtual point at $(0,0,1)$ in each camera's coordinate system, transformed to world space before alignment [S2, unofficial]. Choose it when camera centers are collinear or translation noise is high, though it trades off translation accuracy for rotation accuracy [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Used in BARF and L2G-NeRF for pose quality assessment alignment [S2, unofficial]. Standard Sim(3) causes fewer translation errors, especially when pose accuracy is high, whereas Sim(3) with rotation reduces rotation errors but increases translation errors [S2, unofficial].

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
Standard Sim(3) reliably aligns well-distributed camera trajectories but fails under collinear configurations or high translation noise [S2, unofficial]. Sim(3) with rotation mitigates degeneracy but harms translation accuracy when pose accuracy is high [S2, unofficial].

**When to Use:**
Use when aligning predicted camera poses to ground truth for quality assessment or initialization in neural rendering pipelines [S2, unofficial].

**When Not to Use:**
Avoid when camera centers are collinear or translation noise is high without using the rotation variant, as standard Procrustes becomes unreliable [S2, unofficial].

## Background
Originating from the need to align predicted camera parameters with ground-truth world coordinates in neural rendering methods, Sim(3) Alignment via Procrustes Analysis is used in BARF and L2G-NeRF [S2, unofficial]. It addresses the inconsistency between the model's predicted coordinate system and the ground-truth world coordinate system assumed by prior methods [S1, unofficial]. The method leverages Procrustes analysis for shape comparison and registration [S2, unofficial]. Pose accuracy evaluation also relies on this alignment to measure relative pose deviations [S3].

## Sources
[S1] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
[S2] CT-NeRF: Incremental Optimizing Neural Radiance Field and Poses with Complex Trajectory, https://doi.org/10.48550/arxiv.2404.13896, fetched 2026-10-26 (unofficial)
[S3] DBARF: Deep Bundle-Adjusting Generalizable Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00011, fetched 2026-10-29
