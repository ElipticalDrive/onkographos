# GroupFlow
## Overview
GroupFlow is a motion compression technique for dynamic 3D Gaussian Splatting that distills per-Gaussian neural deformation fields into shared SE(3) transformations for groupwise motion [S1, unofficial]. It solves the computational bottleneck of evaluating individual neural networks for every Gaussian at every timestep by clustering Gaussians into groups and assigning each group a single time-varying rigid body transformation [S1, unofficial]. Unlike sibling methods that may rely on dense neural fields or complex voxel-based selection, GroupFlow explicitly reduces the number of transformations from $N$ (per Gaussian) to $J$ (per group), accelerating rendering and training while maintaining temporal coherence [S1, unofficial].

## How it works
GroupFlow replaces the per-Gaussian deformation network with a set of $J$ learned SE(3) trajectories [S1, unofficial]. The method operates on a sequence of $F$ timesteps [S1, unofficial].

**Inputs and Outputs**
*   **Input:** A set of $N$ dynamic 3D Gaussians, where each Gaussian $\mathcal{G}_i$ is represented by a sequence of mean positions $\mathcal{M}_i = \{\mu_i^t\}_{t=0}^{F-1}$ across $F$ timesteps [S1, unofficial].
*   **Output:** $J$ control trajectories, each defined by an initial position $h_j^0$, a rotation matrix sequence $R_j^t$, and a translation vector sequence $T_j^t$ for $j \in \{0, \dots, J-1\}$ [S1, unofficial].

**Data Structures**
*   **Gaussian Means:** A list of sequences. For Gaussian $i$, $\mu_i^t \in \mathbb{R}^3$ [S1, unofficial].
*   **Control Trajectories:** A list of $J$ groups. Each group $j$ stores:
    *   $h_j^0 \in \mathbb{R}^3$: Initial position of the control point [S1, unofficial].
    *   $R_j^t \in \mathbb{R}^{3 \times 3}$: Rotation matrix at timestep $t$ [S1, unofficial].
    *   $T_j^t \in \mathbb{R}^3$: Translation vector at timestep $t$ [S1, unofficial].

**Algorithm Steps**

1.  **Initialization:** Initialize $J$ control trajectories $\{h_j^t\}_{t=0}^{F-1}$ using farthest point sampling on the initial mean positions $\{\mu_i^0\}_{i=0}^{N-1}$ at $t=0$ [S1, unofficial].
2.  **Assignment:** Assign each Gaussian $\mathcal{G}_i$ to a group $j$ based on the trajectory similarity score $S_{i,j}$ [S1, unofficial].
3.  **Optimization:** Jointly optimize the shared flow parameters $\{h_j^0, R_j^t, T_j^t\}$ with the scene representation [S1, unofficial].

**Formulas**

The assignment of Gaussian $i$ to group $j$ is determined by minimizing the similarity score $S_{i,j}$:

$$
S_{i,j} = \lambda_r \, \mathrm{std}_t(\| \mu_i^t - h_j^t \|) + (1-\lambda_r) \, \mathrm{mean}_t(\| \mu_i^t - h_j^t \|)
$$

Where:
*   $S_{i,j}$ is the trajectory similarity score between Gaussian $i$ and control trajectory $j$ [S1, unofficial].
*   $\lambda_r \in [0, 1]$ is a weighting factor balancing stability and accuracy [S1, unofficial].
*   $\mathrm{std}_t(\cdot)$ computes the standard deviation over timesteps $t=0 \dots F-1$ [G].
*   $\mathrm{mean}_t(\cdot)$ computes the mean over timesteps $t=0 \dots F-1$ [G].
*   $\| \cdot \|$ is the Euclidean norm [G].
*   $\mu_i^t$ is the mean position of Gaussian $i$ at time $t$ [S1, unofficial].
*   $h_j^t$ is the position of control trajectory $j$ at time $t$ [S1, unofficial].

The predicted mean position $\mu_i^t$ for a Gaussian $\mathcal{G}_i$ assigned to group $j$ at timestep $t$ is calculated as:

$$
\mu_i^t = R_j^t (\mu_i^0 - h_j^0) + h_j^0 + T_j^t
$$

Where:
*   $\mu_i^t$ is the predicted mean position of Gaussian $i$ at time $t$ [S1, unofficial].
*   $R_j^t$ is the rotation matrix for group $j$ at time $t$ [S1, unofficial].
*   $T_j^t$ is the translation vector for group $j$ at time $t$ [S1, unofficial].
*   $\mu_i^0$ is the initial mean position of Gaussian $i$ [S1, unofficial].
*   $h_j^0$ is the initial position of control trajectory $j$ [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def groupflow_forward(means_sequence, num_groups, lambda_r, R, T):
    """
    Assigns Gaussians to groups and predicts deformed means using SE(3) transformations.
    
    Args:
        means_sequence: np.ndarray of shape (N, F, 3).
        num_groups: Integer J.
        lambda_r: Float weighting factor.
        R: np.ndarray of shape (J, F, 3, 3) containing rotation matrices R_j^t.
        T: np.ndarray of shape (J, F, 3) containing translation vectors T_j^t.
        
    Returns:
        assignments: np.ndarray of shape (N,) with group indices.
        deformed_means: np.ndarray of shape (N, F, 3).
        control_trajectories: np.ndarray of shape (J, F, 3) storing h_j^t.
    """
    N, F, _ = means_sequence.shape
    
    # Step 1: Initialize control trajectories via farthest point sampling at t=0 [G]
    initial_means = means_sequence[:, 0, :]
    control_positions = farthest_point_sampling(initial_means, num_groups)
    control_trajectories = np.tile(control_positions[:, np.newaxis, :], (1, F, 1))
    
    assignments = np.zeros(N, dtype=int)
    
    # Step 2: Compute similarity scores and assign
    for i in range(N):
        mu_i_t = means_sequence[i]
        best_score = np.inf
        best_group = -1
        for j in range(num_groups):
            h_j_t = control_trajectories[j]
            dists = np.linalg.norm(mu_i_t - h_j_t, axis=1)
            score = lambda_r * np.std(dists) + (1 - lambda_r) * np.mean(dists)
            if score < best_score:
                best_score = score
                best_group = j
        assignments[i] = best_group
        
    # Step 3: Predict deformed means using SE(3) transformation
    deformed_means = np.zeros((N, F, 3))
    for i in range(N):
        j = assignments[i]
        mu_i_0 = means_sequence[i, 0, :]
        for t in range(F):
            R_t = R[j, t]
            T_t = T[j, t]
            diff = mu_i_0 - control_trajectories[j, 0, :]
            deformed_means[i, t, :] = R_t @ diff + control_trajectories[j, 0, :] + T_t
            
    return assignments, deformed_means, control_trajectories

def farthest_point_sampling(points, k):
    """Standard farthest point sampling algorithm [G]."""
    N = points.shape[0]
    if k >= N:
        return np.arange(N)
    centroids = np.zeros(k, dtype=int)
    centroids[0] = 0
    dists = np.full(N, np.inf)
    for i in range(1, k):
        centroid = points[centroids[i-1]]
        new_dists = np.linalg.norm(points - centroid, axis=1)
        dists = np.minimum(dists, new_dists)
        centroids[i] = np.argmax(dists)
    return centroids
```

**Parameters**
*   $J$: Number of groups. Not given in the sources.
*   $F$: Number of timesteps. Not given in the sources.
*   $\lambda_r$: Weighting factor for the similarity score. Not given in the sources.

**Edge Cases and Pitfalls**
*   **Precision:** The source does not specify numerical precision requirements. Standard float32 is assumed for GPU acceleration [G].
*   **Boundaries:** The method assumes a fixed number of timesteps $F$. Handling variable-length sequences requires padding or truncation, which is not described [G].
*   **Degenerate Input:** If all Gaussians have identical motion, the assignment may be arbitrary. The farthest point sampling initialization helps diversify initial groups [G].

## Subtopics

### 3DGS-MCMC
Uses Markov Chain Monte Carlo for densification [G]. [7852-3dgs-mcmc.md]

### VS-Splat Voxel Selection
Selects voxels based on variance [G]. [9132-vs-splat-voxel-selection.md]

### Locality-preserving Densification
Preserves local structure during densification [G]. [9585-locality-preserving-densification.md]

### Progressive and Multi-stage Training
Trains in stages to improve stability [G]. [9966-progressive-and-multi-stage-training.md]

### Hyperparameter Settings
General settings for training [G]. [11076-hyperparameter-settings.md]

### Adaptive Gaussian Refinement
Refines Gaussians adaptively [G]. [11448-adaptive-gaussian-refinement.md]

### Hybrid and Diffusion Representations
Combines Gaussians with diffusion [G]. [11473-hybrid-and-diffusion-representations.md]

### Termination entropy criterion
Stops training based on entropy [G]. [12065-termination-entropy-criterion.md]

### Pruning and Sparsification
Removes low-opacity Gaussians [G]. [12354-pruning-and-sparsification.md]

### Texel Size Adaptation and Primitive Management
Manages primitives based on texel size [G]. [12592-texel-size-adaptation-and-primitive-management.md]

### Momentum Consistency-Guided Densification
Uses momentum for densification [G]. [14457-momentum-consistency-guided-densification.md]

### GSGEN Appearance Refinement
Refines appearance [G]. [15753-gsgen-appearance-refinement.md]

### Multi-view Consistency and Scoring
Ensures multi-view consistency [G]. [15793-multi-view-consistency-and-scoring.md]

### Guided Sampling
Guides sampling for densification [G]. [16326-guided-sampling.md]

### 3D Gaussian Splatting Optimization Heuristics
General optimization heuristics [G]. [16882-3d-gaussian-splatting-optimization-heuristics.md]

### Multi-view Consistent Densification
Densifies based on multi-view consistency [G]. [17168-multi-view-consistent-densification.md]

### Hyper-3DG
Hyper-parameterized 3DGS [G]. [17300-hyper-3dg.md]

### Selective Gaussian Densification
Selectively densifies [G]. [18688-selective-gaussian-densification.md]

### PSCD-GS (Perception-Structure Collaborative Densification)
Collaborative densification [G]. [18905-pscd-gs-perception-structure-collaborative-densification.md]

### Parallel Grid Sorting Algorithm
Parallel sorting for rendering [G]. [19021-parallel-grid-sorting-algorithm.md]

## Operating characteristics
*   **Time Complexity:** Reduces the number of transformations per frame from $N$ (per Gaussian) to $J$ (per group) [S1, unofficial]. This significantly accelerates rendering and training.
*   **Memory Complexity:** Stores $J$ SE(3) trajectories instead of $N$ neural networks or deformation fields.
*   **Measured Performance:** On the 50 dynamic scenes in MonoDyGauBench, integrating GroupFlow (along with TSP and TSS) into DeformableGS accelerates rendering by 13.71× and reduces training time by 2.53× compared to baselines [S1, unofficial].
*   **Strengths:** Substantial acceleration in training and rendering; maintains temporally coherent, high-quality motion reconstruction; regularizes the learned motion field, smoothing noisy trajectories [S1, unofficial].
*   **Limitations:** Requires clustering Gaussians into groups, which may lose fine-grained individual motion details if $J$ is too small. The source does not specify the impact of $J$ on quality.
*   **When to use:** When rendering dynamic scenes with 3D Gaussian Splatting and computational efficiency is critical, and the motion exhibits local coherence.
*   **When not to use:** When individual Gaussian motion is highly diverse and cannot be well-approximated by rigid body transformations.

## Background
GroupFlow was introduced in "SpeeDe3DGS: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping" [S1, unofficial]. It is part of a suite of techniques including Temporal Sensitivity Pruning (TSP) and Temporal Sensitivity Sampling (TSS) to improve the efficiency of dynamic 3D Gaussian Splatting.

## Sources
[S1] SpeeDe3DGS: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping, https://speede3dgs.github.io/, fetched 2026-10-29 (unofficial)
