# Shonan Averaging for Pose Synchronization

Also called: Global pose configuration, Pose Synchronization (Global Alignment), Pose Synchronization via Shonan Averaging, Shonan averaging, global pose estimation, pose averaging

## Overview
Shonan Averaging for Pose Synchronization computes a globally consistent set of camera poses from noisy, local relative pose measurements [S1]. It solves the non-convex optimization problem of aligning multiple local coordinate systems (mini-scenes) into a single global reference frame [S1]. It sets itself apart from local optimization methods (like [Lie Algebra (Tangent Plane) Pose Optimization](14005-lie-algebra-tangent-plane-pose-optimization.md)) by using a convex relaxation strategy that iteratively lifts the problem to higher-dimensional special-orthogonal spaces ($SO(n)$) to avoid local minima [S1].

## How it works
**Inputs:**
1. A set of $N$ local mini-scenes [S1].
2. For each pair of overlapping mini-scenes (or cameras), a relative pose estimate $P_{ij} \in SE(3)$ consisting of rotation $R_{ij}$ and translation $t_{ij}$ [S1].
3. Confidence metrics for these estimates, specifically the Peak Signal-to-Noise Ratio (PSNR) of rendered images from each mini-scene [S1].
4. A Minimum Spanning Tree (MST) structure connecting the mini-scenes, used for scale propagation [S1].

**Outputs:**
1. A set of $N$ global poses $P_i \in SE(3)$ for all cameras/mini-scenes [S1].
2. A globally consistent scale for the scene [S1].

**Data Structures:**
*   **Relative Pose Graph:** Nodes represent mini-scenes. Edges represent relative pose measurements between overlapping scenes. Multiple edges may exist between two nodes if cameras appear in multiple mini-scenes [S1].
*   **MST:** A tree structure connecting all mini-scenes, weighted by edge consistency, used to propagate scale [S1].

**Steps:**

1.  **Heuristic Selection of Relative Poses:**
    If multiple relative pose measurements exist between camera pair $C_i$ and $C_j$ (where $i < j$), select the single best measurement. Let $I_i$ be the rendering of camera $i$ in the mini-scene centered at $C_i$, and $I'_i$ be the rendering of camera $i$ in the mini-scene centered at $C_j$.
    *   If $PSNR(I_i) > PSNR(I'_i)$, select the relative pose estimation derived from the mini-scene centered at $C_i$.
    *   Otherwise, select the estimation from the mini-scene centered at $C_j$ [S1].

2.  **Scale Resolution (MST Propagation):**
    To resolve scale ambiguity across mini-scenes:
    *   Construct an MST connecting the mini-scene centers.
    *   Fix the scale of one reference mini-scene.
    *   Propagate the scale to other mini-scenes through the MST edges.
    *   Rescale each mini-scene so that edges connecting different mini-scenes are scale-consistent. Specifically, overlapping edges sharing a connection must have consistent lengths [S1].

3.  **Shonan Rotation Averaging:**
    Estimate the global rotations $R_i$ by solving the rotation synchronization problem. This is done using the off-the-shelf Shonan averaging method [S1].
    *   The method solves a convex relaxation of the rotation averaging problem.
    *   It iteratively converts the problem into higher-dimensional special-orthogonal spaces $SO(n)$ (e.g., $SO(3) \to SO(4) \to \dots$) until convergence [S1].
    *   *Pitfall:* Depth regularization is critical during the preceding local pose estimation (e.g., in LU-NeRF). Without it, Shonan averaging may fail to converge to a reasonable global configuration, even if the maximum relative rotation error appears small [S1].

4.  **Translation Optimization:**
    With rotations $R_i$ fixed from Step 3, solve for translations $t_i$ using least-squares optimization.
    *   The core linear constraint for each edge $(i, j)$ is:
        $$ t_j - t_i = R_i t_{ij} $$
        where $t_{ij}$ is the relative translation from the selected measurement in Step 1, and $R_i$ is the global rotation of camera $i$ [S1].
    *   This forms a sparse linear system $A \mathbf{t} = \mathbf{b}$, where $\mathbf{t}$ is the vector of all global translations [S1].
    *   The same heuristic from Step 1 is used to select which relative translation $t_{ij}$ to include in the system if multiple candidates exist [S1].
    *   The system is solved using standard least-squares solvers (e.g., normal equations or sparse Cholesky decomposition) [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def shonan_pose_synchronization(mini_scenes, relative_poses, psnr_scores, mst_edges):
    """
    mini_scenes: List of N mini-scene objects with a 'scale' attribute.
    relative_poses: Dict mapping (i, j) to list of dicts {R, t, source_scene_idx}.
    psnr_scores: Dict mapping (scene_idx, camera_idx) to float PSNR.
    mst_edges: List of (i, j) tuples representing the Minimum Spanning Tree.
    """
    N = len(mini_scenes)
    selected_poses = {}

    # Step 1: Heuristic Selection of Relative Poses
    for (i, j), candidates in relative_poses.items():
        if i > j:
            i, j = j, i
        best_candidate = None
        best_psnr = -1.0
        for cand in candidates:
            source_idx = cand['source_scene_idx']
            # Compare PSNR of camera i's render in scene i vs scene j
            psnr_val_i = psnr_scores.get((i, i), 0.0)
            psnr_val_j = psnr_scores.get((i, j), 0.0)
            if psnr_val_i > psnr_val_j and psnr_val_i > best_psnr:
                best_psnr = psnr_val_i
                best_candidate = cand
        selected_poses[(i, j)] = best_candidate

    # Step 2: Scale Resolution via MST Propagation
    mini_scenes[0].scale = 1.0
    queue = [0]
    visited = {0}
    while queue:
        current = queue.pop(0)
        for neighbor in mst_edges:
            if neighbor[0] == current and neighbor[1] not in visited:
                next_node = neighbor[1]
                rel_t = selected_poses[(current, next_node)]['t']
                # Propagate scale: set neighbor scale to match edge length relative to current
                mini_scenes[next_node].scale = mini_scenes[current].scale + np.linalg.norm(rel_t)
                visited.add(next_node)
                queue.append(next_node)

    # Step 3: Shonan Rotation Averaging
    # Off-the-shelf Shonan rotation averaging solver [G]
    global_rotations = shonan_rotation_averaging(selected_poses)

    # Step 4: Translation Optimization
    # Build linear system: t_j - t_i = R_i * t_ij
    # Variables: t_0, t_1, ..., t_{N-1} (3N variables)
    A = []
    b = []
    for (i, j), pose in selected_poses.items():
        t_ij = pose['t']
        R_i = global_rotations[i]
        rhs = R_i @ t_ij
        # Constraint: t_j - t_i = rhs (3 scalar equations)
        row_i = np.zeros(3 * N)
        row_j = np.zeros(3 * N)
        for r in range(3):
            row_i[3 * i + r] = -1.0
            row_j[3 * j + r] = 1.0
        A.append(row_i)
        b.append(rhs)
        A.append(row_j)
        b.append(rhs)
    # Solve min ||Ax - b||^2 using standard least-squares solver [G]
    global_translations = solve_least_squares(np.array(A), np.array(b))

    # Construct final poses
    global_poses = []
    for i in range(N):
        P_i = (global_rotations[i], global_translations[i])
        global_poses.append(P_i)
    return global_poses

def shonan_rotation_averaging(rotation_graph):
    # Off-the-shelf Shonan rotation averaging solver [G]
    # Returns list of N 3x3 rotation matrices
    return [np.eye(3) for _ in rotation_graph]

def solve_least_squares(A, b):
    # Solve min ||Ax - b||^2 using standard least-squares solver [G]
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return x
```

## Subtopics

### [Pose Synchronization](17143-pose-synchronization.md)
Generalizes this method to the full $SE(3)$ setting, registering local mini-scene poses into a common global frame. Unlike this method which splits rotation and translation, it handles the coupled problem directly, building on the Shonan averaging foundation.

## Operating characteristics
*   **Time Complexity:** The Shonan rotation averaging step is iterative and depends on the dimension $n$ of the lifted space $SO(n)$ [S1]. The translation step is a sparse linear least-squares solve [S1].
*   **Memory Complexity:** Linear in the number of cameras and edges, storing the rotation graph and the sparse linear system for translations [S1].
*   **Performance:** In the LU-NeRF pipeline, the pose synchronization step runs on CPU and has a negligible running time (e.g., 3.18 seconds for the synchronization step in reported benchmarks) compared to the neural network training steps (e.g., 1.08 hours for LU-NeRF-1) [S1].
*   **Strengths:** Robust to noise due to convex relaxation; handles global alignment without requiring initial poses close to ground truth (unlike BARF which is used *after* this step) [S1].
*   **Limitations:** Requires depth regularization in the preceding local pose estimation to ensure convergence; fails if depth regularization is omitted, even with small max rotation errors [S1].
*   **When to use:** When aligning multiple locally estimated poses (e.g., from mini-scene NeRFs) into a global coordinate system [S1].
*   **When not to use:** When high-quality depth regularization is unavailable or when the relative pose graph is disconnected [S1].

## Background
The method originates from the LU-NeRF paper (2023), which proposes estimating scene and pose by synchronizing local unposed NeRFs [S1]. It builds on the Shonan averaging technique for rotation averaging [20], adapting it to the pose synchronization problem in the context of neural radiance fields. The approach addresses the challenge of non-convexity in global pose estimation by leveraging convex relaxations [S1].

## Sources
[S1] LU-NeRF: Scene and Pose Estimation by Synchronizing Local Unposed NeRFs, https://doi.org/10.1109/iccv51070.2023.01679, fetched 2026-10-26
