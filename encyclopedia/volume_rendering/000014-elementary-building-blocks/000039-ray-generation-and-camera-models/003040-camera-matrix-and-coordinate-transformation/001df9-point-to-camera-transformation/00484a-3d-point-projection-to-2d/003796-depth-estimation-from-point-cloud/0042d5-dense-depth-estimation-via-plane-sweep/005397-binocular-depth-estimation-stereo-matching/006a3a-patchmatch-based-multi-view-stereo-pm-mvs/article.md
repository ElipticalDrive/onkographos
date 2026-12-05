# PatchMatch-based Multi-view Stereo (PM-MVS)

Also called: PM-MVS, PatchMatch Stereo

## Overview
PM-MVS is a traditional multi-view stereo method that represents scene geometry using depth and/or normal maps, estimating these attributes for each pixel in a reference image by exploiting inter-image photometric and geometric consistency [S1]. It distinguishes itself from sibling methods like [MASt3R Feature Integration](15806-mast3r-feature-integration.md) by relying on explicit probabilistic optimization and PatchMatch for correspondence rather than learned feature matching, and it serves as a foundational technique for generating dense point clouds that can be meshed, such as via Screened Poisson reconstruction [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A reference image $I_{ref}$ and a set of source images $I_{src} = \{I^m \mid m = 1 \dots M\}$ capturing the same scene [S1]. The camera poses for all images are assumed known [G].
*   **Outputs:** For each pixel $l$ in $I_{ref}$ (where $l \in \{1, \dots, L\}$), the method predicts depth $d_l \in \mathbb{R}^+$, normal $n_l \in \mathbb{R}^3$ with $\|n_l\| = 1$, and an occlusion indicator $Z_{src} = \{Z^m_l \mid l=1\dots L, m=1\dots M\}$ indicating visibility in source views [S1]. The final output is the set of optimized parameters $\{d^*_l, n^*_l\}$ and the fused global point cloud [S1].

**Data Structures:**
*   **Patches:** For each pixel $l$ and source view $m$, a homography-warped patch $A^m_l$ is extracted from the source image $I^m$ [S1].
*   **Probability Distribution:** $P_l(m)$ serves as a view selection probability that assigns weights to source views based on consistency [S1].

**Optimization Objective:**
The optimization is formulated as a probabilistic graphical model and solved using a Generalized Expectation-Maximization (GEM) algorithm [S1]. The goal is to maximize the posterior probability:

$$
\{d^*_l, n^*_l\} = \arg \max P(d_l, n_l \mid A_{src}, Z_{src}) \propto \arg \max P(A_{src} \mid d_l, n_l, Z_{src}) P(d_l, n_l)
$$

This is equivalent to minimizing the following energy function:

$$
\{d^*_l, n^*_l\} = \arg \min \sum_{m=1}^M P_l(m) \xi^m_l(d_l, n_l)
$$

Where the cost term $\xi^m_l$ is defined as:

$$
\xi^m_l = 1 - \rho^m_l(d_l, n_l) + \eta \min(\phi^m_l(d_l, n_l), \phi_{max})
$$

**Definitions:**
*   $\rho^m_l(d_l, n_l)$: Color similarity between the reference patch $A^l_{ref}$ and the source patch $A^m_l$, computed via normalized cross-correlation (NCC) [S1].
*   $\phi^m_l(d_l, n_l)$: Forward-backward reprojection error, evaluating geometric consistency incurred by the predicted $d_l$ and $n_l$ [S1].
*   $\phi_{max}$: A pre-defined cap for the reprojection error $\phi^m_l$ [S1].
*   $\eta$: A weighting parameter for the geometric consistency term [G].
*   $P_l(m)$: View selection probability [S1].

**Algorithm Steps:**
1.  **Initialization:** For each pixel $l$ in $I_{ref}$, initialize depth $d_l$ and normal $n_l$ randomly or using a coarse estimate [G]. Initialize view probabilities $P_l(m)$ uniformly [G].
2.  **Patch Extraction:** For each source view $m$, extract the homography-warped patch $A^m_l$ corresponding to the current estimate $(d_l, n_l)$ [S1].
3.  **Cost Computation:** Compute the photometric cost $\rho^m_l(d_l, n_l)$ using NCC between $A^l_{ref}$ and $A^m_l$ [S1]. Compute the geometric cost $\phi^m_l(d_l, n_l)$ using forward-backward reprojection error [S1].
4.  **PatchMatch Optimization:** Use the PatchMatch algorithm to efficiently establish pixel-wise correspondences across multi-view images [S1]. The algorithm propagates and randomly searches for estimates $(d_l, n_l)$ that minimize the total cost $\sum_{m=1}^M P_l(m) \xi^m_l(d_l, n_l)$ [G].
5.  **View Selection:** Update the view selection probabilities $P_l(m)$ based on the consistency scores $\xi^m_l$ [S1].
6.  **Iteration:** Repeat steps 2-5 until convergence or a maximum number of iterations is reached [G].
7.  **Fusion:** Fuse the depth maps from all reference images into a global point cloud using filtering operations [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def compute_ncc(patch_ref, patch_src):
    """Normalized cross-correlation between two image patches."""
    mean_ref = sum(patch_ref) / len(patch_ref)
    mean_src = sum(patch_src) / len(patch_src)
    num = sum((x - mean_ref) * (y - mean_src) for x, y in zip(patch_ref, patch_src))
    den = math.sqrt(sum((x - mean_ref)**2 for x in patch_ref) * sum((y - mean_src)**2 for y in patch_src))
    return num / (den + 1e-8)

def compute_reprojection_error(d, n, cam_pose_ref, cam_pose_src):
    """Forward-backward reprojection error in pixels [G]."""
    # [G] Simplified geometric reprojection model for traceability
    x_cam = d * n
    x_world = cam_pose_ref.inv() @ (x_cam - cam_pose_ref.t)
    x_src_proj = cam_pose_src @ x_world
    # Euclidean distance in 2D image plane
    return math.sqrt((x_src_proj[0] - x_src_proj[1])**2 + (x_src_proj[2] - x_src_proj[3])**2)

def softmax(costs):
    """Compute softmax probabilities over costs."""
    max_c = max(costs)
    exps = [math.exp(-c + max_c) for c in costs]
    sum_exps = sum(exps)
    return [e / sum_exps for e in exps]

def get_neighbors(pixel_idx, width, height):
    """Return indices of 4-connected neighbors."""
    neighbors = []
    x, y = pixel_idx % width, pixel_idx // width
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            neighbors.append(ny * width + nx)
    return neighbors

def patchmatch_mvs(I_ref, I_src, camera_poses, num_iterations, phi_max, eta):
    """
    I_ref: Reference image (list of rows, each row is list of pixel values)
    I_src: List of source images
    camera_poses: List of camera poses for I_src relative to I_ref
    num_iterations: Number of PatchMatch/GEM iterations
    phi_max: Pre-defined cap for reprojection error
    eta: Weight for geometric consistency
    """
    height = len(I_ref)
    width = len(I_ref[0])
    L = height * width
    M = len(I_src)
    
    # Initialize depth and normal for each pixel
    depth = [random.uniform(0.1, 10.0) for _ in range(L)]
    # Initialize normals as unit vectors
    normal = []
    for _ in range(L):
        v = [random.random() * 2 - 1 for _ in range(3)]
        norm_val = math.sqrt(sum(x**2 for x in v))
        normal.extend([x / norm_val for x in v])
    
    # Initialize view probabilities uniformly
    P = [[1.0 / M] * L for _ in range(M)]
    
    for iteration in range(num_iterations):
        for pixel_l in range(L):
            d_l = depth[pixel_l]
            n_l = normal[3*pixel_l:3*pixel_l+3]
            
            best_cost = float('inf')
            best_d = d_l
            best_n = n_l
            
            # Evaluate cost for each source view
            for m in range(M):
                # [G] Extract homography-warped patch A^m_l from I_src[m] using current (d_l, n_l)
                A_m_l = I_src[m][pixel_l] 
                
                # Compute photometric cost (NCC)
                rho = compute_ncc(I_ref[pixel_l], A_m_l)
                
                # Compute geometric cost (forward-backward reprojection error)
                phi = compute_reprojection_error(d_l, n_l, camera_poses[0], camera_poses[m])
                
                # Cap geometric cost
                phi_capped = min(phi, phi_max)
                
                # Compute total cost for this view: xi = 1 - rho + eta * min(phi, phi_max)
                cost = 1 - rho + eta * phi_capped
                
                # Weighted cost: P_l(m) * xi
                weighted_cost = P[m][pixel_l] * cost
                
                if weighted_cost < best_cost:
                    best_cost = weighted_cost
                    best_d = d_l
                    best_n = n_l
            
            # Propagate best neighbor's estimate
            neighbors = get_neighbors(pixel_l, width, height)
            for neighbor in neighbors:
                d_n = depth[neighbor]
                n_n = normal[3*neighbor:3*neighbor+3]
                
                neighbor_cost = 0
                for m in range(M):
                    A_m_n = I_src[m][neighbor]
                    rho_n = compute_ncc(I_ref[neighbor], A_m_n)
                    phi_n = compute_reprojection_error(d_n, n_n, camera_poses[0], camera_poses[m])
                    phi_capped_n = min(phi_n, phi_max)
                    neighbor_cost += P[m][neighbor] * (1 - rho_n + eta * phi_capped_n)
                
                if neighbor_cost < best_cost:
                    best_cost = neighbor_cost
                    best_d = d_n
                    best_n = n_n
            
            # Random search around best estimate
            d_rand = best_d + random.gauss(0, 0.1)
            n_rand = [best_n[i] + random.gauss(0, 0.05) for i in range(3)]
            norm_val = math.sqrt(sum(x**2 for x in n_rand))
            n_rand = [x / norm_val for x in n_rand]
            
            rand_cost = 0
            for m in range(M):
                A_m_rand = I_src[m][pixel_l]
                rho_rand = compute_ncc(I_ref[pixel_l], A_m_rand)
                phi_rand = compute_reprojection_error(d_rand, n_rand, camera_poses[0], camera_poses[m])
                phi_capped_rand = min(phi_rand, phi_max)
                rand_cost += P[m][pixel_l] * (1 - rho_rand + eta * phi_capped_rand)
            
            if rand_cost < best_cost:
                best_d = d_rand
                best_n = n_rand
            
            depth[pixel_l] = best_d
            normal[3*pixel_l:3*pixel_l+3] = best_n
        
        # Update view probabilities P_l(m) based on final costs (GEM step)
        for pixel_l in range(L):
            costs = []
            for m in range(M):
                d_l = depth[pixel_l]
                n_l = normal[3*pixel_l:3*pixel_l+3]
                A_m_l = I_src[m][pixel_l]
                rho = compute_ncc(I_ref[pixel_l], A_m_l)
                phi = compute_reprojection_error(d_l, n_l, camera_poses[0], camera_poses[m])
                phi_capped = min(phi, phi_max)
                cost = 1 - rho + eta * phi_capped
                costs.append(cost)
            softmax_probs = softmax(costs)
            for m in range(M):
                P[m][pixel_l] = softmax_probs[m]
            
    return depth, normal
```

**Edge Cases and Pitfalls:**
*   **Textureless Areas:** In indoor scenes with textureless areas, the inherent homogeneity inactivates the photometric measure ($\rho$), posing difficulties for accurate depth estimation [S1].
*   **Occlusion:** The occlusion indicator $Z_{src}$ must be handled to avoid penalizing pixels that are not visible in certain source views [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Can produce plausible geometry of textured surfaces; traditionally well-explored and robust for multi-view setups with good texture [S1].
*   **Limitations:** Struggles with textureless areas; artifacts and missing parts in low-texture regions; relies heavily on photometric consistency [S1].
*   **When to Use:** Scenes with rich textures and multiple overlapping views with known poses [G].
*   **When Not to Use:** Scenes with large textureless regions or insufficient overlap [G].

## Background
PM-MVS is traditionally one of the most explored techniques in multi-view stereo [S1]. It builds on the PatchMatch algorithm for efficient correspondence search and formulates the stereo problem as a probabilistic graphical model solved via GEM [S1]. It is often used as a preprocessing step for meshing algorithms like Screened Poisson surface reconstruction [S1].

## Sources
[S1] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
