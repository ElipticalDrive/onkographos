# PlanarNeRF

Also called: PlanarNeRF-S, PlanarNeRF-SS

## Overview
PlanarNeRF is an online learning framework for detecting dense 3D planar primitives from monocular RGB and depth sequences [S1]. It combines plane segmentation rendering, an efficient plane fitting module, and a global memory bank to learn plane primitives in an online fashion using neural field representation, appearance, and geometry knowledge [S1]. It distinguishes itself from standard NeRF training loops by explicitly modeling planar instances via a dedicated rendering branch and maintaining a global memory bank for consistent plane tracking across views [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular RGB image sequence and corresponding depth image sequence [S1]. Optional 2D plane instance segmentation annotations for the supervised mode (PlanarNeRF-S) [S1].
*   **Outputs:** Reconstructed 3D planar primitives (plane parameters), plane instance segmentation labels, and standard NeRF outputs (color, depth) [S1].

**Data Structures:**
1.  **Neural Fields:**
    *   **SDF MLP:** Predicts Signed Distance Function (SDF) values $s_i$ at sampled points [S1].
    *   **Color MLP:** Predicts color $c_i$ [S1].
    *   **Plane MLP:** Predicts plane classification probability vector $p_i$ [S1].
    *   **Input to MLPs:** The SDF MLP takes 3D coordinates directly [G]. The Plane MLP and Color MLP share the same input, which combines a one-blob encoded 3D coordinate and a learned SDF feature vector [S1].
2.  **Global Memory Bank:** A list of stored plane parameter vectors $p_{bank} = [n, d]^T$, where $n$ is the normal vector and $d$ is the offset [S1].

**Parameters:**
*   $\tau_{dist}$: Distance threshold for plane similarity. Typical value: 0.1 [S1].
*   $\psi$: Exponential Moving Average (EMA) coefficient. Typical value: 0.999 [S1].
*   $M$: Number of sampled points along a ray. Typical value: 768 [S1].
*   $tr$: Predefined truncation threshold for SDF [S1].

**Rendering Equations:**
The weight $w_i$ for a sampled point $i$ is computed based on the SDF value $s_i$ and truncation threshold $tr$:
$$ w_i = \frac{s_i - tr}{\sigma(s_i) - tr} $$
where $\sigma(\cdot)$ is the sigmoid function [S1].

Color rendering:
$$ C(R) = \frac{1}{M} \frac{\sum_{i=1}^M w_i c_i(R(t), v)}{\sum_{i=1}^M w_i} $$
where $c_i$ is the predicted color [S1].

Depth rendering:
$$ D(R) = \frac{1}{M} \frac{\sum_{i=1}^M w_i d_{pi}(R(t), v)}{\sum_{i=1}^M w_i} $$
where $d_{pi}$ is the depth of the sampled point along the ray [S1].

Plane rendering:
$$ P(R) = \frac{1}{M} \frac{\sum_{i=1}^M w_i p_i(R(t), v)}{\sum_{i=1}^M w_i} $$
where $p_i$ is the plane classification probability vector of the sampled point [S1].

**Algorithm Steps:**

1.  **Sampling:** Sample $M$ points along each ray [S1].
2.  **Feature Extraction:** For each sampled point, compute the one-blob encoded 3D coordinate and retrieve the learned SDF feature vector [S1].
3.  **MLP Forward Pass:**
    *   Input 3D coordinates to the SDF MLP to obtain $s_i$ and the learned SDF feature vector [G].
    *   Input the combined one-blob encoded coordinates and SDF feature vector to the Color and Plane MLPs to obtain $c_i$ and $p_i$ [S1].
4.  **Gradient Blocking:** During backpropagation, block gradients from the plane branch to the SDF branch to prevent negative impacts on geometry learning [S1].
5.  **Plane Instance Tracking (Global Memory Bank):**
    *   **Self-Supervised Mode (PlanarNeRF-SS):** Use RANSAC on a highly sparse set of sampled points in each iteration to estimate local plane instances [S1].
    *   **Similarity Check:** For a new plane parameter vector $p_{new}$, compute similarity to each existing bank vector $p_{bank}$ using the points-to-plane distance metric [S1]:
        $$ \text{dist}(p_1, p_2) = 1 - \frac{1}{n} \sum_{j=1}^n \frac{n_{x1} x_j + n_{y1} y_j + n_{z1} z_j - d_1}{\|n_1\|} $$
        where $p_1 = [n_1, d_1]^T$ represents the plane, and $PO_2 = \{p_j\}$ are points belonging to the other plane instance $p_2$ [S1].
    *   **Update or Add:**
        *   If $\text{dist}(p_{new}, p_{bank}) < \tau_{dist}$, return the index of $p_{bank}$ as the label for the sampled points belonging to $p_{new}$ [S1].
        *   Update the bank's plane parameters using EMA: $p_{bank} = \psi p_{new} + (1 - \psi) p_{bank}$ [S1]. Note: Before EMA update, ensure offset values satisfy $d \ge 0$ [S1].
        *   If no similar plane is found, add $p_{new}$ to the bank [S1].
    *   **Supervised Mode (PlanarNeRF-S):** Use provided 2D plane annotations to generate labels $y_c = \mathbb{1}\{c=k\}$ [S1].
6.  **Loss Computation:** Compute losses for color, depth, and plane rendering based on the rendered outputs and ground truth (or generated labels) [S1].
7.  **Optimization:** Update network parameters [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_weight(sdf_val, truncation_threshold):
    sigma = sigmoid(sdf_val)
    denom = sigma - truncation_threshold
    return (sdf_val - truncation_threshold) / denom

def points_to_plane_distance(plane_params, points):
    nx, ny, nz, d = plane_params
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    if norm < 1e-8:
        return 1.0
    distances = (nx * points[:, 0] + ny * points[:, 1] + nz * points[:, 2] - d) / norm
    return 1.0 - np.mean(distances)

def fit_plane_ransac(sparse_points, iterations=1000, threshold=0.05):
    best_inliers = 0
    best_params = np.array([0.0, 0.0, 1.0, 0.0])
    for _ in range(iterations):
        idx = np.random.choice(len(sparse_points), 3, replace=False)
        p1, p2, p3 = sparse_points[idx]
        normal = np.cross(p2 - p1, p3 - p1)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        d = np.dot(normal, p1)
        if d < 0:
            normal = -normal
            d = -d
        inliers = np.abs(sparse_points[:, 0]*normal[0] + sparse_points[:, 1]*normal[1] + sparse_points[:, 2]*normal[2] - d) < threshold
        if np.sum(inliers) > best_inliers:
            best_inliers = np.sum(inliers)
            best_params = np.concatenate([normal, [d]])
    return best_params

def planarnerf_step(ray_origins, ray_directions, t_vals, rgb_gt, depth_gt, bank, tau_dist=0.1, psi=0.999, M=768, tr=0.0, mode='SS'):
    # 1. Sample points along rays
    points = ray_origins[:, None, :] + t_vals[None, :, None] * ray_directions[:, None, :]
    num_rays, num_samples, _ = points.shape

    # 2. Forward pass through MLPs
    # SDF MLP takes 3D coordinates directly
    sdf_values = sdf_mlp(points)
    sdf_features = sdf_mlp.get_features(points)

    # Color and Plane MLPs share input: one-blob encoded 3D coordinates + SDF features
    color_output = color_mlp(points, sdf_features)
    plane_output = plane_mlp(points, sdf_features)

    # 3. Compute weights
    weights = compute_weight(sdf_values, tr)
    weights = np.clip(weights, 0, 1)

    # 4. Render outputs
    w_sum = np.sum(weights, axis=1, keepdims=True) + 1e-8
    color_rendered = (1.0 / M) * (np.sum(weights[:, :, None] * color_output, axis=1) / w_sum)
    depth_rendered = (1.0 / M) * (np.sum(weights * points[:, :, 2], axis=1) / np.sum(weights, axis=1))
    plane_rendered = (1.0 / M) * (np.sum(weights[:, :, None] * plane_output, axis=1) / w_sum)

    # 5. Plane Instance Tracking (Global Memory Bank)
    if mode == 'SS':
        sparse_pts = points[::10].reshape(-1, 3)
        new_plane_params = fit_plane_ransac(sparse_pts)
    else:
        new_plane_params = np.array([0.0, 0.0, 1.0, 0.0])

    best_idx = -1
    min_dist = tau_dist + 1.0
    for i, bank_plane in enumerate(bank):
        dist = points_to_plane_distance(bank_plane, points[0])
        if dist < min_dist:
            min_dist = dist
            best_idx = i

    if best_idx != -1:
        bank[best_idx][3] = max(0.0, bank[best_idx][3])
        new_plane_params[3] = max(0.0, new_plane_params[3])
        bank[best_idx] = psi * new_plane_params + (1 - psi) * bank[best_idx]
        plane_target = np.zeros(len(bank))
        plane_target[best_idx] = 1.0
    else:
        bank.append(new_plane_params)
        plane_target = np.zeros(len(bank))
        plane_target[-1] = 1.0

    # 6. Compute Losses
    color_loss = np.mean((color_rendered - rgb_gt) ** 2)
    depth_loss = np.mean((depth_rendered - depth_gt) ** 2)
    plane_loss = np.mean((plane_rendered - plane_target) ** 2)
    total_loss = color_loss + depth_loss + plane_loss

    # 7. Optimization
    # Block gradients from plane branch to SDF branch [G]
    return bank, total_loss
```

## Operating characteristics
*   **Time Complexity:** Training time is slower than pure inference of offline-trained models [S1]. SDF and color rendering takes around 180ms per step; self-supervised plane estimation and plane rendering learning takes around 148ms per step [S1].
*   **Memory Complexity:** Low GPU memory consumption compared to other baselines like PlanarRecon [S1].
*   **Strengths:** Maintains high-quality performance across diverse indoor rooms; generates plane instance segmentation highly close to ground truth in supervised mode; high-standard segmentation quality in self-supervised mode without annotations [S1].
*   **Limitations:** Slower than offline inference methods; sensitive to noise if incorrect similarity measures are used [S1].
*   **When to use:** Online 3D plane detection from monocular RGB-D sequences where consistent plane tracking and instance segmentation are required [S1].
*   **When not to use:** When offline inference speed is critical and pre-trained models are acceptable, as this method is slower than pure inference of offline-trained models [S1].

## Background
PlanarNeRF was introduced by Zheng Chen et al. in 2024/2025 [S1]. It builds on the neural radiance field (NeRF) representation to enhance 3D plane detection with concurrent appearance and geometry knowledge [S1]. It addresses the limitation of prior methods that were restricted to 2D segment recovery or simplifying 3D structures [S1]. The method is evaluated on ScanNetv2, Replica, and Synthetic scenes from NeuralRGBD datasets [S1].

## Sources
[S1] PlanarNeRF: Online Learning of Planar Primitives with Neural Radiance Fields, https://doi.org/10.1109/icra55743.2025.11128604, fetched 2026-10-29
