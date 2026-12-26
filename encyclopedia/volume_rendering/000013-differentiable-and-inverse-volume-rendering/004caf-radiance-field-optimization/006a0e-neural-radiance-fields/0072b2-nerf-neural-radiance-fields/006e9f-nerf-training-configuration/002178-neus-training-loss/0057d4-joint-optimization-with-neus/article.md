# Joint Optimization with NeuS

Also called: NeuS-based reconstruction

## Overview
A framework for neural surface reconstruction that jointly optimizes camera poses and a neural implicit surface (SDF) by integrating photometric, geometric, and multi-view consistency losses into the NeuS architecture [S1]. It distinguishes itself from standard NeuS by explicitly handling outlier correspondences through a dual-network color loss strategy and by employing Intersection-of-Union (IoU) and re-projection losses to enforce geometric consistency across views, addressing the shape-radiance ambiguity that often causes standard methods to overfit to outliers [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images $\{I_i\}$, initial camera poses $\{(R_i, t_i)\}$, and matched keypoints $\{k_{p_i}\}$ between image pairs [S1].
*   **Outputs:** Optimized camera poses, a signed distance field (SDF) $f(\mathbf{x})$, and a color field [S1].

**Data Structures:**
*   **Color Networks:** Two networks are used:
    *   $C_o$: Original color network, taking geometry features and viewing direction as input [S1].
    *   $C_n$: Detached color network, taking only geometry features (no viewing direction) [S1]. Gradients from $L_{color}(C_n)$ backpropagate only to $C_n$ [S1].
*   **Sampling:** Points $\mathbf{p}_i$ are sampled along rays using a Mixture of Gaussians (MoG) distribution [S1].
*   **Keypoint Representation:** Keypoints are represented as 3D Gaussian distributions $MoG(\mathbf{k}_p)$ for volume intersection calculations [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For each pixel, sample points $\mathbf{p}_i$ along the ray using the MoG distribution defined by the current SDF estimate [S1].
2.  **SDF and Color Prediction:**
    *   Compute the SDF value $f(\mathbf{p}_i)$ and its gradient $\nabla f(\mathbf{p}_i)$ [S1].
    *   Compute opacity $\alpha_i$ and color $\hat{C}_i$ using volume rendering [S1].
    *   Compute color $\hat{C}_n$ using the detached network $C_n$ [S1].
3.  **Loss Calculation:** Compute the components of the total loss $L$ (see Formulas below) [S1].
4.  **Pose and Network Update:**
    *   **Inlier-Inlier Pairs:** Jointly optimize camera poses and network parameters (SDF, $C_o$, $C_n$) [S1].
    *   **Outlier-Outlier Pairs:** Bypass optimization (no gradients applied) [S1].
    *   **Inlier-Outlier Pairs:** Fix the inlier's pose and the NeuS backbone; optimize only the outlier's pose [S1].
5.  **Confidence Update:** Update confidence scores based on PSNR discrepancies between $C_o$ and $C_n$ to filter outliers [S1].

**Formulas:**
The total loss is defined as [S1]:
$$ L = L_{NSR} + \alpha L_{iou} + \beta L_{rep} $$

Where $L_{NSR}$ is the NeuS-based reconstruction loss [S1]:
$$ L_{NSR} = L_{color}(C_o) + L_{color}(C_n) + \lambda L_{reg} $$

*   **Photometric Loss ($L_{color}$):**
    $$ L_{color} = \|\hat{C} - C\|_2^2 $$
    where $\hat{C}$ is the rendered color from volume rendering and $C$ is the ground truth color [S1].

*   **Eikonal Regularization ($L_{reg}$):**
    $$ L_{reg} = \frac{1}{k} \sum_{i=1}^k (\|\nabla f(\mathbf{p}_i)\|_2^2 - 1)^2 $$
    where $f(\mathbf{p}_i)$ is the distance estimate for sampled point $\mathbf{p}_i$ [S1].

*   **Intersection-of-Union Loss ($L_{iou}$):**
    Given matched keypoints $\mathbf{k}_{p_i}$ and $\mathbf{k}_{p_j}$ from images $I_i$ and $I_j$:
    $$ I = MoG(\mathbf{k}_{p_i}) \cdot MoG(\mathbf{k}_{p_j}) $$
    $$ U = MoG(\mathbf{k}_{p_i}) + MoG(\mathbf{k}_{p_j}) - I $$
    $$ L_{iou} = 1 - \frac{I}{U} $$
    where $MoG(\cdot)$ is the mixture of Gaussians for sampling points along the ray [S1].

*   **Re-projection Loss ($L_{rep}$):**
    Approximate the depth $d_i$ of $\mathbf{k}_{p_i}$ by selecting the point with maximal weight [S1]. Let $\mathbf{k}'_{p_i}$ be the re-projected point of $\mathbf{k}_{p_i}$ into image $I_j$ [S1].
    $$ L_{rep} = L_\delta(\mathbf{k}'_{p_i}, \mathbf{k}_{p_j}) $$
    where $L_\delta$ is the Huber loss [S1].

**Parameters:**
*   $\lambda$: Weight for $L_{reg}$, set to 0.1 [S1].
*   $\alpha$: Weight for $L_{iou}$, set to 0.2 [S1].
*   $\beta$: Weight for $L_{rep}$, set to 0.001 [S1].
*   $\tau$: Threshold for scene graph sparsification (e.g., 70 for SG-NeRF, 45 for DTU) [S1].
*   $\tau_1$: Inlier-outlier threshold for PSNR discrepancy (e.g., 9) [S1].
*   $N_p$: Number of particles for Monte Carlo re-localization, set to 24 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_pdf(x, mu=0.0, sigma=1.0):
    return (1.0 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((x - mu) / sigma) ** 2)

def volume_render(pts, colors, sdf_net):
    sigmas = [1.0 - math.exp(-sdf_net(p) * 0.1) for p in pts]
    Ts = [1.0]
    for s in sigmas[:-1]:
        Ts.append(Ts[-1] * (1.0 - s))
    return sum(t * c for t, c in zip(Ts, colors))

def huber_loss(a, b, delta=1.0):
    diff = abs(a - b)
    return diff if diff >= delta else 0.5 * diff ** 2

def generate_ray_from_pose(pose, keypoint):
    return (pose.origin + keypoint * pose.direction, pose.direction)

def sample_along_ray(ray, num_samples=256):
    return [ray.origin + ray.direction * t for t in linspace(ray.t_near, ray.t_far, num_samples)]

def compute_view_dirs(pts, pose):
    return [normalize(p - pose.origin) for p in pts]

def get_pixel_color(image, keypoint):
    return image[keypoint.y][keypoint.x]

def compute_render_weights(pts, colors, sdf_net):
    sigmas = [1.0 - math.exp(-sdf_net(p) * 0.1) for p in pts]
    Ts = [1.0]
    for s in sigmas[:-1]:
        Ts.append(Ts[-1] * (1.0 - s))
    return [t * s for t, s in zip(Ts, sigmas)]

def reproject_to_image(keypoint, pose_from, depth, pose_to):
    return project_3d_to_2d(keypoint * depth, pose_from, pose_to)

def pair_type(i, j):
    return "inlier-inlier" # Classification based on PSNR discrepancy thresholds

def joint_optimization_step(images, poses, keypoint_pairs, sdf_net, color_net_o, color_net_n, lambda_p, alpha_p, beta_p):
    total_loss = 0.0
    l_color_o = 0.0
    l_color_n = 0.0
    l_reg = 0.0
    l_iou = 0.0
    l_rep = 0.0

    for i, j, k_pi, k_pj in keypoint_pairs:
        ray_o = generate_ray_from_pose(poses[i], k_pi)
        ray_j = generate_ray_from_pose(poses[j], k_pj)
        pts_o = sample_along_ray(ray_o, num_samples=256)
        pts_j = sample_along_ray(ray_j, num_samples=256)

        feat_o, view_o = sdf_net(pts_o), compute_view_dirs(pts_o, poses[i])
        col_o = color_net_o(feat_o, view_o)
        render_o = volume_render(pts_o, col_o, sdf_net)
        gt_o = get_pixel_color(images[i], k_pi)
        l_color_o += sum((render_o - gt_o) ** 2)

        feat_n = sdf_net(pts_o)
        col_n = color_net_n(feat_n)
        render_n = volume_render(pts_o, col_n, sdf_net)
        l_color_n += sum((render_n - gt_o) ** 2)

        grad_f = compute_gradient(sdf_net, pts_o)
        l_reg += sum((math.sqrt(sum(g**2 for g in grad_f)) ** 2 - 1) ** 2) / len(pts_o)

        iou_vol = sum(gaussian_pdf(k_pi) * gaussian_pdf(k_pj))
        union_vol = sum(gaussian_pdf(k_pi) + gaussian_pdf(k_pj) - gaussian_pdf(k_pi) * gaussian_pdf(k_pj))
        l_iou += 1.0 - iou_vol / union_vol

        weights = compute_render_weights(pts_o, col_o, sdf_net)
        depth_i = pts_o[weights.index(max(weights))]
        k_pi_reproj = reproject_to_image(k_pi, poses[i], depth_i, poses[j])
        l_rep += huber_loss(k_pi_reproj, k_pj)

    l_nsr = l_color_o + l_color_n + lambda_p * l_reg
    total_loss = l_nsr + alpha_p * l_iou + beta_p * l_rep

    if pair_type(i, j) == "inlier-inlier":
        apply_gradients(total_loss)
    elif pair_type(i, j) == "outlier-outlier":
        pass # Bypass optimization
    elif pair_type(i, j) == "inlier-outlier":
        # Fix inlier pose and backbone, optimize only outlier pose
        pass

    return total_loss
```

**Edge Cases and Pitfalls:**
*   **Shape-Radiance Ambiguity:** Outliers may exhibit higher PSNR than inliers, leading to incorrect sampling [S1]. Mitigated by using the detached network $C_n$ and comparing PSNR discrepancies [S1].
*   **Epipolar Loss Invariance:** Epipolar loss is invariant to the scale of the translation part, making it less reliable for scene geometry than re-projection loss [S1].
*   **Precision:** The Huber loss $L_\delta$ is used for re-projection to handle large errors robustly [S1].

## Operating characteristics
*   **Time Complexity:** The method runs for 150k iterations on the SG-NeRF dataset (average 13 hours) and 300k iterations on the DTU dataset (average 22 hours) on NVIDIA RTX 3090 GPUs [S1].
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Handles outliers effectively by bypassing outlier-outlier pairs and optimizing only outlier poses in inlier-outlier pairs [S1]. Re-projection loss is more reliable to scene geometry than epipolar loss [S1].
*   **Limitations:** Requires matched keypoints and careful threshold tuning for scene graph sparsification [S1].
*   **When to use:** When robustness to outlier correspondences is critical and high-quality mesh reconstruction is required [S1].

## Background
The method is built upon the NeuS framework [S1]. It addresses limitations in standard neural surface reconstruction where shape-radiance ambiguity leads to overfitting on outliers [S1]. The IoU loss was originally proposed by SG-NeRF [S1], and the re-projection loss is cited from [S1]. The approach was validated on the SG-NeRF and DTU datasets [S1].

## Sources
[S1] Robust SG-NeRF: Robust Scene Graph Aided Neural Surface Reconstruction, https://arxiv.org/abs/2411.13620v1, fetched 2026-10-26
