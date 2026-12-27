# On-the-Fly GS Progressive Training

Also called: On-the-Fly Gaussian Splatting

## Overview
On-the-Fly GS Progressive Training is a method for incrementally optimizing a 3D Gaussian Splatting (3DGS) field as new images are acquired in real-time, addressing the problem of overfitting and computational bottlenecks in sequential scene reconstruction [S1]. It distinguishes itself from offline training methods by integrating On-the-Fly SfM pose updates with a hierarchical image weighting scheme and load-balancing loss to ensure rapid convergence on new regions without degrading previously learned geometry [S1].

## How it works
The method structures training into three phases: Initial 3DGS Training, Progressive 3DGS Training, and Final Optimization [S1].

### Inputs and Outputs
**Inputs:**
*   Sequence of incoming RGB images.
*   Camera intrinsics.
*   Initial sparse point cloud and poses from On-the-Fly SfM for the first $N_0$ images [S1].

**Outputs:**
*   Optimized 3D Gaussian field (positions, covariances, opacities, spherical harmonics coefficients) [G].
*   Updated camera poses [S1].

### Data Structures
*   **3DGS Field:** Standard 3DGS representation containing $N$ Gaussians [G].
*   **Sparse Point Cloud:** A set of 3D points $\mathbf{P}$ derived from SfM, used for initializing new Gaussians [S1].
*   **Search Tree:** A spatial index (e.g., KD-Tree) built on the existing sparse point cloud $\mathbf{P}$ to query distances for new points [S1].
*   **Image Overlap Matrix $M$:** $M_{i,j}$ stores the number of matched feature points between image $i$ and image $j$ [S1].
*   **Gaussian Count per Pixel $G_p$:** For a given image, the number of Gaussians splatting onto pixel $p$ [S1].

### Parameters
*   $N_0$: Number of initial images for Phase 1. Typical value: 30 [S1].
*   Initial training iterations for Phase 1. Typical value: 2,000 [S1].
*   $T_I$: Total training iterations performed for each new fly-in image in Phase 2. Typical value: 200 [S1].
*   $N_m$: Number of top-weighted images selected as key training targets for local optimization. Typical value: 10 [S1].
*   $T_a$: Predefined parameter representing iterations required for satisfactory rendering quality. Typical value: 200 [S1].
*   $\eta^0$: Initial learning rate. Typical value: $1.6 \times 10^{-4}$ [S1].
*   $\eta^f$: Final learning rate. Typical value: $1.6 \times 10^{-6}$ [S1].
*   $\lambda_1$: Weight for $L_1$-Loss. Typical value: 0.47 [S1].
*   $\lambda_{ssim}$: Weight for SSIM-Loss. Typical value: 0.12 [S1].
*   $\lambda_{load}$: Weight for Load-Balancing-Loss. Typical value: 0.41 [S1].

### Steps

#### Phase 1: Initial 3DGS Training
1.  On-the-Fly SfM estimates poses and generates a sparse point cloud for the first $N_0$ images [S1].
2.  Initialize the 3DGS field using the original 3DGS training method on these $N_0$ images [S1].
3.  Limit training to 2,000 iterations to prevent overfitting to the initial small set of images [S1].

#### Phase 2: Progressive 3DGS Training
For each newly acquired image $n$:
1.  **Pose and Point Cloud Update:** On-the-Fly SfM estimates the pose of image $n$ and optimizes poses of neighboring connected images via local Bundle Adjustment (BA), updating the sparse point cloud $\mathbf{P}$ [S1].
2.  **Search Tree Construction:** Construct a search tree for the current sparse point cloud $\mathbf{P}$ [S1].
3.  **New Gaussian Initialization:** Query points from image $n$ against the search tree [S1]. Identify points whose shortest distance to existing points in $\mathbf{P}$ exceeds a predefined threshold [S1]. Classify these as newly added points [S1]. Initialize these points as new Gaussians and append them to the 3DGS field [S1].
4.  **Hierarchical Image Weighting:** Calculate weights for existing images to determine training focus [S1]. Set weight of new image $\omega_{11} = 1$ [S1]. For images $I_{2i}$ with direct overlap ($M_{i,n} \neq 0$), calculate weight:
    $$ \omega_{2i} = M_{i,n} $$
    where $M_{i,n}$ is the number of matched feature points between image $i$ and new image $n$ [S1].
    For images in layer $k$ ($k \ge 3$) with indirect overlap, calculate weight:
    $$ \omega_{ki} = \frac{\sum_{j=1}^{N_{k-1}} \omega_{j}^{(k-1)} \times M_{j,ki}^{(k-1)}}{N_{k-1}} $$
    where $\omega_{j}^{(k-1)}$ is the weight of image $j$ in layer $k-1$, $M_{j,ki}^{(k-1)}$ is the match count between image $j$ and image $i$, and $N_{k-1}$ is the number of images in layer $k-1$ [S1].
5.  **Local & Semi-Global Optimization:** Perform $T_I$ iterations to optimize the field [S1].
    *   **Local Optimization:** Select top $N_m$ images with highest weights as key targets [S1]. For each key image $i$ with weight $\omega_i$, calculate training iterations $T_{im}$:
        $$ T_{im} = \frac{1 - e^{-\omega_i}}{\sum_{j=1}^{N_m} (1 - e^{-\omega_j})} \times T_I $$
        Train image $i$ for $T_{im}$ iterations [S1].
    *   **Semi-Global Optimization:** Distribute the remaining $T_I / 2$ iterations evenly among other images [S1].
6.  **Adaptive Learning Rate:** Update learning rates based on image-specific progress and overlap [S1]. For image $j$ trained for $T_j$ iterations, calculate base learning rate $\eta_j^c$:
    $$ \eta_j^c = (\eta_j^0)^{(1-t_i)} \times (\eta_j^f)^{t_i} $$
    where $t_i = \min(1, T_j / T_a)$ [S1].
    Adjust for overlapping images $I$ (where $M_{i,j} > 0$):
    $$ \eta_j = \frac{\eta_j^c + \sum_{i \in I} M_{i,j} \times \eta_i^c}{N_I + 1} $$
    where $N_I$ is the count of overlapping images [S1].
7.  **Loss Calculation:** Compute total loss using Load-Balancing-Loss [S1]. Record $G_p$, the number of Gaussians associated with pixel $p$ in the current image [S1]. Calculate Load-Balancing-Loss:
    $$ L_{load} = \text{std}(G_p), \quad p \in i $$
    where $\text{std}$ is the standard deviation [S1].
    Total Loss:
    $$ L_{total} = \lambda_1 L_1 + \lambda_{ssim} L_{ssim} + \lambda_{load} L_{load} $$
    where $L_1$ is the L1 reconstruction loss and $L_{ssim}$ is the SSIM loss [S1].
8.  **Gradient Accumulation:** Implement splatting-based parallelism by accumulating gradients per Gaussian instead of per-pixel to eliminate thread contention [S1].

#### Phase 3: Final Optimization
1.  After all images are acquired, perform global Bundle Adjustment (BA) on estimated poses [S1].
2.  Apply rapid additional optimization to the current 3DGS field to improve overall rendering quality [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def on_the_fly_gs_training(image_sequence, initial_poses, initial_cloud, intrinsics):
    # Parameters [S1]
    N0 = 30
    TI = 200
    Nm = 10
    Ta = 200
    eta0 = 1.6e-4
    eta_f = 1.6e-6
    lambda1 = 0.47
    lambda_ssim = 0.12
    lambda_load = 0.41
    
    # Phase 1: Initial Training
    gaussians = initialize_gaussians_from_cloud(initial_cloud, intrinsics)
    poses = initial_poses
    train_3dgs(gaussians, poses, image_sequence[:N0], intrinsics, iterations=2000)
    
    # Phase 2: Progressive Training
    for new_image in image_sequence[N0:]:
        poses, sparse_cloud = update_sfm_and_cloud(poses, sparse_cloud, new_image, intrinsics)
        search_tree = build_kd_tree(sparse_cloud)
        new_points = query_points_exceeding_threshold(new_image.depth_map, search_tree, sparse_cloud, threshold=0.01)
        new_gaussians = initialize_gaussians_from_points(new_points, intrinsics)
        gaussians = gaussians + new_gaussians
        
        M = calculate_overlap_matrix(poses, image_sequence[:len(image_sequence)])
        weights = {new_image.id: 1.0}
        
        direct_overlap_images = [img for img in image_sequence if img.id != new_image.id and M[img.id, new_image.id] > 0]
        for img in direct_overlap_images:
            weights[img.id] = M[img.id, new_image.id]
            
        current_layer_ids = [img.id for img in direct_overlap_images]
        while current_layer_ids:
            next_layer_ids = []
            for img_id in current_layer_ids:
                for other_img in image_sequence:
                    if other_img.id not in weights and M[other_img.id, img_id] > 0:
                        sum_weighted_matches = sum(weights.get(prev_id, 0) * M[prev_id, other_img.id] for prev_id in current_layer_ids)
                        N_prev = len(current_layer_ids)
                        weights[other_img.id] = sum_weighted_matches / N_prev
                        next_layer_ids.append(other_img.id)
            current_layer_ids = next_layer_ids
            
        sorted_images = sorted(image_sequence, key=lambda x: weights.get(x.id, 0), reverse=True)
        key_images = sorted_images[:Nm]
        other_images = sorted_images[Nm:]
        
        total_local_iters = TI / 2
        sum_exp = sum(1 - math.exp(-weights.get(k.id, 0)) for k in key_images)
        for img in key_images:
            omega_i = weights.get(img.id, 0)
            t_im = ((1 - math.exp(-omega_i)) / sum_exp) * total_local_iters if sum_exp > 0 else total_local_iters / Nm
            t_i = min(1, t_im / Ta)
            eta_j_c = (eta0 ** (1 - t_i)) * (eta_f ** t_i)
            overlapping_imgs = [k for k in image_sequence if k.id != img.id and M[k.id, img.id] > 0]
            N_I = len(overlapping_imgs)
            sum_overlap_eta = sum(M[k.id, img.id] * (eta0 ** (1 - min(1, t_im/Ta))) * (eta_f ** min(1, t_im/Ta)) for k in overlapping_imgs)
            eta_j = (eta_j_c + sum_overlap_eta) / (N_I + 1)
            train_3dgs(gaussians, poses, [img], intrinsics, iterations=t_im, learning_rate=eta_j)
            
        semi_global_iters = TI / 2
        if other_images:
            iters_per_img = semi_global_iters / len(other_images)
            for img in other_images:
                eta_j = (eta0 ** (1 - min(1, iters_per_img/Ta))) * (eta_f ** min(1, iters_per_img/Ta))
                train_3dgs(gaussians, poses, [img], intrinsics, iterations=iters_per_img, learning_rate=eta_j)
                
    # Phase 3: Final Optimization
    poses = global_bundle_adjustment(poses, gaussians, image_sequence, intrinsics)
    train_3dgs(gaussians, poses, image_sequence, intrinsics, iterations=1000)
    return gaussians, poses

def initialize_gaussians_from_cloud(cloud, intrinsics):
    # Initialize Gaussian parameters from SfM points [G]
    return [Gaussian(p) for p in cloud]

def update_sfm_and_cloud(poses, cloud, new_image, intrinsics):
    # On-the-Fly SfM updates poses and refines sparse point cloud [S1]
    # Implementation depends on specific SfM pipeline
    return new_poses, new_cloud

def build_kd_tree(points):
    # Standard KD-Tree construction [G]
    return KDTree(points)

def query_points_exceeding_threshold(depth_map, tree, existing_cloud, threshold):
    # Project depth map to 3D, query tree, return points with dist > threshold [S1]
    projected_points = project_depth_to_3d(depth_map)
    new_points = []
    for p in projected_points:
        if tree.query(p)[1] > threshold:
            new_points.append(p)
    return new_points

def initialize_gaussians_from_points(points, intrinsics):
    # Initialize new Gaussians from points [S1]
    return [Gaussian(p) for p in points]

def calculate_overlap_matrix(poses, images):
    # Calculate feature matches between image pairs [S1]
    M = np.zeros((len(images), len(images)))
    for i, img_i in enumerate(images):
        for j, img_j in enumerate(images):
            M[i, j] = count_feature_matches(img_i, img_j)
    return M

def train_3dgs(gaussians, poses, images, intrinsics, iterations, learning_rate=1e-4):
    for _ in range(iterations):
        rendered_images = render_gaussians(gaussians, poses, images, intrinsics)
        L1 = calculate_l1_loss(rendered_images, images)
        Lssim = calculate_ssim_loss(rendered_images, images)
        Lload = 0
        for img in images:
            G_p = get_gaussian_counts_per_pixel(gaussians, img, intrinsics)
            Lload += np.std(G_p)
        Lload /= len(images)
        L_total = lambda1 * L1 + lambda_ssim * Lssim + lambda_load * Lload
        gradients = compute_gradients_per_gaussian(gaussians, L_total)
        update_gaussians(gaussians, gradients, learning_rate)

def render_gaussians(gaussians, poses, images, intrinsics):
    # Differentiable rasterization of Gaussians [G]
    return [Rasterize(g, p, cam) for g, p, cam in zip(gaussians, poses, images)]

def calculate_l1_loss(rendered, targets):
    return np.mean(np.abs(rendered - targets))

def calculate_ssim_loss(rendered, targets):
    # Standard SSIM calculation [G]
    return 1 - ssim(rendered, targets)

def get_gaussian_counts_per_pixel(gaussians, image, intrinsics):
    # Count Gaussians splatting to each pixel [S1]
    counts = np.zeros(image.resolution)
    for g in gaussians:
        pixels = project_gaussian_to_pixels(g, image, intrinsics)
        for p in pixels:
            counts[p] += 1
    return counts

def compute_gradients_per_gaussian(gaussians, loss):
    # Backpropagate loss to Gaussian parameters [G]
    loss.backward()
    return gaussians.grad

def update_gaussians(gaussians, gradients, lr):
    # SGD update step [G]
    for g in gaussians:
        g -= lr * gradients[g]

def global_bundle_adjustment(poses, gaussians, images, intrinsics):
    # Global BA on estimated poses [S1]
    return optimized_poses
```

### Edge Cases and Pitfalls
*   **Overfitting in Phase 1:** Training too long on the initial $N_0$ images can cause the field to overfit to the sparse initial geometry. Strict iteration limits (2,000) are required [S1].
*   **Learning Rate Inconsistency:** If learning rates are not adapted per image, local quality inconsistencies may arise in the 3DGS field. The adaptive scheme considers overlapping images to mitigate this [S1].
*   **Gaussian Accumulation:** Without Load-Balancing-Loss, Gaussians may accumulate abnormally in specific regions, increasing training time and memory usage. The loss term $L_{load}$ prevents this [S1].

## Operating characteristics
*   **Time Complexity:** Training time per new image is constant, approximately $T_I$ iterations (200) [S1]. This allows near real-time optimization as the scene grows [S1].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians, which increases with the number of images. Load-balancing loss helps reduce the total number of Gaussians [S1].
*   **Performance:** On RTX 4090 GPU, the method achieves near real-time optimization [S1].
*   **Strengths:** Rapid convergence on new regions, prevents overfitting to initial images, reduces total Gaussian count via load balancing, and accelerates training via splatting-based parallelism [S1].
*   **Limitations:** Requires On-the-Fly SfM for pose estimation and sparse point cloud generation [S1]. Performance depends on the quality of feature matching for overlap calculation [S1].

## Background
On-the-Fly GS Progressive Training was proposed in the paper "Gaussian On-the-Fly Splatting: A Progressive Framework for Robust Near Real-Time 3DGS Optimization" [S1]. It builds on the original 3DGS method and integrates concepts from On-the-Fly SfM [S1]. The method addresses the limitations of offline 3DGS training, which is computationally expensive and prone to overfitting when applied to sequential data [S1]. It also incorporates gradient accumulation strategies from Taming 3DGS to improve parallel efficiency [S1].

## Sources
[S1] Gaussian On-the-Fly Splatting: A Progressive Framework for Robust Near Real-Time 3DGS Optimization, https://doi.org/10.1109/lra.2025.3632729, fetched 2026-10-30
