# Panoptic Neural Fields

Also called: MARS, PNF / LANe / MARS, Panoptic Neural Fields (PNF) Model Architecture, Panoptic Neural Fields (PNF) Rendering & Compositing

## Overview
Panoptic Neural Fields (PNF) is a method that decomposes a dynamic 3D scene into distinct "things" (moving objects) and "stuff" (static background), representing each with separate neural radiance fields [S1, S2]. Unlike shared-MLP approaches that use latent codes for instances, PNF assigns a dedicated MLP to each object instance, enabling explicit modeling of dynamic, rigid objects and their specific appearances [S2]. It builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by extending the output to include semantic and instance labels, and composites these fields using bounding box intersections [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of RGB images, camera poses, 2D semantic segmentations (predicted via off-the-shelf algorithms), and 3D object detections (oriented bounding boxes and categories) [S2]. No 3D supervision or ground-truth semantic labels are required during training [S2].
*   **Outputs:** A panoptic-radiance field queryable for color, density, semantic label, and instance label at any 3D point $\mathbf{x} \in \mathbb{R}^3$, viewing direction $\mathbf{d} \in S^2$, and time $t \in \mathbb{R}$ [S2].

**Data Structures:**
1.  **Stuff Field:** A single MLP (or two for large scenes: foreground/background) representing the static background [S1, S2].
    *   **Architecture:** 8 hidden layers, width 256 [S2].
    *   **Inputs:** Position $\mathbf{x}$, view direction $\mathbf{d}$.
    *   **Outputs:** Density $\sigma$, color $\mathbf{c}$, semantic logits $\mathbf{s}$ [S2].
2.  **Thing Fields:** A set of MLPs, one per detected object instance $k$ [S2].
    *   **Architecture:** 4 hidden layers, width 128 [S2].
    *   **Inputs:** Object coordinates $\mathbf{x}'$ (transformed from world), view direction $\mathbf{d}$.
    *   **Outputs:** Density $\sigma$, color $\mathbf{c}$, semantic logits $\mathbf{s}$, instance ID [S2].
3.  **Object Tracks:** For each object $k$, a track $T_k$ parameterized by discrete timestamps.
    *   **Parameters:** Rotation matrix $\mathbf{R} \in \mathbb{R}^{3 \times 3}$, translation vector $\mathbf{t} \in \mathbb{R}^3$, and time-invariant box extent $\mathbf{s} \in \mathbb{R}^3$ [S2].
    *   **Interpolation:** For arbitrary time $t$, the transformation is interpolated from discrete track steps [S2].

**Positional Encoding:**
*   **Stuff:** Positional encoding with $L=10$ frequencies for position coordinates [S2].
*   **Things:** Positional encoding with $L=6$ frequencies for position coordinates in object space [S2].
*   **View Direction:** $L=2$ frequencies, gradually activated over optimization [S2].

**Rendering Formula:**
The panoptic-radiance field aggregates contributions from bounding boxes and the stuff field. For color $\mathbf{c}$:
$$
\mathbf{c}(\mathbf{x} | \theta) = \mathbb{1}_S(\mathbf{x}) \mathbf{c}_s(\mathbf{x} | \theta) + \sum_k \mathbf{c}_k(T_k^{-1} \mathbf{x} | \theta)
$$
where $\mathbb{1}_S(\mathbf{x}) = 1$ if $\mathbf{x}$ intersects no bounding boxes, $\mathbf{c}_s$ is the stuff color field, and $\mathbf{c}_k$ is the thing color field [S2]. For other fields (density, semantic, instance), substitute $\mathbf{c}$ with the respective function [S2].

**Training Steps:**
1.  **Initialization:**
    *   Predict camera poses, 2D semantic segmentations, and 3D object bounding boxes using off-the-shelf algorithms [S2].
    *   Initialize Thing MLP weights using category-specific meta-learned initialization (via FedAvg on ShapeNet data) or biased density initialization [S2].
    *   Initialize Stuff MLP weights [S2].
2.  **Optimization Loop:**
    *   Sample rays from input images [S2].
    *   For each ray, sample points. Determine if points lie inside any object bounding boxes [S2].
    *   Query Thing MLPs for points inside boxes (transforming coordinates via $T_k$) and Stuff MLP for points outside [S2].
    *   Render color and semantic logits via volume rendering [S2].
    *   Compute Loss:
        *   Photometric Loss: Mean Squared Error (MSE) between rendered and input RGB [S2].
        *   Semantic Loss: Softmax cross-entropy between rendered semantic probabilities and predicted 2D semantic labels [S2].
        *   Total Loss: $\mathcal{L}_{total} = \mathcal{L}_{color} + \lambda \mathcal{L}_{sem}$, where $\lambda < 1$ scales down semantic loss to prevent dominance [S2].
    *   Update parameters:
        *   MLP weights using Adam optimizer [S2].
        *   Object track parameters ($\mathbf{R}, \mathbf{t}$) using Adam [S2].
        *   **Orthogonalization:** After each gradient step for rotation $\mathbf{R}$, apply SVD to project back onto SO(3) [S2].
3.  **Inference:**
    *   Render novel views by volume rendering the composed field [S2].
    *   Render depth by over-compositing point depths along rays with opacity values [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_frequencies):
    """Standard NeRF positional encoding."""
    x_enc = []
    for i in range(num_frequencies):
        freq = 2.0 ** i * np.pi
        x_enc.append(np.sin(freq * x))
        x_enc.append(np.cos(freq * x))
    return np.concatenate(x_enc)

def interpolate_track(track, time):
    """Linear interpolation of track translation and rotation at arbitrary time."""
    idx = np.searchsorted(track.timestamps, time)
    t_frac = (time - track.timestamps[idx-1]) / (track.timestamps[idx] - track.timestamps[idx-1])
    R = track.rotations[idx-1] + t_frac * (track.rotations[idx] - track.rotations[idx-1])
    t = track.translations[idx-1] + t_frac * (track.translations[idx] - track.translations[idx-1])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

def check_obb_intersection(point, track, time):
    """Check if point lies inside the oriented bounding box at given time."""
    T = interpolate_track(track, time)
    T_inv = np.linalg.inv(T)
    point_local = T_inv[:3, :3].T @ (point - T_inv[:3, 3])
    return np.all(np.abs(point_local) <= track.extent)

def softmax(logits):
    """Numerically stable softmax."""
    e = np.exp(logits - np.max(logits))
    return e / np.sum(e)

def mse_loss(pred, target):
    return np.mean((pred - target) ** 2)

def cross_entropy_loss(pred_probs, target_probs):
    return -np.sum(target_probs * np.log(pred_probs + 1e-8))

def render_ray(ray_origin, ray_direction, time, stuff_mlp, thing_mpls, tracks, step=0.5, max_dist=100.0, num_classes=10):
    """Volume render a single ray through the panoptic field."""
    t_vals = np.arange(0, max_dist, step)
    num_samples = len(t_vals)
    delta = step

    accumulated_transmittance = 1.0
    rendered_color = np.zeros(3)
    rendered_semantics = np.zeros(num_classes)
    rendered_depth = 0.0

    for i in range(num_samples):
        point = ray_origin + ray_direction * t_vals[i]

        hit_thing = None
        for k, track in enumerate(tracks):
            if check_obb_intersection(point, track, time):
                hit_thing = k
                break

        if hit_thing is not None:
            sigma, color, sem_logits = thing_mpls[hit_thing](
                positional_encoding(point, num_frequencies=6),
                positional_encoding(ray_direction, num_frequencies=2)
            )
        else:
            sigma, color, sem_logits = stuff_mlp(
                positional_encoding(point, num_frequencies=10),
                positional_encoding(ray_direction, num_frequencies=2)
            )

        alpha = 1.0 - np.exp(-sigma * delta)
        weight = accumulated_transmittance * alpha

        rendered_color += weight * color
        rendered_semantics += weight * softmax(sem_logits)
        rendered_depth += weight * t_vals[i]

        accumulated_transmittance *= (1.0 - alpha)

        if accumulated_transmittance < 1e-4:
            break

    return rendered_color, rendered_semantics, rendered_depth

def train_step(batch, stuff_mlp, thing_mpls, tracks, optimizer, lambda_sem=0.1):
    """Single training step with SVD orthogonalization."""
    optimizer.zero_grad()
    total_loss = 0.0
    
    for ray_origin, ray_direction, gt_color, gt_semantics in batch:
        pred_color, pred_semantics, _ = render_ray(
            ray_origin, ray_direction, time, stuff_mlp, thing_mpls, tracks
        )
        
        color_loss = mse_loss(pred_color, gt_color)
        sem_loss = cross_entropy_loss(softmax(pred_semantics), gt_semantics)
        loss = color_loss + lambda_sem * sem_loss
        total_loss += loss
    
    total_loss.backward()
    optimizer.step()
    
    for track in tracks:
        U, S, Vt = np.linalg.svd(track.R)
        track.R = U @ Vt
        
    return total_loss.item()
```

**Edge Cases and Pitfalls:**
*   **Rotation Optimization:** Optimizing rotation matrices requires maintaining orthogonality; after each gradient descent step, orthogonalize $\mathbf{R}$ using SVD to project it back onto SO(3) [S2].
*   **Detection Errors:** The framework does not handle missing/duplicate detections, incorrect class predictions, or deformable objects [S2].
*   **Light Transport:** Does not model complex light transport effects such as shadowing under object motion [S2].
*   **Compute Intensity:** The method is compute-intensive and currently limited to offline applications [S2].

## Operating characteristics
*   **Time Complexity:** Compute-intensive due to separate MLPs per object and volume rendering [S2]. Outperforms NSG by 10x fewer FLOPs in instance MLPs due to smaller size and meta-learning priors [S2].
*   **Memory Complexity:** Higher than shared-MLP methods due to storing multiple MLPs, but smaller per-instance MLPs mitigate this [S2].
*   **Strengths:** Handles dynamic scenes with multiple moving objects; explicit instance representation allows scene editing (removing/adding objects); state-of-the-art panoptic segmentation on dynamic scenes (+9.2 mIoU over SemanticNeRF) [S2].
*   **Limitations:** Does not handle deformable objects; limited to rigid moving objects; compute-intensive (offline applications only); does not handle complex light transport (shadows); sensitive to detection errors (missing/duplicate boxes, incorrect classes) [S2].
*   **When to use:** Novel view synthesis, 2D panoptic segmentation, 3D scene editing, and multiview depth prediction on dynamic scenes with rigid objects [S2].
*   **When not to use:** Real-time applications; scenes with deformable objects; scenes with complex lighting/shadowing under motion; scenes with poor object detection/tracking [S2].

## Background
Panoptic Neural Fields (PNF) was introduced by Google Research, Georgia Tech, Simon Fraser University, and Stanford University in May 2022 [S2]. It addresses the limitations of previous object-aware frameworks that shared MLPs for multiple objects, limiting instance-specific reproduction [S2]. It builds on NeRF [37] and SemanticNeRF [70], extending them to be object-aware and dynamic [S2]. Evaluated on KITTI and KITTI-360 datasets [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Panoptic Neural Fields: A Semantic Object-Aware Neural Scene Representation, https://doi.org/10.1109/cvpr52688.2022.01253, fetched 2026-10-26
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
