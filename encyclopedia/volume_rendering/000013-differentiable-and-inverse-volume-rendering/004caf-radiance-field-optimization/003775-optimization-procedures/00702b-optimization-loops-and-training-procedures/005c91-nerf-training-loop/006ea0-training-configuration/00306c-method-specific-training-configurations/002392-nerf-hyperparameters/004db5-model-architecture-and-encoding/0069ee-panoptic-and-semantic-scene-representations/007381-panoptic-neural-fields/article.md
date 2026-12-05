# Panoptic Neural Fields

Also called: MARS, PNF / LANe / MARS, Panoptic Neural Fields (PNF) Model Architecture, Panoptic Neural Fields (PNF) Rendering & Compositing

## Overview
Panoptic Neural Fields (PNF) is an object-aware neural scene representation that decomposes a dynamic 3D scene into distinct "things" (moving objects) and "stuff" (static background), representing each with separate MLP-based neural functions [S2]. Unlike sibling methods like [Panoptic Radiance Field](15849-panoptic-radiance-field.md) or [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md) which often share MLPs or lack dynamic object handling, PNF assigns a dedicated, instance-specific MLP to each object within a dynamic bounding box, enabling the modeling of multiple moving objects and scene editing [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of RGB images, camera parameters (predicted via off-the-shelf algorithms), 2D semantic segmentations (predicted via off-the-shelf algorithms), and a set of 3D object detections with oriented bounding boxes and category labels [S2].
*   **Outputs:** A panoptic-radiance field that, given a query $(\mathbf{x}, \mathbf{d}, t)$, returns color $\mathbf{c}$, density $\sigma$, semantic logits $s$, and instance identifiers [S2].

**Data Structures:**
1.  **Stuff Field:** A single MLP (or two for large scenes: foreground/background) representing the static background [S2].
    *   Input: $\mathbf{x} \in \mathbb{R}^3$, $\mathbf{d} \in \mathbb{R}^3$.
    *   Architecture: 8 hidden layers, width 256 [S2].
    *   Positional Encoding: $L=10$ frequencies for $\mathbf{x}$ [S2].
2.  **Thing Fields:** A set of MLPs, one per object instance $k$ [S2].
    *   Input: Object coordinates $\mathbf{x}' \in \mathbb{R}^3$ (transformed from world $\mathbf{x}$), $\mathbf{d} \in \mathbb{R}^3$.
    *   Architecture: 4 hidden layers, width 128 [S2].
    *   Positional Encoding: $L=6$ frequencies for $\mathbf{x}'$ [S2].
3.  **Object Tracks ($T_k$):** Parameterizes the motion of each object's bounding box [S2].
    *   Defined by a sequence of transformation matrices at discrete timestamps [S2].
    *   Parameters per timestamp: Rotation matrix $\mathbf{R} \in \mathbb{R}^{3\times3}$, translation vector $\mathbf{t} \in \mathbb{R}^3$, and time-invariant box extent $\mathbf{s} \in \mathbb{R}^3$ [S2].
    *   Interpolation: Linear interpolation of discrete track steps determines the coordinate frame at arbitrary real-valued timestamps [S2].
4.  **View Direction Encoding:** $L=2$ frequencies, gradually activated over the course of optimization [S2].

**Rendering Aggregation:**
The final panoptic-radiance field aggregates contributions from the stuff field and all intersecting thing fields [S2]. For any output channel $f$ (color, density, semantic, instance), the value at point $\mathbf{x}$ is:
$$ f(\mathbf{x} | \theta) = \mathbb{1}_S(\mathbf{x}) f_s(\mathbf{x} | \theta) + \sum_{k \in \text{hits}} f_k(T_k^{-1}(\mathbf{x}, t) | \theta) $$
where $\mathbb{1}_S(\mathbf{x})$ is 1 if $\mathbf{x}$ intersects no bounding boxes, $f_s$ is the stuff field function, and $f_k$ is the thing field function for instance $k$ [S2]. For color specifically:
$$ c(\mathbf{x} | \theta) = \mathbb{1}_S(\mathbf{x}) c_s(\mathbf{x} | \theta) + \sum_{k} c_k(T_k^{-1} \mathbf{x} | \theta) $$
where $T_k^{-1}$ transforms the world coordinate $\mathbf{x}$ to the object's local bounding box frame at time $t$ [S2].

**Training Steps:**
1.  **Initialization:**
    *   Predict camera poses, 2D semantic segmentations, and 3D object detections/bounding boxes using off-the-shelf algorithms [S2].
    *   Initialize Thing MLP weights using category-specific meta-learned initialization via Federated Averaging (FedAvg) or biased density initialization [S2].
    *   Initialize Stuff MLP weights similarly to standard NeRF [S2].
2.  **Sampling:**
    *   Sample 1024 points per ray using stratified sampling (no hierarchical sampling) [S2].
3.  **Query:**
    *   For each sample point $\mathbf{x}_i$ and time $t$, determine if it lies inside any object bounding box $T_k$ [S2].
    *   Transform $\mathbf{x}_i$ to local coordinates if inside a box [S2].
    *   Query the corresponding MLP (Thing or Stuff) to get $\sigma, \mathbf{c}, s$, and instance identifier [S2].
4.  **Rendering:**
    *   Render color, semantic probabilities, and depth along rays using standard volume rendering equations [S2].
    *   Depth is rendered by over-compositing point depths weighted by opacity [S2].
5.  **Loss Calculation:**
    *   Photometric Loss: Mean Squared Error (MSE) between rendered color and input RGB [S2].
    *   Semantic Loss: Softmax Cross-Entropy between rendered semantic probabilities and predicted 2D semantic labels [S2].
    *   Total Loss: $\mathcal{L} = \mathcal{L}_{color} + \lambda \mathcal{L}_{semantic}$, where $\lambda$ scales down semantic loss to prevent dominance [S2].
6.  **Optimization:**
    *   Jointly optimize MLP weights and bounding box parameters ($\mathbf{R}, \mathbf{t}, \mathbf{s}$) using Adam [S2].
    *   **Constraint Enforcement:** After each gradient step, orthogonalize $\mathbf{R}$ using SVD to project it back onto SO(3) [S2].
    *   Gradually activate view direction encoding frequencies ($L=2$) over the course of optimization [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

NUM_CLASSES = 19  # Matches KITTI dataset class count
LAMBDA_SEM = 0.1  # Semantic loss scaling factor

def orthogonalize_R(R):
    """Project rotation matrix R onto SO(3) using SVD."""
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt

def is_inside_box(x_local, s):
    """Check if point x_local is inside bounding box with half-extent s."""
    return np.all(np.abs(x_local) <= s)

def sample_stratified(origin, direction, num_samples, ray_length=1.0):
    """Generate stratified samples along a ray."""
    t = np.linspace(0, ray_length, num_samples)
    jitter = np.random.uniform(0, 1.0 / num_samples, size=num_samples)
    t += jitter
    return origin + direction * t[:, np.newaxis]

def softmax_cross_entropy(pred, target):
    """Compute softmax cross-entropy loss."""
    pred = pred / np.sum(pred)  # Normalize to probability
    return -np.sum(target * np.log(pred + 1e-8))

def query_panoptic_field(x_world, d, t, stuff_mlp, thing_mpls, tracks):
    """
    Query the panoptic field for a single point.
    Returns: sigma, c, s, instance_id
    """
    hits = []
    for k, track in tracks.items():
        T_k = track.get_transform(t)
        T_k_inv = np.linalg.inv(T_k)
        x_local = T_k_inv[:3, :3] @ x_world + T_k_inv[:3, 3]
        if is_inside_box(x_local, track.s):
            hits.append((k, x_local))

    sigma_total = 0.0
    c_total = np.zeros(3)
    s_total = np.zeros(NUM_CLASSES)
    instance_id = -1

    if not hits:
        sigma_s, c_s, s_s = stuff_mlp(x_world, d)
        sigma_total += sigma_s
        c_total += sigma_s * c_s
        s_total += sigma_s * s_s
    else:
        for k, x_local in hits:
            sigma_k, c_k, s_k = thing_mpls[k](x_local, d)
            sigma_total += sigma_k
            c_total += sigma_k * c_k
            s_total += sigma_k * s_k
            instance_id = k

    return sigma_total, c_total, s_total, instance_id

def train_step(rays, stuff_mlp, thing_mpls, tracks, optimizer, t):
    """
    rays: list of (origin, direction, target_color, target_semantics)
    t: float, current timestamp
    """
    optimizer.zero_grad()
    total_loss = 0.0

    for origin, direction, target_c, target_s in rays:
        samples = sample_stratified(origin, direction, num_samples=1024)
        rendered_c = np.zeros(3)
        rendered_s = np.zeros(NUM_CLASSES)
        T_trans = 1.0
        delta = 1.0 / 1024.0  # Approximate spacing

        for x in samples:
            sigma, c, s, _ = query_panoptic_field(x, direction, t, stuff_mlp, thing_mpls, tracks)
            alpha = 1.0 - np.exp(-sigma * delta)
            weight = T_trans * alpha
            rendered_c += weight * c
            rendered_s += weight * s
            T_trans *= (1.0 - alpha)

        color_loss = np.mean((rendered_c - target_c)**2)
        semantic_loss = softmax_cross_entropy(rendered_s, target_s)
        loss = color_loss + LAMBDA_SEM * semantic_loss
        total_loss += loss

    # Compute gradients and update weights via standard backpropagation
    optimizer.step()

    for k, track in tracks.items():
        track.R = orthogonalize_R(track.R)

    return total_loss
```

## Operating characteristics
*   **Time Complexity:** Compute-intensive due to multiple MLP queries per ray and lack of hierarchical sampling (uses 1024 samples/ray) [S2].
*   **Memory Complexity:** Higher than shared-MLP methods because each object instance has its own MLP [S2]. However, instance MLPs are smaller (4 layers, 128 width) compared to a shared MLP covering the whole scene [S2].
*   **Performance:** Outperforms SemanticNeRF by +9.2 mIoU on dynamic scenes and NSG with 10x fewer FLOPs in instance MLPs [S2].
*   **Strengths:** Handles dynamic scenes with multiple moving objects; enables 3D scene editing (removing/adding objects); instance-specific MLPs allow overfitting to specific novel instances [S2].
*   **Limitations:** Does not handle missing/duplicate detections, incorrect class predictions, deformable objects, or complex light transport (e.g., shadows under motion) [S2]. Limited to offline applications due to compute intensity [S2].

## Background
Panoptic Neural Fields (PNF) was introduced by Google Research, Georgia Tech, Simon Fraser University, and Stanford University in May 2022 [S2]. It builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by extending the radiance field function to output semantic and instance labels while decomposing the scene into object-aware components [S2]. It addresses limitations of previous object-aware frameworks that shared MLPs for multiple objects, limiting instance-specific reproduction [S2]. It is evaluated on the KITTI and KITTI-360 datasets for novel view synthesis, panoptic segmentation, depth estimation, and scene editing [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Panoptic Neural Fields: A Semantic Object-Aware Neural Scene Representation, https://doi.org/10.1109/cvpr52688.2022.01253, fetched 2026-10-26
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
