# Panoptic Neural Fields

Also called: MARS, PNF / LANe / MARS, Panoptic Neural Fields (PNF) Model Architecture, Panoptic Neural Fields (PNF) Rendering & Compositing

## Overview
Panoptic Neural Fields (PNF) is a semantic object-aware neural scene representation that decomposes a dynamic 3D scene into distinct "things" (moving object instances) and "stuff" (static background) [S2]. Unlike sibling methods like [Panoptic Radiance Field](15849-panoptic-radiance-field.md) which may share MLPs or lack dynamic handling, PNF assigns a separate, instance-specific MLP to each object within a dynamic bounding box, enabling the modeling of multiple rigid moving objects from RGB images alone [S2]. It solves the problem of joint 3D reconstruction, semantic understanding, and instance tracking in dynamic environments without requiring 3D ground-truth supervision [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of RGB images, predicted camera parameters, 2D semantic segmentations (pseudo-supervision), and 3D object detections (oriented bounding boxes with category labels) [S2].
*   **Outputs:** A panoptic-radiance field querying color, density, semantic logits, and instance labels for any 3D point $\mathbf{x}$, view direction $\mathbf{d}$, and time $t$ [S2].

**Data Structures and Layout:**
1.  **Stuff Field:** A single MLP (or two for large scenes: foreground/background) representing the static background [S2].
    *   **Architecture:** 8 hidden layers, width 256 [S2].
    *   **Positional Encoding:** $L=10$ frequencies for world position coordinates [S2].
    *   **View Encoding:** $L=2$ frequencies, gradually activated [S2].
    *   **Outputs:** Density $\sigma$, Color $\mathbf{c}$, Semantic Logits $s$ [S2].
2.  **Thing Fields:** One MLP per object instance $k$ [S2].
    *   **Architecture:** 4 hidden layers, width 128 [S2].
    *   **Bounding Box Track ($T_k$):** Parameterized by discrete timestamps. Each timestamp includes rotation $R \in \mathbb{R}^{3\times3}$, translation $t \in \mathbb{R}^3$, and time-invariant extent $s \in \mathbb{R}^3$ [S2].
    *   **Positional Encoding:** $L=6$ frequencies for object-local coordinates [S2].
    *   **View Encoding:** $L=2$ frequencies, gradually activated [S2].
    *   **Outputs:** Density $\sigma$, Color $\mathbf{c}$, Semantic Logits $s$, Instance ID [S2].

**Numbered Steps:**

1.  **Initialization:**
    *   Run off-the-shelf algorithms to predict camera poses, 2D semantic segmentations, and 3D object tracks (bounding boxes) [S2].
    *   Initialize Thing MLP weights using category-specific meta-learned initialization (via FedAvg/REPTILE) or biased density initialization [S2].
    *   Initialize Stuff MLP weights [S2].

2.  **Coordinate Transformation:**
    *   For a query point $\mathbf{x}$ at time $t$, determine if it intersects any Thing bounding boxes [S2].
    *   If intersecting Thing $k$, transform $\mathbf{x}$ from world frame to object-local frame using the interpolated track $T_k(t)$: $\mathbf{x}_{local} = R_k(t)^{-1}(\mathbf{x} - t_k(t))$ [S2].

3.  **Field Querying:**
    *   Query Stuff MLP: $f_{stuff}(\mathbf{x}, \mathbf{d}) \rightarrow (\sigma_s, \mathbf{c}_s, s_s)$ [S2].
    *   Query Thing $k$ MLP: $f_{thing}(\mathbf{x}_{local}, \mathbf{d}) \rightarrow (\sigma_k, \mathbf{c}_k, s_k)$ [S2].
    *   Note: Density and semantic outputs depend only on position; color depends on position and direction [S2].

4.  **Panoptic Composition:**
    *   Compute the final field value for any channel (e.g., color $c$) by summing contributions from intersecting things, defaulting to stuff if no intersection [S2]:
        $$ c(\mathbf{x} | \theta) = \mathbb{1}_S(\mathbf{x}) c_s(\mathbf{x} | \theta) + \sum_{k \in \text{hits}} c_k(T_k^{-1}(t)\mathbf{x} | \theta) $$
        where $\mathbb{1}_S(\mathbf{x}) = 1$ if $\mathbf{x}$ intersects no bounding boxes, else 0 [S2].

5.  **Volume Rendering:**
    *   Render color, density, and semantics along ray $\mathbf{r}$ with $K$ samples [S2]:
        $$ \hat{C}(\mathbf{r}) = \sum_{k=1}^K T_k (1 - \exp(-\sigma_k \Delta t_k)) \mathbf{c}_k $$
        $$ \hat{S}(\mathbf{r}) = \sum_{k=1}^K T_k (1 - \exp(-\sigma_k \Delta t_k)) s_k $$
        where $T_k = \exp(-\sum_{j<k} \sigma_j \Delta t_j)$ is transmittance [S1].
    *   Convert semantic logits $\hat{S}$ to probabilities $\hat{p}$ via softmax [S1]:
        $$ \hat{p}_i(\mathbf{r}) = \frac{\exp(\hat{S}_i(\mathbf{r}))}{\sum_{j=1}^{P+1} \exp(\hat{S}_j(\mathbf{r}))} $$

6.  **Loss Calculation:**
    *   Photometric Loss (MSE): $\mathcal{L}_{color} = || \hat{C}(\mathbf{r}) - C_{gt}(\mathbf{r}) ||^2$ [S2].
    *   Semantic Loss (Cross-Entropy): $\mathcal{L}_{seg} = -\sum_{l} p_l(\mathbf{r}) \log \hat{p}_l(\mathbf{r})$ [S1].
    *   Total Loss: $\mathcal{L}_{total} = \mathcal{L}_{color} + \lambda \mathcal{L}_{seg}$ [S1]. $\lambda$ scales semantic loss lower to prevent dominance [S2].

7.  **Optimization:**
    *   Jointly optimize MLP weights and bounding box parameters ($R, t$) using Adam [S2].
    *   **Rotation Orthogonalization:** After each gradient step, orthogonalize $R$ using SVD to project back onto SO(3) [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Ray:
    def __init__(self, origin, direction, time):
        self.origin = origin
        self.direction = direction
        self.time = time

class Track:
    def __init__(self, timestamps, rotations, translations, extent):
        self.timestamps = np.array(timestamps)
        self.rotations = np.array(rotations)
        self.translations = np.array(translations)
        self.extent = np.array(extent)
        
    def interpolate(self, t):
        idx = np.searchsorted(self.timestamps, t)
        idx = min(idx, len(self.timestamps)-1)
        return self.rotations[idx], self.translations[idx]

def softmax(logits, axis=-1):
    e = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)

def mse(pred, target):
    return np.mean((pred - target) ** 2)

def cross_entropy(probs, targets):
    return -np.mean(np.log(probs[np.arange(len(probs)), targets] + 1e-8))

def ray_marching_bounds(origin, direction, near=0.0, far=10.0):
    return near, far

def is_inside_box(x_local, extent):
    return np.all(np.abs(x_local) <= extent)

def orthogonalize_rotation(R):
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt

def get_rays_from_image(image, camera_intrinsics, camera_extrinsics):
    rays = []
    h, w = image.shape[:2]
    for y in range(h):
        for x in range(w):
            origin = camera_extrinsics[y, x]
            direction = camera_intrinsics[y, x]
            rays.append(Ray(origin, direction, 0.0))
    return rays

def query_panoptic_field(x_world, d, t, stuff_mlp, thing_mpls, tracks, num_classes):
    thing_contributions = []
    hit_anything = False
    
    for k, (thing_mlp, track) in enumerate(zip(thing_mpls, tracks)):
        R_k, t_k = track.interpolate(t)
        x_local = np.linalg.inv(R_k) @ (x_world - t_k)
        
        if is_inside_box(x_local, track.extent):
            hit_anything = True
            sigma, color, semantic = thing_mlp(x_local, d)
            thing_contributions.append({
                'k': k,
                'sigma': sigma,
                'color': color,
                'semantic': semantic
            })
            
    sigma_s, color_s, semantic_s = stuff_mlp(x_world, d)
    
    if hit_anything:
        final_color = np.zeros(3)
        final_semantic = np.zeros(num_classes)
        final_sigma = 0.0
        
        for item in thing_contributions:
            final_color += item['color']
            final_semantic += item['semantic']
            final_sigma += item['sigma']
            
        return final_sigma, final_color, final_semantic
    else:
        return sigma_s, color_s, semantic_s

def render_ray(ray_origin, ray_direction, t, stuff_mlp, thing_mpls, tracks, num_samples=1024, num_classes=20):
    t_min, t_max = ray_marching_bounds(ray_origin, ray_direction)
    ts = np.linspace(t_min, t_max, num_samples)
    points = ray_origin + ts[:, None] * ray_direction
    
    T_accum = 1.0
    rendered_color = np.zeros(3)
    rendered_semantic = np.zeros(num_classes)
    
    for i, point in enumerate(points):
        sigma, color, semantic = query_panoptic_field(point, ray_direction, t, stuff_mlp, thing_mpls, tracks, num_classes)
        
        dt = ts[i+1] - ts[i] if i < len(ts)-1 else 0.0
        alpha = 1.0 - np.exp(-sigma * dt)
        
        weight = T_accum * alpha
        
        rendered_color += weight * color
        rendered_semantic += weight * semantic
        
        T_accum *= (1.0 - alpha)
        
        if T_accum < 1e-4:
            break
            
    return rendered_color, rendered_semantic

def optimize_step(stuff_mlp, thing_mpls, tracks, images, gt_semantics, optimizer, camera_intrinsics, camera_extrinsics, lambda_sem=0.1, num_classes=20):
    optimizer.zero_grad()
    
    total_loss = 0.0
    
    for img, gt_sem in zip(images, gt_semantics):
        rays = get_rays_from_image(img, camera_intrinsics, camera_extrinsics)
        
        rendered_colors = []
        rendered_semantics = []
        
        for ray in rays:
            r_color, r_sem = render_ray(ray.origin, ray.direction, ray.time, 
                                        stuff_mlp, thing_mpls, tracks, num_classes=num_classes)
            rendered_colors.append(r_color)
            rendered_semantics.append(r_sem)
            
        rendered_colors = np.stack(rendered_colors)
        rendered_semantics = np.stack(rendered_semantics)
        
        probs = softmax(rendered_semantics, axis=-1)
        
        color_loss = mse(rendered_colors, img)
        semantic_loss = cross_entropy(probs, gt_sem)
        
        loss = color_loss + lambda_sem * semantic_loss
        total_loss += loss
        
    total_loss.backward()
    
    for track in tracks:
        track.rotations = orthogonalize_rotation(track.rotations)
        
    optimizer.step()
```

**Parameters:**
*   **Optimizer:** Adam [S2].
*   **Samples per ray:** 1024 (stratified sampling, no hierarchical sampling) [S2].
*   **Stuff MLP:** 8 layers, width 256 [S2].
*   **Thing MLP:** 4 layers, width 128 [S2].
*   **Positional Encoding (Stuff):** $L=10$ [S2].
*   **Positional Encoding (Thing):** $L=6$ [S2].
*   **View Encoding:** $L=2$, gradually activated [S2].
*   **Loss Weighting:** Semantic loss scaled lower than color loss [S2].

**Edge Cases and Pitfalls:**
*   **Rotation Optimization:** Rotation matrices must be orthogonalized after each gradient step using SVD to remain in SO(3) [S2].
*   **Missing/Duplicate Detections:** The method does not handle missing or duplicate 3D detections or incorrect class predictions from the off-the-shelf detector [S2].
*   **Deformable Objects:** Restricted to rigid moving objects; does not handle deformable objects [S2].
*   **Light Transport:** Does not model complex light transport like shadowing under object motion [S2].
*   **Compute Intensity:** High computational cost, suitable for offline applications [S2].

## Operating characteristics
*   **Time Complexity:** Compute-intensive due to separate MLPs per object and lack of hierarchical sampling [S2].
*   **Memory Complexity:** Higher than shared-MLP approaches due to storing weights for each instance, but smaller per-instance MLPs mitigate this compared to large shared networks [S2].
*   **Performance:** Outperforms SemanticNeRF by +9.2 mIoU on dynamic scenes (KITTI) due to instance-specific modeling [S2]. Uses 10x fewer FLOPs in instance MLPs than NSG due to meta-learning priors [S2].
*   **Strengths:** Handles dynamic scenes with multiple moving objects; enables 3D scene editing (clone, remove, transform objects); provides consistent semantic and instance segmentation [S2].
*   **Limitations:** Requires off-the-shelf 3D detection/tracking; sensitive to detection errors; cannot handle deformable objects; offline-only [S2].
*   **When to use:** Novel view synthesis, 2D panoptic segmentation, 3D scene editing, and multiview depth prediction on dynamic scenes with rigid objects [S2].
*   **When not to use:** Real-time applications, scenes with deformable objects, or scenes with poor 3D detection quality [S2].

## Background
Panoptic Neural Fields (PNF) was introduced by Google Research, Georgia Tech, Simon Fraser University, and Stanford University in May 2022 [S2]. It builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by extending NeRF with semantic and instance outputs. It differs from prior object-aware frameworks (e.g., NSG) by using separate MLPs per instance rather than a shared MLP with latent codes, allowing for category-specific meta-learning initialization [S2]. It was evaluated on the KITTI and KITTI-360 datasets [S1, S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Panoptic Neural Fields: A Semantic Object-Aware Neural Scene Representation, https://doi.org/10.1109/cvpr52688.2022.01253, fetched 2026-10-26
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
