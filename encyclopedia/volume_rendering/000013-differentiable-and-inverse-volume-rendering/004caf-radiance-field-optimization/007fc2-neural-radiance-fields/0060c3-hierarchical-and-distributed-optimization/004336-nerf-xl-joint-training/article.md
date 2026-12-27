# NeRF-XL Joint Training

Also called: Distributed NeRF, Multi-GPU NeRF, NeRF-XL

## Overview
NeRF-XL is a method for distributing Neural Radiance Fields across multiple GPUs by allocating NeRF parameters across a disjoint set of spatial regions and training them jointly [S1]. It solves the scalability and consistency problems of independent multi-NeRF training (e.g., BlockNeRF, MegaNeRF) by eliminating the need for 2D or 3D blending and resolving per-camera embedding inconsistencies [S1]. Unlike siblings that rely on overlapping regions and post-hoc merging, NeRF-XL uses 0% overlap and joint optimization, enabling arbitrarily large capacity without redundancy or boundary artifacts [S1].

## How it works
**Inputs:**
- A set of training images with known camera poses and intrinsics [G].
- A 3D scene bounding box partitioned into $K$ disjoint spatial regions (tiles) [S1].
- $K$ GPUs, each assigned one region [S1].
- A base NeRF architecture (MLP) with parameters $\theta_k$ for region $k$ [S1].

**Outputs:**
- Optimized parameters $\{\theta_1, \dots, \theta_K\}$ and a single global set of per-camera embeddings $\{e_i\}$ [S1].

**Data Structures:**
- **Region Assignment:** A mapping from 3D coordinates to GPU index $k$ [S1].
- **NeRF Parameters:** $\theta_k$ stored on GPU $k$ [S1].
- **Per-Camera Embeddings:** A single global set of embeddings $\{e_i\}$ for each training image $i$, synchronized across all GPUs [S1].
- **Ray Samples:** For each ray, a list of 3D points $\{t_n, \dots, t_f\}$ sampled along the ray [G].

**Numbered Steps:**

1. **Partitioning:** Partition the scene's bounding box into $K$ disjoint spatial regions with 0% overlap [S1]. Assign each region to a distinct GPU [S1].
2. **Forward Pass (Local Evaluation):** For each training image $i$ and ray $\mathbf{r}$, sample points along the ray [G]. On GPU $k$, evaluate the local NeRF $\mathcal{N}_k$ at points $t_j$ assigned to region $k$ to obtain density $\sigma_j$ and color $\mathbf{c}_j$ [S1].
3. **Synchronization (Forward):** Broadcast the sample color and density values from each GPU to all other GPUs [S1].
4. **Global Rendering:** On each GPU, perform global volume rendering using the received samples from all GPUs to compute the final pixel color $\hat{C}_i$ [S1].
5. **Loss Computation:** Compute the photometric loss $\mathcal{L}_{rgb}$ between $\hat{C}_i$ and the ground truth image $C_i$ [G]. Compute the distortion loss $\mathcal{L}_{dist}$ to regularize floaters [S1].
6. **Backward Pass (Local Gradients):** Compute gradients for the local NeRF parameters $\theta_k$ locally on each GPU [S1]. No synchronization is required between GPUs during the backward pass [S1].
7. **Parameter Update:** Update $\theta_k$ and the synchronized per-camera embeddings $\{e_i\}$ using an optimizer (e.g., Adam) [G].

**Formulas:**
The standard emission-absorption model computes the color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ as:
$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
$$
where $\sigma_i$ is the density, $\delta_i$ is the step size, $\mathbf{c}_i$ is the color, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance [G].

The continuous volume rendering equation used in the method is:
$$
C(t_n \rightarrow t_f) = \int_{t_n}^{t_f} T(t_n \rightarrow t) \sigma(t) c(t) dt
$$
where $T(t_n \rightarrow t) = \exp\left(-\int_{t_n}^t \sigma(s) ds\right)$, $T$ is transmittance, $\sigma$ is density, and $c$ is color [S1].

The distortion loss regularizer is:
$$
\mathcal{L}_{dist}(t_n \rightarrow t_f) = \int_{t_n}^{t_f} w(t_i)w(t_j) |t_i - t_j| \, dt_i \, dt_j
$$
where $w(t) = T(t_n \rightarrow t)\sigma(t)$ is the volume rendering weight [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def nerf_xl_forward(ray_origins, ray_directions, near, far, num_samples, camera_embeddings, region_map, nerf_models, rank, num_ranks):
    # Step 2: Local Evaluation
    local_samples = []
    t_step = (far - near) / (num_samples - 1)
    for i, (orig, dir) in enumerate(zip(ray_origins, ray_directions)):
        for j in range(num_samples):
            t = near + j * t_step
            pos = [orig[d] + dir[d] * t for d in range(3)]
            k = region_map(pos)
            if k == rank:
                sigma, c = nerf_models[k](pos, camera_embeddings[i])
                local_samples.append((t, sigma, c))

    # Step 3: Synchronization (Forward)
    # Collect samples from all GPUs via collective all-gather [G]
    all_samples = []
    for r in range(num_ranks):
        samples_r = local_samples if r == rank else []
        all_samples.extend(samples_r)

    # Step 4: Global Rendering
    C = []
    for i, (orig, dir) in enumerate(zip(ray_origins, ray_directions)):
        # Filter and sort samples for this ray across all regions
        ray_samps = sorted([s for s in all_samples if near <= s[0] <= far], key=lambda s: s[0])
        T_acc = 1.0
        color_acc = [0.0, 0.0, 0.0]
        prev_t = near
        for t, sigma, c in ray_samps:
            delta_t = t - prev_t
            if delta_t <= 0:
                prev_t = t
                continue
            alpha = 1.0 - math.exp(-sigma * delta_t)
            weight = T_acc * alpha
            color_acc = [color_acc[d] + weight * c[d] for d in range(3)]
            T_acc *= (1.0 - alpha)
            prev_t = t
        C.append(color_acc)
    return C

def nerf_xl_backward(rendered_colors, ground_truth, camera_embeddings, nerf_models, loss_dist_weight, ray_samples_all):
    # Step 5: Loss Computation
    loss_rgb = sum(sum((c[d] - gt[d])**2 for d in range(3)) for c, gt in zip(rendered_colors, ground_truth))
    
    # Discrete approximation of distortion loss [S1]
    loss_dist = 0.0
    for ray_samps in ray_samples_all:
        for i in range(len(ray_samps)):
            t_i, sigma_i, _ = ray_samps[i]
            w_i = math.exp(-sum(s[1] * (ray_samps[j+1][0] - ray_samps[j][0]) for j in range(i))) * sigma_i
            for j in range(len(ray_samps)):
                t_j, sigma_j, _ = ray_samps[j]
                w_j = math.exp(-sum(s[1] * (ray_samps[k+1][0] - ray_samps[k][0]) for k in range(j))) * sigma_j
                loss_dist += w_i * w_j * abs(t_i - t_j)
                
    total_loss = loss_rgb + loss_dist_weight * loss_dist

    # Step 6: Backward Pass (Local Gradients)
    # No inter-GPU sync required [S1]
    # Compute gradients via standard reverse-mode automatic differentiation [G]
    grads = standard_ad_backward(total_loss, nerf_models, camera_embeddings)
    return grads
```

**Parameters:**
- **Overlap:** 0% (disjoint regions) [S1].
- **Number of GPUs:** Scales with scene size; demonstrated on Matrix-City (258K images, 25km²) [S1].

**Edge Cases and Pitfalls:**
- **Boundary Artifacts:** Avoided by 0% overlap and joint training; independent training with overlap causes 3D blending artifacts (blur, deviations from volume rendering equation) [S1].
- **Per-Camera Embedding Consistency:** Independent training leads to inconsistent per-camera embeddings (appearance and pose) across GPUs, causing color and geometry inconsistencies [S1].
- **Communication Bottleneck:** The forward pass requires synchronization; NeRF-XL rewrites the rendering equation to minimize this transfer, but it remains a bottleneck compared to the backward pass which requires none [S1].

## Operating characteristics
- **Time Complexity:** Scales linearly with the number of GPUs for the forward pass evaluation, but communication overhead exists; the backward pass is fully parallel with no synchronization cost [S1].
- **Memory Complexity:** Each GPU stores only the parameters for its assigned region, allowing arbitrarily large total model capacity limited only by the sum of GPU memories [S1].
- **Performance:** Demonstrates multi-GPU scaling laws: reconstruction quality improves with larger parameter counts, and speed improves with more GPUs [S1].
- **Strengths:** No blending artifacts; consistent camera embeddings; arbitrary scalability; no train-test discrepancy (rendering is identical during training and inference) [S1].
- **Limitations:** Requires forward-pass synchronization; complex implementation due to region mapping and rewritten rendering equations [S1].
- **When to use:** Large-scale scenes (e.g., city-scale, 25km²) where single-GPU capacity is insufficient and high detail is required [S1].

## Background
NeRF-XL was introduced in "NeRF-XL: Scaling NeRFs with Multiple GPUs" [S1]. It addresses the limitations of prior distributed methods like BlockNeRF (50% overlap) and MegaNeRF (15% overlap) which required blending and suffered from independent training artifacts [S1]. It is the first method to reveal multi-GPU scaling laws for NeRFs [S1]. It has been applied to datasets including Matrix-City (258K images, 25km²), street scans, drone flyovers, and object-centric videos [S1].

## Sources
[S1] NeRF-XL: Scaling NeRFs with Multiple GPUs, https://doi.org/10.1007/978-3-031-73195-2_6, fetched 2026-10-26
