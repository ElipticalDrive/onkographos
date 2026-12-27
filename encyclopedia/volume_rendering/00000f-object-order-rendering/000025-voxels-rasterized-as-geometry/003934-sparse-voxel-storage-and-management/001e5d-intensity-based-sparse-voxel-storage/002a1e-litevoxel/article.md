# LiteVoxel

Also called: LiteVoxel training framework, LiteVoxel pipeline

## Overview
LiteVoxel is a self-tuning training framework for sparse-voxel rasterization that addresses edge-dominated gradients, depth-coupled sampling bias, and unstable sparsity updates without adding neural modules or heavy priors [S1, unofficial]. It replaces fixed thresholds and myopic refinement with low-frequency-aware loss reweighting, depth-quantile pruning, and priority-driven subdivision to bound VRAM and improve low-frequency fidelity and boundary stability [S1, unofficial]. It matches SVRaster’s perceptual quality at 40–60% of peak VRAM, with less than 1% loss in PSNR, SSIM, or LPIPS [S2, unofficial].

## How it works
LiteVoxel builds on [Intensity-based Sparse Voxel Storage](1775-intensity-based-sparse-voxel-storage.md) by introducing three coordinated modules: inverse-Sobel reweighted loss, depth-quantile pruning, and priority-driven subdivision [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- Camera poses and intrinsics.
- Ground-truth images $I(x, y)$.
- SfM-initialized sparse voxel field [S1, unofficial].

**Outputs:**
- Optimized voxel field (centers, half-sizes, colors, opacities).
- Rendered images $\hat{C}(x, y)$ [S1, unofficial].

### Data Structures
Each voxel $v$ stores:
- Center $x_v \in \mathbb{R}^3$.
- Half-size $h_v \in \mathbb{R}$.
- RGB color $\mathbf{c}_v \in [0, 1]^3$.
- Opacity $\alpha_v \in [0, 1]$ [S1, unofficial].

Voxels are organized in an octree where level $l$ cells have edge length $2^l h_0$, and $l_{\max}$ denotes the finest level [S1, unofficial].

### Rendering
Rays are traced from camera centers through pixel footprints. A primary ray is defined as [S1, unofficial]:

$$
\mathbf{r}(t) = o + t d(x, y), \quad t \geq 0.
$$

where $o \in \mathbb{R}^3$ is the camera center, $d(x,y) \in S^2$ is the unit direction through pixel $(x,y)$, and $t$ is ray distance [S1, unofficial].

Let $\{v_k\}_{k=1}^K$ be the voxels intersected by $\mathbf{r}(t)$, ordered front-to-back. Using standard alpha compositing [S1, unofficial]:

$$
T_0 = 1,
$$
$$
w_k = T_{k-1} \alpha_{v_k},
$$
$$
T_k = T_{k-1}(1 - \alpha_{v_k}),
$$
$$
\hat{C}(x, y) = \sum_{k=1}^K w_k \mathbf{c}_{v_k}.
$$

Here $T_k$ is accumulated transmittance, $w_k$ is voxel contribution, $\alpha_{v_k}$ is opacity, $\mathbf{c}_{v_k}$ is RGB color, and $K$ is the number of voxels intersected by the ray [S1, unofficial].

During rasterization, per-voxel statistics are gathered:
- Maximum blending weight:
$$
w_{\max}(v) = \max_{\text{rays } r \text{ hitting } v} \{T_{k(v,r)-1} \alpha_v\},
$$
where $w_{\max}(v)$ is the maximum blending weight observed for voxel $v$, serving as a proxy for voxel contribution/visibility [S1, unofficial].
- Local inter-ray spacing $\delta_v$: the image-plane footprint at voxel depth, used as a depth proxy [S1, unofficial].

### Training Loop
1. **Initialize:** Start from an SfM-initialized voxel field [S1, unofficial].
2. **Render:** Project voxels, rasterize, and compute $\hat{C}(x, y)$ using front-to-back alpha compositing [S1, unofficial].
3. **Loss:** Compute the photometric objective with inverse-Sobel reweighting (see below) [S1, unofficial].
4. **Back-propagate:** Update voxel parameters [S1, unofficial].
5. **Adapt:** Periodically prune and subdivide voxels (see below) [S1, unofficial].

### Inverse-Sobel Reweighted Loss
Standard photometric losses are edge-dominated, leaving flat regions under-optimized [S1, unofficial]. LiteVoxel reweights the loss to shift gradient focus to low-frequency regions after geometric stabilization [S1, unofficial].

1. Compute the Sobel filter magnitude on the ground-truth image $S$, producing $S_2$ [S2, unofficial].
2. Normalize $S_2$ to percentile-normalized Sobel magnitude $s(p) \in [0, 1]$ at pixel $p$, treating it as stop-grad [S1, unofficial].
3. Compute unnormalized weight:
$$
w(p) = (\varepsilon + 1 - s(p))^{\gamma(t)}, \quad \varepsilon \approx 10^{-3}.
$$
4. Apply mean normalization to stabilize gradient scale [S1, unofficial].
5. Apply $\gamma(t)$ ramp mid-training to gradually shift gradient budget to flat regions only after early geometry stabilizes [S1, unofficial].

### Depth-Quantile Pruning
Ad-hoc deletion with global thresholds is depth-biased (conservative far, over-zealous near silhouettes) [S1, unofficial]. LiteVoxel replaces this with depth-aware, adaptive quantile pruning [S1, unofficial].

1. Group voxels by a depth proxy into bins $V_b$ [S1, unofficial].
2. Compute empirical quantiles of $w_{\max}$ per bin [S2, unofficial].
3. Prune voxels with $w_{\max}(v)$ below the quantile cutoff $\tau_b$ [S1, unofficial].
4. Stabilize pruning using:
   - EMA-hysteresis guards [S1, unofficial].
   - Contour dilation (keep-halo) [S1, unofficial].
   - Per-step deletion cap to smooth deletion [S1, unofficial].

### Priority-Driven Subdivision
Myopic subdivision over-refines near geometry and ignores far voxels, inflating VRAM [S1, unofficial]. LiteVoxel drives subdivision by an image-resolution test and depth-aware priority [S1, unofficial].

1. **Eligibility:** A voxel $v$ is eligible for subdivision if it is not at the finest octree level and [S1, unofficial]:
$$
h_v > \kappa \delta_v, \quad \kappa \approx 1.
$$
This restricts splits to voxels where resolution is warranted [S1, unofficial].
2. **Priority:** Rank eligible voxels by depth-aware priority $p_v = u_v b(z_v)$, favoring far geometry [S1, unofficial].
3. **Selection:** Select splits under a global growth budget [S1, unofficial].
4. **Re-initialize:** Re-initialize the optimizer after subdivision [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def litevoxel_training_loop(voxels, cameras, images, config):
    """
    LiteVoxel training loop.
    voxels: list of dicts with keys: center, half_size, color, opacity, level, ema_w_max
    cameras: list of dicts with keys: origin, directions (H, W, 3)
    images: list of np.arrays (H, W, 3)
    config: dict with hyperparameters
    """
    epsilon = config.get('epsilon', 1e-3)
    kappa = config.get('kappa', 1.0)
    tau_b = config.get('tau_b', 0.5)
    max_level = config.get('max_level', 10)
    growth_budget = config.get('growth_budget', 100)
    ema_alpha = config.get('ema_alpha', 0.9)
    step_cap = config.get('step_cap', 50)
    adapt_interval = config.get('adapt_interval', 100)
    lr = config.get('lr', 1e-3)

    for step in range(config.max_steps):
        rendered_images = []
        voxel_stats = {id(v): {'w_max': 0.0, 'delta_v': 0.0} for v in voxels}

        for cam, gt_image in zip(cameras, images):
            H, W, _ = gt_image.shape
            ray_origins = cam['origin']
            ray_directions = cam['directions']
            rendered_image = np.zeros_like(gt_image)

            for i in range(H):
                for j in range(W):
                    ray_o = ray_origins
                    ray_d = ray_directions[i, j]
                    intersected_voxels = get_intersected_voxels(voxels, ray_o, ray_d)

                    T = 1.0
                    for v in intersected_voxels:
                        alpha = v['opacity']
                        w_k = T * alpha
                        T = T * (1.0 - alpha)
                        rendered_image[i, j] += w_k * v['color']

                        vid = id(v)
                        if w_k > voxel_stats[vid]['w_max']:
                            voxel_stats[vid]['w_max'] = w_k

                        depth = np.dot(ray_o - v['center'], ray_d)
                        if depth > 0:
                            voxel_stats[vid]['delta_v'] = v['half_size'] / depth * (1.0 / W)
                        else:
                            voxel_stats[vid]['delta_v'] = v['half_size']

            rendered_images.append(rendered_image)

        total_loss = 0.0
        for rendered, gt in zip(rendered_images, images):
            sobel_mag = compute_sobel_magnitude(gt)
            s_p = normalize_percentile(sobel_mag)
            gamma = config.gamma_t(step)
            w_p = (epsilon + 1.0 - s_p) ** gamma
            w_p_mean = np.mean(w_p)
            w_p_norm = w_p / (w_p_mean + epsilon)
            diff = rendered - gt
            total_loss += np.mean(w_p_norm * diff * diff)

        for v in voxels:
            v['center'] -= lr * v['grad']['center']
            v['color'] -= lr * v['grad']['color']
            v['opacity'] -= lr * v['grad']['opacity']

        if step % adapt_interval == 0:
            adapt_voxels(voxels, voxel_stats, config, ema_alpha, tau_b, kappa, max_level, growth_budget, step_cap)

    return voxels

def get_intersected_voxels(voxels, ray_o, ray_d):
    hits = []
    for v in voxels:
        t_min = (v['center'] - v['half_size'] - ray_o) / ray_d
        t_max = (v['center'] + v['half_size'] - ray_o) / ray_d
        t_enter = np.max(np.minimum(t_min, t_max))
        t_exit = np.min(np.maximum(t_min, t_max))
        if t_enter < t_exit and t_enter > 0:
            hits.append((t_enter, v))
    hits.sort(key=lambda x: x[0])
    return [v for _, v in hits]

def compute_sobel_magnitude(image):
    gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    mag = np.zeros_like(image)
    for c in range(3):
        ch = image[:, :, c]
        sx = np.convolve(ch.flatten(), gx.flatten(), mode='same').reshape(ch.shape)
        sy = np.convolve(ch.flatten(), gy.flatten(), mode='same').reshape(ch.shape)
        mag[:, :, c] = np.sqrt(sx**2 + sy**2)
    return mag

def normalize_percentile(mag):
    flat = mag.flatten()
    p0, p100 = np.percentile(flat, 1), np.percentile(flat, 99)
    norm = np.clip((mag - p0) / (p100 - p0 + 1e-6), 0, 1)
    return norm

def adapt_voxels(voxels, voxel_stats, config, ema_alpha, tau_b, kappa, max_level, growth_budget, step_cap):
    depth_bins = {}
    for v in voxels:
        z = v['center'][2]
        bin_idx = int(z * 10)
        depth_bins.setdefault(bin_idx, []).append(v)

    voxels_to_prune = []
    for bin_idx, bin_voxels in depth_bins.items():
        w_vals = [voxel_stats[id(v)]['w_max'] for v in bin_voxels if id(v) in voxel_stats]
        if not w_vals: continue
        cutoff = np.quantile(w_vals, tau_b)
        for v in bin_voxels:
            vid = id(v)
            if vid in voxel_stats:
                current_w = voxel_stats[vid]['w_max']
                if 'ema_w_max' not in v:
                    v['ema_w_max'] = current_w
                v['ema_w_max'] = ema_alpha * current_w + (1 - ema_alpha) * v['ema_w_max']
                if v['ema_w_max'] < cutoff * 0.9:
                    voxels_to_prune.append(v)

    voxels_to_prune = voxels_to_prune[:step_cap]
    for v in voxels_to_prune:
        voxels.remove(v)

    eligible = []
    for v in voxels:
        if v['level'] < max_level:
            delta_v = voxel_stats.get(id(v), {}).get('delta_v', 0.0)
            if v['half_size'] > kappa * delta_v:
                u_v = voxel_stats.get(id(v), {}).get('w_max', 0.0)
                z_v = v['center'][2]
                b_z = 1.0 / (1.0 + z_v)
                p_v = u_v * b_z
                eligible.append((v, p_v))

    eligible.sort(key=lambda x: x[1], reverse=True)
    to_subdivide = [v for v, _ in eligible[:growth_budget]]
    for v in to_subdivide:
        new_voxels = []
        for dx in [-1, 1]:
            for dy in [-1, 1]:
                for dz in [-1, 1]:
                    child = {
                        'center': v['center'] + np.array([dx, dy, dz]) * v['half_size'] / 2.0,
                        'half_size': v['half_size'] / 2.0,
                        'color': v['color'].copy(),
                        'opacity': v['opacity'],
                        'level': v['level'] + 1,
                        'ema_w_max': 0.0
                    }
                    new_voxels.append(child)
        voxels.remove(v)
        voxels.extend(new_voxels)

    for v in voxels:
        v['grad'] = {'center': np.zeros(3), 'color': np.zeros(3), 'opacity': 0.0}
```

## Operating characteristics
- **VRAM Reduction:** LiteVoxel reduces peak VRAM by ~40–60% while preserving low-frequency detail and maintaining comparable PSNR, SSIM, training time, and FPS on Mip-NeRF 360 (6 scenes) and Tanks & Temples (3 scenes) [S1, unofficial]. It reduces peak VRAM by up to 60% (down to 7.9 GB from 12 GB) while maintaining PSNR ≈ 32.13 dB and SSIM ≈ 0.937 [S2, unofficial].
- **Quality:** Matches SVRaster’s perceptual quality at 40–60% of peak VRAM, with less than 1% loss in PSNR, SSIM, or LPIPS [S2, unofficial].
- **Performance:** Maintains comparable PSNR/SSIM/FPS to SVRaster baseline [S1, unofficial].
- **Strengths:** Mitigates low-frequency underfitting, depth-biased pruning, and myopic subdivision. Binds VRAM and model size while improving low-frequency fidelity and boundary stability [S1, unofficial].
- **Limitations:** Requires careful tuning of hyperparameters like $\gamma(t)$, $\kappa$, and $\tau_b$. EMA-hysteresis and per-step caps add complexity to the adaptation loop [S1, unofficial].

## Background
LiteVoxel was introduced by Jee Won Lee and Jongseong Brad Choi, supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (Grant No. RS-2022-NR067080 and RS-2025-05515607) [S1, unofficial]. It addresses failure modes specific to sparse-voxel rasterization, targeting low-frequency fidelity, depth fairness, and sparsity stability [S1, unofficial]. It is an extension to SVRaster, introducing three modules to counteract low-frequency underfitting and memory overgrowth [S2, unofficial].

## Sources
[S1] LiteVoxel: Low-memory Intelligent Thresholding for Efficient Voxel Rasterization, https://doi.org/10.48550/arxiv.2511.02510, fetched 2026-10-26 (unofficial)
[S2] Sparse Voxel Rasterization (SVRaster), https://www.emergentmind.com/topics/sparse-voxel-rasterization-svraster, fetched 2026-10-27 (unofficial)
