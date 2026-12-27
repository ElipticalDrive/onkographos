# Block-NeRF

Also called: Block-based NeRF, Spatially Decomposed NeRF

## Overview
Block-NeRF scales Neural Radiance Fields to city-scale environments by decomposing the scene into multiple individually trained, memory-constrained NeRFs [S1][S3, unofficial]. It decouples rendering time from the total scene size by dynamically selecting and compositing only the relevant blocks for a given camera viewpoint [S1]. Unlike a single monolithic NeRF, it allows for piecewise updates and independent optimization of spatial regions [S1]. It differs from [Zip-NeRF Training Procedure](9538-zip-nerf-training-procedure.md) and [VaxNeRF](11379-vaxnerf.md) by using independent, separately trained MLPs per block rather than a single shared network with spatial hashing or voxel caching.

## How it works
Block-NeRF extends the mip-NeRF architecture [S1, S2] to handle large-scale outdoor data collected over time, addressing transient objects, pose errors, and appearance variations [S1].

### Inputs and Outputs
*   **Inputs:** A set of posed camera images covering a large area (e.g., street-level imagery), semantic segmentation masks for dynamic objects, and camera exposure metadata (shutter speed, analog gain) [S1].
*   **Outputs:** A collection of independent Block-NeRF models, one per spatial block, and rendered images for novel views via compositing [S1].

### Data Structures
Each Block-NeRF consists of three Multi-Layer Perceptrons (MLPs) [S1]:
1.  **Density Network ($f_\sigma$):**
    *   Input: Positional encoded position $\mathbf{x}$.
    *   Output: Density $\sigma$ and a feature vector $\mathbf{f}$.
    *   Structure: 8 layers, width 512 (Mission Bay) or 1024 (other experiments) [S1].
2.  **Color Network ($f_c$):**
    *   Input: Concatenation of $\mathbf{f}$, viewing direction $\mathbf{d}$, exposure embedding, and appearance embedding $\mathbf{a}$ [S1].
    *   Output: Color $\mathbf{c}$.
    *   Structure: 3 layers, width 128 [S1].
3.  **Visibility Network ($f_v$):**
    *   Input: Position $\mathbf{x}$ and viewing direction $\mathbf{d}$.
    *   Output: Predicted visibility/transmittance $\hat{T}$ [S1].
    *   Structure: 4 layers, width 128 [S1].

**Appearance Embeddings:** A latent vector $\mathbf{a}$ of dimension 32, optimized per image using Generative Latent Optimization [S1, S2].

**Pose Correction:** A learned offset per driving segment consisting of a translation vector and a $3 \times 3$ residual rotation matrix added to the identity matrix and normalized [S1].

### Steps

1.  **Scene Partitioning:**
    *   Divide the environment into spatial blocks [S1]. Typically, one Block-NeRF is placed at each intersection, covering the intersection and 75% of the way to the next, resulting in 50% overlap between adjacent blocks on connecting streets [S1].
    *   Apply a geographical filter to ensure training data for each block stays within its intended bounds [S1].

2.  **Preprocessing:**
    *   Use a semantic segmentation model to mask out transient objects (cars, pedestrians) [S1, S2].
    *   Process camera exposure information as $\gamma PE(\text{shutter speed} \times \text{analog gain} / t)$, where $\gamma PE$ is a sinusoidal positional encoding with 4 levels and $t=1000$ [S1].

3.  **Training Individual Block-NeRFs:**
    *   For each block, train $f_\sigma$, $f_c$, and $f_v$ independently [S1].
    *   **Density/Color Loss:** Standard NeRF volumetric rendering loss [S1].
    *   **Visibility Loss:** Train $f_v$ to predict transmittance $T_i$ using Mean Squared Error (MSE) loss, scaled by $10^{-6}$, supervised by the density $\sigma$ from $f_\sigma$ [S1, S2].
    *   **Pose Refinement:** Optimize pose offsets jointly with the NeRF [S1]. Initialize offsets to 0. Regularize the element-wise L2 norm of the offsets, scaled by $10^5$ initially, linearly decaying to $10^{-1}$ after 5000 iterations [S1].
    *   **Optimizer:** Adam [S1].
    *   **Batch Size:** 16384 [S1].
    *   **Iterations:** 300,000 [S1].
    *   **Learning Rate:** Annealed logarithmically from $2 \cdot 10^{-3}$ to $2 \cdot 10^{-5}$, with warm-up for the first 1024 iterations [S1].
    *   **Sampling:** 256 samples per ray during training (coarse and fine networks) [S1].

4.  **Appearance Matching:**
    *   To align adjacent Block-NeRFs, optimize their appearance embeddings to minimize the L2 loss between renders of overlapping areas [S1].
    *   Propagate optimized appearance iteratively through the scene starting from a root Block-NeRF [S1].

5.  **Inference (Rendering):**
    *   **Selection:** Compute visibility maps for all Block-NeRFs within a given radius of the camera. Discard Block-NeRFs with low visibility [S1, S2].
    *   **Rendering:** Render color images from the filtered Block-NeRFs [S1].
    *   **Compositing:** Interpolate the rendered images using Inverse Distance Weighting (IDW) in 2D image space [S1].
        *   Weight for block $i$: $w_i \propto \text{distance}(\mathbf{c}, \mathbf{x}_i)^{-p}$, where $\mathbf{c}$ is the camera origin, $\mathbf{x}_i$ is the block center, and $p$ is a power parameter (e.g., $p=4$ for Alamo Square, $p=1$ for Mission Bay) [S1, S2].
        *   Final color: $\mathbf{c}_{out} = \frac{\sum w_i \mathbf{c}_i}{\sum w_i}$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def integrate_positional_encoding(x, num_freqs=10):
    """Standard NeRF positional encoding [G]."""
    scales = np.array([2**i for i in range(num_freqs)])
    xb = np.reshape((x[..., None, :] * scales), (x.shape[0], -1))
    return np.concatenate([np.sin(xb), np.cos(xb)], axis=-1)

def ray_box_intersection(ray_origin, ray_dir, box_min, box_max):
    """Returns (t_min, t_max) of ray intersection with axis-aligned box [G]."""
    inv_dir = 1.0 / ray_dir
    t1 = (box_min - ray_origin) * inv_dir
    t2 = (box_max - ray_origin) * inv_dir
    t_min = np.maximum(t1, t2).min()
    t_max = np.minimum(t1, t2).max()
    if t_max < t_min:
        return -1.0, -1.0
    return t_min, t_max

def apply_pose_correction(ray_origin, ray_dir, pose_offset):
    """Applies learned translation and normalized 3x3 rotation to ray [G]."""
    R = pose_offset['rotation'] / np.linalg.norm(pose_offset['rotation'])
    t = pose_offset['translation']
    corrected_dir = R @ ray_dir
    corrected_origin = ray_origin + t
    return corrected_origin, corrected_dir

def sample_points_along_ray(origin, direction, num_samples, near=0.1, far=100.0):
    """Uniform sampling along ray [G]."""
    t_vals = np.linspace(near, far, num_samples)
    return origin + t_vals[:, None] * direction

def compute_transmittance(sigma, deltas):
    """Computes transmittance from density and step sizes [G]."""
    T = np.exp(-np.cumsum(sigma * deltas, axis=0))
    return T

def volumetric_render_block(block, camera, num_samples):
    """Standard NeRF volume rendering for a single block [G]."""
    points = sample_points_along_ray(camera.origin, camera.direction, num_samples)
    pe_points = integrate_positional_encoding(points)
    
    sigma, feature_vec = block.f_sigma(pe_points)
    app_emb = block.appearance_embeddings[camera.image_id]
    exposure_val = camera.shutter_speed * camera.analog_gain / 1000.0
    exposure_pe = np.sin(2 * np.pi * exposure_val * np.array([2**i for i in range(4)]))
    
    color_input = np.concatenate([feature_vec, camera.direction, exposure_pe, app_emb], axis=-1)
    color = block.f_c(color_input)
    
    deltas = np.diff(points, axis=0)[:, 0]
    deltas = np.append(deltas, 1e-10)
    
    T = compute_transmittance(sigma, deltas)
    alpha = 1.0 - np.exp(-sigma * deltas)
    weights = alpha * T
    rendered_color = np.sum(weights[:, None] * color, axis=0)
    return rendered_color

class BlockNeRF:
    def __init__(self, origin, width=1024):
        self.origin = origin
        self.f_sigma = MLP(8, width)
        self.f_c = MLP(3, 128)
        self.f_v = MLP(4, 128)
        self.appearance_embeddings = {}
        self.pose_offset = {'translation': np.zeros(3), 'rotation': np.eye(3)}

class MLP:
    def __init__(self, num_layers, width):
        self.weights = [np.random.randn(width, width) for _ in range(num_layers)]
        self.biases = [np.zeros(width) for _ in range(num_layers)]
    def forward(self, x):
        for w, b in zip(self.weights, self.biases):
            x = np.maximum(0, x @ w + b)
        return x

def train_block_nerf(block_data, block_origin):
    """Trains a single Block-NeRF for a specific spatial block [S1]."""
    block = BlockNeRF(block_origin, width=1024)
    optimizer = AdamOptimizer(lr=2e-3, warmup_steps=1024)
    
    for iteration in range(300000):
        reg_scale = 1e5 * max(1 - iteration/5000, 0) + 1e-1 * min(iteration/5000, 1)
        
        batch = sample_batch(block_data, batch_size=16384)
        
        for ray in batch:
            t_min, t_max = ray_box_intersection(ray.origin, ray.direction, 
                                                block_origin - 50, block_origin + 50)
            if t_max < 0:
                continue
                
            corrected_origin, corrected_dir = apply_pose_correction(ray.origin, ray.direction, block.pose_offset)
            points = sample_points_along_ray(corrected_origin, corrected_dir, 256)
            pe_points = integrate_positional_encoding(points)
            
            sigma, feature_vec = block.f_sigma(pe_points)
            app_emb = block.appearance_embeddings[ray.image_id]
            exposure_val = ray.shutter_speed * ray.analog_gain / 1000.0
            exposure_pe = np.sin(2 * np.pi * exposure_val * np.array([2**i for i in range(4)]))
            
            color_input = np.concatenate([feature_vec, ray.direction, exposure_pe, app_emb], axis=-1)
            color = block.f_c(color_input)
            
            vis_input = np.concatenate([pe_points, ray.direction], axis=-1)
            vis_pred = block.f_v(vis_input)
            
            deltas = np.diff(points, axis=0)[:, 0]
            deltas = np.append(deltas, 1e-10)
            transmittance = np.exp(-np.cumsum(sigma[:-1] * deltas[:-1], axis=0))
            
            color_loss = np.mean((color - ray.pixel_color)**2)
            vis_loss = np.mean((vis_pred - transmittance)**2) * 1e-6
            pose_loss = np.sum(block.pose_offset['rotation']**2 + block.pose_offset['translation']**2) * reg_scale
            
            total_loss = color_loss + vis_loss + pose_loss
            optimizer.step([block.f_sigma.weights, block.f_c.weights, block.f_v.weights, block.pose_offset], [total_loss])

def render_block_nerf(camera, block_nerfs):
    """Renders a view by compositing relevant Block-NeRFs [S1]."""
    RENDER_RADIUS = 500.0
    VISIBILITY_THRESHOLD = 0.1
    
    active_blocks = []
    for block in block_nerfs:
        if np.linalg.norm(camera.origin - block.origin) > RENDER_RADIUS:
            continue
        center_vis = block.f_v(integrate_positional_encoding(block.origin) + np.zeros_like(block.origin))
        if center_vis < VISIBILITY_THRESHOLD:
            continue
        active_blocks.append(block)
        
    renders = []
    for block in active_blocks:
        img = volumetric_render_block(block, camera, num_samples=512)
        renders.append((img, block.origin))
        
    if not renders:
        return np.zeros((900, 1200, 3))
        
    final_image = np.zeros_like(renders[0][0])
    weight_sum = 0.0
    
    for img, origin in renders:
        dist = np.linalg.norm(camera.origin - origin)
        weight = dist ** -4 
        final_image += img * weight
        weight_sum += weight
        
    return final_image / weight_sum

class AdamOptimizer:
    def __init__(self, lr, warmup_steps):
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.step_count = 0
    def step(self, params, grads):
        self.step_count += 1
        current_lr = self.lr * min(self.step_count / self.warmup_steps, 1.0)
        for p, g in zip(params, grads):
            p -= current_lr * g

def sample_batch(data, batch_size):
    return data[:batch_size]
```

### Parameters and Edge Cases
*   **Overlap:** 50% overlap is typical between adjacent blocks on connecting streets [S1]. Reducing overlap improves PSNR/SSIM but increases block size constraints; overlap is necessary to avoid temporal artifacts during interpolation [S1].
*   **Transient Objects:** Masked out using semantic segmentation [S1]. If not properly masked, they cause artifacts [S1].
*   **Pose Errors:** Addressed by learned pose offsets [S1]. Regularization is critical in early training to prevent instability [S1].
*   **Exposure:** Handled via $\gamma PE$ encoding. Allows modifying exposure at inference [S1].

## Subtopics

### Inverse Distance Weighting (IDW) Interpolation
A method for blending outputs from multiple Block-NeRFs based on the distance between the camera and the Block-NeRF centers to smooth transitions [S1].
*   **Definition:** Weights are calculated as $w_i \propto \text{distance}(\mathbf{c}, \mathbf{x}_i)^{-p}$ in 2D image space [S1].
*   **Performance:** On the Mission Bay dataset, IDW 2D achieved PSNR 26.59, SSIM 0.890, LPIPS 0.278, compared to Nearest Neighbor's PSNR 26.40 [S1].
*   **Comparison:** IDW 2D is preferred for flythrough videos for temporal consistency. IDW 3D (using projected 3D points) suffers from artifacts if depth predictions are incorrect [S1]. Nearest neighbor is least compute-intensive but has harsh jumps [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time is decoupled from scene size [S1]. Only a subset of blocks (typically <3) are rendered per frame [S1].
*   **Memory Complexity:** Each Block-NeRF fits into memory independently [S1]. Total memory scales with the number of blocks, but each block is small [S1].
*   **Performance:** Training takes 9-24 hours per Block-NeRF on 32 TPU v3 cores [S1]. Rendering a 1200x900px image for a single block takes ~5.9 seconds [S1].
*   **Strengths:** Scales to arbitrarily large environments (e.g., entire neighborhoods). Allows piecewise updates without retraining the whole scene [S1].
*   **Limitations:** Requires overlap for seamless compositing. Distant objects may be blurrier due to unbounded volumetric sampling [S1]. Real-time rendering is challenging due to MLP evaluation cost [S1].
*   **When to use:** Large-scale urban reconstruction, autonomous driving simulation, city-scale mapping [S1][S3, unofficial].
*   **When not to use:** Small scenes where a single NeRF suffices, or applications requiring real-time interactive frame rates without significant optimization [S1].

## Background
Block-NeRF was introduced by Matthew Tancik, Vincent Casser, Xinchen Yan, Ben Mildenhall, Pratul P. Srinivasan, Jonathan T. Barron, Sabeek Pradhan, and Henrik Kretzschmar in arXiv:2202.05263v1 on Feb 10, 2022 [S1]. It was developed to address the limitations of single NeRFs in scaling to city-sized environments, leveraging data collected from Waymo autonomous vehicles [S1]. It builds on mip-NeRF and NeRF-W [S1, S2].

## Sources
[S1] Block-NeRF: Scalable Large Scene Neural View Synthesis, https://doi.org/10.1109/cvpr52688.2022.00807, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
