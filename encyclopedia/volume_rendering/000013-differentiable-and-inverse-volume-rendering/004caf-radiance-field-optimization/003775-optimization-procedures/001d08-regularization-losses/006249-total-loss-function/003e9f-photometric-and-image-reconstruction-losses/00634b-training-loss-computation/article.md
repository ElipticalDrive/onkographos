# Training Loss Computation

Also called: Composite Training Loss with Regularization, Total Training Loss

## Overview
This method computes the scalar training loss for differentiable volume rendering by aggregating a photometric reconstruction error with optional regularization terms for albedo, BRDF, and light source smoothness [S1, unofficial][S2]. It distinguishes itself from simpler photometric losses by explicitly incorporating spatial and cross-channel Total Variation (TV) penalties for light sources and smoothness constraints for material properties, addressing the instability of training implicit surfaces without large initial meshes [S1, unofficial].

## How it works
**Inputs:**
- Rendered RGB color $\hat{\mathbf{C}}(\mathbf{r})$ and ground truth RGB $\mathbf{C}(\mathbf{r})$ for a batch of rays [S1, unofficial].
- Albedo $\mathbf{a}$ and BRDF parameters $\mathbf{b}$ (if noise-based smoothness is enabled) [S1, unofficial].
- Light source field $\mathbf{L}$ (if TV regularization is enabled) [S1, unofficial].
- Hit mask $m$ indicating valid ray intersections [S1, unofficial].
- Hyperparameters: `albedo_smooth_weight`, `brdf_smooth_weight`, `light_tv_weight`, `light_achro_weight`, `mask_volume_clipped` [S1, unofficial].

**Data Structures:**
- Tensors for all inputs with shape matching the batch size and channel dimensions [G].
- Mask values are clamped to $[10^{-3}, 1-10^{-3}]$ to prevent exploding gradients when the predicted mask is close to 1 but the ground truth is 0 [S1, unofficial].

**Steps:**
1. **Image Reconstruction Loss:** Compute the Mean Squared Error (MSE) between rendered and ground truth RGB, masked by the hit mask [S1, unofficial].
   $$ \mathcal{L}_{photo} = \frac{1}{N} \sum_{i=1}^{N} m_i \| \hat{\mathbf{C}}_i - \mathbf{C}_i \|_2^2 $$
2. **Albedo/BRDF Smoothness (Optional):** If noise is enabled, jitter the albedo and BRDF inputs [S1, unofficial]. Compute L1 or MSE loss between the original and jittered outputs, weighted by `albedo_smooth_weight` and `brdf_smooth_weight` [S1, unofficial].
3. **Light Source TV (Optional):** If `light_tv_weight > 0`, compute spatial TV for the light source field [S1, unofficial]. This is the sum of squared differences in the x and y directions [S1, unofficial].
4. **Light Source Achromatic TV (Optional):** If `light_achro_weight > 0`, compute cross-channel TV for the light source [S1, unofficial]. This is the sum of squared differences in the channel direction [S1, unofficial].
5. **Total Loss Aggregation:** Sum the photometric loss and all active regularization terms [S1, unofficial]. Apply global training loss scale factors to all loss terms [S1, unofficial].

**Formula:**
The total loss is defined as [S2]:
$$ \mathcal{L} = \| \hat{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r}) \|_2^2 + \mathcal{L}^s + \mathcal{L}^d $$
Where $\mathcal{L}^s$ and $\mathcal{L}^d$ represent static and dynamic regularization components, which in the implementation context include the albedo/BRDF smoothness and light source TV terms [S1, unofficial][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_training_loss(rendered_rgb, target_rgb, hit_mask,
                          albedo=None, brdf=None, light_source=None,
                          albedo_smooth_weight=0.0, brdf_smooth_weight=0.0,
                          light_tv_weight=0.0, light_achro_weight=0.0,
                          mask_volume_clipped=1e-3, loss_scale=1.0):
    # Clamp mask to [mask_volume_clipped, 1 - mask_volume_clipped] [S1, unofficial]
    mask = clamp(hit_mask, mask_volume_clipped, 1.0 - mask_volume_clipped)
    
    # 1. Photometric Loss: MSE between rendered and target RGB, masked [S1, unofficial]
    diff_sq = [(r - t) ** 2 for r, t in zip(rendered_rgb, target_rgb)]
    photo_loss = mean([m * d for m, d in zip(mask, diff_sq)])
    
    total_loss = photo_loss * loss_scale
    
    # 2. Albedo/BRDF Smoothness: L1 between original and jittered versions [S1, unofficial]
    if albedo_smooth_weight > 0 and albedo is not None:
        albedo_jittered = [a + uniform_noise(0.01) for a in albedo] # [G]
        albedo_loss = mean([abs(a - j) for a, j in zip(albedo, albedo_jittered)])
        total_loss += albedo_smooth_weight * albedo_loss * loss_scale
        
    if brdf_smooth_weight > 0 and brdf is not None:
        brdf_jittered = [b + uniform_noise(0.01) for b in brdf] # [G]
        brdf_loss = mean([abs(b - j) for b, j in zip(brdf, brdf_jittered)])
        total_loss += brdf_smooth_weight * brdf_loss * loss_scale
        
    # 3. Light Source Spatial TV: sum of squared differences in x and y [S1, unofficial]
    if light_tv_weight > 0 and light_source is not None:
        dx = [(light_source[i+1][j] - light_source[i][j]) ** 2 for i in range(len(light_source)-1) for j in range(len(light_source[0]))]
        dy = [(light_source[i][j+1] - light_source[i][j]) ** 2 for i in range(len(light_source)) for j in range(len(light_source[0])-1)]
        tv_loss = mean(dx + dy)
        total_loss += light_tv_weight * tv_loss * loss_scale
        
    # 4. Light Source Cross-Channel TV: sum of squared differences in channel direction [S1, unofficial]
    if light_achro_weight > 0 and light_source is not None:
        dc = [(light_source[i][j][k+1] - light_source[i][j][k]) ** 2 for i in range(len(light_source)) for j in range(len(light_source[0])) for k in range(len(light_source[0][0])-1)]
        achro_loss = mean(dc)
        total_loss += light_achro_weight * achro_loss * loss_scale
        
    return total_loss

def clamp(tensor, min_val, max_val):
    return [[max(min_val, min(max_val, x)) for x in row] for row in tensor]

def uniform_noise(scale=0.01):
    import random
    return random.uniform(-scale, scale) # [G]

def mean(tensor):
    return sum(tensor) / len(tensor)
```

**Parameters:**
- `mask_volume_clipped`: Default $10^{-3}$ [S1, unofficial].
- `albedo_smooth_weight`, `brdf_smooth_weight`: Weights for material smoothness [S1, unofficial].
- `light_tv_weight`, `light_achro_weight`: Weights for light source regularization [S1, unofficial].

## Operating characteristics
- **Complexity:** Linear in the number of rays $N$ for the photometric term [S1, unofficial]. TV terms add complexity proportional to the spatial resolution of the light source field [S1, unofficial].
- **Strengths:** Stabilizes training for implicit surfaces lacking large initial meshes by enforcing smoothness on material and light properties [S1, unofficial].
- **Limitations:** Not given in the sources.

## Background
This loss formulation is used in the L-Tracing framework for training dynamic radiance fields [S1, unofficial][S2]. It addresses the challenge of simultaneous camera pose, focal length, and radiance field estimation in unbounded scenes [S2]. The specific inclusion of light source TV and albedo/BRDF smoothness is detailed in the L-Tracing implementation [S1, unofficial].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S2] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
