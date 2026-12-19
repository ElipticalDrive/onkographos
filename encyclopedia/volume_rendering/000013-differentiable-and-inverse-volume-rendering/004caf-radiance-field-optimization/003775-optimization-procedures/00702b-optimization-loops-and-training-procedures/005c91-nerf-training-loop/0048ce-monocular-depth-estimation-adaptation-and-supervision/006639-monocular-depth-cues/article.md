# Monocular Depth Cues
Also called: Monocular geometric cues, off-the-shelf depth prediction
## Overview
Monocular Depth Cues extract relative geometric priors (depth and surface normals) from input RGB images using pretrained monocular depth estimators (MDE) to regularize neural implicit surface reconstruction [S1]. Unlike learned depth completion or multi-view stereo methods, this approach relies entirely on single-image priors without requiring multi-view consistency during cue generation, making it applicable to sparse-view or single-view scenarios [S1]. It sets itself apart by providing complementary local (normal) and semi-local (depth) constraints that guide the optimization of implicit fields, particularly in textureless or ambiguous regions [S1].

## How it works
**Inputs and Outputs:**
- Input: RGB image $I$ of resolution $H \times W$ [S1].
- Output: Relative depth map $\bar{D}$ and surface normal map $\bar{N}$, both of resolution $H \times W$ (or lower resolution if downsampled) [S1].

**Data Structures:**
- $\bar{D}$: Float32 tensor of shape $(H, W)$, values in $[0, 1]$ representing relative depth [S1].
- $\bar{N}$: Float32 tensor of shape $(H, W, 3)$, values in $[-1, 1]$ representing surface normals [S1].

**Steps:**
1. **Cue Generation:** Pass the input RGB image $I$ through a pretrained monocular depth predictor $G_\phi$ (e.g., Omnidata [S1]). The model outputs the relative depth map $\bar{D}$ and the surface normal map $\bar{N}$ [S1].
   - Note: The absolute scale of $\bar{D}$ is unknown and scene-dependent [S1].
2. **Alignment (if required):** If the cues are to be used for supervision against a rendered metric depth $D_{\text{rendered}}$, align $\bar{D}$ to $D_{\text{rendered}}$ using a linear transformation $w \cdot \bar{D} + q$, where $w$ (scale) and $q$ (shift) are computed via least-squares optimization [G]. Apply a stop-gradient operator $\text{sg}(\cdot)$ to prevent gradients from flowing back into the MDE network [G]. MonoSDF references this alignment procedure as Eq. 21 [S1].
3. **Loss Computation:** Compute the depth consistency loss $\mathcal{L}_{\text{depth}}$ between the aligned relative depth and the rendered depth using L1 or L2 distance [G]. Compute the normal consistency loss $\mathcal{L}_{\text{normal}}$ between $\bar{N}$ and the rendered normals [G].

**Formulas:**
- Depth Loss: $\mathcal{L}_{\text{depth}} = \| \text{sg}(w \cdot \bar{D} + q) - D_{\text{rendered}} \|_1$ [G].
- Normal Loss: $\mathcal{L}_{\text{normal}} = 1 - \bar{N} \cdot N_{\text{rendered}}$ [G].

**Parameters:**
- Predictor: Omnidata [S1].
- Resolution: Standard cues are generated at $384 \times 384$ [S1].

**Edge Cases and Pitfalls:**
- **Scale Ambiguity:** MDE outputs are relative; direct comparison with metric depth without alignment leads to incorrect supervision [S1].
- **Local vs. Global:** Normal cues capture local geometric detail, while depth cues provide semi-local relative information; they are complementary [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_monocular_cues(image_rgb, predictor):
    """
    Generate relative depth and normal maps from an RGB image using a pretrained predictor.
    
    Args:
        image_rgb: Tensor of shape (H, W, 3), RGB image.
        predictor: Pretrained monocular depth estimator (e.g., Omnidata).
        
    Returns:
        depth_map: Tensor of shape (H, W), relative depth.
        normal_map: Tensor of shape (H, W, 3), surface normals.
    """
    # The predictor is frozen and does not receive gradients
    depth_map, normal_map = predictor(image_rgb)
    return depth_map, normal_map

def compute_least_squares(depth_map, rendered_depth):
    """Compute scale w and shift q via least-squares: min ||w*d + q - r||^2."""
    d = [float(x) for x in depth_map.flatten()]
    r = [float(x) for x in rendered_depth.flatten()]
    n = len(d)
    sum_d2 = sum(x*x for x in d)
    sum_d = sum(d)
    sum_dr = sum(x*y for x,y in zip(d, r))
    sum_r = sum(r)
    det = sum_d2 * n - sum_d * sum_d
    if det == 0:
        return 1.0, 0.0
    w = (n * sum_dr - sum_d * sum_r) / det
    q = (sum_d2 * sum_r - sum_d * sum_dr) / det
    return w, q

def stop_gradient(tensor):
    """Detach tensor from computation graph."""
    return tensor.detach()

def l1_loss(pred, target):
    """Compute L1 loss."""
    return sum(abs(p - t) for p, t in zip(pred.flatten(), target.flatten())) / len(pred.flatten())

def angular_loss(pred, target):
    """Compute angular loss between normal vectors."""
    pred_flat = [float(x) for x in pred.flatten()]
    target_flat = [float(x) for x in target.flatten()]
    n = len(pred_flat) // 3
    loss = 0.0
    for i in range(n):
        px, py, pz = pred_flat[i*3], pred_flat[i*3+1], pred_flat[i*3+2]
        tx, ty, tz = target_flat[i*3], target_flat[i*3+1], target_flat[i*3+2]
        norm_p = math.sqrt(px*px + py*py + pz*pz) + 1e-6
        norm_t = math.sqrt(tx*tx + ty*ty + tz*tz) + 1e-6
        dot = (px*tx + py*ty + pz*tz) / (norm_p * norm_t)
        loss += 1.0 - dot
    return loss / n

def align_and_compute_loss(depth_map, normal_map, rendered_depth, rendered_normal):
    """
    Align relative depth to rendered metric depth and compute consistency losses.
    
    Args:
        depth_map: Relative depth map from MDE.
        normal_map: Normal map from MDE.
        rendered_depth: Metric depth rendered from the NeRF/implicit field.
        rendered_normal: Normal rendered from the NeRF/implicit field.
        
    Returns:
        depth_loss: Scalar, L1 loss between aligned depth and rendered depth.
        normal_loss: Scalar, Angular loss between aligned normal and rendered normal.
    """
    # Compute scale and shift via least-squares
    w, q = compute_least_squares(depth_map, rendered_depth)
    
    # Align depth map
    aligned_depth = w * depth_map + q
    
    # Apply stop-gradient to prevent MDE update
    aligned_depth_sg = stop_gradient(aligned_depth)
    
    # Compute depth loss
    depth_loss = l1_loss(aligned_depth_sg, rendered_depth)
    
    # Compute normal loss
    normal_loss = angular_loss(normal_map, rendered_normal)
    
    return depth_loss, normal_loss
```

## Subtopics

### [Heuristic Depth Estimation](24328-heuristic-depth-estimation.md)
Heuristic Depth Estimation generates a pseudo-depth map from a single RGB image without machine learning, using luminance, local contrast, center bias, and vertical gradient to create a smooth relief. Unlike learned methods that output metric or normalized disparity, this method produces a normalized relative depth map where higher values indicate closer proximity, derived from geometric and photometric priors.

### Divide-and-conquer high-resolution cue generation
A method to generate higher-resolution monocular depth and normal maps by partitioning the input image into overlapping sub-images, predicting cues for each, merging them, and aligning them to recover fine details lost at lower resolutions [S1].
- **Steps:**
  1. Partition a high-resolution input image into multiple overlapping sub-images [S1].
  2. Predict monocular depth and normal maps for each sub-image using a pretrained predictor (e.g., Omnidata) [S1].
  3. Merge the predictions from all sub-images into a single high-resolution depth and normal map [S1].
  4. Align the merged depth maps using Eq. 21 from [S1] (linear alignment).
- **Comparison:** Produces cues with more fine details compared to the standard $384 \times 384$ resolution cues used in the main pipeline [S1].
- **Usage:** Used in MonoSDF to train neural implicit surface reconstruction models when higher-quality geometric priors are desired [S1].

## Operating characteristics
- **Time Complexity:** Depends on the MDE predictor [G]. Omnidata is a deep neural network; inference time is proportional to image resolution [G]. High-resolution generation via divide-and-conquer increases computational cost due to multiple predictions and merging [S1].
- **Memory Complexity:** Requires storing depth and normal maps for each input view [G].
- **Strengths:** Provides strong geometric priors for sparse-view or single-view reconstruction; complements multi-view cues; easy to integrate with existing implicit surface methods [S1].
- **Limitations:** MDE outputs are relative and absolute scale is unknown; performance depends on the quality of the pretrained MDE model [S1].

## Background
Monocular Depth Cues were introduced in MonoSDF (2022) as a method to explore monocular geometric cues for neural implicit surface reconstruction [S1]. The method leverages pretrained monocular depth and normal predictors (Omnidata) to provide geometric priors that guide the optimization of implicit fields, particularly in scenarios with limited input views [S1]. The approach has been extended to high-resolution cue generation via divide-and-conquer strategies to capture finer geometric details [S1].

## Sources
[S1] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26
