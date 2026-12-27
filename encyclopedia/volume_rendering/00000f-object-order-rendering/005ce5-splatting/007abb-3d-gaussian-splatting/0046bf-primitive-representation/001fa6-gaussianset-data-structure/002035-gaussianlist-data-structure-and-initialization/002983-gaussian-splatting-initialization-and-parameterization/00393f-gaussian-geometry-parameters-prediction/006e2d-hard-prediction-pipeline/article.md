# Hard Prediction Pipeline


## Overview
The Hard Prediction Pipeline generates 3D Gaussian primitives from a monocular depth predictor and refines their geometry to strictly match a target depth map, applying covariance adjustments if specified [S1, unofficial]. It enforces a hard constraint on camera-space Z-coordinates for specific pixels, ensuring generated Gaussians adhere to authoritative depth data while preserving lateral ray positions [S1, unofficial]. The method integrates external depth priors with a target depth map, using a transition zone to avoid depth cliffs without altering unmodified background regions [S1, unofficial].

## How it works
The method takes an input RGB image, a predicted depth map (from a monodepth network), a target depth map (containing holes), and camera intrinsics [S1, unofficial]. It outputs a set of 3D Gaussian parameters (means, singular values, opacities) and diagnostic metrics [S1, unofficial].

### Inputs and Outputs
- **Inputs**:
  - `rgb`: Input image of shape `(H, W, 3)`.
  - `predicted_depth`: Output from a monodepth predictor (disparity or depth).
  - `target_depth`: Reference depth map, potentially with holes (NaN or invalid values).
  - `hole_mask`: Boolean mask indicating invalid regions in `target_depth`.
  - `intrinsic`: Camera intrinsic matrix $K$ (3x3).
  - `args`: Configuration parameters (see Parameters).
- **Outputs**:
  - `gaussians`: 3D Gaussian parameters (means, singular values, opacities).
  - `metrics`: Depth error metrics, rendering quality, and diagnostic flags [S1, unofficial].

### Data Structures
The core data structure is a grid of Gaussians that is flattened for storage [S1, unofficial]. Each grid cell stores:
- **Mean**: $(x, y, z)$ in camera space.
- **Singular values**: $(s_x, s_y, s_z)$ representing scale.
- **Opacity**: Scalar $\alpha$.
- **Base coordinates**: $(base\_x, base\_y)$ for surface Jacobian computation [S1, unofficial].

### Parameters
- `internal`: Tuple `(1536, 1536)`, fixed internal resolution for model inference [S1, unofficial].
- `surface_tangent_sigma`: In $(0, 2]$ [S1, unofficial].
- `surface_normal_min_ratio`, `surface_normal_max_ratio`: In $[0, 1]$ with $\le 1.0$ [S1, unofficial].
- `surface_max_stretch`: $\ge 1.0$ [S1, unofficial].
- `edge_blend_pixels`: Default 16.0 [S1, unofficial].
- `max_boundary_p95`: Default 0.035 [S1, unofficial].
- `max_plane_angle_deg`: Default 5.0 [S1, unofficial].
- `max_hole_plane_p95`: Default 0.035 [S1, unofficial].
- `planar_ring_p95`: Default 0.12 [S1, unofficial].
- `max_nonplanar_calibration_p95`: Default 0.50 [S1, unofficial].
- `max_nonplanar_gradient_ratio`: Default 6.0 [S1, unofficial].
- `nonplanar_depth_envelope_margin`: Default 0.75 [S1, unofficial] [S1, unofficial].

### Steps

1. **Preprocessing and Validation**:
   - Validate input files exist and CUDA is available [S1, unofficial].
   - Load `rgb`, `target_depth`, `hole_mask`, and `camera_json` (extracting $K$ and focal length) [S1, unofficial].
   - Validate dimensions match. Ensure `target_depth` is dense, finite, and $> 1.0 \times 10^{-3}$ where valid [S1, unofficial].
   - Resize `rgb` and `target_depth` to `internal` resolution $(1536, 1536)$ using bilinear interpolation [S1, unofficial].

2. **Monodepth Processing**:
   - Compute `monodepth` from the predictor's output:
     $$ \text{monodepth} = \frac{\text{disparity\_factor}}{\text{monodepth\_output.disparity}} $$
     where $\text{disparity\_factor} = \frac{\text{focal}}{\text{width}}$. Clamp `monodepth` to $[10^{-4}, 10^4]$ [S1, unofficial].
   - If `monodepth` has 2 channels, compute ratio:
     $$ \text{ratio} = \frac{\text{monodepth}[:, 1:2]}{\text{monodepth}[:, 0:1]} $$
     Clamp `ratio` to $[1.01, 2.0]$. Create `injected_depth` as $[\text{target\_resized}, \text{target\_resized} \times \text{ratio}]$ [S1, unofficial].

3. **Initial Gaussian Generation**:
   - Run `init_model` on `image_resized` and `injected_depth` to get `init_output` [S1, unofficial].
   - Extract features using `feature_model` with `init_output.feature_input` and `monodepth_output.output_features` [S1, unofficial].
   - Predict delta using `prediction_head`, then compose `gaussians_grid` using `gaussian_composer` with `delta`, `base_values`, and `global_scale` [S1, unofficial].

4. **Hard Depth Anchoring (Refinement)**:
   - Interpolate `target_resized` to the grid resolution of `gaussians_grid` (matching opacities shape) to get `target_grid` [S1, unofficial].
   - Compute `depth_ratio`:
     $$ \text{depth\_ratio} = \frac{\text{target\_grid}}{\max(\text{old\_means}[:, 2], 10^{-6})} $$
     where `old_means` are the Z-coordinates of the initially generated Gaussians [S1, unofficial].
   - Update means:
     $$ \text{means}[:, :, 0] = \text{old\_means} \times \text{depth\_ratio}[:, \text{None}] $$
     $$ \text{means}[:, :, 2] = \text{target\_grid} $$
     This preserves lateral ray positions (X, Y) and sets the camera Z exactly to `target_grid` [S1, unofficial].
   - Scale singular values:
     $$ \text{singular\_values}[:, :, 0] = \text{singular\_values}[:, :, 0] \times \text{depth\_ratio}[:, \text{None}] $$
   - If multiple layers are used, set `opacities[:, 1:] = 0.0` to disable unsupervised layers [S1, unofficial].
   - Create `anchored_grid` with updated means, singular values, and opacities. Flatten to `gaussians_ndc` [S1, unofficial].

5. **Unprojection and Surface Jacobian**:
   - Unproject `gaussians_ndc` to camera space using the identity view matrix and `intrinsic_resized` (scaled by `internal/width` and `internal/height`) [S1, unofficial].
   - Compute `surface_ndc` from $\text{target\_grid} \times \text{base\_x}$, $\text{target\_grid} \times \text{base\_y}$, $\text{target\_grid}$ and unproject to get `surface_camera` [S1, unofficial].
   - If `covariance_mode` is `'surface_jacobian'`, call `surface_jacobian_covariance` with `gaussians`, `surface_camera`, and parameters [S1, unofficial].

6. **LingBot Fusion (Hole Filling)**:
   - Calibrate the predicted depth (LingBot) to the observed camera-Z in the surrounding context ring using robust affine transformation [S1, unofficial].
   - Fill missing hole depth by smoothly extrapolating calibrated values inside the hole, avoiding depth cliffs [S1, unofficial].
   - Blend boundary pixels using a polynomial easing function:
     $$ \text{blend} = \text{clip}\left(\frac{\text{distance}}{\text{edge\_blend\_pixels}}, 0.0, 1.0\right) $$
     $$ \text{blend} = \text{blend}^2 (3 - 2 \cdot \text{blend}) $$
     $$ \text{hole\_depth} = \text{nearest\_source} \cdot (1 - \text{blend}) + \text{calibrated} \cdot \text{blend} $$
   - Ensure bit-exact preservation of depth outside the hole mask [S1, unofficial].

7. **Evaluation and Output**:
   - Compute error metrics: `error = abs(camera_grid_cpu - target_grid_cpu)` [S1, unofficial].
   - Render Gaussians to get `rgb_render`, `depth_render`, `alpha_render` [S1, unofficial].
   - Compute depth metrics and alpha quality [S1, unofficial].
   - Save Gaussians to PLY and rendered images. Check against failure thresholds (e.g., `layer0_center_absolute_error_p99 > 0.005`) [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import cv2
from scipy import ndimage

def robust_affine(x: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray]:
    if x.size < 1000:
        raise RuntimeError("too few calibration samples")
    design = np.stack([x, np.ones_like(x)], axis=1).astype(np.float64)
    target = y.astype(np.float64)
    weights = np.ones_like(target)
    solution = np.array([1.0, 0.0], dtype=np.float64)
    for _ in range(8):
        root_w = np.sqrt(weights)
        solution = np.linalg.lstsq(design * root_w[:, None], target * root_w, rcond=None)[0]
        residual = target - design @ solution
        center = np.median(residual)
        mad = np.median(np.abs(residual - center))
        scale = max(1.4826 * mad, 1.0e-5)
        normalized = np.abs(residual - center) / (2.5 * scale)
        weights = np.ones_like(normalized)
        np.divide(1.0, normalized, out=weights, where=normalized > 1.0)
    return float(solution[0]), float(solution[1]), target - design @ solution

def robust_plane(points: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    keep = np.ones(points.shape[0], dtype=bool)
    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    offset = 0.0
    for _ in range(6):
        active = points[keep]
        center = np.median(active, axis=0)
        _, _, vh = np.linalg.svd(active - center, full_matrices=False)
        normal = vh[-1]
        normal /= np.linalg.norm(normal)
        offset = -float(normal @ center)
        residual = np.abs(points @ normal + offset)
        active_residual = residual[keep]
        med = float(np.median(active_residual))
        mad = float(np.median(np.abs(active_residual - med)))
        limit = max(med + 3.5 * 1.4826 * mad, 0.002)
        next_keep = residual <= limit
        if next_keep.sum() < 100 or np.array_equal(next_keep, keep):
            break
        keep = next_keep
    residual = np.abs(points @ normal + offset)
    return normal, offset, residual

def unproject_ndc(ndc_coords: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    # ndc_coords: (N, 3) in [0,1] or normalized device coordinates
    # Returns camera space points (N, 3)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    x = (ndc_coords[:, 0] - cx) / fx * ndc_coords[:, 2]
    y = (ndc_coords[:, 1] - cy) / fy * ndc_coords[:, 2]
    return np.stack([x, y, ndc_coords[:, 2]], axis=1)

def hard_prediction_pipeline(rgb, predicted_depth, target_depth, hole_mask, intrinsic, args):
    # 1. Preprocessing
    internal_res = (1536, 1536)
    rgb_resized = cv2.resize(rgb, internal_res, interpolation=cv2.INTER_LINEAR)
    target_resized = cv2.resize(target_depth, internal_res, interpolation=cv2.INTER_LINEAR)
    
    # 2. Monodepth Processing
    focal = intrinsic[0, 0]
    width = rgb.shape[1]
    disparity_factor = focal / width
    monodepth = disparity_factor / predicted_depth
    monodepth = np.clip(monodepth, 1e-4, 1e4)
    
    if monodepth.ndim == 3 and monodepth.shape[2] == 2:
        ratio = monodepth[:, :, 1:2] / monodepth[:, :, 0:1]
        ratio = np.clip(ratio, 1.01, 2.0)
        injected_depth = np.stack([target_resized, target_resized * ratio], axis=2)
    else:
        injected_depth = target_resized
    
    # 3. Initial Gaussian Generation
    # [G] Standard neural network forward pass; source does not specify architecture
    init_output = init_model(rgb_resized, injected_depth)
    features = feature_model(init_output.feature_input, predicted_depth.output_features)
    delta = prediction_head(features)
    gaussians_grid = gaussian_composer(delta, base_values, global_scale)
    
    # 4. Hard Depth Anchoring
    target_grid = cv2.resize(target_resized, gaussians_grid.opacities.shape[:2], interpolation=cv2.INTER_LINEAR)
    old_z = np.clip(gaussians_grid.means[:, :, 2], 1e-6, None)
    depth_ratio = target_grid / old_z
    
    gaussians_grid.means[:, :, 0] = gaussians_grid.means[:, :, 0] * depth_ratio[:, :, None]
    gaussians_grid.means[:, :, 2] = target_grid
    
    gaussians_grid.singular_values[:, :, 0] = gaussians_grid.singular_values[:, :, 0] * depth_ratio[:, :, None]
    
    if gaussians_grid.opacities.ndim > 1 and gaussians_grid.opacities.shape[1] > 1:
        gaussians_grid.opacities[:, 1:] = 0.0
        
    gaussians_ndc = gaussians_grid.flatten()
    
    # 5. Unprojection
    intrinsic_resized = intrinsic.copy()
    intrinsic_resized[0, :] *= internal_res[0] / width
    intrinsic_resized[1, :] *= internal_res[1] / rgb.shape[0]
    
    gaussians_camera = unproject_ndc(gaussians_ndc, intrinsic_resized)
    
    if args.covariance_mode == 'surface_jacobian':
        surface_ndc = np.stack([
            target_grid * gaussians_grid.base_x,
            target_grid * gaussians_grid.base_y,
            target_grid
        ], axis=-1).flatten()
        surface_camera = unproject_ndc(surface_ndc, intrinsic_resized)
        # [G] Source calls surface_jacobian_covariance but does not provide formula
        gaussians_camera = surface_jacobian_covariance(gaussians_camera, surface_camera, args)
        
    # 6. LingBot Fusion
    # Calibrate predicted depth to target depth in context ring
    calibration_mask = ~hole_mask & np.isfinite(target_resized) & (target_resized > 1e-3)
    scale, offset, _ = robust_affine(predicted_depth[calibration_mask], target_resized[calibration_mask])
    calibrated = scale * predicted_depth + offset
    calibrated_valid = np.isfinite(calibrated) & (calibrated > 1e-3)
    
    # Fill holes
    missing = hole_mask & ~calibrated_valid
    if np.any(missing):
        distance, nearest = ndimage.distance_transform_edt(~calibrated_valid, return_indices=True)
        source_safe = np.where(calibrated_valid, calibrated, 0.0)
        nearest_source = source_safe[nearest[0], nearest[1]]
        blend = np.clip(distance / args.edge_blend_pixels, 0.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        hole_depth = np.zeros_like(calibrated)
        hole_depth[missing] = (nearest_source[missing] * (1.0 - blend[missing]) + calibrated[missing] * blend[missing]).astype(np.float32)
        calibrated = np.where(missing, hole_depth, calibrated)
        calibrated_valid = calibrated_valid | missing
        
    # 7. Evaluation
    error = np.abs(gaussians_camera[:, 2] - target_resized.flatten())
    # [G] Standard rendering call; source does not specify renderer internals
    rgb_render, depth_render, alpha_render = render(gaussians_camera, intrinsic_resized, rgb.shape)
    metrics = compute_depth_metrics(depth_render, alpha_render, calibrated, hole_mask, args)
    save_ply(gaussians_camera, args.output_dir)
    
    return gaussians_camera, metrics
```

## Operating characteristics
- **Time Complexity**: Dominated by the monodepth inference and the initial Gaussian generation model [S1, unofficial].
- **Memory Complexity**: Proportional to the number of Gaussians generated, which is typically one per pixel or a fixed density grid [S1, unofficial].
- **Strengths**:
  - Ensures geometric consistency with authoritative depth maps, especially in occlusion holes [S1, unofficial].
  - Avoids depth cliffs by using a smooth transition zone [S1, unofficial].
  - Preserves lateral ray positions, maintaining image alignment [S1, unofficial].
- **Limitations**:
  - Relies on the quality of the monodepth predictor and the target depth map [S1, unofficial].
  - Requires careful calibration of the external depth prior to the camera space [S1, unofficial].
- **When to use**: When high-fidelity geometry is required in specific regions (e.g., holes, occlusions) and a reliable depth prior is available [S1, unofficial].
- **When not to use**: When the depth prior is unreliable or when real-time performance is critical and the overhead of the refinement step is prohibitive [S1, unofficial].

## Background
The Hard Prediction Pipeline originates from the SplatMend repository, an unofficial implementation that integrates external depth priors with 3D Gaussian Splatting [S1, unofficial]. It addresses the challenge of generating 3D Gaussians that strictly adhere to a target depth map, particularly in regions where the depth is known but the initial Gaussian generation might deviate [S1, unofficial]. The method uses a hard anchoring technique to enforce Z-coordinates, ensuring that the generated geometry matches the target depth exactly in those regions [S1, unofficial].

## Sources
[S1] zjllllllllll/SplatMend, https://github.com/zjllllllllll/SplatMend, fetched 2026-10-27 (unofficial)
