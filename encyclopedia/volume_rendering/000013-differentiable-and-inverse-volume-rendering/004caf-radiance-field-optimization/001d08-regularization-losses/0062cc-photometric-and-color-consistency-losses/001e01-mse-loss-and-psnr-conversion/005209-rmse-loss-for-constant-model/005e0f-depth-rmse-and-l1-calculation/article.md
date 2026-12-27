# Depth RMSE and L1 Calculation

Also called: 2D Depth L1 Metric via Random Views, 2D Depth Map Evaluation, Depth Error Metrics, Depth RMSE/L1

## Overview
This method computes quantitative reconstruction errors between predicted and ground truth depth maps, serving as a validation metric for differentiable volume rendering and neural radiance field optimization [S1, unofficial]. It calculates the Root Mean Squared Error (RMSE) and L1 loss between rasterized depth and ground truth depth, optionally masking by silhouette and valid depth masks depending on the training state [S1, unofficial]. Unlike standard photometric losses, it explicitly evaluates geometric consistency by rendering ground truth and reconstructed meshes from randomly sampled camera views that avoid seeing unseen ground truth points [S2, unofficial]. It sets itself apart from simple pixel-wise comparisons by incorporating validity masks to exclude invalid depth values and by supporting multiple error formulations including absolute, relative, and log-squared differences [S3, unofficial].

## How it works
**Inputs:**
- Rasterized depth map $D_{rast}$ (predicted) [S1, unofficial].
- Ground truth depth map $D_{gt}$ [S1, unofficial].
- Silhouette mask $M_{sil}$ (binary, presence of object) [S1, unofficial].
- Valid depth mask $M_{valid}$ (binary, valid depth range) [S3, unofficial].
- Camera parameters (focal length, principal point, resolution) [S2, unofficial].
- Mesh data (for random view sampling variants) [S2, unofficial].

**Outputs:**
- RMSE value.
- L1 error value.
- Optional: Accuracy ratios and LogRMSE [S3, unofficial].

**Data Structures:**
- Depth maps: 2D arrays of floats, shape $(H, W)$ [G].
- Masks: 2D boolean or float arrays, shape $(H, W)$ [G].
- Camera matrices: $4 \times 4$ matrices for view transformation [G].

**Steps:**

1. **Mask Initialization:**
   - If the training state indicates no new Gaussians are being added (`add_new_gaussians` is false) or mapping iterations are zero (`mapping_iters` == 0), apply the silhouette mask $M_{sil}$ to the depth error calculation [S1, unofficial].
   - Define the valid depth mask $M_{valid}$ as pixels where $D_{gt} > 0$ [S1, unofficial]. In some implementations, a stricter validity check is applied where $D_{pred} > 0$ and $0 < D_{gt} < 10$ [S3, unofficial].

2. **Error Computation (Standard Masked):**
   - Compute the squared difference between rasterized depth and ground truth depth: $(D_{rast} - D_{gt})^2$ [S1, unofficial].
   - Multiply by the silhouette mask if applicable: $((D_{rast} - D_{gt}) \cdot M_{sil})^2$ [S1, unofficial].
   - Multiply by the valid depth mask $M_{valid}$ to exclude invalid pixels [S1, unofficial].
   - Sum the masked squared differences.
   - Sum the valid depth mask pixels to get the count of valid pixels $N_{valid}$ [S1, unofficial].
   - Compute RMSE using the source's explicit formula:
     $$
     rmse = \frac{\sum_{i,j} \sqrt{((D_{rast}(i,j) - D_{gt}(i,j)) \cdot M_{sil}(i,j))^2} \cdot M_{valid}(i,j)}{\sum_{i,j} M_{valid}(i,j)}
     $$
     Note: This formula computes the Mean Absolute Error (L1) because $\sqrt{x^2} = |x|$, despite the variable name `rmse` [S1, unofficial].
   - Standard RMSE is defined as $\sqrt{\frac{1}{N}\sum (d_p - d_t)^2}$ [S3, unofficial].
   - For L1:
     $$
     l1 = \frac{\sum_{i,j} |D_{rast}(i,j) - D_{gt}(i,j)| \cdot M_{valid}(i,j)}{\sum_{i,j} M_{valid}(i,j)}
     $$

3. **Error Computation (Random Views / Mesh-based):**
   - Initialize a rendering context with width $W=500$ and height $H=500$ [S2, unofficial].
   - Enable back-face rendering [S2, unofficial].
   - Set camera intrinsics: focal length $f = 300$, $f_x = f_y = f$, principal point $c_x = H/2.0 - 0.5$, $c_y = W/2.0 - 0.5$ [S2, unofficial].
   - For $n_{imgs} = 1000$ iterations [S2, unofficial]:
     a. Sample a camera origin within the vacant area bounds of the ground truth mesh using volume sampling [S2, unofficial].
     b. Sample a random target direction [S2, unofficial].
     c. Compute the camera-to-world matrix $C2W$ using the view matrix [S2, unofficial].
     d. Check if any unseen ground truth points project into the current view. If they do, resample the camera pose until they do not [S2, unofficial].
     e. Render the ground truth mesh to obtain $D_{gt}$ buffer [S2, unofficial].
     f. Render the reconstructed mesh to obtain $D_{pred}$ buffer [S2, unofficial].
     g. Filter out pixels where $D_{pred} = 0$ [S2, unofficial].
     h. Compute the mean absolute difference between $D_{gt}$ and $D_{pred}$ for valid pixels [S2, unofficial].
     i. Accumulate the error.
   - After all views, compute the mean of accumulated errors and multiply by 100 to return the final metric [S2, unofficial].

4. **Advanced Metrics (Optional):**
   - **Absolute Difference:** $|d_p - d_t|$ [S3, unofficial].
   - **Relative Difference:** $|d_p - d_t| / d_t$ [S3, unofficial].
   - **Log Squared Difference:** $(\log d_p - \log d_t)^2$ [S3, unofficial].
   - **Accuracy Threshold Ratio:** $r = \max(d_t/d_p, d_p/d_t)$. Compute ratios for $r < 1.25$, $r < 1.25^2$, $r < 1.25^3$ [S3, unofficial].
   - **LogRMSE:** $\sqrt{\frac{1}{N}\sum (\log d_p - \log d_t)^2}$ [S3, unofficial].

**Parameters:**
- `mapping_iters`: Number of mapping iterations. If 0, silhouette mask is applied [S1, unofficial].
- `add_new_gaussians`: Boolean flag. If false, silhouette mask is applied [S1, unofficial].
- $H, W$: Image resolution. Typically 500x500 for random view evaluation [S2, unofficial].
- $f$: Focal length. Typically 300 pixels [S2, unofficial].
- $n_{imgs}$: Number of random camera views. Typically 1000 [S2, unofficial].

**Edge Cases and Pitfalls:**
- Invalid depth values ($\le 0$) must be excluded by multiplying by the valid depth mask, defined as $(D_{gt} > 0)$ [S1, unofficial].
- In random view sampling, ensure the camera does not see unseen ground truth points to avoid unfair comparisons [S2, unofficial].
- Precision issues may arise if depth values are very small or very large; log-based metrics can help [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def compute_depth_metrics(D_rast, D_gt, M_sil=None, M_valid=None, use_silhouette=True):
    """
    Compute RMSE and L1 error between rasterized and ground truth depth maps.
    """
    if M_valid is None:
        M_valid = (D_gt > 0)
        
    if use_silhouette and M_sil is not None:
        effective_mask = M_sil & M_valid
    else:
        effective_mask = M_valid
        
    num_valid_pixels = np.sum(effective_mask)
    if num_valid_pixels == 0:
        return 0.0, 0.0
        
    diff = D_rast - D_gt
    masked_diff = diff * effective_mask.astype(float)
    
    # Source formula uses sqrt(sum((diff*M_sil)^2)*M_valid) / sum(M_valid)
    # which simplifies to mean absolute error due to sqrt(x^2) = |x| [S1, unofficial]
    l1 = np.sum(np.abs(masked_diff)) / num_valid_pixels
    
    # Standard RMSE definition [S3, unofficial]
    rmse = math.sqrt(np.sum(masked_diff ** 2) / num_valid_pixels)
    
    return rmse, l1

def compute_random_view_depth_error(gt_mesh, pred_mesh, n_imgs=1000, H=500, W=500, focal=300):
    """
    Compute depth error by rendering from random camera views.
    """
    fx = focal
    fy = focal
    cx = H / 2.0 - 0.5
    cy = W / 2.0 - 0.5
    
    total_error = 0.0
    valid_views = 0
    
    for _ in range(n_imgs):
        # Sample origin within vacant area of gt_mesh using volume sampling [S2, unofficial]
        origin = sample_origin_in_vacant_area(gt_mesh)
        
        # Sample random target direction [S2, unofficial]
        direction = sample_random_direction()
        
        # Compute C2W matrix using view matrix [S2, unofficial]
        c2w = compute_c2w_matrix(origin, direction, fx, fy, cx, cy)
        
        # Check if unseen GT points project into view; resample if true [S2, unofficial]
        if sees_unseen_gt_points(origin, direction, gt_mesh):
            continue
            
        # Render GT mesh with back-face rendering enabled [S2, unofficial]
        D_gt = render_depth(gt_mesh, c2w, H, W)
        
        # Render Pred mesh [S2, unofficial]
        D_pred = render_depth(pred_mesh, c2w, H, W)
        
        # Filter out pixels where D_pred = 0 [S2, unofficial]
        valid = (D_pred > 0) & (D_gt > 0)
        
        if np.sum(valid) == 0:
            continue
            
        # Compute mean absolute difference for valid pixels [S2, unofficial]
        error = np.sum(np.abs(D_gt[valid] - D_pred[valid])) / np.sum(valid)
        
        total_error += error
        valid_views += 1
        
    # Multiply by 100 to return final metric [S2, unofficial]
    mean_error = (total_error / max(valid_views, 1)) * 100
    return mean_error

# Helper functions for rendering pipeline. Implementation details not provided in sources.
def sample_origin_in_vacant_area(mesh):
    # Use trimesh volume sampling within vacant area bounds [S2, unofficial]
    pass

def sample_random_direction():
    # Return normalized 3D vector
    pass

def compute_c2w_matrix(origin, direction, fx, fy, cx, cy):
    # Construct 4x4 camera-to-world matrix from origin, direction, and intrinsics
    pass

def sees_unseen_gt_points(origin, direction, mesh):
    # Check if any part of the mesh is occluded or outside the view frustum
    pass

def render_depth(mesh, c2w, H, W):
    # Render depth buffer using back-face rendering enabled
    pass
```

## Subtopics

### Ground Truth Error Measurement
This variant focuses on evaluating the accuracy of sphere tracing algorithms by comparing them against a practically exact ground truth depth map [S4, unofficial]. The ground truth is created using 10,000 iterations of basic sphere tracing, with the camera oriented such that no ray escapes to infinity [S4, unofficial]. The error at each iteration is measured as the squared length of the difference vector between the depth values of the ground truth and the algorithm: $E = ||d_{gt} - d_{alg}||^2$ [S4, unofficial]. The primary performance indicator is the execution time required to reach a prescribed error threshold, and the error-decrease velocity is measured as the product of error and execution time [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(H \cdot W)$ for standard pixel-wise comparison. $O(n_{imgs} \cdot H \cdot W)$ for random view evaluation, where $n_{imgs}$ is the number of views [G].
- **Memory Complexity:** $O(H \cdot W)$ for storing depth maps and masks [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Linear with image resolution and number of views [G].
- **Strengths:** Provides robust geometric evaluation by masking invalid regions and avoiding unseen points. Supports multiple error metrics (L1, RMSE, LogRMSE, Accuracy Ratios) [S3, unofficial].
- **Limitations:** Computationally expensive for random view evaluation. Requires valid ground truth depth maps. Sensitive to invalid depth values if masks are not correctly applied [S3, unofficial].
- **When to use:** When evaluating the geometric accuracy of reconstructed meshes or depth maps from different camera viewpoints [G].
- **When not to use:** When only photometric consistency is of interest, or when ground truth depth is unavailable [G].

## Background
The method is used in evaluation frameworks for Gaussian SLAM and SplaTAM to validate reconstruction quality [S1, S2, unofficial]. The random view sampling approach is designed to ensure fair comparison by avoiding views that expose unseen parts of the scene [S2, unofficial]. The ground truth error measurement variant is derived from sphere tracing benchmarking, where performance is measured against a high-precision ground truth [S4, unofficial]. The accuracy threshold ratios (1.25, 1.25^2, 1.25^3) are standard in stereo and depth estimation literature [S3, unofficial].

## Sources
[S1] spla-tam/SplaTAM, https://github.com/spla-tam/SplaTAM, fetched 2026-10-27 (unofficial)
[S2] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
[S3] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
[S4] Accelerating Sphere Tracing, https://people.inf.elte.hu/csabix/publications/articles/eurographics-2018-shortpaper.pdf, fetched 2026-10-28 (unofficial)
