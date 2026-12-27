# Multi-View Geometric Consistency Loss


## Overview
Computes a loss based on the consistency of projected 2D coordinates between two views, derived from depth values and camera geometry [S1, unofficial]. It differs from [Cycle Reprojection Error](23215-cycle-reprojection-error.md) by using explicit matched UV coordinates from a correspondence dataset rather than computing reprojection error for all pixels, making it a supervised geometric consistency metric [S1, unofficial].

## How it works
**Inputs:**
- `cam0`: Source camera object containing `intr0` (intrinsics), `w2c0` (world-to-camera matrix), `img_name0` (image name), `width`, `height` [S1, unofficial].
- `match_infos`: List of target camera objects [S1, unofficial].
- `match_data`: Dictionary containing matched UV coordinates `xy0` (source) and `xy1` (target) for each pair [S1, unofficial].
- `depth0`: Rendered depth map for `cam0` [S1, unofficial].
- `cam_rays_d0`: Ray directions for `cam0` (used to convert depth to world coordinates) [S1, unofficial].
- `rayso0`: Ray origins for `cam0` [S1, unofficial].

**Outputs:**
- `total_loss`: Scalar tensor representing the mean geometric reprojection error [S1, unofficial].

**Data Structures:**
- `intr`: Contains `model` ("SIMPLE_PINHOLE" or "PINHOLE") and `params` (focal lengths) [S1, unofficial].
- `w2c`: 4x4 transformation matrix [S1, unofficial].
- `xy0`, `xy1`: Arrays of shape $(N, 2)$ containing pixel coordinates $(u, v)$ [S1, unofficial].

**Steps:**
1. **Camera Setup:** Extract `intr0`, `w2c0`, `width`, `height` from `cam0` [S1, unofficial].
2. **Masking:** For each target image `img_name1` in `match_infos`, retrieve Blender masks `mask0` and `mask1` from both views [S1, unofficial]. Define `valid_mask` as the element-wise product of `mask0` and `mask1` being greater than 0 [S1, unofficial].
3. **Normalization:** Retrieve matched UV coordinates `xy0` from `match_data` [S1, unofficial]. Normalize them to $[-1, 1]$ range: $norm\_x = (xy0[:, 0] / width) \times 2 - 1$, $norm\_y = (xy0[:, 1] / height) \times 2 - 1$ [S1, unofficial].
4. **Depth Sampling:** Sample the depth map `depth0` at the normalized grid coordinates using bilinear interpolation to get `match_depth0` [S1, unofficial].
5. **World Point Reconstruction:** Compute the 3D world point `world_pts0` corresponding to the sampled depth [S1, unofficial]. Calculate $zval0 = match\_depth0 / cam\_rays\_d0[:, 2]$, then $world\_pts0 = rayso0 + cam\_rays\_d0 \times zval0$ [S1, unofficial].
6. **Reprojection:** Project `world_pts0` into the second camera's coordinate system [S1, unofficial]. Transform to camera space using `w2c1`, then to normalized device coordinates using `intr1` [S1, unofficial]. Extract projected 2D coordinates `xy_0to1` by dividing the first two components by the third (depth), adding $1e-8$ for numerical stability [S1, unofficial].
7. **Boundary Masking:** Define `mask_0to1` for pixels within the image bounds $[0, width]$ and $[0, height]$ [S1, unofficial].
8. **Target Retrieval:** Retrieve target UV coordinates `xy1` from the second view's match data [S1, unofficial].
9. **Loss Calculation:** Calculate the current match loss `match_loss_curr` as the mean absolute difference between projected coordinates `xy_0to1` and target `xy1`, normalized by image width and height [S1, unofficial]. Accumulate the total loss by summing the product of `match_loss_curr`, `mask_0to1`, and `valid_mask`, divided by the sum of the valid mask weights plus $1e-8$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multi_view_geometric_consistency_loss(cam0, match_infos, match_data, depth0, cam_rays_d0, rayso0):
    width = cam0.width
    height = cam0.height
    total_loss = 0.0
    total_weight = 0.0

    for target_cam in match_infos:
        w2c1 = target_cam.w2c
        width1 = target_cam.width
        height1 = target_cam.height

        mask0 = cam0.mask
        mask1 = target_cam.mask
        valid_mask = (mask0 > 0) * (mask1 > 0)

        xy0 = match_data['xy0']
        xy1 = match_data['xy1']

        norm_x = (xy0[:, 0] / width) * 2 - 1
        norm_y = (xy0[:, 1] / height) * 2 - 1

        match_depth0 = bilinear_sample(depth0, norm_x, norm_y)

        zval0 = match_depth0 / cam_rays_d0[:, 2]
        world_pts0 = rayso0 + cam_rays_d0 * zval0[:, None]

        world_pts0_homo = np.hstack([world_pts0, np.ones((world_pts0.shape[0], 1))])
        cam_pts0 = (w2c1 @ world_pts0_homo.T).T[:, :3]

        xy_0to1_x = cam_pts0[:, 0] / (cam_pts0[:, 2] + 1e-8)
        xy_0to1_y = cam_pts0[:, 1] / (cam_pts0[:, 2] + 1e-8)
        xy_0to1 = np.stack([xy_0to1_x, xy_0to1_y], axis=1)

        mask_0to1 = (xy_0to1[:, 0] >= 0) & (xy_0to1[:, 0] < width1) & \
                    (xy_0to1[:, 1] >= 0) & (xy_0to1[:, 1] < height1)

        diff = np.abs(xy_0to1 - xy1)
        norm_diff = diff / np.array([width1, height1])
        match_loss_curr = np.mean(norm_diff, axis=1)

        weights = valid_mask & mask_0to1
        loss_sum = np.sum(match_loss_curr * weights.astype(float))
        weight_sum = np.sum(weights.astype(float)) + 1e-8

        total_loss += loss_sum
        total_weight += weight_sum

    return total_loss / total_weight

def bilinear_sample(tensor, x, y):
    h, w = tensor.shape[-2], tensor.shape[-1]
    x = (x + 1) / 2 * w - 0.5
    y = (y + 1) / 2 * h - 0.5
    x0 = np.floor(x).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y).astype(int)
    y1 = y0 + 1
    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y1, 0, h - 1)
    Ia = tensor[..., y0, x0]
    Ib = tensor[..., y1, x0]
    Ic = tensor[..., y0, x1]
    Id = tensor[..., y1, x1]
    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)
    return wa * Ia + wb * Ib + wc * Ic + wd * Id
```

**Parameters:**
- Numerical stability epsilon: $1e-8$ [S1, unofficial].

**Edge Cases:**
- Division by zero in depth projection handled by adding epsilon [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] alexzhenglong/SC-OrthoGS, https://github.com/alexzhenglong/SC-OrthoGS, fetched 2026-11-08 (unofficial)
