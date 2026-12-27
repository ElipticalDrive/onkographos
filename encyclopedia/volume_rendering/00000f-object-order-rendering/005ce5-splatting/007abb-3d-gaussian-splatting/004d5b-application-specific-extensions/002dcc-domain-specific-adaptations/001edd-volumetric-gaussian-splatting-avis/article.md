# Volumetric Gaussian Splatting (AVIS)

Also called: Avis Gaussian Splatting, Volume-supervised 3DGS

## Overview
Volumetric Gaussian Splatting (AVIS) is a method for reconstructing 3D medical-style volumes (CT/MR) by optimizing a 3D Gaussian representation against a target volume and an aligned region-of-interest (ROI) mask [S1, unofficial]. Unlike standard 3D Gaussian Splatting which synthesizes novel views from multi-view RGB images, AVIS rasterizes Gaussians into a voxel grid and optimizes them using volumetric losses (e.g., MSE, Dice) on the mask density and CT intensity [S1, unofficial]. It replaces photometric supervision with direct volume supervision, initializing Gaussians from voxels within the mask rather than sparse Structure-from-Motion (SfM) points [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `volume_path` (target 3D volume in `.nii`, `.nii.gz`, `.npy`, `.mhd` format), `mask_path` (aligned ROI mask), `model_path` (output directory), and `supervision_target` (`'mask'`, `'ct'`, or `'joint'`) [S1, unofficial].
- **Outputs:** Optimized 3D Gaussian parameters (position, covariance, opacity, intensity) stored in a PLY file, and evaluation metrics (masked MSE, PSNR) [S1, unofficial].

**Data Structures:**
- **Volume Tensor:** Shape `[D, H, W]` corresponding to `[Z, Y, X]` [S1, unofficial]. Values are normalized to `[0, 1]` by the loader [S1, unofficial]. Hounsfield Units are not preserved unless the loading path is modified [S1, unofficial].
- **Gaussian Coordinates:** Normalized positions `[x, y, z]` in `[0, 1]^3` [S1, unofficial].
- **Gaussian Attributes:** Inherits standard 3DGS attributes (position, scale, rotation, opacity) plus intensity/feature vectors [S1, unofficial].

**Numbered Steps:**
1. **Initialization:** Load volume and mask, normalize volume to `[0, 1]`, and sample initial Gaussian centers from voxels inside the mask [S1, unofficial].
2. **Rasterization:** Rasterize Gaussians into a voxel grid by accumulating opacity-weighted intensity at projected grid indices [S1, unofficial].
3. **Footprint Pooling:** If `enable_footprint_pooling` is `True` and `radius_scale > 0`, for points where `max(scale) >= max(voxel_norm)`, compute offsets using a `[-1, 0, 1]^3` meshgrid scaled by `0.5 * radius_scale` [S1, unofficial]. Compute Gaussian weights, sample the volume at offset positions, clamp to `[0, 1]`, and average using weights [S1, unofficial].
4. **Intensity Sampling:** Sample volume intensities at Gaussian centers using trilinear interpolation [S1, unofficial].
5. **Loss Computation:** Compute losses based on `supervision_target` against the rasterized grid and target volume [S1, unofficial].
6. **Optimization:** Update Gaussian parameters using gradients from the loss, supporting densification and pruning if `enable_densification` is `True` [S1, unofficial].
7. **Evaluation:** Periodically compute masked MSE/PSNR using the volume rasterizer [S1, unofficial].

**Formulas:**
- **Footprint Pooling Weights:** $w_k = \exp(-0.5 \cdot \text{offset}_k^2)$ [S1, unofficial].
- **Pooled Intensity:** $I_{\text{pool}} = \frac{\sum_k w_k \cdot \text{clamp}(V(\mathbf{p} + \mathbf{s} \cdot \text{offset}_k), 0, 1)}{\sum_k w_k}$, where $\mathbf{p}$ is the Gaussian center, $\mathbf{s}$ is the scale, and $V$ is the target volume [S1, unofficial].
- **Trilinear Interpolation:** $V(\mathbf{x}) = \sum_{i,j,k \in \{0,1\}} (1-f_x)^{1-i}(f_x)^i (1-f_y)^{1-j}(f_y)^j (1-f_z)^{1-k}(f_z)^k \cdot V_{ijk}$, where $f_x, f_y, f_z$ are fractional distances to voxel corners [S1, unofficial].

**Parameters:**
- `init_n_points`: Initial number of Gaussians sampled from the mask (e.g., 250,000) [S1, unofficial].
- `radius_scale`: Multiplier for standard deviations in footprint pooling (default 2.0) [S1, unofficial].
- `padding_mode`: Padding mode for boundary handling (default `'zeros'`) [S1, unofficial].
- `normalize`: Whether to normalize intensity to `[0, 1]` (default `True`) [S1, unofficial].
- `supervision_target`: `'mask'`, `'ct'`, or `'joint'` [S1, unofficial].
- `volume_loss_type`: Loss for mask branch (`'mse'`, `'dice'`, `'tversky'`, `'kl'`) [S1, unofficial].
- `ct_loss_type`: Loss for CT branch (`'mse'`, `'dice'`, `'tversky'`, `'kl'`) [S1, unofficial].
- `mask_loss_weight`, `ct_loss_weight`: Weights for joint supervision [S1, unofficial].
- `enable_footprint_pooling`: Opt-in flag for footprint pooling [S1, unofficial].
- `medical_mode`: Preset behavior (`'none'`, `'organ'`, `'vessel'`, `'vessel_anisotropy'`) [S1, unofficial].
- `intensity_mode`: How per-Gaussian intensity is handled (`'learned'`, `'sampled'`, `'sampled_mean_covered'`) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Near-constant volume:** If `volume_max - volume_min <= 1e-8`, return mid-gray (0.5 if `normalize`, else `volume_min`) to avoid division by zero or meaningless gradients [S1, unofficial].
- **Nondeterminism:** GPU kernels can introduce small nondeterministic differences depending on hardware and library versions, even with seeds set [S1, unofficial].
- **Hounsfield Units:** Volumes are normalized to `[0, 1]` by default; HU values are not preserved unless the loading path is changed [S1, unofficial].
- **Coordinate System:** Volume tensor order is `[D, H, W] = [Z, Y, X]`, while Gaussian coordinates are normalized `[x, y, z]` in `[0, 1]^3` [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def train_step(gaussians, volume, mask, grid_shape, radius_scale=2.0, padding_mode='zeros', enable_footprint_pooling=True):
    D, H, W = grid_shape
    rasterized = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    rasterized_alpha = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(D)]

    for g in gaussians:
        gx = int(g.pos[0] * (W - 1))
        gy = int(g.pos[1] * (H - 1))
        gz = int(g.pos[2] * (D - 1))
        gx = max(0, min(gx, W - 1))
        gy = max(0, min(gy, H - 1))
        gz = max(0, min(gz, D - 1))
        rasterized[gz][gy][gx] += g.intensity * g.opacity
        rasterized_alpha[gz][gy][gx] += g.opacity

    for d in range(D):
        for h in range(H):
            for w in range(W):
                if rasterized_alpha[d][h][w] > 1e-6:
                    rasterized[d][h][w] /= rasterized_alpha[d][h][w]
                else:
                    rasterized[d][h][w] = 0.0

    loss = 0.0
    count = 0
    for d in range(D):
        for h in range(H):
            for w in range(W):
                if mask[d][h][w] > 0.5:
                    target = volume[d][h][w]
                    pred = rasterized[d][h][w]
                    loss += (pred - target) ** 2
                    count += 1

    if count == 0:
        return 0.0, None

    loss /= count
    return loss, None

def sample_volume_trilinear(volume, coords, padding_mode='zeros'):
    D, H, W = len(volume), len(volume[0]), len(volume[0][0])
    samples = []
    for c in coords:
        x, y, z = c
        ix = x * (W - 1)
        iy = y * (H - 1)
        iz = z * (D - 1)
        x0, x1 = int(ix), min(int(ix) + 1, W - 1)
        y0, y1 = int(iy), min(int(iy) + 1, H - 1)
        z0, z1 = int(iz), min(int(iz) + 1, D - 1)
        fx, fy, fz = ix - x0, iy - y0, iz - z0
        def v(d, h, w):
            if d < 0 or d >= D or h < 0 or h >= H or w < 0 or w >= W:
                return 0.0 if padding_mode == 'zeros' else volume[d][h][w]
            return volume[d][h][w]
        val = (v(z0, y0, x0) * (1 - fx) * (1 - fy) * (1 - fz) +
               v(z1, y0, x0) * fx * (1 - fy) * (1 - fz) +
               v(z0, y1, x0) * (1 - fx) * fy * (1 - fz) +
               v(z1, y1, x0) * fx * fy * (1 - fz) +
               v(z0, y0, x1) * (1 - fx) * (1 - fy) * fz +
               v(z1, y0, x1) * fx * (1 - fy) * fz +
               v(z0, y1, x1) * (1 - fx) * fy * fz +
               v(z1, y1, x1) * fx * fy * fz)
        samples.append(val)
    return samples

def footprint_pool(volume, center, scale, radius_scale=2.0):
    offsets = []
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            for k in [-1, 0, 1]:
                offsets.append([i * 0.5 * radius_scale, j * 0.5 * radius_scale, k * 0.5 * radius_scale])
    weights = []
    samples = []
    for off in offsets:
        w = math.exp(-0.5 * (off[0]**2 + off[1]**2 + off[2]**2))
        weights.append(w)
        pts = [center[0] + scale[0] * off[0], center[1] + scale[1] * off[1], center[2] + scale[2] * off[2]]
        samples.append(pts)
    raw_samples = sample_volume_trilinear(volume, samples, padding_mode='zeros')
    clamped = [max(0.0, min(1.0, s)) for s in raw_samples]
    num = sum(w * s for w, s in zip(weights, clamped))
    den = sum(weights)
    return num / den if den > 0 else 0.0
```

## Subtopics

### R2-Gaussian Training Paradigm
A volume reconstruction method trained primarily from X-ray projections, using volumetric data only as a regularization signal, optimized to match projection consistency rather than direct volumetric fidelity [S2, unofficial]. It synthesizes X-ray projections from ground-truth volume using the TIGRE toolbox and provides both synthetic projections and ground-truth volume during reconstruction [S2, unofficial]. It achieves higher 2D PSNR than volumetric methods because it is optimized for projection matching, but yields significantly lower 3D PSNR (e.g., 22.92 vs. 51.54 on Aneurysm) due to lower 3D spatial fidelity [S2, unofficial]. Training time is notably faster [S2, unofficial]. It is limited to datasets up to Neuron size due to lack of support for large raw volumetric data [S2, unofficial].

## Operating characteristics
- **Time Complexity:** AVIS requires iterative optimization of Gaussians against a voxel grid, with training time controlled by `iterations` and `max_points_per_iter` [S1, unofficial]. Projection-based variants like R2-Gaussian train notably faster [S2, unofficial].
- **Memory Complexity:** VRAM usage is bounded by `max_points_per_iter` and `volume_downscale_factor`, requiring downsampling for large volumes [S1, unofficial].
- **Performance:** AVIS achieves high 3D fidelity (e.g., 51.54 PSNR on Aneurysm) compared to projection-based methods [S2, unofficial].
- **Strengths:** Direct volume supervision, efficient medical data visualization, and support for multiple loss functions (MSE, Dice, Tversky, KL) [S1, unofficial].
- **Limitations:** Requires spatially aligned volume and mask, does not preserve Hounsfield Units by default, and exhibits hardware-dependent nondeterminism [S1, unofficial].
- **When to use:** Medical volume reconstruction and visualization where direct volume supervision is preferred over multi-view synthesis [S1, unofficial].
- **When not to use:** When large raw volumetric data exceeds memory limits without downsampling [S1, unofficial].

## Background
AVIS is a research fork of 3D Gaussian Splatting adapted for volume-supervised training on 3D medical-style data [S1, unofficial]. The original 3D Gaussian Splatting paper focused on novel-view synthesis from calibrated multi-view images [S1, unofficial]. AVIS retargets the Gaussian parameterization and optimization machinery to masked 3D reconstruction from medical volumes [S1, unofficial]. The associated paper is expected to be published in CGI conference proceedings [S1, unofficial].

## Sources
[S1] ValentinKraft/vgs, https://github.com/ValentinKraft/vgs, fetched 2026-10-27 (unofficial)
[S2] ESVR: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling, https://arxiv.org/abs/2608.05564v1, fetched 2026-10-26 (unofficial)
