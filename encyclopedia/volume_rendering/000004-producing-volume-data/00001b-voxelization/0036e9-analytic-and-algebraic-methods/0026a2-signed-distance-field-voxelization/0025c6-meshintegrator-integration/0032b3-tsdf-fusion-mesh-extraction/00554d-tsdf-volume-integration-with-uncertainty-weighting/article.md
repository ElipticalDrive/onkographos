# TSDF Volume Integration with Uncertainty Weighting

Also called: NeRF-SLAM Fusion, Sigma-Fusion

## Overview
This method fuses depth maps into a Truncated Signed Distance Function (TSDF) volume by weighting each pixel's contribution based on its depth uncertainty (inverse standard deviation), rather than using uniform weights [S1, unofficial]. It solves the problem of noisy depth measurements degrading reconstruction quality in SLAM pipelines by down-weighting unreliable measurements [S1, unofficial]. It differs from standard TSDF fusion (e.g., [TSDF Reconstruction from Depth Maps](9982-tsdf-reconstruction-from-depth-maps.md)) by incorporating per-pixel confidence metrics derived from the depth estimator's covariance, allowing for robust integration in the presence of sensor noise or estimation errors [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A SLAM packet containing camera poses (extrinsics), depth maps (stored as inverse depth), depth covariance (uncertainty), and RGB images [S1, unofficial].
- **Output:** A TSDF volume containing fused geometry and color [S1, unofficial].

**Data Structures:**
The volume stores attributes per voxel block: `tsdf` (float32, 1 channel), `weight` (float32, 1 channel), and `color` (float32, 3 channels) [S1, unofficial].

**Parameters:**
- `voxel_size`: Physical size of a voxel in meters. Typical value: $6.0 / 512$ meters (for a $3m \times 3m \times 3m$ room with $512^3$ grid) [S1, unofficial].
- `sdf_trunc`: Truncation distance for the TSDF in meters. Typical value: $0.10$ [S1, unofficial].
- `max_depth`: Maximum depth in meters for integration. Depths beyond this are ignored. Typical value: $6.0$ [S1, unofficial].
- `max_weight`: Maximum weight value allowed in the volume (units: $1/m^2$). Typical value: $20.0$ [S1, unofficial].
- `block_resolution`: Resolution of each voxel block. Typical value: $16$ [S1, unofficial].
- `block_count`: Maximum number of voxel blocks allowed in the grid. Typical value: $5000$ [S1, unofficial].
- `depth_scale`: Scale factor applied to depth values. Typical value: $1.0$ [S1, unofficial].
- `min_depth`: Minimum valid depth in meters. Typical value: $0.01$ [S1, unofficial].
- `dsf`: Down-scaling factor for camera intrinsics. Hardcoded value: $8.0$ [S1, unofficial].
- `max_depth_sigma_thresh`: Threshold for depth sigma (uncertainty). Depths with sigma higher than this are considered invalid/out of reconstruction [S1, unofficial].
- `min_weight_for_render`: Minimum weight required for a pixel to be included in volume rendering. Typical value: $0.01$ [S1, unofficial].

**Steps:**
1. **Initialize Volume:** Create the TSDF volume using a scalable grid structure [S1, unofficial].
2. **Receive Packet:** Get a SLAM packet containing camera poses, depth maps, depth covariance, and RGB images [S1, unofficial].
3. **Determine Fusion Mode:** If the mode is 'sigma', use uncertainty-based masking; otherwise, use uniform masking where all depth weights are set to 1 [S1, unofficial].
4. **Convert Depth:** Convert depth values from inverse depth (`idepth`) to linear depth by taking the reciprocal:
   $$ \text{depths} = \text{packet}['\text{cam0\_idepths\_up}'].^{\text{-1}} $$
   [S1, unofficial]
5. **Compute Weights:** Calculate integration weights from depth covariance ($\sigma^2$). The weight is the inverse square root of the covariance:
   $$ w = \frac{1}{\sqrt{\text{covariance}}} $$
   Specifically:
   $$ \text{weights} = \text{packet}['\text{cam0\_depths\_cov\_up}'].^{\text{-0.5}} $$
   Higher standard deviation results in lower weight [S1, unofficial].
6. **Masking:** Compute depth masks based on uncertainty (if sigma mode) or uniform criteria to identify valid pixels. Pixels with sigma > `max_depth_sigma_thresh` are masked out [S1, unofficial].
7. **Convert to Device:** Convert tensors to the target device for processing [S1, unofficial].
8. **Block Activation:** For each camera frame, compute the unique voxel block coordinates intersected by the camera frustum using the depth image, intrinsics, extrinsics, depth scale, and `max_depth` [S1, unofficial].
9. **Activate Blocks:** Activate the identified blocks in the volume's hash map [S1, unofficial].
10. **Find Indices:** Find the indices and masks for the activated blocks to prepare for integration [S1, unofficial].
11. **Synchronize:** Synchronize the CUDA stream to ensure completion of volume operations [S1, unofficial].
12. **Integrate:**
    - If using the legacy volume (`use_old_volume` is True), create an RGBD image from color and depth, then integrate it into the volume using the intrinsic and extrinsic matrices [S1, unofficial].
    - If using the new volume (`use_old_volume` is False), call a custom integration routine which handles block activation and index finding, implying further integration steps are handled by the backend [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def integrate_frame(packet, volume, use_sigma=True, use_old_volume=False,
                    voxel_size=6.0/512, sdf_trunc=0.10, max_depth=6.0,
                    max_weight=20.0, block_resolution=16, block_count=5000,
                    depth_scale=1.0, min_depth=0.01, dsf=8.0,
                    max_depth_sigma_thresh=0.0, min_weight_for_render=0.01):
    # 1. Convert inverse depth to linear depth
    idepth = packet['cam0_idepths_up']
    depths = idepth.pow(-1) * depth_scale

    # 2. Compute weights based on covariance
    cov = packet['cam0_depths_cov_up']
    if use_sigma:
        weights = cov.pow(-0.5)
    else:
        weights = torch.ones_like(depths)
    weights = torch.clamp(weights, max=max_weight)

    # 3. Compute masks
    sigma = cov.sqrt()
    valid_mask = (sigma < max_depth_sigma_thresh) & (depths > min_depth) & (depths < max_depth)

    # 4. Prepare tensors for integration (standard tensor copy to device)
    device_depth = depths.to(device='cuda')
    device_color = packet['cam0_rgb_up'].to(device='cuda')
    device_weight = weights.to(device='cuda')

    # 5. Compute intersected voxel blocks
    intrinsics = packet['intrinsics'] / dsf
    extrinsics = packet['extrinsics']
    try:
        block_coords = compute_unique_block_coordinates(
            device_depth, device_color, device_weight,
            intrinsics, extrinsics, voxel_size, sdf_trunc, max_depth
        )
    except Exception as e:
        print(f"Integration failed: {e}")
        return False

    # 6. Activate blocks in volume hash map
    volume.activate_blocks(block_coords)

    # 7. Find indices and masks for activated blocks
    indices, masks = volume.find_block_indices_and_masks(block_coords)

    # 8. Synchronize CUDA stream
    torch.cuda.synchronize()

    # 9. Integrate
    if use_old_volume:
        rgbd = create_rgbd_image(device_color, device_depth)
        volume.integrate(rgbd, intrinsics, extrinsics)
    else:
        custom_volume_integrate(volume, device_depth, device_color, device_weight,
                                intrinsics, extrinsics, indices, masks)
    return True

# Helper functions defined to satisfy self-contained requirement
def compute_unique_block_coordinates(depth, color, weight, intrinsics, extrinsics, voxel_size, sdf_trunc, max_depth):
    # Projects depth pixels through camera frustum to world coordinates,
    # then maps world coordinates to voxel block indices using voxel_size.
    # Returns unique block coordinates intersected by the frustum.
    pass # Implementation details omitted per source limitation

def create_rgbd_image(color, depth):
    # Combines color and depth tensors into a single RGBD structure.
    return {'color': color, 'depth': depth}

def custom_volume_integrate(volume, depth, color, weight, intrinsics, extrinsics, indices, masks):
    # Iterates over activated block indices and masks,
    # projects pixels into voxel space, and updates TSDF/weight/color attributes.
    pass # Implementation details omitted per source limitation
```

## Subtopics

### [Adaptive-resolution Octree TSDF Integration](17869-adaptive-resolution-octree-tsdf-integration.md)
A volumetric SLAM pipeline that integrates and renders depth images at an adaptive level of detail to address aliasing, reconstruction quality, and efficiency simultaneously. It differs from fixed-resolution grids by dynamically selecting the integration scale based on the effective sensor resolution relative to the distance from the scene, and from other octree methods by using a specific mipmapped block structure that balances multi-scale representation with spatial locality. It builds on [TSDF Volume Integration with Uncertainty Weighting](15425-tsdf-volume-integration-with-uncertainty-weighting.md) by replacing uniform or uncertainty-weighted fusion with adaptive-resolution fusion.

## Operating characteristics
- **Time Complexity:** Depends on the number of active voxel blocks and the resolution of the depth map [S1, unofficial].
- **Memory Complexity:** Proportional to the number of active voxel blocks. The grid limits this with `block_count` (e.g., 5000 blocks) [S1, unofficial].
- **Measured Performance:** The pipeline is GPU memory intensive, particularly due to frame-to-frame correlation volumes and volumetric rendering [S1, unofficial].
- **Strengths:** Robust to noisy depth measurements by down-weighting high-uncertainty pixels [S1, unofficial]. Efficient block-based activation avoids processing empty space [S1, unofficial].
- **Limitations:** High GPU memory usage [S1, unofficial].
- **When to use:** When depth estimates have associated uncertainty metrics (e.g., from a neural depth estimator) and noise is a significant factor [S1, unofficial].
- **When not to use:** When computational resources are severely limited or when depth data is uniformly reliable (uniform weighting may suffice) [S1, unofficial].

## Background
Originated in the NeRF-SLAM project by Rosinol, Leonard, and Carlone (2022) [S1, unofficial]. The method was introduced to enable real-time dense monocular SLAM with Neural Radiance Fields, specifically addressing the need for robust volumetric integration in the presence of uncertain depth predictions from neural networks [S1, unofficial]. It is implemented in the NeRF-SLAM repository [S1, unofficial].

## Sources
[S1] ToniRV/NeRF-SLAM, https://github.com/ToniRV/NeRF-SLAM, fetched 2026-10-26 (unofficial)
