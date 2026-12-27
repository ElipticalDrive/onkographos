# Video Generation from Volume Samples

Also called: Make Video, Video Generation from NeRF

## Overview
A procedure to generate video files (MP4 or GIF) from a set of rendered volume samples (RGB and Depth) across multiple camera poses [S1, unofficial]. It differs from single-image novel view synthesis by batching latent codes and poses to produce temporal sequences, calculating an FPS to aim for at least a 2-second video output [S1, unofficial].

## How it works
**Inputs:**
- Trained NeRF generator model.
- Configuration specifying data dimensions, latent code distribution, and camera parameters [S1, unofficial].
- $N_{\text{samples}}$: Number of distinct input samples.
- $N_{\text{frames}}$: Number of frames in the output video.
- $z_{\text{dim}}$: Dimensionality of the latent code.
- $H, W$: Output image height and width.

**Outputs:**
- Video files (MP4 or GIF) containing RGB and Depth frames for each sample [S1, unofficial].

**Data Structures:**
- Latent codes $z$: Tensor of shape $(N_{\text{samples}} \times N_{\text{frames}}, z_{\text{dim}})$ [S1, unofficial].
- Poses: Tensor of shape $(N_{\text{samples}} \times N_{\text{frames}}, 3, 4)$ representing camera extrinsics [S1, unofficial].
- Rays: Tensor of shape $(2, B \times H \times W, 3)$, where $B$ is batch size [S1, unofficial].
- Results: Tensors for RGB and Depth, reshaped to $(N_{\text{samples}}, N_{\text{frames}}, C, H, W)$ [S1, unofficial].

**Steps:**

1.  **Generate Camera Poses:**
    Calculate spherical camera poses for $N_{\text{frames}}$ [S2, unofficial]. The number of poses in theta ($N_\theta$) and phi ($N_\phi$) directions is determined by the angular ranges and a constraint of at least 1 frame per degree [S1, unofficial]:
    $$ N_\theta = \min(\lfloor \theta_{\max} - \theta_{\min} \rfloor, N_{\text{poses}}) $$
    $$ N_\phi = \min(\lfloor \phi_{\max} - \phi_{\min} \rfloor, N_{\text{poses}}) $$
    Poses are generated using a spherical parameterization with a specified radius and angle ranges [S1, unofficial].

2.  **Expand Inputs:**
    Expand latent codes $z$ and poses to cover all sample-pose combinations. $z$ becomes $(N_{\text{samples}} \times N_{\text{frames}}, z_{\text{dim}})$ and poses become $(N_{\text{samples}} \times N_{\text{frames}}, 3, 4)$ [S1, unofficial].

3.  **Initialize Storage:**
    Initialize lists for RGB and Depth results [S2, unofficial].

4.  **Calculate FPS:**
    Determine the frames per second (FPS) to ensure a minimum video duration:
    $$ \text{FPS} = \min(\lfloor N_{\text{frames}} / 2 \rfloor, 25) $$
    This aims for at least a 2-second video [S1, unofficial].

5.  **Render in Chunks:**
    Loop through frames in chunks of size `chunk` (batch_size) [S2, unofficial]. For each chunk:
    a.  Sample coordinates for the current image width/height [S2, unofficial].
    b.  Query the generator with coordinates and current poses to render RGB and Depth [S1, S2, unofficial].
    c.  Reshape results from $(N \times H \times W) \times C$ to $N \times C \times H \times W$ [S1, unofficial].
    d.  If the target image dimensions are larger than current dimensions, resize the results [S2, unofficial].
    e.  Append RGB and Depth results to their respective lists [S2, unofficial].

6.  **Save Videos:**
    Iterate over each sample index $i$. Save RGB and Depth videos using a `save_video` function with the appropriate filename and calculated FPS [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np
import torch
import imageio

def generate_video(generator, config, N_samples, N_frames, output_basename, batch_size):
    # 1. Generate Camera Poses
    theta_range = (config['data']['umin'], config['data']['umax'])
    phi_range = (config['data']['vmin'], config['data']['vmax'])
    theta_mean = 0.5 * (theta_range[0] + theta_range[1])
    phi_mean = 0.5 * (phi_range[0] + phi_range[1])
    N_theta = min(int(theta_range[1] - theta_range[0]), N_frames)
    N_phi = min(int(phi_range[1] - phi_range[0]), N_frames)
    
    render_poses_rotation = generate_spherical_poses(config['render_radius'], phi_range, theta_mean, N_phi)
    render_poses_elevation = generate_spherical_poses(config['render_radius'], theta_range, phi_mean, N_theta, swap_angles=True)
    # Combine rotation and elevation poses to form the full trajectory [S1, unofficial]
    render_poses = torch.cat([render_poses_rotation, render_poses_elevation], dim=0)

    # 2. Expand Inputs
    # Expand latent codes z and poses to cover all sample-pose combinations [S1, unofficial]
    z_expanded = torch.cat([z.unsqueeze(0).repeat(N_frames, 1, 1) for z in config['z']], dim=0)
    poses_expanded = torch.cat([render_poses for _ in range(N_samples)], dim=0)

    # 3. Initialize Storage
    rgb_list = []
    depth_list = []

    # 4. Calculate FPS
    fps = min(int(N_frames / 2), 25) # Aims for at least a 2-second video [S1, unofficial]

    # 5. Render in Chunks
    chunk_size = batch_size
    for i in range(0, N_samples * N_frames, chunk_size):
        z_chunk = z_expanded[i:i+chunk_size]
        poses_chunk = poses_expanded[i:i+chunk_size]

        # Sample coordinates for the current image width/height [S2, unofficial]
        H, W = config['data']['hwfr'][1], config['data']['hwfr'][2]
        h = torch.arange(H).unsqueeze(1).expand(H, W).float()
        w = torch.arange(W).unsqueeze(0).expand(H, W).float()
        coords = torch.cat([h, w], dim=-1).unsqueeze(0).expand(chunk_size, -1, -1, -1)

        # Query the generator with coordinates and current poses [S2, unofficial]
        rays = coords.permute(1, 0, 2, 3).flatten(1, 2)
        rgb_chunk, depth_chunk, _, _ = generator(z_chunk, rays=rays)

        # Reshape results to (chunk_size, C, H, W) [S1, unofficial]
        C = rgb_chunk.shape[1]
        rgb_chunk = rgb_chunk.view(chunk_size, H, W, C).permute(0, 3, 1, 2)
        depth_chunk = depth_chunk.view(chunk_size, H, W, 1).permute(0, 3, 1, 2)

        # If the target image dimensions are larger than current dimensions, resize the results [S2, unofficial]
        if config['data']['img_wh_end'] > config['data']['img_wh_curr']:
            rgb_chunk = torch.nn.functional.interpolate(rgb_chunk, size=(config['data']['img_wh_end'][1], config['data']['img_wh_end'][2]), mode='bilinear')
            depth_chunk = torch.nn.functional.interpolate(depth_chunk, size=(config['data']['img_wh_end'][1], config['data']['img_wh_end'][2]), mode='bilinear')

        # Append RGB and depth results to their respective lists [S2, unofficial]
        rgb_list.append(rgb_chunk)
        depth_list.append(depth_chunk)

    # Concatenate and Reshape to (N_samples, N_frames, C, H, W) [S1, unofficial]
    all_rgb = torch.cat(rgb_list)
    all_depth = torch.cat(depth_list)
    all_rgb = all_rgb.view(N_samples, N_frames, *all_rgb.shape[1:])
    all_depth = all_depth.view(N_samples, N_frames, *all_depth.shape[1:])

    # 6. Save Videos
    for i in range(N_samples):
        # Convert RGB tensors to numpy: permute to [N, H, W, 3], divide by 2, add 0.5, clip to [0, 1], multiply by 255, cast to uint8 [S2, unofficial]
        rgb_np = all_rgb[i].permute(1, 2, 0).numpy() / 2.0 + 0.5
        rgb_np = np.clip(rgb_np, 0, 1) * 255
        rgb_np = rgb_np.astype(np.uint8)
        # Write RGB frames to a GIF file named 'rgb_{it:04}.gif' with fps 24 [S2, unofficial]
        save_video(rgb_np, f"{output_basename}_{i:04d}_rgb.gif", fps=24)

        # Convert Depth tensors to numpy: permute to [N, H, W, 1], clip to [0, 1], multiply by 255, cast to uint8 [S2, unofficial]
        depth_np = all_depth[i].permute(1, 2, 0).numpy()
        depth_np = np.clip(depth_np, 0, 1) * 255
        depth_np = depth_np.astype(np.uint8)
        # Write Depth frames to a GIF file named 'depth_{it:04}.gif' with fps 24 [S2, unofficial]
        save_video(depth_np, f"{output_basename}_{i:04d}_depth.gif", fps=24)

def generate_spherical_poses(radius, angle_range, theta, N, swap_angles=False):
    angles = torch.linspace(angle_range[0], angle_range[1], N)
    poses = []
    for a in angles:
        if swap_angles:
            x, y, z = math.cos(a) * math.cos(theta), math.cos(a) * math.sin(theta), math.sin(a)
        else:
            x, y, z = math.cos(theta) * math.cos(a), math.cos(theta) * math.sin(a), math.sin(theta)
        T = torch.tensor([x, y, z]) * radius
        R = look_at_rotation(T)
        pose = torch.cat([R, T.unsqueeze(1)], dim=1)
        poses.append(pose)
    return torch.stack(poses)

def look_at_rotation(camera_pos):
    forward = -camera_pos / camera_pos.norm()
    up = torch.tensor([0.0, 0.0, 1.0])
    right = torch.cross(forward, up)
    up = torch.cross(right, forward)
    R = torch.stack([right, up, forward], dim=1)
    return R

def save_video(frames, filename, fps):
    with imageio.get_writer(filename, fps=fps) as writer:
        for frame in frames:
            writer.append_data(frame)
```

**Edge Cases and Pitfalls:**
- Precision: Depth values must be clipped to [0, 1] and scaled to uint8 for visualization [S2, unofficial].
- Boundaries: Ensure $N_\theta$ and $N_\phi$ are at least 1 to avoid empty pose sets [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Produces smooth, temporally consistent video from static 3D representations. [G]
- **Limitations:** Quality depends on the NeRF training data and camera path smoothness. [G]

## Background
Originating from NeRF-based reconstruction pipelines, this method enables the visualization of 3D reconstructions as video [S1, S2, unofficial].

## Sources
[S1] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
[S2] quan-meng/gnerf, https://github.com/quan-meng/gnerf, fetched 2026-11-03 (unofficial)
