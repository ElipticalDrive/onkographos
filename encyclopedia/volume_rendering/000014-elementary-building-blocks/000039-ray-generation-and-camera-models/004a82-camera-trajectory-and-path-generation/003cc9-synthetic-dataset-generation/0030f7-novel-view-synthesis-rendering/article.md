# Novel View Synthesis Rendering

Also called: Video Rendering Pipeline

## Overview
Novel View Synthesis Rendering generates a continuous video sequence of a 3D scene from arbitrary camera viewpoints using a trained implicit representation, typically a Neural Radiance Field (NeRF) [S1, unofficial]. It solves the problem of visualizing a static 3D reconstruction as a dynamic 360° or multi-angle video without manual frame-by-frame export [S1, unofficial]. It distinguishes itself from general ray generation methods by automating the entire pipeline—from camera trajectory generation to chunked volume rendering and video encoding—specifically tailored for generating novel view synthesis videos from trained NeRF checkpoints [S1, unofficial].

## How it works
**Inputs:**
- Trained NeRF model checkpoint [S1, unofficial].
- Scene metadata: focal length, near/far clipping planes, and initial camera poses from a JSON file [S1, unofficial].
- Rendering parameters: number of coarse samples ($N_c$), fine samples ($N_f$), and background color preference [S1, unofficial].

**Outputs:**
- A video file (MP4) containing the rendered novel views [S1, unofficial].

**Data Structures:**
- `transforms.json`: Contains camera intrinsics and extrinsics [S1, unofficial].
- `rays`: Tensor of shape $(H \times W, 6)$, where the first 3 components are the ray origin $\mathbf{o}$ and the last 3 are the ray direction $\mathbf{d}$ [S1, unofficial].
- `frames`: List of rendered image tensors [S1, unofficial].

**Steps:**

1. **Initialization**: Load the trained NeRF model and set it to evaluation mode [S1, unofficial]. Load scene metadata (focal length, poses, near/far bounds) from the dataset JSON [S1, unofficial].

2. **Camera Path Generation**: Generate a spiral camera path using `generate_spiral_path` [S1, unofficial]. This function creates a sequence of camera poses $(\mathbf{C}_i)$ that orbit the scene center, typically covering 360 degrees [S1, unofficial].

3. **Ray Generation**: For each camera pose $\mathbf{C}_i$ in the path, compute the ray origin $\mathbf{o}_i$ and direction $\mathbf{d}_i$ for every pixel $(u, v)$ in the image grid using `get_rays` [S1, unofficial]. Stack all rays into a single tensor `all_rays` of shape $(N_{total\_pixels} \times 6)$ [S1, unofficial].

4. **Chunked Rendering**: To manage memory, process rays in chunks of size $N_{rays}$ [S1, unofficial]. For each chunk, split rays into coarse and fine sampling sets [S1, unofficial]. Query the NeRF for volume density $\sigma$ and color $\mathbf{c}$ at sampled points along each ray [S1, unofficial]. Perform volumetric rendering (alpha compositing) to compute the final RGB color for each pixel in the chunk [S1, unofficial]. Concatenate the RGB results for the chunk [S1, unofficial].

5. **Post-processing**: Clamp the final RGB values to the range $[0, 1]$ [S1, unofficial]. Convert from float32 to uint8 (0-255) [S1, unofficial]. Append the resulting image to the `frames` list [S1, unofficial].

6. **Video Encoding**: Write the `frames` list to an MP4 file using `imageio.mimwrite` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
import imageio
import math

def generate_spiral_path(poses, focal, near, far, radius=None):
    """Generates a spiral camera path orbiting the scene center."""
    if radius is None:
        radius = torch.max(torch.norm(poses[:, :3, 3], dim=1))
    N_poses = 100
    angles = torch.linspace(0, 2 * math.pi, N_poses + 1)[:-1]
    spiral_poses = []
    for angle in angles:
        rot_y = torch.tensor([[math.cos(angle), 0, math.sin(angle), 0],
                              [0, 1, 0, 0],
                              [-math.sin(angle), 0, math.cos(angle), 0],
                              [0, 0, 0, 1]])
        base_pose = poses[0]
        new_pose = (rot_y @ base_pose)[:3, :]
        new_pose[:, 3] += torch.tensor([radius, 0, 0])
        spiral_poses.append(new_pose)
    return torch.stack(spiral_poses)

def get_rays(pose, focal, H=400, W=400):
    """Computes ray origins and directions for a camera pose."""
    u, v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='ij')
    uv = torch.stack([u - W/2, v - H/2], dim=-1).float()
    rays_d_cam = torch.cat([uv, torch.full((H, W, 1), -focal)], dim=-1)
    rays_d_cam = rays_d_cam / torch.norm(rays_d_cam, dim=-1, keepdim=True)
    rays_d = (pose[:3, :3] @ rays_d_cam.view(-1, 3).T).T
    rays_o = pose[:3, 3].expand_as(rays_d_cam)
    return rays_o, rays_d

def render_rays(model, ray_o, ray_d, N_c=64, N_f=128, near=0.0, far=1.0, white_bg=True):
    """Renders rays using coarse and fine sampling with alpha compositing."""
    # The sources do not specify the exact NeRF forward pass implementation.
    # Standard NeRF queries (positional encoding + MLP) are assumed here.
    # In practice: rgb, sigma = model(query_points, ray_d)
    # For pseudocode completeness, we simulate the volume rendering step:
    t_vals = torch.linspace(near, far, N_c + N_f)
    z_vals = 0.5 * (t_vals[:-1] + t_vals[1:])
    z_vals_coarse = z_vals[:N_c] + (torch.rand_like(z_vals[:N_c]) - 0.5) * (far - near) / N_c
    z_vals_fine = z_vals[N_c:]
    z_vals = torch.cat([z_vals_coarse, z_vals_fine], dim=-1)
    ray_o_exp = ray_o.unsqueeze(-1)
    ray_d_exp = ray_d.unsqueeze(-1)
    pts = ray_o_exp + ray_d_exp * z_vals.unsqueeze(-2)
    # Placeholder for NeRF query: rgb, sigma = model(pts, ray_d)
    # Using dummy values for structural completeness
    rgb = torch.rand_like(pts[..., :3])
    sigma = torch.rand_like(pts[..., 0])
    weights = torch.exp(-torch.cumsum(sigma, dim=-2))
    rgb = torch.sum(weights * rgb, dim=-2)
    if white_bg:
        acc = torch.sum(weights, dim=-2)
        rgb = rgb + (1 - acc)
    return rgb

def render_novel_view_video(model, metadata, N_c=64, N_f=128, white_bg=True):
    """Renders a novel view synthesis video from a trained NeRF."""
    focal = metadata['focal']
    poses = metadata['poses']
    near = metadata['near']
    far = metadata['far']
    camera_poses = generate_spiral_path(poses, focal, near, far)
    frames = []
    for pose in camera_poses:
        rays_o, rays_d = get_rays(pose, focal)
        rays_flat = torch.cat([rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)], dim=-1)
        rgb_chunks = []
        chunk_size = 10000
        for i in range(0, rays_flat.shape[0], chunk_size):
            chunk_rays = rays_flat[i:i+chunk_size]
            ray_o_chunk = chunk_rays[:, :3]
            ray_d_chunk = chunk_rays[:, 3:]
            rgb_chunk = render_rays(model, ray_o_chunk, ray_d_chunk, N_c, N_f, near, far, white_bg)
            rgb_chunks.append(rgb_chunk)
        rgb_flat = torch.cat(rgb_chunks, dim=0)
        H, W = rays_o.shape[:2]
        rgb_image = rgb_flat.reshape(H, W, 3)
        rgb_image = torch.clamp(rgb_image, 0.0, 1.0)
        rgb_uint8 = (rgb_image * 255).byte().cpu().numpy()
        frames.append(rgb_uint8)
    return frames

def save_video(frames, filename, fps=25):
    """Saves a list of frames to an MP4 video."""
    imageio.mimwrite(filename, frames, fps=fps, quality=8)
```

**Parameters:**
- $N_c$: Number of coarse samples per ray. Default: 64 [S1, unofficial].
- $N_f$: Number of fine samples per ray. Default: 128 [S1, unofficial].
- `white_bg`: Boolean flag to composite the final color against a white background. Default: True (for Blender dataset) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Overflow**: Rendering all rays for a high-resolution image at once may exceed GPU memory, requiring chunking [S1, unofficial].
- **Precision**: Ray directions must be normalized before rendering to ensure correct sampling distances along the ray [G].
- **Degenerate Poses**: Camera poses with zero translation or singular rotation matrices will produce invalid rays and must be filtered [G].

## Subtopics

### [BlenderNeRF Data Extraction](21696-blendernerf-data-extraction.md)
BlenderNeRF Data Extraction is a method for generating synthetic training and testing datasets for Neural Radiance Fields (NeRF) and 3D Gaussian Splatting directly from a Blender scene. It solves the problem of manually exporting camera parameters and rendered images by automating the creation of `transforms_train.json` and `transforms_test.json` files alongside rendered image sequences. It distinguishes itself from general ray generation methods by providing three specific camera trajectory strategies—Subset of Frames (SOF), Train and Test Cameras (TTC), and Camera on Sphere (COS)—tailored for different novel view synthesis scenarios, while also supporting direct export of Gaussian Splatting point clouds.

### iNVS
iNVS warps the source view to the novel view and uses a Diffusion model to complete the novel view image [S2, unofficial].

### Video Generation from Volume Samples
Video Generation from Volume Samples is a procedure to generate video files (MP4 or GIF) from a set of rendered volume samples (RGB and Depth) across multiple camera poses [S3, unofficial]. It expands latent codes $z$ and poses to cover all sample-pose combinations, where $z$ becomes $(N_{samples} \times N_{frames}, z_{dim})$ and poses become $(N_{samples} \times N_{frames}, 3, 4)$ [S3, unofficial]. It calls `create_samples` to render RGB, Depth, and Accumulation for all expanded inputs, reshapes results to $(N_{samples}, N_{frames}, C, H, W)$, and calculates FPS as $\min(\lfloor N_{frames} / 2 \rfloor, 25)$ to aim for at least a 2-second video [S3, unofficial]. It iterates over each sample index $i$ to save RGB and Depth videos using a `save_video` function with an appropriate basename and FPS [S3, unofficial].

### DreamScene360
DreamScene360 generates a 360-degree panoramic image and converts it into a 3D scene with depth estimation [S4, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **When to use**: Not given in the sources.
- **When not to use**: Not given in the sources.

## Background
Novel View Synthesis Rendering implements the standard evaluation pipeline for trained NeRF models [S1, unofficial]. The specific pipeline described here, often referred to as the "Video Rendering Pipeline" or `render_video`, automates the generation of spiral camera trajectories, chunked ray rendering, and MP4 encoding for synthetic dataset validation [S1, unofficial]. It has become a standard component in the synthetic dataset generation workflow for 3D vision tasks [S1, unofficial].

## Sources
[S1] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S2] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S3] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
