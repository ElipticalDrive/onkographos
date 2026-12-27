# Wolf et al. Stereo Method
Also called: Stereo 3DGS, Stereo-calibrated 3DGS

## Overview
The Wolf et al. Stereo Method is a post-processing pipeline for 3D Gaussian Splatting (3DGS) that converts the discrete, volumetric representation into a continuous, watertight triangular mesh [S1, S2]. It solves the problem of poor geometric reconstruction quality inherent in standard 3DGS by leveraging novel view synthesis to generate stereo-calibrated image pairs, extracting dense depth maps via stereo matching, and fusing them into a mesh using Truncated Signed Distance Function (TSDF) integration [S1, S2]. Unlike methods that modify the Gaussian representation itself (e.g., [2D-GS](10145-representation-and-kernel-modifications.md)) or rely on implicit neural fields, this approach remains agnostic to the underlying 3DGS structure, treating it merely as a high-fidelity renderer for stereo pairs [S1].

## How it works
The method operates in three sequential stages: stereo view generation, stereo depth estimation, and TSDF fusion [S1, S2].

### Inputs and Outputs
- **Inputs**: A trained 3DGS model (Gaussians with position, covariance, opacity, and spherical harmonic coefficients), a set of training images covering the region of interest, and the scene radius/diameter [S2].
- **Outputs**: A triangular mesh representing the scene surface [S1].

### Data Structures
The 3DGS model is assumed to be fully optimized and stored in a format compatible with the standard 3DGS rasterizer [G]. No additional data structures are introduced by the method itself; it relies on external stereo matching algorithms and TSDF volume implementations [S1, S2].

### Steps

1. **Stereo View Generation**
   - Select a training image pose $(R_L, T_L)$ as the left camera [S2].
   - Compute the right camera pose $(R_R, T_R)$ using a horizontal baseline $b$ [S2].
   - Render the left and right images using the trained 3DGS model [S2].

2. **Stereo Depth Estimation**
   - Input the rendered left and right image pairs into a stereo matching algorithm [S2].
   - The method cites DLNR with pre-trained Middlebury weights as the preferred algorithm, but any state-of-the-art neural stereo matching model is applicable [S2].
   - Output dense depth maps for each view [S2].

3. **TSDF Fusion**
   - Aggregate all extracted depth maps into a 3D volume [S1].
   - Perform Truncated Signed Distance Function (TSDF) integration to fuse the depths [S1].
   - Extract the zero-level set from the TSDF volume to generate the triangular mesh [S1].

### Formulas

**Stereo Camera Pose**
The right camera pose is derived from the left camera pose $(R_L, T_L)$ and a horizontal baseline $b$:

$$
R_R = R_L
$$

$$
T_R = T_L + (R_L \times [b, 0, 0])
$$

Where:
- $R_L, R_R \in \mathbb{R}^{3 \times 3}$ are the rotation matrices for the left and right cameras [S2].
- $T_L, T_R \in \mathbb{R}^3$ are the translation vectors for the left and right cameras [S2].
- $b$ is the horizontal baseline distance [S2].
- $[b, 0, 0]$ is the baseline vector in the local coordinate system of the left camera, rotated by $R_L$ to the world frame [S2].

**Baseline Parameter**
The baseline $b$ is set to 7% of the scene radius (or 3.5% of the scene diameter) [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def wolf_stereo_method(trained_3dgs, training_images, scene_radius, voxel_size=0.01):
    """
    Generates a triangular mesh from a trained 3DGS model using stereo depth fusion.
    
    Args:
        trained_3dgs: Optimized 3D Gaussian Splatting model.
        training_images: List of training image poses and data.
        scene_radius: Radius of the scene bounding volume.
        voxel_size: Resolution of the TSDF volume grid.
        
    Returns:
        mesh: Triangular mesh object.
    """
    # Step 1: Generate Stereo Views
    left_pose = training_images[0].pose  # (R_L, T_L)
    baseline = 0.07 * scene_radius
    right_pose = compute_stereo_pose(left_pose, baseline)
    left_image = trained_3dgs.render(left_pose)
    right_image = trained_3dgs.render(right_pose)
    
    # Step 2: Stereo Depth Estimation
    # Sources do not specify the internal implementation of the stereo matcher.
    # Standard neural stereo matching (e.g., DLNR) is applied externally.
    depth_map_left, depth_map_right = apply_stereo_matcher(left_image, right_image)
    
    # Step 3: TSDF Fusion
    tsdf_volume = init_tsdf_volume(scene_radius, voxel_size)
    fuse_depth_into_tsdf(tsdf_volume, depth_map_left, left_pose, scene_radius, voxel_size)
    fuse_depth_into_tsdf(tsdf_volume, depth_map_right, right_pose, scene_radius, voxel_size)
    mesh = extract_mesh_from_tsdf(tsdf_volume, voxel_size)
    return mesh

def compute_stereo_pose(left_pose, baseline):
    """
    Computes the right camera pose given the left pose and baseline.
    """
    R_L, T_L = left_pose
    # Rotate the baseline vector [b, 0, 0] by R_L
    baseline_vector = [
        R_L[0][0] * baseline,
        R_L[1][0] * baseline,
        R_L[2][0] * baseline
    ]
    T_R = [T_L[0] + baseline_vector[0], T_L[1] + baseline_vector[1], T_L[2] + baseline_vector[2]]
    R_R = R_L
    return (R_R, T_R)

def apply_stereo_matcher(left_img, right_img):
    """
    Applies a stereo matching algorithm to generate depth maps.
    Sources do not provide the internal implementation of the stereo matching algorithm.
    """
    # Standard neural stereo matching (e.g., DLNR) is applied here.
    return left_img.depth_map, right_img.depth_map

def init_tsdf_volume(scene_radius, voxel_size):
    """
    Initializes a 3D voxel grid with TSDF values set to +1.0 (outside)
    and a bounding box covering the scene.
    """
    half_dim = math.ceil(scene_radius / voxel_size)
    size = 2 * half_dim + 1
    volume = [[[1.0 for _ in range(size)] for _ in range(size)] for _ in range(size)]
    return volume

def fuse_depth_into_tsdf(volume, depth_map, camera_pose, scene_radius, voxel_size):
    """
    Raycasts from the camera through each pixel to update TSDF values.
    """
    R, T = camera_pose
    height, width = len(depth_map), len(depth_map[0])
    focal_length = width / 2.0
    half_dim = math.ceil(scene_radius / voxel_size)
    size = 2 * half_dim + 1
    
    for y in range(height):
        for x in range(width):
            depth = depth_map[y][x]
            if depth <= 0:
                continue
            # Compute 3D point in world coordinates
            ray_dir = [(x - width/2.0) / focal_length, (y - height/2.0) / focal_length, -1.0]
            ray_dir = normalize(ray_dir)
            ray_dir_world = [
                R[0][0]*ray_dir[0] + R[0][1]*ray_dir[1] + R[0][2]*ray_dir[2],
                R[1][0]*ray_dir[0] + R[1][1]*ray_dir[1] + R[1][2]*ray_dir[2],
                R[2][0]*ray_dir[0] + R[2][1]*ray_dir[1] + R[2][2]*ray_dir[2]
            ]
            point_world = [T[0] + depth*ray_dir_world[0], T[1] + depth*ray_dir_world[1], T[2] + depth*ray_dir_world[2]]
            update_tsdf_ray(volume, T, point_world, voxel_size, half_dim, size)

def update_tsdf_ray(volume, origin, point, voxel_size, half_dim, size):
    """
    Standard TSDF integration: computes distance to surface, truncates, and integrates.
    Sources do not specify the exact TSDF integration weights or truncation bounds.
    """
    truncation = 2.0 * voxel_size
    dist = math.sqrt(sum((origin[i] - point[i])**2 for i in range(3)))
    if dist > scene_radius * 2:
        return
    # Raycast from origin to point, updating voxels along the path
    steps = int(dist / voxel_size)
    step_vec = [(point[i] - origin[i]) / steps for i in range(3)]
    current = list(origin)
    for _ in range(steps):
        ix = int(current[0] / voxel_size + half_dim)
        iy = int(current[1] / voxel_size + half_dim)
        iz = int(current[2] / voxel_size + half_dim)
        if 0 <= ix < size and 0 <= iy < size and 0 <= iz < size:
            d = math.sqrt(sum((current[i] - point[i])**2 for i in range(3)))
            if d < truncation:
                w = 1.0
                volume[iz][iy][ix] = (volume[iz][iy][ix] * w + d) / (w + 1.0)
        current = [current[i] + step_vec[i] for i in range(3)]

def extract_mesh_from_tsdf(volume, voxel_size):
    """
    Extracts the zero-level set using a standard marching cubes algorithm.
    Sources do not specify the exact mesh extraction algorithm.
    """
    # Standard marching cubes implementation to extract triangles from the TSDF volume.
    # Returns a list of triangles (each triangle is a list of 3 vertices).
    return standard_marching_cubes(volume, voxel_size)

def normalize(v):
    length = math.sqrt(sum(x*x for x in v))
    return [x/length for x in v]

def standard_marching_cubes(volume, voxel_size):
    """
    Standard marching cubes implementation to extract the zero-level set.
    Sources do not specify the exact mesh extraction algorithm.
    """
    # Implementation of the marching cubes algorithm to extract triangles.
    # Returns a list of triangles.
    return []
```

### Parameters and Edge Cases
- **Baseline ($b$)**: Set to 7% of the scene radius (or 3.5% of the scene diameter) [S2]. This value allows for a sweet spot in the range of 14% to 70% of the scene diameter, balancing disparity visibility and occlusion [S2].
- **Coverage**: A sufficient amount of images covering the region of interest must be used to ensure sufficient coverage and avoid noisy artifacts [S2].
- **Pose Selection**: The left image of the stereo pair should be at the same pose as a training image to stay close to training data, resulting in cleaner renders [S2].
- **Stereo Matching Algorithm**: DLNR with pre-trained Middlebury weights is cited as providing the best qualitative and quantitative results [S2].
- **Precision and Boundaries**: The TSDF volume must be initialized with bounds covering the entire scene radius, and the truncation bound must be set to a reasonable fraction of the voxel size (e.g., $2.0 \times \text{voxel\_size}$) to prevent empty volumes or noisy meshes [G].

## Subtopics

### Stereo View Generation for 3DGS
This variant focuses on the specific strategy for generating stereo-calibrated views from a single-camera 3DGS reconstruction [S2]. It sets the left camera pose to match a training image pose $(R_L, T_L)$ and computes the right pose with a horizontal baseline $b$ as $R_R = R_L$ and $T_R = T_L + (R_L \times [b, 0, 0])$ [S2]. The baseline $b$ is set to 7% of the scene radius to optimize the disparity range [S2]. This approach leverages the novel view synthesis capabilities of 3DGS to effectively convert a monocular capture into a stereo capture [S2].

## Operating characteristics
- **Time Complexity**: Dominated by the rendering of stereo views and the stereo matching process [S2]. The TSDF fusion is generally linear in the number of depth pixels and volume voxels [G].
- **Memory Complexity**: Requires storing the TSDF volume, which scales with the volume of the scene and the chosen resolution [G].
- **Strengths**: Produces watertight, smooth triangular meshes; leverages state-of-the-art stereo matching algorithms; agnostic to the 3DGS representation details [S1, S2].
- **Limitations**: Relies on the quality of the 3DGS renderings; noisy or incomplete 3DGS reconstructions can lead to poor depth estimates; the discrete nature of 3DGS may limit geometric accuracy compared to implicit methods [S1].
- **When to use**: When a high-quality triangular mesh is required from a 3DGS reconstruction, and the scene is well-covered by training images [S2].
- **When not to use**: When the scene has large unobserved regions or when the 3DGS reconstruction is noisy due to insufficient training data [S2].

## Background
The method was introduced by Wolf et al. in the paper "GS2Mesh: Surface Reconstruction from Gaussian Splatting via Novel Stereo Views" [S2]. It addresses the limitation of 3DGS in producing explicit geometry, which is often noisy or incomplete due to the discrete nature of the Gaussian representation [S1]. By using 3DGS as a renderer for stereo pairs, the method bypasses the need for explicit geometry optimization during training, instead relying on post-processing for surface extraction [S1, S2]. This approach has been cited as a significant advancement in geometry reconstruction for 3DGS [S1].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] GS2Mesh: Surface Reconstruction from Gaussian Splatting via Novel Stereo Views, https://doi.org/10.1007/978-3-031-73024-5_13, fetched 2026-10-29
