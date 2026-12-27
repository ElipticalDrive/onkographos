# Epipolar Ray Intersection

Also called: Epipolar 3D Lifting and Depth Computation, Get Depth, Lift 2D Points to 3D via Epipolar Lines, Lift to 3D, depth from 2D points, lift_to_3d / get_depth

## Overview
Epipolar Ray Intersection lifts 2D image coordinates to 3D world space by intersecting rays projected from those 2D points with a set of input world-space rays [S1, S2, S3, unofficial]. It solves the problem of finding the precise 3D location and depth corresponding to specific 2D points on epipolar lines defined by camera origins and directions [S2, S3, unofficial]. It is distinct from [Depth to 3D Points Conversion](7929-depth-to-3d-points-conversion.md), which converts a full depth map, whereas Epipolar Ray Intersection typically operates on specific 2D points or sparse coordinates [S1, S2, unofficial].

## How it works
**Inputs:**
- `origins`: Float tensor of shape `(*#batch, 3)`, representing ray origins in world space [S1, unofficial].
- `directions`: Float tensor of shape `(*#batch, 3)`, representing ray directions in world space [S1, unofficial].
- `xy`: Float tensor of shape `(*#batch, 2)`, representing 2D image coordinates [S1, unofficial].
- `extrinsics`: Float tensor of shape `(*#batch, 4, 4)`, camera extrinsic matrices [S1, S2, unofficial].
- `intrinsics`: Float tensor of shape `(*#batch, 3, 3)`, camera intrinsic matrices [S1, S2, unofficial].

**Outputs:**
- `xyz`: Float tensor of shape `(*#batch, 3)`, the 3D positions corresponding to the 2D points on the epipolar lines [S2, S3, unofficial].
- `depth`: Float tensor, the distance from the camera origin to the 3D point [S3, unofficial].

**Data Structures:**
The method operates on batched tensors for origins, directions, and 2D coordinates [S1, unofficial]. Rays are represented by origin and direction vectors [G].

**Steps:**
1. **Validate Input Bounds:** Check if XY coordinates are in bounds (normalized 0 to 1) by verifying $xy \ge -\epsilon$ and $xy \le 1 + \epsilon$ for all dimensions [S3, unofficial]. Check if points are in front of the camera by verifying the Z coordinate is greater than $-\epsilon$ [S3, unofficial]. Check if ray parameter $t$ is positive by verifying $t > -\epsilon$ [S3, unofficial].
2. **Compute World Rays from 2D Points:** Convert the 2D points `xy` and camera extrinsics/intrinsics into world-space ray origins and directions using `get_world_rays` [S1, S2, S3, unofficial]. This function unprojects the 2D pixel coordinates through the inverse intrinsic matrix and applies the extrinsic rotation/translation to place the ray in world space [G]. Let the resulting ray origins be $O_{xy}$ and directions be $D_{xy}$ [S2, unofficial].
3. **Intersect Rays:** Intersect the input world-space rays (`origins`, `directions`) with the newly created world rays from the 2D points (`xy_origins`, `xy_directions`) using `intersect_rays` [S1, S2, S3, unofficial]. This function computes the closest point between the two skew rays [G]. The result is the 3D point `xyz` [S2, unofficial].
4. **Compute Depth:** Compute the depth as the L2 norm (Euclidean distance) of the difference between the lifted 3D point and the ray origin [S1, S2, unofficial]. The formula is:
    $$ \text{depth} = \| \text{xyz} - \text{origins} \| $$
    [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.linalg

def get_world_rays(xy: torch.Tensor, extrinsics: torch.Tensor, intrinsics: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Converts 2D image coordinates to world-space ray origins and directions.
    xy: (*batch, 2)
    extrinsics: (*batch, 4, 4)
    intrinsics: (*batch, 3, 3)
    Returns: (origins, directions) both (*batch, 3)
    """
    # Homogeneous coordinates for xy: (x, y, 1)
    xy_homo = torch.cat([xy, torch.ones_like(xy[..., :1])], dim=-1) # (*batch, 3)
    
    # Invert intrinsics to get camera space direction
    K_inv = torch.linalg.inv(intrinsics) # (*batch, 3, 3)
    cam_dirs = torch.bmm(K_inv, xy_homo.unsqueeze(-1)).squeeze(-1) # (*batch, 3)
    
    # Normalize directions
    cam_dirs = torch.nn.functional.normalize(cam_dirs, dim=-1)
    
    # Transform to world space
    R = extrinsics[..., :3, :3] # (*batch, 3, 3)
    T = extrinsics[..., :3, 3]  # (*batch, 3)
    
    world_dirs = torch.bmm(R, cam_dirs.unsqueeze(-1)).squeeze(-1) # (*batch, 3)
    world_origins = T # (*batch, 3)
    
    return world_origins, world_dirs

def intersect_rays(origin1: torch.Tensor, dir1: torch.Tensor, origin2: torch.Tensor, dir2: torch.Tensor) -> torch.Tensor:
    """
    Computes the midpoint of the common perpendicular between two skew rays.
    origin1, dir1: (*batch, 3)
    origin2, dir2: (*batch, 3)
    Returns: xyz (*batch, 3)
    """
    # Vector between origins
    d_o = origin2 - origin1 # (*batch, 3)
    
    # Cross product of directions
    n = torch.cross(dir1, dir2, dim=-1) # (*batch, 3)
    n_norm_sq = torch.sum(n * n, dim=-1, keepdim=True) # (*batch, 1)
    
    # Guard against parallel rays (division by zero) [G]
    n_norm_sq = torch.clamp(n_norm_sq, min=1e-8)
    
    # Project d_o onto the normal
    cross1 = torch.cross(d_o, dir2, dim=-1) # (*batch, 3)
    cross2 = torch.cross(d_o, dir1, dim=-1) # (*batch, 3)
    
    t1 = torch.sum(cross1 * n, dim=-1, keepdim=True) / n_norm_sq # (*batch, 1)
    t2 = torch.sum(cross2 * n, dim=-1, keepdim=True) / n_norm_sq # (*batch, 1)
    
    # Points on each ray
    p1 = origin1 + dir1 * t1 # (*batch, 3)
    p2 = origin2 + dir2 * t2 # (*batch, 3)
    
    # Midpoint
    xyz = (p1 + p2) / 2.0
    
    return xyz

def lift_to_3d(origins: torch.Tensor, directions: torch.Tensor, xy: torch.Tensor, extrinsics: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """
    Lifts 2D points to 3D using epipolar ray intersection.
    """
    # Step 2: Get world rays from 2D points
    xy_origins, xy_directions = get_world_rays(xy, extrinsics, intrinsics)
    
    # Step 3: Intersect with input rays
    xyz = intersect_rays(origins, directions, xy_origins, xy_directions)
    
    return xyz

def get_depth(xyz: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
    """
    Computes depth as L2 norm of difference between 3D point and ray origin.
    """
    diff = xyz - origins
    depth = torch.linalg.norm(diff, dim=-1)
    return depth
```

**Parameters:**
- `origins`: Ray origins in world space. Shape: `Float[Tensor, "*#batch 3"]` [S1, unofficial].
- `directions`: Ray directions in world space. Shape: `Float[Tensor, "*#batch 3"]` [S1, unofficial].
- `xy`: 2D image coordinates. Shape: `Float[Tensor, "*#batch 2"]` [S1, unofficial].
- `extrinsics`: Camera extrinsic matrices. Shape: `Float[Tensor, "batch _ 4 4"]` [S1, unofficial].
- `intrinsics`: Camera intrinsic matrices. Shape: `Float[Tensor, "batch _ 3 3"]` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Out of Bounds:** 2D points outside the image bounds (normalized 0 to 1) may produce invalid rays [S3, unofficial].
- **Parallel Rays:** If the input ray and the epipolar ray are parallel, the cross product of their directions will be zero, leading to division by zero in the intersection calculation [G].
- **Behind Camera:** Points behind the camera (negative Z in camera space) should be filtered out [S3, unofficial].

## Subtopics

### Depth Labeling on Epipolar Lines
This variant involves interpolating epipolar line endpoints in pixel space and rendering depth labels along the line [S4, unofficial]. It is used for visualization and evaluation purposes [S4, unofficial].
- **Steps:**
    1. Interpolate epipolar line endpoints in pixel space: $pt = \text{projection}["xy\_min"] \times t + (1 - t) \times \text{projection}["xy\_max"]$ for $t$ in $[0, 1]$ [S4, unofficial].
    2. Compute depth as Euclidean distance from camera center to 3D point: $\text{depth} = \| \text{xyz} - \text{extrinsics}[0, :3, 3] \|$ [S4, unofficial].
    3. Render depth labels along the epipolar line with white backer rectangles and rotated text [S4, unofficial].

### Epipolar Line Projection
This variant focuses on the validation and projection of points onto epipolar lines [S3, unofficial].
- **Steps:**
    1. Check if XY coordinates are in bounds (normalized 0 to 1) by verifying $xy \ge -\epsilon$ and $xy \le 1 + \epsilon$ for all dimensions [S3, unofficial].
    2. Check if points are in front of the camera by verifying the Z coordinate is greater than $-\epsilon$ [S3, unofficial].
    3. Check if ray parameter $t$ is positive by verifying $t > -\epsilon$ [S3, unofficial].

### Triangulation-based 3D Point Lifting
This variant uses hand tracking with Mediapipe and triangulation from two cameras to estimate 3D hand pose [S5]. It is used for volumetric display interaction [S5].
- **Definition:** A hand tracking method using Mediapipe and triangulation from two cameras to estimate 3D hand pose and transform coordinates from camera space to volumetric display space [S5].
- **Steps:**
    1. Run a Mediapipe hand tracking solution on a computer running Python 3.8.20 [S5].
    2. Triangulate hand points using the two cameras [S5].
    3. Transform the coordinates from camera space to volumetric display space [S5].

### Discrete Z-Buffer
This variant computes screen-to-object distance and approximate normal vectors in a parallel projection setting using discrete planes [S6]. It avoids the need for a fixed point of view [S6].
- **Definition:** A method to compute screen-to-object distance and approximate normal vectors in a parallel projection setting using discrete planes, avoiding the need for a fixed point of view [S6].
- **Steps:**
    1. Define a naive plane through origin $O$ and normal to the discrete 3D line $OC$. The plane is defined by parameters $a, b, c, d$ and $\omega$ [S6].
- **Formula:**
    Plane definition: $a = u_c - u_0$, $b = v_c - v_0$, $c = t_c - t_0$, $d = [\frac{\omega}{2}] - (au_0 + bv_0 + ct_0)$, and $\omega = \max(|a|, |b|, |c|)$ [S6].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
Not given in the sources.

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
Epipolar geometry is a fundamental concept in computer vision, describing the geometric relationship between two views of the same scene [G]. The epipolar line is the projection of a ray from one camera center through a 3D point onto the other camera's image plane [G]. Intersecting rays from two views allows for triangulation of 3D points [G]. This method is widely used in structure from motion, stereo vision, and multi-view reconstruction [G]. The specific implementation details provided here are derived from recent deep learning-based multi-view reconstruction frameworks like NoPoSplat, VolSplat, and VoLoDSplat, which use epipolar constraints to lift 2D features to 3D space [S1, S2, S3, unofficial].

## Sources
[S1] cvg/NoPoSplat, https://github.com/cvg/NoPoSplat, fetched 2026-10-27 (unofficial)
[S2] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S3] pulangk97/VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)
[S4] dcharatan/pixelsplat, https://github.com/dcharatan/pixelsplat, fetched 2026-10-27 (unofficial)
[S5] Direct Interaction with a Reach-through Volumetric Display that uses an Elastic Diffuser, https://doi.org/10.1145/3772363.3799374, fetched 2026-10-09
[S6] Discrete Ray-Casting, https://doi.org/10.1007/3-540-49126-0_34, fetched 2026-10-24
