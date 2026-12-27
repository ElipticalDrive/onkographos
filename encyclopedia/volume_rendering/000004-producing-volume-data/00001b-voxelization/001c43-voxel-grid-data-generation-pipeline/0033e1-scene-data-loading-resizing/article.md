# Scene Data Loading & Resizing

Also called: COLMAP Scene Loader, Pose Normalization and Loading, Trajectory Loading & Normalization, Trajectory Loading and Normalization

## Overview
This method loads camera poses, intrinsics, and 3D point clouds from Structure-from-Motion (SfM) outputs (COLMAP, OpenSfM) or pre-computed trajectory files (`.npy`, `.json`), normalizes them to a canonical coordinate system, and resizes source images to a target resolution [S1, S3, S4, unofficial]. It solves the problem of heterogeneous input formats and coordinate system mismatches between SfM outputs and rendering pipelines [S1, S3, S4, unofficial]. It provides the foundational data ingestion and normalization layer for downstream volume rendering pipelines [S4, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
1.  **Scene Data Path:** Path to a COLMAP model directory (containing `images.bin`, `cameras.bin`, `points3D.bin`) or a directory containing image files [S2, S4, unofficial].
2.  **Trajectory File (Optional):** Path to a `.npy` or `.json` file containing camera poses (instant-npg/sdfstudio format) [S1, S3, unofficial].
3.  **Target Resolution (`target_res`):** Integer, target pixel size for the image long edge. Typical value: 400 [S4, unofficial].
4.  **Max Points (`max_points`):** Integer, maximum number of 3D points to load for hardware safety. Typical value: 1000 [S4, unofficial].

**Outputs:**
1.  **Camera Info List:** A list of `CameraInfo` objects, each containing:
    *   `R`: Rotation matrix (3x3 `torch.float`) [S4, unofficial]
    *   `T`: Translation vector (3x1 `torch.float`) [S4, unofficial]
    *   `fx`, `fy`: Focal lengths in pixels (float) [S4, unofficial]
    *   `cx`, `cy`: Principal point offsets (float) [S4, unofficial]
    *   `width`, `height`: Resized image dimensions (int) [S4, unofficial]
    *   `image_path`: String path to the image file [S4, unofficial]
    *   `image_name`: String name of the image file [S4, unofficial]
2.  **Point Cloud:** A tensor of shape $(N, 3)$ containing XYZ coordinates and $(N, 3)$ containing RGB values (normalized to [0, 1]), where $N \le max\_points$ [S4, unofficial].

### Data Structures
**CameraInfo**
*   `R`: `torch.Tensor` of shape `(3, 3)`, float32.
*   `T`: `torch.Tensor` of shape `(3, 1)`, float32.
*   `fx`, `fy`, `cx`, `cy`: `float`.
*   `width`, `height`: `int`.
*   `image_path`: `str`.
*   `image_name`: `str`.
[S4, unofficial]

### Steps

1.  **Load Trajectory Data:**
    *   If input is a `.npy` file: Load the numpy array directly [S1, unofficial].
    *   If input is a `.json` file (instant-npg/sdfstudio format): Parse `meta['frames']` [S1, S3, unofficial]. For each frame, extract `file_path` to determine the image index (`new_i = int(filepath[13:18]) - 1`) and extract `transform_matrix` [S1, S3, unofficial].

2.  **Load COLMAP Data (if applicable):**
    *   Use `read_model(path=model_path, ext=".bin")` to load `cameras_extrinsic`, `images_intrinsic`, and `points3D` [S4, unofficial].
    *   Iterate over `images_intrinsic`. For each image key:
        *   Retrieve `colmap_image` and corresponding `colmap_cam` using `colmap_image.camera_id` [S4, unofficial].

3.  **Normalize Poses:**
    *   Apply `auto_orient_and_center_poses(poses, method='up', center_poses=True)` to align the scene's up vector and center the origin [S1, S3, unofficial].
    *   Compute `scale_factor = 1.0 / max(|poses[:, :3, 3]|)` [S3, unofficial].
    *   Scale translations: `poses[:, :3, 3] *= scale_factor` [S3, unofficial].
    *   Ensure all poses are 4x4 matrices. If input shape is `(3, 4)`, append a row `[0, 0, 0, 1]` [S1, S3, unofficial].

4.  **Process Camera Intrinsics and Images:**
    *   For each camera:
        *   Get original dimensions `orig_w`, `orig_h` [S4, unofficial].
        *   Compute `scale = target_res / max(orig_w, orig_h)` [S4, unofficial].
        *   Compute new dimensions: `new_w = int(orig_w * scale)`, `new_h = int(orig_h * scale)` [S4, unofficial].
        *   Convert quaternion `qvec` to rotation matrix `R` using `qvec2rotmat` [S4, unofficial].
        *   Apply coordinate system adjustment: Negate Y and Z axes of `R` and `T` (`R[1:3, :] *= -1`, `T[1:3] *= -1`) [S4, unofficial].
        *   Scale intrinsics by `scale`:
            *   If `PINHOLE`: `fx, fy, cx, cy = params[0]*scale, params[1]*scale, params[2]*scale, params[3]*scale` [S4, unofficial].
            *   If `SIMPLE_PINHOLE`: `fx = fy = params[0]*scale`, `cx, cy = params[1]*scale, params[2]*scale` [S4, unofficial].
            *   Fallback: Same as `SIMPLE_PINHOLE` [S4, unofficial].
        *   Construct `CameraInfo` object with resized dimensions and scaled intrinsics [S4, unofficial].

5.  **Process Point Cloud:**
    *   Extract `xyz` and `rgb` from `points3D` [S4, unofficial].
    *   Normalize RGB: `rgb /= 255.0` [S4, unofficial].
    *   If number of points exceeds `max_points`, subsample points (see Subtopics) [S4, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
import os
import json

class CameraInfo:
    def __init__(self, R, T, fx, fy, cx, cy, width, height, image_path, image_name):
        self.R = R
        self.T = T
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.image_path = image_path
        self.image_name = image_name

def qvec2rotmat(qvec):
    """Converts quaternion to rotation matrix [G]."""
    return np.array([[1 - 2*qvec[2]**2 - 2*qvec[3]**2, 2*qvec[1]*qvec[2] - 2*qvec[3]*qvec[0], 2*qvec[1]*qvec[3] + 2*qvec[2]*qvec[0]],
                     [2*qvec[1]*qvec[2] + 2*qvec[3]*qvec[0], 1 - 2*qvec[1]**2 - 2*qvec[3]**2, 2*qvec[2]*qvec[3] - 2*qvec[1]*qvec[0]],
                     [2*qvec[1]*qvec[3] - 2*qvec[2]*qvec[0], 2*qvec[2]*qvec[3] + 2*qvec[1]*qvec[0], 1 - 2*qvec[1]**2 - 2*qvec[2]**2]])

def read_model(path, ext):
    """Parses COLMAP binary/text model files to return cameras, images, and points3D dictionaries [G]."""
    # Standard COLMAP model parser implementation [G]
    return {}, {}, {}

def auto_orient_and_center_poses(poses, method, center_poses):
    """Aligns scene up vector and centers origin based on method [G]."""
    return poses

def load_and_resize_scene(model_path=None, images_path=None, trajectory_path=None,
                          target_res=400, max_points=1000):
    """
    Load scene data, normalize poses, and resize images.
    """
    cam_infos = []
    points_xyz = None
    points_rgb = None

    # 1. Load Trajectory or COLMAP Data
    if trajectory_path:
        if trajectory_path.endswith('.npy'):
            poses = np.load(trajectory_path)
        elif trajectory_path.endswith('.json'):
            with open(trajectory_path, 'r') as f:
                meta = json.load(f)
            poses = []
            for frame in meta['frames']:
                # Extract index from file_path (e.g., "images/00001.png" -> 0)
                # Note: Exact parsing logic depends on specific dataset format
                # Example: new_i = int(frame['file_path'].split('/')[-1].split('.')[0]) - 1
                mat = torch.tensor(frame['transform_matrix'], dtype=torch.float32)
                poses.append(mat)
            poses = torch.stack(poses)
        else:
            raise ValueError("Unsupported trajectory format")
        
        # Normalize poses
        poses = auto_orient_and_center_poses(poses, method='up', center_poses=True)
        max_coord = torch.max(torch.abs(poses[:, :3, 3]))
        scale_factor = 1.0 / max_coord
        poses[:, :3, 3] *= scale_factor
        
        # Ensure 4x4
        if poses.shape[-2] == 3:
            padding = torch.zeros_like(poses[:, :1, :])
            padding[:, 0, 3] = 1.0
            poses = torch.cat([poses, padding], dim=1)

    elif model_path and images_path:
        # Load from COLMAP
        cameras, images, points3D = read_model(path=model_path, ext=".bin")
        
        # Process Points
        xyz = np.array([p.xyz for p in points3D.values()])
        rgb = np.array([p.rgb for p in points3D.values()]) / 255.0
        
        # Subsample if necessary
        if len(xyz) > max_points:
            # Subsample points to max_points [S4, unofficial]. 
            # For birthday scenes, retain 25% of SfM points from each frame (except first), 
            # selecting points with longest distance to nearest neighbor [S5].
            n_points = len(xyz)
            indices = np.random.choice(n_points, max_points, replace=False)
            xyz, rgb = xyz[indices], rgb[indices]
        
        points_xyz = torch.from_numpy(xyz).float()
        points_rgb = torch.from_numpy(rgb).float()

        # Process Cameras
        for key in images:
            colmap_image = images[key]
            colmap_cam = cameras[colmap_image.camera_id]
            
            orig_w = colmap_cam.width
            orig_h = colmap_cam.height
            scale = target_res / max(orig_w, orig_h)
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            
            # Rotation and Translation
            R = torch.from_numpy(qvec2rotmat(colmap_image.qvec)).float()
            T = torch.from_numpy(colmap_image.tvec).float()
            
            # Coordinate adjustment
            R[1:3, :] *= -1
            T[1:3] *= -1
            
            # Intrinsics scaling
            params = colmap_cam.params
            if colmap_cam.model == "PINHOLE":
                fx, fy, cx, cy = params[0]*scale, params[1]*scale, params[2]*scale, params[3]*scale
            elif colmap_cam.model == "SIMPLE_PINHOLE":
                fx = fy = params[0]*scale
                cx, cy = params[1]*scale, params[2]*scale
            else:
                fx = fy = params[0]*scale
                cx, cy = params[1]*scale, params[2]*scale
            
            img_path = os.path.join(images_path, colmap_image.name)
            
            cam_info = CameraInfo(
                R=R, T=T, fx=fx, fy=fy, cx=cx, cy=cy,
                width=new_w, height=new_h,
                image_path=img_path, image_name=colmap_image.name
            )
            cam_infos.append(cam_info)
            
    else:
        raise ValueError("Provide either trajectory_path or (model_path and images_path)")

    return cam_infos, points_xyz, points_rgb
```

### Parameters
*   `target_res`: Target pixel size for the image long edge. Typical value: 400 [S4, unofficial].
*   `max_points`: Maximum number of points to load for hardware safety. Typical value: 1000 [S4, unofficial].

### Edge Cases and Pitfalls
*   **Coordinate Systems:** COLMAP uses a right-handed coordinate system with Z-forward, while many rendering engines expect Y-up or Z-up. Negating Y and Z axes is required [S4, unofficial]. OpenSfM also uses OpenCV convention, requiring similar transformation [S3, unofficial].
*   **Matrix Dimensions:** Input poses may be 3x4 or 4x4. The method must append `[0, 0, 0, 1]` if 3x4 [S1, S3, unofficial].
*   **Intrinsic Models:** COLMAP supports multiple camera models (`PINHOLE`, `SIMPLE_PINHOLE`, etc.). The method must handle parameter count differences (4 vs 3) [S4, unofficial].
*   **Precision:** Use `torch.float32` for poses and intrinsics [S1, S3, unofficial].
*   **Hardware Limits:** Large point clouds can exceed GPU memory. Subsampling is mandatory if point count exceeds `max_points` [S4, unofficial].

## Subtopics

### [COLMAP Binary Model Parsing](3455-colmap-binary-model-parsing.md)
Parses binary reconstruction files (`.bin`) generated by COLMAP to extract 3D points, camera intrinsics, and camera extrinsics for use in reconstruction pipelines. It converts raw Structure-from-Motion (SfM) output into structured Python objects (`Camera`, `Image`, `Point3D`) compatible with downstream rendering pipelines.

### [OpenSfM Reconstruction Loader & Coordinate Transformation](6855-opensfm-reconstruction-loader-coordinate-transformation.md)
This method loads camera poses, intrinsics, and 3D point clouds from OpenSfM's `reconstruction.json` and `image_list.txt`, converting them into a format suitable for volume rendering pipelines. It addresses the coordinate system mismatch between OpenSfM (OpenCV convention) and rendering engines (OpenGL convention) by negating Y and Z axes, and normalizes scene scale and focal lengths to ensure numerical stability. It differs from [COLMAP Binary Model Parsing](3455-colmap-binary-model-parsing.md) by handling JSON-based sparse reconstructions and from [COLMAP Camera Loading](12434-colmap-camera-loading.md) by including the full point cloud transformation and auto-scaling logic.

### [COLMAP Camera Loading](12434-colmap-camera-loading.md)
This method loads camera extrinsics and intrinsics from COLMAP reconstruction files (binary or text) to create `CameraInfo` objects for volume rendering pipelines. It handles multiple camera models, specifically supporting undistorted datasets using `PINHOLE` or `SIMPLE_PINHOLE`/`SIMPLE_RADIAL` models. It sets apart from general reconstruction loaders by strictly enforcing undistortion requirements and mapping COLMAP's quaternion-based extrinsics and focal-length-based intrinsics into a unified `CameraInfo` structure with computed Field of View (FoV) values.

### [Scale-Consistent Volume Rescaling (SCVR)](19658-scale-consistent-volume-rescaling-scvr.md)
Scale-Consistent Volume Rescaling (SCVR) is an iterative algorithm that rescales Disparity Probability Volumes (DPVs) from multiple source views to ensure cross-view scale consistency before fusion. It solves the problem where disparity intervals correspond to different object-space distances across captures due to varying camera settings (e.g., focal length), by aligning DPVs to sparse 3D anchors derived from COLMAP. Unlike one-off rescaling, SCVR iteratively refines the alignment, trimming, and interpolation to produce a compact, high-resolution volume suitable for coherent fusion into a target frustum.

### Redundant SfM Point Subsampling
For birthday scenes, retain only 25% of SfM points from each frame, except the first frame which uses all available points [S5]. Compute the distance between each SfM point and its nearest neighbor. Sort the computed distances in ascending order and keep the points with the longest distances to reduce redundancy [S5].

### Test Data Loader
Loads and preprocesses test scene data from an NPZ file, applying cropping, grid repetition, and random attribute generation for testing purposes [S6, unofficial]. Load NPZ file from `data_path` (default: `'../assets/test_garden.npz'`) [S6, unofficial]. Extract `height`, `width`, `viewmats`, `Ks`, `means3d`, and `colors` [S6, unofficial]. Crop `means` and `colors` based on scene AABB: select points where `means >= aabb[:3]` and `means <= aabb[3:]` [S6, unofficial]. Create grid coordinates using `meshgrid` for x and y axes ranging from `-(repeats//2)` to `repeats//2`, with z=0 [S6, unofficial]. Repeat means by adding grid offsets scaled by scene edges: `means = means[None, :, :] + grid[:, None, :] * edges[None, None, :]`, then reshape to `(-1, 3)` [S6, unofficial]. Repeat colors by `repeats**2` times [S6, unofficial]. Generate random Gaussian attributes: scales (`rand * 0.02`), quats (normalized `randn`), opacities (`rand`) [S6, unofficial]. Parameters: `scene_crop` (AABB bounding box, default `(-2, -2, -2, 2, 2, 2)`), `scene_grid` (Integer grid repetition factor, must be odd, default 1) [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method standardizes input data for neural rendering techniques like 3D Gaussian Splatting and NeRFs, which require precise camera parameters and 3D geometry [S1, S2, S3, S4, unofficial]. COLMAP is the standard for Structure-from-Motion, but its output format and coordinate system require transformation for rendering pipelines [S4, unofficial]. The inclusion of coordinate transformation logic addresses the mismatch between OpenCV-based SfM outputs and rendering pipelines [S3, S4, unofficial].

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] jibo27/3DGS_Hierarchical_Training, https://github.com/jibo27/3DGS_Hierarchical_Training, fetched 2026-10-27 (unofficial)
[S3] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S4] metin-yat/mini-splat, https://github.com/metin-yat/mini-splat, fetched 2026-10-28 (unofficial)
[S5] Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis, https://huggingface.co/papers/2312.16812, fetched 2026-10-30
[S6] carlinds/splatad, https://github.com/carlinds/splatad, fetched 2026-10-27 (unofficial)
