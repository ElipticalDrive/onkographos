# OpenSfM Reconstruction Loader & Coordinate Transformation

Also called: OpenSfM Data Reading, OpenSfM Pose and Point Cloud Loading

## Overview
This method loads camera poses, intrinsics, and 3D point clouds from OpenSfM's `reconstruction.json` and `image_list.txt`, converting them into a format suitable for volume rendering pipelines [S1, unofficial]. It addresses the coordinate system mismatch between OpenSfM (OpenCV convention) and rendering engines (OpenGL convention) by negating Y and Z axes, and normalizes scene scale and focal lengths to ensure numerical stability [S1, unofficial]. It differs from [COLMAP Binary Model Parsing](3455-colmap-binary-model-parsing.md) by handling JSON-based sparse reconstructions and from [COLMAP Camera Loading](12434-colmap-camera-loading.md) by including the full point cloud transformation and auto-scaling logic [S1, unofficial].

## How it works
**Inputs:**
- `projectRoot`: Path to the OpenSfM project directory.
- `reconstruction.json`: JSON file containing camera poses, intrinsics, and 3D points.
- `image_list.txt`: Text file mapping image IDs to filenames.
- `projectionType`: String, either `"perspective"` or `"brown"` [S1, unofficial].

**Outputs:**
- `InputData` struct containing:
  - `cameras`: List of `Camera` objects with normalized intrinsics.
  - `poses`: List of 4x4 camera-to-world matrices in OpenGL coordinates.
  - `points`: 3D point cloud with XYZ coordinates and RGB values.
  - `translation` and `scale`: Factors used for auto-scaling.

**Data Structures:**
- `Camera`:
  - `fx, fy`: Normalized focal lengths (float).
  - `cx, cy`: Normalized principal point (float).
  - `k1, k2, k3, p1, p2`: Distortion coefficients (float).
  - `width, height`: Image dimensions (int).
- `Pose`:
  - `matrix`: 4x4 float tensor (camera-to-world).
- `Point`:
  - `xyz`: 3D position (float).
  - `rgb`: 3-channel uint8 color.

**Steps:**
1. **Validation and Path Resolution:** Verify `reconstruction.json` exists and contains at least one reconstruction [S1, unofficial]. Read `image_list.txt` to map image IDs to filenames. Resolve absolute paths for images by checking directories `masks`, `mask`, `segmentation`, `dynamic_masks` with extensions `.png`, `.jpg`, `.jpeg`, `.mask.png` [S1, unofficial].
2. **Camera Pose Extraction:** For each shot, extract rotation vector $r$ and translation vector $t$ [S1, unofficial]. Convert Rodrigues rotation vector $r$ to 3x3 rotation matrix $R$ using `rodrigues_to_rotation` [S1, unofficial]. Construct world-to-camera matrix $W2C = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$ and invert to get camera-to-world matrix $C2W$ [S1, unofficial].
3. **Coordinate System Conversion:** Convert from OpenCV (Y-down, Z-forward) to OpenGL (Y-up, Z-backward) [S1, unofficial]. Negate the Y and Z axes of the camera-to-world pose by multiplying rows 0-2, columns 1-2 by $-1.0$ [S1, unofficial].
4. **Auto-Scaling and Centering:** Compute scene center and scale factor to normalize scene scale and center at origin [S1, unofficial]. Store translation and scale factors for later use [S1, unofficial].
5. **Intrinsic Normalization:** For each camera, compute `normalizer = max(width, height)` [S1, unofficial]. Normalize focal lengths and principal points: $f_x' = f_x / \text{normalizer}$, $f_y' = f_y / \text{normalizer}$, $c_x' = c_x / \text{normalizer}$, $c_y' = c_y / \text{normalizer}$ [S1, unofficial].
6. **Point Cloud Transformation:** Extract XYZ and RGB from OpenSfM points [S1, unofficial]. Apply inverse scaling and translation: $p_{final} = (p_{xyz} - \text{translation}) \times \text{scale}$ [S1, unofficial]. Store RGB as uint8 tensor [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_opensfm(project_root, projection_type):
    if projection_type not in ("perspective", "brown"):
        raise RuntimeError("projectionType must be 'perspective' or 'brown'")
    
    reconstruction = parse_json(project_root / "reconstruction.json")
    assert len(reconstruction) > 0, "Reconstruction must contain at least one entry"
    image_map = parse_image_list(project_root / "image_list.txt")
    
    cameras = []
    poses = []
    points_xyz = []
    points_rgb = []
    
    for shot in reconstruction.shots:
        R = rodrigues_to_rotation(shot.rotation)
        t = shot.translation
        w2c = torch.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w = torch.linalg.inv(w2c)
        c2w[0:3, 1:3] *= -1.0
        poses.append(c2w)
        
        normalizer = max(shot.width, shot.height)
        cameras.append({
            "fx": shot.fx / normalizer, "fy": shot.fy / normalizer,
            "cx": shot.cx / normalizer, "cy": shot.cy / normalizer,
            "k1": shot.k1, "k2": shot.k2, "k3": shot.k3,
            "p1": shot.p1, "p2": shot.p2,
            "width": shot.width, "height": shot.height
        })
        
    translation, scale = auto_scale_and_center(poses, points_xyz)
    
    for i, shot in enumerate(reconstruction.shots):
        poses[i][0:3, 3] = (poses[i][0:3, 3] - translation) * scale
        
    for pt in reconstruction.points:
        points_xyz.append((pt.xyz - translation) * scale)
        points_rgb.append(pt.rgb.astype(np.uint8))
        
    return InputData(cameras, poses, points_xyz, points_rgb, translation, scale)
```

**Parameters:**
- `projectionType`: Must be `"perspective"` or `"brown"` [S1, unofficial].
- Distortion coefficients $k_1$-$k_3$, $p_1$-$p_2$: Loaded directly from JSON [S1, unofficial].

**Edge Cases and Pitfalls:**
- If `projectionType` is not `"perspective"` or `"brown"`, the loader throws a `runtime_error` [S1, unofficial].
- Missing distortion coefficients default to $0$ [S1, unofficial].
- Image path resolution falls back through multiple directories and extensions if the primary path is missing [S1, unofficial].

## Subtopics

### Approximate Real-World Scaling
This variant applies a uniform scale factor $s = H_{real} / H_{sfm}$ to convert SfM coordinates to approximate real-world units [S2]. Using a measured wall height $H_{real} = 2.6$ m and the corresponding SfM distance $H_{sfm} = 1.1$, the factor is $s = 2.36$ [S2]. This factor is applied to SfM and MVS point clouds, camera positions, Gaussian-center coordinates, and Gaussian scales [S2]. It is used only for approximate interpretation and does not guarantee absolute surveying accuracy [S2].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of cameras and points, as each is processed sequentially [G].
- **Memory Complexity:** $O(N)$ for storing poses, intrinsics, and points [G].
- **Strengths:** Automatically handles OpenCV-to-OpenGL coordinate conversion and normalizes scene scale for numerical stability [S1, unofficial].
- **Limitations:** Approximate real-world scaling is not accurate for surveying purposes [S2].
- **When to use:** Loading OpenSfM data for volume rendering or Gaussian Splatting pipelines [S1, unofficial].
- **When not to use:** When exact real-world coordinates are required without additional calibration [S2].

## Background
The loader is implemented in the OpenSplat project to enable efficient loading of OpenSfM reconstructions for 3D Gaussian Splatting [S1, unofficial]. The approximate real-world scaling method was introduced in a practical evaluation of standard 3D Gaussian Splatting for real-world scene reconstruction [S2].

## Sources
[S1] OpenSplat – 3D gaussian splatting in C++ with CPU and GPU support, https://github.com/pierotofy/OpenSplat, fetched 2026-10-26 (unofficial)
[S2] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
