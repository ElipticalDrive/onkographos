# COLMAP Data Format Reader

Also called: COLMAP Camera Model Loader, COLMAP PLY Reader

## Overview
The COLMAP Data Format Reader loads scene geometry (3D points) and camera parameters (intrinsics/extrinsics) from COLMAP reconstruction files, providing foundational data for volume rendering pipelines that rely on sparse or dense point clouds for initialization or guidance [S1, unofficial]. It distinguishes itself by explicitly handling both text and binary formats for points while enforcing a strict 'PINHOLE' camera model constraint for subsequent processing steps [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- Path to a COLMAP reconstruction directory containing camera and point data files [G].

**Outputs:**
- A list of `Camera` objects containing intrinsics [S1, unofficial].
- A list of `Image` objects containing extrinsics and associated 2D-3D matches [S1, unofficial].
- A list of `Point3D` objects containing 3D coordinates, colors, and visibility tracks [S1, unofficial].

### Data Structures
The reader defines the following data structures to store parsed data [S1, unofficial]:

1. **`CameraModel`**:
    - `model_id: int`
    - `model_name: str`
    - `num_params: int`
    - Supported models include: `SIMPLE_PINHOLE` (3 params), `PINHOLE` (4 params), `SIMPLE_RADIAL` (4 params), `RADIAL` (5 params), `OPENCV` (8 params), `OPENCV_FISHEYE` (8 params), `FULL_OPENCV` (12 params), `FOV` (5 params), `SIMPLE_RADIAL_FISHEYE` (4 params), `RADIAL_FISHEYE` (5 params), `THIN_PRISM_FISHEYE` (12 params) [S1, unofficial].

2. **`Camera`**:
    - `id: int`
    - `model: str`
    - `width: int`
    - `height: int`
    - `params: np.array` (floats) [S1, unofficial].

3. **`Image`**:
    - `id: int`
    - `qvec: np.array` (quaternion, usually 4 floats) [G].
    - `tvec: np.array` (translation, usually 3 floats) [G].
    - `camera_id: int`
    - `name: str`
    - `xys: np.array` (2D keypoints) [G].
    - `point3D_ids: np.array` (indices into Point3D list) [S1, unofficial].

4. **`Point3D`**:
    - `id: int`
    - `xyz: np.array` (3 floats)
    - `rgb: np.array` (3 ints, 0-255)
    - `error: float`
    - `image_ids: np.array`
    - `point2D_idxs: np.array` [S1, unofficial].

### Steps

#### 1. Read Camera Intrinsics (Text Format)
1. Open `cameras.txt`.
2. Iterate through lines. Skip empty lines and comments.
3. Parse each valid line into fields: `camera_id` (int), `model` (str), `width` (int), `height` (int), and `params` (list of floats) [S1, unofficial].
4. Assert that `model` is `'PINHOLE'` [S1, unofficial].
5. Construct `Camera` objects and store them in a dictionary keyed by `camera_id` [G].

#### 2. Read 3D Points (Text Format)
1. Open `points3D.txt`.
2. Iterate through lines. Skip empty lines and comments.
3. Parse lines starting with non-comment characters [S1, unofficial].
4. Extract `xyz` (3 floats), `rgb` (3 ints), `error` (1 float) [S1, unofficial].
5. Store in numpy arrays [S1, unofficial].
6. (Note: Track parsing details are not given in the sources for text format [G].)

#### 3. Read 3D Points (Binary Format)
1. Open `points3D.bin` in binary read mode.
2. Read `num_points` as `uint64` [S1, unofficial].
3. For each point $i$ from 0 to `num_points` - 1:
    a. Read 43 bytes sequentially: `id` (`uint64`), `x`, `y`, `z` (`double`), `r`, `g`, `b` (`uint8`), `error` (`double`) [S1, unofficial].
    b. Read `track_length` as `uint64` [S1, unofficial].
    c. Read `track_length * 2` integers as `int32` [S1, unofficial]. These form pairs of `(image_id, point2D_idx)` [S1, unofficial].
4. Construct `Point3D` objects using the parsed data [G].

#### 4. Read Images (Extrinsics)
1. Open `images.txt` (or `images.bin`).
2. Parse lines for `image_id` (int), `qvec` (4 floats), `tvec` (3 floats), `camera_id` (int), `name` (str) [G].
3. Parse subsequent lines for the same image ID to populate `xys` and `point3D_ids` arrays [G].
4. Construct `Image` objects [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct
import numpy as np
from collections import namedtuple

CameraModel = namedtuple('CameraModel', ['model_id', 'model_name', 'num_params'])
Camera = namedtuple('Camera', ['id', 'model', 'width', 'height', 'params'])
Image = namedtuple('Image', ['id', 'qvec', 'tvec', 'camera_id', 'name', 'xys', 'point3D_ids'])
Point3D = namedtuple('Point3D', ['id', 'xyz', 'rgb', 'error', 'image_ids', 'point2D_idxs'])

def read_cameras_txt(filepath):
    cameras = {}
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = np.array([float(p) for p in parts[4:]])
            
            # Assert PINHOLE as per source notes [S1, unofficial]
            if model != 'PINHOLE':
                raise ValueError(f"Only PINHOLE camera model is supported, got {model}")
            
            cameras[camera_id] = Camera(
                id=camera_id,
                model=model,
                width=width,
                height=height,
                params=params
            )
    return cameras

def read_points3d_txt(filepath):
    points3d = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            point_id = int(parts[0])
            xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            rgb = np.array([int(parts[4]), int(parts[5]), int(parts[6])], dtype=np.uint8)
            error = float(parts[7])
            
            # Track parsing details are not given in the sources [G]
            points3d.append(Point3D(
                id=point_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=np.array([]),
                point2D_idxs=np.array([])
            ))
    return points3d

def read_points3d_bin(filepath):
    points3d = []
    with open(filepath, 'rb') as f:
        num_points = struct.unpack('<Q', f.read(8))[0]
        
        for _ in range(num_points):
            # Read 43 bytes for point data
            point_data = f.read(43)
            if len(point_data) < 43:
                break
                
            # Unpack point data: Q (uint64), d (double), B (uint8)
            point_id, x, y, z, r, g, b, error = struct.unpack('<QdddBBBd', point_data)
            
            xyz = np.array([x, y, z])
            rgb = np.array([r, g, b], dtype=np.uint8)
            
            # Read track length
            track_length_bytes = f.read(8)
            if len(track_length_bytes) < 8:
                break
            track_length = struct.unpack('<Q', track_length_bytes)[0]
            
            # Read track elements: track_length * 2 * 4 bytes (int32)
            track_bytes = f.read(track_length * 2 * 4)
            if len(track_bytes) < track_length * 8:
                break
                
            track_ints = struct.unpack(f'<{track_length * 2}i', track_bytes)
            
            image_ids = []
            point2D_idxs = []
            for i in range(track_length):
                image_ids.append(track_ints[i * 2])
                point2D_idxs.append(track_ints[i * 2 + 1])
                
            points3d.append(Point3D(
                id=point_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=np.array(image_ids),
                point2D_idxs=np.array(point2D_idxs)
            ))
    return points3d
```

### Parameters
- **Camera Model**: The reader asserts `'PINHOLE'`. Other models are defined in `CameraModel` but not processed [S1, unofficial].
- **Point Format**: Text or Binary. Binary is more compact and faster to parse for large scenes [G].

### Edge Cases and Pitfalls
- **Camera Model Mismatch**: The reader explicitly asserts that the camera model is `'PINHOLE'`. If the input COLMAP reconstruction uses a different model, the reader will fail or require modification [S1, unofficial].
- **Binary Parsing Precision**: Ensure correct struct packing for binary point data. Mismatches in byte order or type size will corrupt data [G].
- **Track Parsing**: In text format, track elements are variable length. Ensure the parser correctly handles the variable number of pairs based on `track_length` [G].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of points or cameras. Parsing is linear with respect to file size [G].
- **Memory Complexity**: $O(N)$ to store all points and cameras in memory [G].
- **Performance**: Binary format parsing is generally faster than text format due to reduced I/O overhead and simpler string parsing [G].
- **Strengths**: Handles both text and binary formats; provides structured data access via named tuples [S1, unofficial].
- **Limitations**: Strictly requires 'PINHOLE' camera model; does not handle other camera models supported by COLMAP [S1, unofficial].

## Background
The COLMAP Data Format Reader is part of the Gaussian Splatting ecosystem, specifically used in implementations like `torch-gaussian-splatting-rasterizer` to load scene data for rendering [S1, unofficial]. It bridges the gap between COLMAP's reconstruction output and the rendering pipeline's requirements for camera parameters and 3D point clouds [G].

## Sources
[S1] arnaudstiegler/torch-gaussian-splatting-rasterizer, https://github.com/arnaudstiegler/torch-gaussian-splatting-rasterizer, fetched 2026-12-26 (unofficial)
