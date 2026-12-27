# GaussianCloud Container

Also called: GaussianCloud, GaussianPoint container

## Overview
The GaussianCloud Container is a Python-based in-memory data structure for managing collections of 3D Gaussian primitives in differentiable rendering pipelines [S1, unofficial]. It serves as the primary container for organizing per-primitive attributes (position, color, scale, opacity, rotation) into batched numpy arrays for efficient access [S1, unofficial]. It is distinguished from low-level GPU buffers by its focus on CPU-side manipulation, serialization, and compatibility with standard 3D visualization tools like Blender and MeshLab [S1, unofficial].

## How it works
The container manages a list of `GaussianPoint` objects, providing methods to retrieve these attributes as contiguous numpy arrays [S1, unofficial].

**Inputs and Outputs:**
- Input: None for initialization; dictionaries for reconstruction [S1, unofficial].
- Output: Numpy arrays of shape $(N, 3)$ for positions, colors, scales; $(N,)$ for opacities; $(N, 4)$ for rotations (quaternions); integer $N$ for point count [S1, unofficial].

**Data Structures:**
- `_points`: A list of `GaussianPoint` objects [S1, unofficial].
- `GaussianPoint`: An internal object holding individual primitive attributes [S1, unofficial].

**Numbered Steps:**

1. **Initialization**: Create an empty `GaussianCloud` instance [G].
2. **Adding Points (`add_point`)**: Create a `GaussianPoint` [S1, unofficial]. If `scale` is `None`, default to $[0.02, 0.02, 0.02]$ [S1, unofficial]. Convert `position` and `color` to `float32` [S1, unofficial]. Convert `rotation` to `float32` if provided; otherwise, set to `None` [S1, unofficial]. Append to `_points` [S1, unofficial].
3. **Retrieving Data (`get_*`)**: `get_positions()` returns $(N, 3)$ array [S1, unofficial]. `get_colors()` returns $(N, 3)$ array [S1, unofficial]. `get_scales()` returns $(N, 3)$ array [S1, unofficial]. `get_opacities()` returns $(N,)$ array [S1, unofficial]. `get_rotations()` returns $(N, 4)$ array [S1, unofficial].
4. **Serialization (`to_dict`)**: Construct a dictionary with keys: `'positions'`, `'colors'`, `'scales'`, `'opacities'`, `'rotations'`, `'num_points'` [S1, unofficial].
5. **Deserialization (`from_dict`)**: Iterate $i$ from $0$ to `num_points` - 1 [S1, unofficial]. Retrieve `rotations[i]` if the key exists; else `None` [S1, unofficial]. Call `add_point` with the retrieved attributes [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class GaussianPoint:
    def __init__(self, position, color, scale, opacity, rotation=None):
        self.position = np.array(position, dtype=np.float32)
        self.color = np.array(color, dtype=np.float32)
        self.scale = np.array(scale, dtype=np.float32) if scale is not None else np.array([0.02, 0.02, 0.02], dtype=np.float32)
        self.opacity = opacity
        self.rotation = np.array(rotation, dtype=np.float32) if rotation is not None else None

class GaussianCloud:
    def __init__(self):
        self._points = []

    def add_point(self, position, color, scale, opacity, rotation=None):
        point = GaussianPoint(position, color, scale, opacity, rotation)
        self._points.append(point)

    def get_positions(self):
        return np.array([p.position for p in self._points], dtype=np.float32)

    def get_colors(self):
        return np.array([p.color for p in self._points], dtype=np.float32)

    def get_scales(self):
        return np.array([p.scale for p in self._points], dtype=np.float32)

    def get_opacities(self):
        return np.array([p.opacity for p in self._points], dtype=np.float32)

    def get_rotations(self):
        # Handle None rotations to ensure (N, 4) output as specified [G]
        rots = [p.rotation if p.rotation is not None else np.zeros(4, dtype=np.float32) for p in self._points]
        return np.array(rots, dtype=np.float32)

    def to_dict(self):
        return {
            'positions': self.get_positions(),
            'colors': self.get_colors(),
            'scales': self.get_scales(),
            'opacities': self.get_opacities(),
            'rotations': self.get_rotations(),
            'num_points': len(self._points)
        }

    @classmethod
    def from_dict(cls, data):
        cloud = cls()
        for i in range(data['num_points']):
            rot = data['rotations'][i] if 'rotations' in data and data['rotations'] is not None else None
            cloud.add_point(
                position=data['positions'][i],
                color=data['colors'][i],
                scale=data['scales'][i],
                opacity=data['opacities'][i],
                rotation=rot
            )
        return cloud
```

**Parameters:**
- Default scale: $[0.02, 0.02, 0.02]$ [S1, unofficial].

**Edge Cases:**
- If `rotation` is not provided during `add_point`, it is stored as `None` [S1, unofficial].
- Precision: All geometric attributes are converted to `float32` [S1, unofficial].

## Subtopics

### [Blender Gaussian Instancing](25710-blender-gaussian-instancing.md)
A rendering technique that represents 3D Gaussians as oriented, anisotropically-scaled ellipsoids using Blender's Geometry Nodes instancing, with alpha blending controlled by per-Gaussian opacity attributes, replacing flat uniform-radius point splats.

## Operating characteristics
- **Time Complexity**: $O(N)$ for adding points and retrieving batched arrays, where $N$ is the number of points [G].
- **Memory Complexity**: $O(N)$ for storing point attributes in a list and numpy arrays [G].
- **Strengths**: Simple API, compatibility with standard 3D tools (CloudCompare, MeshLab, Blender) [S1, unofficial].
- **Limitations**: Python list overhead for large $N$; not optimized for direct GPU rendering without conversion to contiguous buffers [G].

## Background
Originated in the GaussianScan-Recon project [S1, unofficial]. It provides a high-level interface for managing 3D Gaussian data in Python, facilitating preprocessing and visualization steps in the reconstruction pipeline [S1, unofficial].

## Sources
[S1] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
