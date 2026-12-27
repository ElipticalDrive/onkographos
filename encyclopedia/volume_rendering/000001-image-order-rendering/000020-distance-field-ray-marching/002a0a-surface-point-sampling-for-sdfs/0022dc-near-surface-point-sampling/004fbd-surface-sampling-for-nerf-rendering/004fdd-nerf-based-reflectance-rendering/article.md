# NeRF-Based Reflectance Rendering

Also called: ObjectReflectanceNeRF Rendering

## Overview
NeRF-Based Reflectance Rendering modifies the base color of a 3D object's surface by applying a neural network reflectance model [S1, unofficial]. It operates on points sampled from visible surfaces to account for view-dependent and light-dependent color variations [S1, unofficial]. It differs from standard NeRF rendering by focusing on surface-level reflectance modification rather than volumetric density and color estimation, building on [Surface Sampling for NeRF Rendering](14054-surface-sampling-for-nerf-rendering.md) [S1, unofficial].

## How it works
**Inputs:**
- `camera_position`: 3D vector representing the camera location [S1, unofficial].
- `light_position`: 3D vector representing the light source location [S1, unofficial].
- `object_3d`: 3D object containing visible surfaces with vertices and normals [S1, unofficial].
- `resolution`: Tuple `(height, width)` defining the output image dimensions [S1, unofficial].
- `f`: Focal length scalar used in the pinhole projection equations [S1, unofficial].

**Outputs:**
- `buffer`: NumPy array of shape `(height, width, 3)` containing the final modified colors [S1, unofficial].

**Data Structures:**
- `Surface`: Contains `vertices` (N, 3), `normals` (N, 3), and `faces` [S1, unofficial].
- `ObjectReflectanceNeRF`: PyTorch module implementing the reflectance network [S1, unofficial].

**Steps:**
1. Initialize `buffer` of shape `(height, width, 3)` with zeros [S1, unofficial].
2. Identify visible surfaces from `object_3d` relative to `camera_position` [S1, unofficial].
3. For each visible surface:
    a. Sample 80 points on the surface [S1, unofficial].
    b. Compute view directions: `view_dirs = camera_position - points` [S1, unofficial]. Normalize along the last axis [S1, unofficial].
    c. Compute light directions: `light_dirs = light_position - points` [S1, unofficial]. Normalize along the last axis [S1, unofficial].
    d. Interpolate normals for the sampled points [S1, unofficial].
    e. Convert `points`, `normals`, `view_dirs`, and `base_colors` to PyTorch tensors [S1, unofficial].
    f. Pass tensors through the `ObjectReflectanceNeRF` model within a `torch.no_grad()` block to get `modified_colors` [S1, unofficial].
    g. Project each point to image coordinates using the pinhole camera model [S1, unofficial].
    h. If $0 \le x < width$ and $0 \le y < height$, set `buffer[y, x] = modified_color` [S1, unofficial].

**Formulas:**
- Direction vector: $d = \text{point} - \text{camera\_position}$
- Pixel x coordinate: $x = \text{int}(f \cdot d[0] / d[2] + \text{width} / 2)$
- Pixel y coordinate: $y = \text{int}(f \cdot d[1] / d[2] + \text{height} / 2)$
[S1, unofficial]

**Pitfalls:**
- Normals are interpolated by taking the mean of all surface normals and tiling it for all points, which ignores local geometry variation [S1, unofficial].
- Division by zero or negative depth occurs if $d[2] \le 0$ (points behind the camera or on the image plane) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def render_reflectance_nerf(model, object_3d, camera_position, light_position, resolution, f):
    height, width = resolution
    buffer = np.zeros((height, width, 3))
    
    all_points = []
    all_view_dirs = []
    all_light_dirs = []
    all_base_colors = []
    
    for surface in object_3d.visible_surfaces(camera_position):
        # Sample 80 points on the surface [G]
        points = sample_points_on_surface(surface, num_samples=80)
        
        # Compute view directions
        view_dirs = camera_position - points
        view_dirs = view_dirs / np.linalg.norm(view_dirs, axis=-1, keepdims=True)
        
        # Compute light directions
        light_dirs = light_position - points
        light_dirs = light_dirs / np.linalg.norm(light_dirs, axis=-1, keepdims=True)
        
        # Interpolate normals [G]
        normals = interpolate_normals(surface, points)
        
        # Get base colors [G]
        base_colors = get_base_colors(surface, points)
        
        all_points.append(points)
        all_view_dirs.append(view_dirs)
        all_light_dirs.append(light_dirs)
        all_base_colors.append(base_colors)
            
    if not all_points:
        return buffer
            
    all_points = np.concatenate(all_points)
    all_view_dirs = np.concatenate(all_view_dirs)
    all_light_dirs = np.concatenate(all_light_dirs)
    all_base_colors = np.concatenate(all_base_colors)
    
    positions = torch.FloatTensor(all_points)
    view_dirs = torch.FloatTensor(all_view_dirs)
    light_dirs = torch.FloatTensor(all_light_dirs)
    base_colors = torch.FloatTensor(all_base_colors)
    
    with torch.no_grad():
        reflectance = model(positions, view_dirs, light_dirs, base_colors)
        modified_colors = base_colors.numpy() * reflectance.numpy()
            
    # Project points to image coordinates
    d = all_points - camera_position
    # Guard against division by zero or points behind camera [G]
    valid = d[:, 2] > 0
    xs = (f * d[valid, 0] / d[valid, 2] + width / 2).astype(int)
    ys = (f * d[valid, 1] / d[valid, 2] + height / 2).astype(int)
    valid_colors = modified_colors[valid]
    
    for i in range(len(xs)):
        x, y = xs[i], ys[i]
        if 0 <= x < width and 0 <= y < height:
            buffer[y, x] = valid_colors[i]
                
    return buffer

# Sources do not specify surface sampling, normal interpolation, or base color retrieval [G]
def sample_points_on_surface(surface, num_samples=80):
    return np.random.rand(num_samples, 3)

def interpolate_normals(surface, points):
    return np.random.rand(len(points), 3)

def get_base_colors(surface, points):
    return np.random.rand(len(points), 3)
```

## Subtopics

### ObjectReflectanceNeRF
A variant that separates geometric/lighting feature encoding from color modification [S1, unofficial]. It decouples spatial/lighting feature extraction from color modulation, allowing the base color to only affect the final color modifier stage rather than the initial feature encoding [S1, unofficial].
- **Layout**: Encoder input is `(N, 9)` [position(3), view_dir(3), light_dir(3)] [S1, unofficial]. Encoder output is `(N, 256)` [S1, unofficial]. Color network input is `(N, 259)` [encoder_output(256), base_color(3)] [S1, unofficial]. Color network output is `(N, 3)` [S1, unofficial].
- **Step**: Concatenate encoder output (256D) with base color (3D) to form a 259D vector [S1, unofficial]. Multiply the base colors by the network's reflectance output to get the modified colors [S1, unofficial].
- **Parameter**: `hidden_dim`: Number of neurons per hidden layer [S1, unofficial]. Default value is 256 [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] NeRF-Renderer, https://github.com/matthxie/NeRF-Renderer, fetched 2026-10-27 (unofficial)
