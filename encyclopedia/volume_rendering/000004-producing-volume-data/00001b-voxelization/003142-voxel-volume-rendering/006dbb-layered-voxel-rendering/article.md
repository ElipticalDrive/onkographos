# Layered Voxel Rendering
## Overview
Layered Voxel Rendering is a real-time technique that converts a 3D voxel scene into a stack of 2D pre-shaded image slices, composited from bottom to top to simulate depth [S1, unofficial]. It differs from standard ray-marched voxel rendering by moving volumetric shading and occlusion calculations to a static pre-processing phase, leaving only 2D image transformations for the final render [S1, unofficial]. It builds on [Voxel Volume Rendering](6488-voxel-volume-rendering.md) and contrasts with [Simple Shader (3D Texture Mapping)](12431-simple-shader-3d-texture-mapping.md) and [Super resolution volume rendering](15901-super-resolution-volume-rendering.md) [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:** Primitive shapes with bounding boxes and sampling functions, a voxel density parameter, the vertical render height, and the camera pitch angle [S1, unofficial].
**Outputs:** A stack of 2D images representing horizontal slices and the final composite frame [S1, unofficial].

### Data Structures
*   **Shape Object:** Stores a 3D axis-aligned bounding box and a sampling function that returns a voxel or null for any coordinate [S1, unofficial].
*   **Voxel Object:** Stores a base color and a surface normal for the nearest surface [S1, unofficial].
*   **Layer Object:** Stores a 2D color array, width, height, and vertical coordinate [S1, unofficial].

### Steps
1.  Define shapes with bounding boxes and sampling functions that determine voxel existence and return the surface normal of the nearest surface [S1, unofficial].
2.  Pre-shade voxels during sampling by calculating the surface angle of the nearest surface and applying lighting to the base color, ensuring occluded voxels retain correct shading when peeking between layers [S1, unofficial].
3.  Create layers by selecting a voxelization region and generating a number of 2D images equal to the vertical height of the render area [S1, unofficial].
4.  Populate each layer by iterating over every pixel coordinate, querying all shapes for a voxel at that position, and assigning the pre-shaded color to the pixel if one exists [S1, unofficial].
5.  Optimize by cropping empty space from each layer image and omitting layers entirely if they contain no voxels [S1, unofficial].
6.  Render by drawing the layers from bottom to top, rotating each image along the vertical axis, and scaling them down vertically to adjust the camera pitch angle [S1, unofficial].

### Formulas
Not given in the sources. [S1, unofficial]

### Parameters
*   **Voxel Density:** A scalar controlling shape solidity, where lower values omit more voxels for porous effects like trees [S1, unofficial].
*   **Camera Pitch:** Controls the vertical scaling factor, where scaling down further points the camera towards the horizon [S1, unofficial].

### Pitfalls and Edge Cases
*   **Camera Pitch Limit:** If the camera is pitched too far horizontally, extreme vertical scaling reveals voxels that should be occluded, creating messy images [S1, unofficial].
*   **Dynamic Objects:** Layers require pre-rendering, necessitating a separate rendering pass for moving objects, which is slow for large objects [S1, unofficial].
*   **Occlusion Artifacts:** Occluded voxels must retain the color and shading of their nearest surface area to prevent visual errors when peeking between layers [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class Shape:
    def __init__(self, bbox, query_fn, normal_fn, base_color):
        self.bbox = bbox
        self.query = query_fn
        self.get_normal = normal_fn
        self.base_color = base_color

class BBox:
    def __init__(self, x_min, x_max, y_min, y_max, z_min, z_max):
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max
        self.z_min, self.z_max = z_min, z_max
    def contains(self, x, y, z):
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max and self.z_min <= z <= self.z_max

def pre_shade(shape, x, y, z, light_dir):
    if not shape.bbox.contains(x, y, z):
        return None
    voxel = shape.query(x, y, z)
    if voxel is None:
        return None
    normal = shape.get_normal(x, y, z)
    # Lighting calculation based on surface angle [G]
    diffuse = max(0.0, normal.x * light_dir.x + normal.y * light_dir.y + normal.z * light_dir.z)
    return (voxel.color.r * diffuse, voxel.color.g * diffuse, voxel.color.b * diffuse)

def build_layers(shapes, bounds, density, light_dir):
    layers = []
    # Create layers equal to vertical height of render area
    for y in range(bounds.y_min, bounds.y_max + 1):
        w = bounds.x_max - bounds.x_min + 1
        h = bounds.z_max - bounds.z_min + 1
        img = [[None] * h for _ in range(w)]
        # Populate each layer by querying shapes
        for x in range(bounds.x_min, bounds.x_max + 1):
            for z in range(bounds.z_min, bounds.z_max + 1):
                # Apply voxel density parameter
                if random.random() > density:
                    continue
                color = None
                for shape in shapes:
                    c = pre_shade(shape, x, y, z, light_dir)
                    if c is not None:
                        color = c
                        break
                if color is not None:
                    img[x - bounds.x_min][z - bounds.z_min] = color
        # Crop empty spaces and omit empty layers
        min_x, max_x, min_z, max_z = w, 0, h, 0
        found = False
        for i in range(w):
            for j in range(h):
                if img[i][j] is not None:
                    found = True
                    min_x = min(min_x, i)
                    max_x = max(max_x, i)
                    min_z = min(min_z, j)
                    max_z = max(max_z, j)
        if not found:
            continue
        cropped = [[img[i][j] for j in range(min_z, max_z + 1)] for i in range(min_x, max_x + 1)]
        layers.append({'data': cropped, 'y': y, 'w': max_x - min_x + 1, 'h': max_z - min_z + 1})
    return layers

def render(layers, pitch, yaw):
    # Rotate images along vertical axis before applying vertical scale [S1, unofficial]
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    screen = []
    # Draw layers from bottom to top
    for layer in sorted(layers, key=lambda l: l['y']):
        transformed = [[None] * layer['w'] for _ in range(layer['h'])]
        for i in range(layer['w']):
            for j in range(layer['h']):
                # Apply rotation first
                cx, cy = i - layer['w']/2, j - layer['h']/2
                rx = cx * cos_y - cy * sin_y
                ry = cx * sin_y + cy * cos_y
                # Then apply vertical scale for camera pitch
                scale_y = max(0.1, 1.0 - pitch)
                sx, sy = int(rx + layer['w']/2), int(ry / scale_y + layer['h']/2)
                if 0 <= sx < layer['w'] and 0 <= sy < layer['h']:
                    transformed[sy][sx] = layer['data'][sx][sy]
        screen.extend(transformed)
    return screen
```
## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Performance:** Rendering is faster than real-time ray marching for static scenes because shading is done offline, but slower than traditional triangle-based rendering for dynamic scenes due to pre-rendering requirements [S1, unofficial].
*   **Strengths:** Enables real-time rendering of static voxel scenes; compact storage when empty space is cropped; lighting model avoids normal calculation during rendering [S1, unofficial].
*   **Limitations:** Poor handling of dynamic objects; limited camera pitch range; higher storage requirements than triangle meshes for dense scenes [S1, unofficial].
## Background
Proposed by Job Talle in 2019 for real-time web-based rendering using JavaScript and Three.js [S1, unofficial]. It addresses the high storage and rendering costs of traditional voxel representations by leveraging 2D image compositing [S1, unofficial].
## Sources
[S1] Job Talle | Layered voxel rendering, https://jobtalle.com/layered_voxel_rendering.html, fetched 2026-10-28 (unofficial)
