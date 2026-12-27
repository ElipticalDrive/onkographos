# Bounded Perspective Camera Setup

Also called: Auto-fit Camera Distance Calculation with Bounding Sphere, Bounded Perspective Camera Setup for SDF Preview, SDF Preview Camera Setup

## Overview
This method configures a perspective camera to fully contain a signed distance field (SDF) preview within the view frustum from specified orbital viewpoints [S1, unofficial]. It differs from standard setups by dynamically computing the camera distance from the bounding sphere radius and a fixed 45° field of view, while simultaneously tuning ray-marching epsilon and maximum distance to the field's geometric scale and Lipschitz constant [S1, unofficial].

## How it works
**Inputs:** `mesh` (geometry source), `pitch` (resolution scale array or scalar), `lipschitz` (Lipschitz constant), `view_name` ('front', 'side', or 'top'), `width` and `height` (render resolution in pixels) [S1, unofficial].
**Outputs:** Camera configuration dictionary containing position, target, up vector, and field of view; ray marching parameters `epsilon` and `max_distance` [S1, unofficial].
**Data Structures:** `view_definitions` maps view names to tuples of `(direction, up)` vectors: `front` maps to `(0, 0, 1)` and `(0, 1, 0)`, `side` maps to `(1, 0, 0)` and `(0, 1, 0)`, and `top` maps to `(0, 1, 0)` and `(0, 0, -1)` [S1, unofficial].
**Steps:**
1. **Validation**: Verify the mesh is watertight, has consistent winding, finite positive dimensions, and valid triangular faces; reject multiple components unless explicitly allowed [S1, unofficial].
2. **Bounding Sphere**: Compute the bounding sphere radius `radius` from the mesh extents and determine the mesh centroid `center` [S1, unofficial].
3. **Field of View Calculation**: Set the vertical field of view to 45 degrees [S1, unofficial]. Calculate the half vertical FOV as $\theta_v = \frac{45^\circ}{2}$ converted to radians [S1, unofficial]. Calculate the half horizontal FOV as $\theta_h = \arctan(\tan(\theta_v) \cdot \frac{width}{height})$ [S1, unofficial].
4. **Distance Calculation**: Determine the minimum half-FOV as $\theta_{min} = \min(\theta_v, \theta_h)$ [S1, unofficial]. Calculate the base distance as $d_{base} = \frac{radius}{\sin(\theta_{min})}$ [S1, unofficial]. Apply the containment multiplier to obtain $distance = d_{base} \times 1.15$ [S1, unofficial].
5. **Camera Positioning**: Retrieve the `(direction, up)` tuple from `view_definitions` using `view_name` [S1, unofficial]. Position the camera at $pos = center + direction \cdot distance$ with the target at $center$ and the specified up vector, using a fixed FOV of 45 degrees [S1, unofficial].
6. **Ray Marching Parameters**: Calculate the base epsilon as $\epsilon_{base} = \max(10^{-5}, \min(pitch) \times 0.02)$ [S1, unofficial]. Scale epsilon by the Lipschitz constant to obtain $\epsilon = \epsilon_{base} \times lipschitz$ [S1, unofficial]. Set the maximum ray distance to $max\_dist = distance + 2 \times radius$ [S1, unofficial].
7. **Post-Trace Verification**: After ray marching, verify that surface hits exist; if no hits are detected, raise a `ValueError` indicating an empty field or incorrect tracing bounds [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def bounded_perspective_camera_setup(mesh, pitch, lipschitz, view_name='front', width=1024, height=1024):
    # 1. Validation (assumed pre-checked per source requirements)
    # mesh must be watertight, winding-consistent, finite, positive dimensions
    
    # 2. Bounding Sphere
    vertices = np.asarray(mesh.vertices)
    center = np.mean(vertices, axis=0)
    extents = np.ptp(vertices, axis=0)
    radius = np.max(extents) / 2.0
    
    # 3. Field of View
    fov_degrees = 45
    half_vertical_fov = math.radians(fov_degrees / 2)
    half_horizontal_fov = math.atan(math.tan(half_vertical_fov) * width / height)
    min_half_fov = min(half_vertical_fov, half_horizontal_fov)
    
    # 4. Distance Calculation
    distance = radius / math.sin(min_half_fov) * 1.15
    
    # 5. Camera Positioning
    view_definitions = {
        'front': ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
        'side': ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        'top': ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
    }
    if view_name not in view_definitions:
        raise ValueError(f"Unknown view: {view_name}")
    
    direction, up = view_definitions[view_name]
    direction = np.asarray(direction, dtype=float)
    up = np.asarray(up, dtype=float)
    
    camera_pos = center + direction * distance
    target = center
    
    # 6. Ray Marching Parameters
    pitch_array = np.atleast_1d(pitch)
    min_pitch = np.min(pitch_array)
    epsilon = max(1e-5, float(min_pitch) * 0.02) * lipschitz
    max_distance = distance + 2 * radius
    
    # 7. Return Configuration
    return {
        'camera_position': camera_pos,
        'target': target,
        'up': up,
        'fov': fov_degrees,
        'epsilon': epsilon,
        'max_distance': max_distance
    }
```
**Edge Cases and Pitfalls:**
- **Empty Field**: If no surface hits are detected within `max_distance`, the pipeline aborts to prevent silent generation of empty previews [S1, unofficial].
- **Lipschitz Scaling**: The renderer compares raw field values rather than physical distances in millimeters, requiring epsilon to be scaled by the Lipschitz bound to avoid sampling artifacts [S1, unofficial].
- **Degenerate Meshes**: The method requires a watertight, winding-consistent mesh with finite positive dimensions; invalid geometry triggers validation errors before setup [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ for camera setup and parameter calculation, assuming bounding sphere extraction is $O(1)$ or precomputed [G]. Ray marching complexity depends on the SDF evaluation cost and step count [G].
- **Memory Complexity**: $O(1)$ auxiliary memory for camera parameters and view definitions [G].
- **Strengths**: Ensures consistent framing for all preview views regardless of object scale [S1, unofficial]. The Lipschitz-scaled epsilon adapts to field smoothness, reducing aliasing or overshooting [S1, unofficial].
- **Limitations**: Fixed FOV (45 degrees) may not be optimal for all aspect ratios or use cases [S1, unofficial]. The 1.15 multiplier is heuristic; extreme aspect ratios might still clip corners if not handled by the renderer's frustum culling [G].
- **When to Use**: SDF preview generation where consistent framing and robust sampling are required [S1, unofficial].
- **When Not to Use**: When dynamic FOV adjustment or specific artistic framing is needed [G].

## Background
This method is part of the implicit SDF modeling pipeline, specifically designed for generating preview images of signed distance fields [S1, unofficial]. It builds on [Auto-fit Camera Distance Calculation](14067-auto-fit-camera-distance-calculation.md) by adding specific ray-marching parameter tuning and view-specific orientation logic [S1, unofficial]. The implementation details are documented in the `implicit-sdf-modeling` repository [S1, unofficial].

## Sources
[S1] polygoku/implicit-sdf-modeling, https://github.com/polygoku/implicit-sdf-modeling, fetched 2026-11-03 (unofficial)
