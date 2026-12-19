# Trajectory Arrow Rendering

Also called: Illustrative rendering of particle systems, speed lines

## Overview
Trajectory Arrow Rendering is an illustrative volume rendering technique that overlays trajectory arrows (speed lines) onto a volume-rendered point cloud to visualize feature movement over time [S1, unofficial]. Unlike sequential volume renderings which make it difficult to track features visually, this method provides temporal context in a single image [S1, unofficial]. It is distinguished from sibling methods like [Flow Volumes](19010-flow-volumes.md) by explicitly rendering geometric arrow primitives that interact with the volume raycaster via depth buffering, rather than encoding flow information directly into the volume texture or using purely volumetric primitives [S1, unofficial].

## How it works
**Inputs:**
*   A time-varying point cloud or particle system representing a flow field [S1, unofficial].
*   Pathlines (trajectories) for particles, filtered to remove paths shorter than a preset threshold and clusters with fewer than a preset minimum number of pathlines [S1, unofficial].
*   A volume rendering raycaster [S1, unofficial].
*   View matrix and projection matrix [S1, unofficial].

**Outputs:**
*   A composite image showing the volume-rendered point cloud with trajectory arrows blended correctly inside and intersecting the volume [S1, unofficial].

**Data Structures:**
*   **Arrow Geometry:** Represented as triangle strips. Each arrow consists of a central line segment (trajectory) and expanded width [S1, unofficial].
*   **Frame Buffer:** Stores the rendered arrow geometry [S1, unofficial].
*   **Depth Texture:** Stores the depth values of the rendered arrow geometry [S1, unofficial].
*   **Background Image:** A full-screen quad containing the rendered arrows [S1, unofficial].

**Steps:**

1.  **Preprocessing:** Filter pathlines to ensure only significant trajectories are rendered. Discard paths shorter than a preset threshold and clusters with fewer than a preset minimum number of pathlines [S1, unofficial].

2.  **Pass 1: Render Arrow Geometry:**
    *   Render the arrow geometry to a frame buffer [S1, unofficial].
    *   Arrows are rendered as triangle strips [S1, unofficial].
    *   **Vertex Shader Expansion:** To ensure arrows always face the view, expand the arrow width in the vertex shader:
        1.  Rotate the line corresponding to the particle trajectory by the viewing matrix [S1, unofficial].
        2.  Add the arrow width to the rotated line perpendicular to the trajectory direction [S1, unofficial].
    *   Store the resulting depth values in a depth texture [S1, unofficial].

3.  **Pass 2: Render Background:**
    *   Render a full-screen quad containing the image of the arrows (from the frame buffer) to the background of the screen [S1, unofficial].

4.  **Pass 3: Volume Raycasting with Arrow Interaction:**
    *   Pass the depth texture of the arrow geometry into the raycaster [S1, unofficial].
    *   **Modified Termination Condition:** During ray marching, check if the current depth of the sample position along the ray is behind the arrow depth (from the depth texture) [S1, unofficial].
    *   If the sample is behind the arrow depth, stop the ray [S1, unofficial].
    *   Blend the current color (from the volume) with the background image of the arrows [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vector math helpers
def vec3(x, y, z): return (x, y, z)
def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def scale(v, s): return (v[0]*s, v[1]*s, v[2]*s)
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def length(v): return (v[0]**2 + v[1]**2 + v[2]**2)**0.5
def normalize(v): l = length(v); return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0,0,0)

def filter_trajectories(pathlines, min_length, min_cluster_size):
    valid = [p for p in pathlines if len(p) >= min_length]
    # [G] Cluster filtering: group pathlines by seed point, remove groups < min_cluster_size
    return valid

def expand_arrow_vertices(position, direction, view_matrix, arrow_width):
    rotated_dir = normalize(view_matrix @ direction)
    view_up = vec3(0, 1, 0)
    perp = normalize(cross(rotated_dir, view_up))
    left = add(position, scale(perp, arrow_width))
    right = sub(position, scale(perp, arrow_width))
    return left, right

def project_to_screen(world_pos, proj_matrix, view_matrix, width, height):
    clip = proj_matrix @ (view_matrix @ world_pos)
    ndc = (clip[0]/clip[3], clip[1]/clip[3], clip[2]/clip[3])
    sx = int((ndc[0] + 1) * 0.5 * width)
    sy = int((ndc[1] + 1) * 0.5 * height)
    return (sx, sy)

def sample_depth_texture(depth_tex, coords):
    x, y = coords
    return depth_tex[y][x] if 0 <= y < len(depth_tex) and 0 <= x < len(depth_tex[0]) else 1.0

def sample_color_texture(color_tex, coords):
    x, y = coords
    return color_tex[y][x] if 0 <= y < len(color_tex) and 0 <= x < len(color_tex[0]) else (0,0,0)

def sample_volume(vol_data, pos):
    # [G] Trilinear interpolation or nearest neighbor lookup
    return vol_data.get(pos, 0.0)

def integrate_step(color, alpha, density, step_size):
    weight = 1.0 - alpha
    color = add(color, scale(vec3(density, density, density), weight * step_size))
    alpha = 1.0 - weight * (1.0 - step_size)
    return color, alpha

def raycast_with_arrows(ray_origin, ray_direction, volume_data, arrow_depth_tex, bg_color_tex, width, height, max_dist, step_size, proj_matrix, view_matrix):
    color = vec3(0.0, 0.0, 0.0)
    alpha = 0.0
    t = 0.0
    while t < max_dist:
        sample_pos = add(ray_origin, scale(ray_direction, t))
        screen_coords = project_to_screen(sample_pos, proj_matrix, view_matrix, width, height)
        arrow_depth = sample_depth_texture(arrow_depth_tex, screen_coords)
        if t > arrow_depth:
            bg_color = sample_color_texture(bg_color_tex, screen_coords)
            final = add(scale(color, 1.0 - alpha), scale(bg_color, alpha))
            return final
        sample_val = sample_volume(volume_data, sample_pos)
        color, alpha = integrate_step(color, alpha, sample_val, step_size)
        t += step_size
    return color
```

## Operating characteristics
*   **Strengths:** Provides clear temporal context in a single image; allows arrows to be blended inside the volume so it is clear which part of the volume the arrow refers to [S1, unofficial].
*   **Limitations:** Can introduce visual clutter if not filtered properly; requires careful handling of depth buffering to ensure correct blending [S1, unofficial].
*   **When to use:** When visualizing time-varying point clouds or particle systems where tracking feature movement is important [S1, unofficial].
*   **When not to use:** When the flow field is too dense to distinguish individual trajectories or when performance is critical and the overhead of multi-pass rendering is unacceptable [S1, unofficial].

## Background
Trajectory Arrow Rendering was introduced by J. Chandler, H. Obermaier, and K. I. Joy in their 2013 paper "Illustrative Rendering of Particle Systems" [S1, unofficial]. The method was developed to address the difficulty of tracking features in time-varying point clouds using sequential volume renderings [S1, unofficial]. It has been applied to flow fields such as the von Karman vortex street and jet data sets [S1, unofficial].

## Sources
[S1] Illustrative Rendering of Particle Systems, https://doi.org/10.2312/pe.vmv.vmv13.177-185, fetched 2026-10-26 (unofficial)
