# Surfel Rendering with Depth Shading and Soft Shadows

Also called: CPU Surfel Renderer, Point Cloud Visualization Pipeline

## Overview
Renders a 3D point cloud as 2D surfels using per-point sprites, applies depth-based color shading, and composites a soft projected floor shadow to provide visual grounding without altering point locations or semantic colors [S1, unofficial]. It builds on [Point Cloud Projection with Depth Sorting](18548-point-cloud-projection-with-depth-sorting.md) by adding explicit shadow compositing and depth-aware sprite scaling, distinguishing itself from [Orthographic Voxelization and Projection](18550-orthographic-voxelization-and-projection.md) through its use of perspective-scaled soft shadows and continuous depth shading rather than hard voxel boundaries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `points` array of shape `[N, 3]` (float32), `labels` array of shape `[N]` (int64), `resolution` (int, default 1000), `point_radius` (float, default 16.0), `azimuth` (float, degrees), `elevation` (float, degrees), `transparent` (bool, default False) [S1, unofficial].
*   **Outputs:** RGBA image array of shape `[size, size, 4]` (uint8), where `size` equals `resolution` [S1, unofficial].

**Data Structures:**
*   `camera`: `[N, 3]` float32, rotated point coordinates [S1, unofficial].
*   `xy`: `[N, 2]` float32, projected 2D coordinates [S1, unofficial].
*   `depth`: `[N]` float32, depth values for sorting [S1, unofficial].
*   `depth_norm`: `[N]` float32, normalized depth values in range [0, 1] [S1, unofficial].
*   `order`: `[N]` int64, indices sorting points by depth [S1, unofficial].

**Steps:**

1.  **Normalization and Rotation:**
    Compute the bounding box span of the input points: `span = points.max(axis=0) - points.min(axis=0)` [S1, unofficial]. Clamp `span` to a minimum of `1e-6` to prevent division by zero when points are degenerate [S1, unofficial]. Calculate the scaling factor: `image_scale = 0.82 * size / float(span.max())` [S1, unofficial]. Apply a rotation matrix constructed from `azimuth` and `elevation` angles to the points to obtain `camera` coordinates [S1, unofficial].

2.  **Projection and Centering:**
    Project the rotated points to 2D by taking the first two coordinates of `camera` to form `xy` [S1, unofficial]. Center the points by subtracting the mean of `xy` [S1, unofficial]. Scale the centered points by `image_scale` [S1, unofficial].

3.  **Depth Sorting:**
    Extract the depth values from the third coordinate of `camera` into `depth` [S1, unofficial]. Compute `depth_norm` by normalizing `depth` to the range [0, 1] using `depth_norm = (depth - depth.min()) / max(depth.max() - depth.min(), 1e-6)` [S1, unofficial]. Generate `order` by sorting indices based on `depth` in ascending order [S1, unofficial].

4.  **Shadow Layer Initialization:**
    Create a blank RGBA canvas for the shadow layer [S1, unofficial]. Determine the ground plane y-coordinate: `ground_y = min(size * 0.95, float(y.max()) + 0.025 * size)` [S1, unofficial]. Draw a base floor shadow ellipse at `ground_y` [S1, unofficial].

5.  **Shadow Compositing:**
    Iterate through points in the order defined by `order` [S1, unofficial]. For each point at index `i`:
    *   Compute shadow offset: `shadow_x = float(xy[i, 0]) + 0.11 * height` and `shadow_y = ground_y + 0.018 * height` [S1, unofficial].
    *   Compute perspective-scaled shadow radius: `shadow_radius_x = point_radius * (0.78 + 0.08 * float(depth_norm[i]))` and `shadow_radius_y = 0.30 * shadow_radius_x` [S1, unofficial].
    *   Draw a semi-transparent ellipse at `(shadow_x, shadow_y)` with axes `(shadow_radius_x, shadow_radius_y)` onto the shadow layer [S1, unofficial].
    *   After all points are processed, apply a Gaussian blur to the shadow layer with radius `max(2.0, 0.55 * point_radius)` [S1, unofficial].

6.  **Surfel Rendering:**
    Create the final RGBA canvas [S1, unofficial]. Composite the blurred shadow layer onto the canvas [S1, unofficial]. Iterate through points in `order` [S1, unofficial]. For each point at index `i`:
    *   Compute shaded color: `color = np.clip(base * (0.84 + 0.16 * float(depth_norm[i])), 0.0, 255.0).astype(np.uint8)` [S1, unofficial].
    *   Compute sprite radius: `point_r = int(round(point_radius * (0.94 + 0.08 * float(depth_norm[i]))))` [S1, unofficial].
    *   Generate a circular sprite with the shaded color and radius `point_r` [G].
    *   Alpha composite the sprite at the 2D position `(xy[i, 0], xy[i, 1])` onto the canvas [S1, unofficial].

7.  **Finalization:**
    Resize the canvas to `(resolution, resolution)` using LANCZOS resampling [S1, unofficial]. If `transparent` is False, composite the result onto a white background and save as RGB [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def render_surfels(points, labels, resolution=1000, point_radius=16.0, azimuth=0.0, elevation=0.0, transparent=False, base_color=None):
    """
    Render a point cloud as surfels with depth shading and soft shadows.
    
    Args:
        points: [N, 3] float32 array of 3D coordinates.
        labels: [N] int64 array of labels.
        resolution: int, output image size.
        point_radius: float, base sprite radius.
        azimuth: float, camera azimuth in degrees.
        elevation: float, camera elevation in degrees.
        transparent: bool, if False, composite on white background.
        base_color: array or scalar, base color for shading. Defaults to white.
        
    Returns:
        RGBA image array [resolution, resolution, 4] uint8.
    """
    N = points.shape[0]
    size = resolution
    height = size
    if base_color is None:
        base_color = np.array([255.0, 255.0, 255.0])

    # 1. Normalization and Rotation
    span = points.max(axis=0) - points.min(axis=0)
    span = np.maximum(span, 1e-6)
    image_scale = 0.82 * size / float(span.max())
    
    az_rad = np.radians(azimuth)
    el_rad = np.radians(elevation)
    ry = np.array([[np.cos(az_rad), 0, np.sin(az_rad)], [0, 1, 0], [-np.sin(az_rad), 0, np.cos(az_rad)]])
    rx = np.array([[1, 0, 0], [0, np.cos(el_rad), -np.sin(el_rad)], [0, np.sin(el_rad), np.cos(el_rad)]])
    camera = (points @ ry.T) @ rx.T

    # 2. Projection and Centering
    xy = camera[:, :2]
    xy = xy - xy.mean(axis=0)
    xy = xy * image_scale

    # 3. Depth Sorting
    depth = camera[:, 2]
    depth_min = depth.min()
    depth_max = depth.max()
    depth_norm = (depth - depth_min) / max(depth_max - depth_min, 1e-6)
    order = np.argsort(depth)

    # 4. Shadow Layer Initialization
    shadow_img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw_shadow = ImageDraw.Draw(shadow_img)
    y_max = xy[:, 1].max()
    ground_y = min(size * 0.95, float(y_max) + 0.025 * size)
    base_shadow_r = size * 0.3
    draw_shadow.ellipse([(-base_shadow_r, ground_y - base_shadow_r * 0.3), 
                         (base_shadow_r, ground_y + base_shadow_r * 0.3)], 
                        fill=(0, 0, 0, 60))

    # 5. Shadow Compositing
    for i in order:
        x, y = xy[i]
        d_norm = depth_norm[i]
        shadow_x = float(x) + 0.11 * height
        shadow_y = ground_y + 0.018 * height
        shadow_radius_x = point_radius * (0.78 + 0.08 * float(d_norm))
        shadow_radius_y = 0.30 * shadow_radius_x
        left, top = shadow_x - shadow_radius_x, shadow_y - shadow_radius_y
        right, bottom = shadow_x + shadow_radius_x, shadow_y + shadow_radius_y
        draw_shadow.ellipse([left, top, right, bottom], fill=(0, 0, 0, 80))

    blur_radius = max(2.0, 0.55 * point_radius)
    shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 6. Surfel Rendering
    final_img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    final_img = Image.alpha_composite(final_img, shadow_img)

    for i in order:
        x, y = xy[i]
        d_norm = depth_norm[i]
        color = np.clip(base_color * (0.84 + 0.16 * float(d_norm)), 0.0, 255.0).astype(np.uint8)
        point_r = int(round(point_radius * (0.94 + 0.08 * float(d_norm))))
        left, top = x - point_r, y - point_r
        right, bottom = x + point_r, y + point_r
        sprite = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        draw_sprite = ImageDraw.Draw(sprite)
        draw_sprite.ellipse([left, top, right, bottom], fill=tuple(color) + (255,))
        final_img = Image.alpha_composite(final_img, sprite)

    # 7. Finalization
    final_img = final_img.resize((size, size), Image.Resampling.LANCZOS)
    if not transparent:
        bg = Image.new('RGB', (size, size), (255, 255, 255))
        final_img_rgb = Image.new('RGB', (size, size), (0, 0, 0))
        final_img_rgb.paste(bg, mask=final_img.split()[3])
        final_img = final_img_rgb
        
    return np.array(final_img)
```

**Parameters:**
*   `resolution`: int, target output image width and height in pixels. Default: 1000 [S1, unofficial].
*   `point_radius`: float, base radius for surfel sprites in normalized coordinates before scaling. Default: 16.0 [S1, unofficial].
*   `azimuth`, `elevation`: float, camera angles in degrees used to construct the rotation matrix [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** Clamping `span` and depth range denominator to `1e-6` prevents errors when points are degenerate or have zero depth spread [S1, unofficial].
*   **Coordinate System:** The rotation matrix construction assumes a specific convention for azimuth and elevation [S1, unofficial].
*   **Shadow Positioning:** The shadow offset and ground y-position use hardcoded constants [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** O(N log N) for depth sorting, O(N) for projection, shadow compositing, and surfel rendering [S1, unofficial].
*   **Memory Complexity:** O(N) for intermediate coordinate and depth arrays [S1, unofficial].
*   **Strengths:** Provides visual grounding via soft shadows without altering point semantics; simple CPU-based implementation; depth-aware shading adds perceptual depth cues [S1, unofficial].
*   **Limitations:** Performance degrades with very large N due to O(N log N) sorting and per-point sprite generation; shadow parameters are heuristic and may not generalize across all scenes; lacks true 3D lighting models [S1, unofficial].
*   **When to Use:** Quick visualization of point clouds where visual grounding is important; CPU-only environments; small to medium-sized point clouds [S1, unofficial].
*   **When Not to Use:** Real-time rendering requirements; very large point clouds (>1M points); scenes requiring accurate lighting or shadow casting [S1, unofficial].

## Background
Originating from the Gaussian-JEPA project, this method is an unofficial visualization pipeline designed to render point clouds with enhanced visual cues [S1, unofficial]. It is part of a broader effort to improve the interpretability of point cloud data in machine learning contexts [S1, unofficial].

## Sources
[S1] Amazingren/Gaussian-JEPA, https://github.com/Amazingren/Gaussian-JEPA, fetched 2026-10-27 (unofficial)
