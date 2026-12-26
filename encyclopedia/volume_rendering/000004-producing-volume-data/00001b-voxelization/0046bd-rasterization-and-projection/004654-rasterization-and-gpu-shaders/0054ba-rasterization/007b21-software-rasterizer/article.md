# Software Rasterizer
Also called: Triangle Rasterizer

## Overview
A software rasterizer converts a 3D triangle mesh into a 2D pixel buffer using perspective projection, z-buffering, and Gouraud shading [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:**
    *   `vertices`: Array of shape $(V, 3)$ containing world-space float positions [S1, unofficial].
    *   `triangles`: Array of shape $(T, 3)$ containing integer indices into `vertices` [S1, unofficial].
    *   `vertex_colors`: Array of shape $(V, 3)$ containing float RGB values in $[0, 1]$ [S1, unofficial].
    *   `view_mat`: $4 \times 4$ world-to-camera matrix [S1, unofficial].
    *   `Camera` parameters: `fov_y` (float, default 60.0, degrees), `near` (float, default 0.1), `far` (float, default 100.0), `width` (int, default 800), `height` (int, default 600) [S1, unofficial].
*   **Output:**
    *   `image`: Array of shape $(H, W, 3)$ containing `uint8` pixel values [S1, unofficial].
    *   `depth_buf`: Internal buffer of shape $(H, W)$ storing perspective-correct depth values [S1, unofficial].

**Data Structures:**
*   **Projection Matrix ($M$):** Constructed from `fov_y`, `aspect` ($W/H$), `near` ($n$), and `far` ($fa$) [S1, unofficial].
    *   $f = 1.0 / \tan(\text{fov}_y / 2)$ [S1, unofficial].
    *   $M_{0,0} = f / \text{aspect}$ [S1, unofficial].
    *   $M_{1,1} = f$ [S1, unofficial].
    *   $M_{2,2} = (fa + n) / (n - fa)$ [S1, unofficial].
    *   $M_{2,3} = (2 \cdot fa \cdot n) / (n - fa)$ [S1, unofficial].
    *   $M_{3,2} = -1$ [S1, unofficial].
    *   All other elements are 0 [S1, unofficial].

**Steps:**
1.  Project 3D world-space vertices to 2D screen-space pixel coordinates using a perspective projection matrix and viewport transform [S1, unofficial].
2.  For each triangle, compute a bounding box clamped to the image [S1, unofficial].
3.  Calculate barycentric coordinates for pixels in the bounding box using the edge function [S1, unofficial].
4.  Perform a z-buffer test using perspective-correct depth interpolation [S1, unofficial].
5.  Interpolate colors using perspective-correct interpolation and write to the color buffer if the pixel is closer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def edge_function(a, b, p):
    """Returns signed area of triangle (a, b, p). Positive if p is left of a->b.
    Formula: E(a, b, p) = (p_x - a_x)(b_y - a_y) - (p_y - a_y)(b_x - a_x) [S1, unofficial]."""
    return (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])

def perspective_correct_interpolate(val0, val1, val2, w0, w1, w2, d0, d1, d2):
    """Interpolate a value (color or depth) using perspective correction.
    Formula: C = (w0*c0/d0 + w1*c1/d1 + w2*c2/d2) / (w0/d0 + w1/d1 + w2/d2) [S1, unofficial]."""
    denom = w0/d0 + w1/d1 + w2/d2
    if denom == 0:
        return val0
    num = (w0 * val0 / d0) + (w1 * val1 / d1) + (w2 * val2 / d2)
    return num / denom

def rasterize_triangle(v0, v1, v2, c0, c1, c2, d0, d1, d2, color_buf, depth_buf, width, height):
    """Rasterize a single triangle.
    v: screen-space coordinates (x, y)
    c: vertex colors (R, G, B)
    d: camera-space depth
    """
    # 2. Bounding Box clamped to image [S1, unofficial]
    min_x = int(max(0, min(v0[0], v1[0], v2[0])))
    max_x = int(min(width - 1, max(v0[0], v1[0], v2[0])))
    min_y = int(max(0, min(v0[1], v1[1], v2[1])))
    max_y = int(min(height - 1, max(v0[1], v1[1], v2[1])))

    # 3. Edge Areas & Degenerate Check [S1, unofficial]
    area = edge_function(v0, v1, v2)
    if abs(area) < 1e-8:
        return

    # 3 & 4. Iterate over pixels in bounding box
    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            p = np.array([float(x), float(y)])
            
            # Calculate Barycentric Coordinates
            w0 = edge_function(v1, v2, p) / area
            w1 = edge_function(v2, v0, p) / area
            w2 = edge_function(v0, v1, p) / area
            
            # Check if inside (all weights positive)
            if w0 >= 0 and w1 >= 0 and w2 >= 0:
                # Perspective-Correct Depth Interpolation [S1, unofficial]
                z = 1.0 / (w0/d0 + w1/d1 + w2/d2)
                
                # Z-Buffer Test [S1, unofficial]
                if z < depth_buf[y, x]:
                    # Perspective-Correct Color Interpolation [S1, unofficial]
                    color = perspective_correct_interpolate(c0, c1, c2, w0, w1, w2, d0, d1, d2)
                    
                    # Write to buffers [S1, unofficial]
                    depth_buf[y, x] = z
                    color_buf[y, x] = (color * 255).astype(np.uint8)

def software_rasterize(vertices, triangles, vertex_colors, view_mat, camera):
    """Main rasterization function.
    vertices: (V, 3) world space
    triangles: (T, 3) indices
    vertex_colors: (V, 3) RGB [0,1]
    view_mat: (4, 4) world to camera
    camera: object with fov_y, near, far, width, height
    """
    width = camera.width
    height = camera.height
    
    # 1. Build Projection Matrix [S1, unofficial]
    fov_y_rad = np.radians(camera.fov_y)
    f = 1.0 / np.tan(fov_y_rad / 2.0)
    aspect = width / height
    n = camera.near
    fa = camera.far
    
    M = np.zeros((4, 4))
    M[0, 0] = f / aspect
    M[1, 1] = f
    M[2, 2] = (fa + n) / (n - fa)
    M[2, 3] = (2 * fa * n) / (n - fa)
    M[3, 2] = -1
    
    # 1. Project Vertices [S1, unofficial]
    verts_h = np.hstack([vertices, np.ones((vertices.shape[0], 1))])
    cam_verts_h = (view_mat @ verts_h.T).T
    clip_verts_h = (M @ cam_verts_h.T).T
    
    # Perspective division to NDC
    w = clip_verts_h[:, 3]
    ndc_verts = clip_verts_h[:, :3] / w[:, np.newaxis]
    
    # Viewport transform to screen space
    screen_verts = np.zeros_like(ndc_verts)
    screen_verts[:, 0] = (ndc_verts[:, 0] + 1) * 0.5 * width
    screen_verts[:, 1] = (ndc_verts[:, 1] + 1) * 0.5 * height
    
    # Initialize Buffers
    color_buf = np.zeros((height, width, 3), dtype=np.uint8)
    depth_buf = np.full((height, width), np.inf, dtype=np.float32)
    
    # 3. Rasterize Triangles
    for i in range(triangles.shape[0]):
        idx0, idx1, idx2 = triangles[i]
        
        v0, v1, v2 = screen_verts[idx0], screen_verts[idx1], screen_verts[idx2]
        c0, c1, c2 = vertex_colors[idx0], vertex_colors[idx1], vertex_colors[idx2]
        
        # Camera space depths (positive if in front of camera)
        d0 = -cam_verts_h[idx0, 2]
        d1 = -cam_verts_h[idx1, 2]
        d2 = -cam_verts_h[idx2, 2]
        
        # Culling: Back-facing or behind near plane [S1, unofficial]
        if d0 <= 0 or d1 <= 0 or d2 <= 0:
            continue
            
        # Culling: Degenerate [S1, unofficial]
        area = edge_function(v0, v1, v2)
        if abs(area) < 1e-8:
            continue
            
        rasterize_triangle(v0, v1, v2, c0, c1, c2, d0, d1, d2, color_buf, depth_buf, width, height)
        
    return color_buf
```

## Operating characteristics
Time and memory complexity, measured performance, scaling behavior, strengths, limitations, and specific usage recommendations are Not given in the sources.

## Background
The software rasterizer described is part of an educational implementation of 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023), built from first principles to demonstrate the underlying mechanics of projection, rasterization, and shading [S1, unofficial].

## Sources
[S1] CC-Shivansh-Gupta/SOC-shiv, https://github.com/CC-Shivansh-Gupta/SOC-shiv, fetched 2026-11-05 (unofficial)
