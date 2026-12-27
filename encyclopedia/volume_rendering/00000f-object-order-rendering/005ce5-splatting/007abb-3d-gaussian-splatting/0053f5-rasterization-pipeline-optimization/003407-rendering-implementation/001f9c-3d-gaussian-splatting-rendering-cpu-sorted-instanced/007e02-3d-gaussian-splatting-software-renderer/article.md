# 3D Gaussian Splatting Software Renderer

Also called: CPU-based Gaussian splat renderer, Python Gaussian splat renderer, Rust Gaussian splat renderer

## Overview
A CPU-based software renderer that synthesizes novel views from a set of 3D Gaussians by projecting them onto a 2D camera plane and blending them in screen space [S1, unofficial]. It differs from GPU-accelerated variants by performing all projection, sorting, and rasterization logic on the CPU, using manual per-pixel iteration in Python or lightweight software shader crates in Rust [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A `.ply` file containing Gaussian primitives (position, scale, rotation, opacity, spherical harmonics coefficients) and a camera configuration (position, target, resolution) [S1, unofficial].
- **Output:** A 2D image representing the synthesized view [S1, unofficial].

**Data Structures:**
- **Gaussian Primitive:**
  - `pos`: 3D position vector $(x, y, z)$ [S1, unofficial].
  - `scale`: 3D scale vector. Stored in PLY as raw values that must be exponentiated to recover actual scale [S1, unofficial].
  - `rot`: Rotation representation [S1, unofficial].
  - `opacity`: Log-opacity value. Stored in PLY as $\log(\alpha)$, must be converted via $\alpha = 1 / (1 + e^{-v})$ [S1, unofficial].
  - `sh`: Spherical Harmonics coefficients for direction-dependent color [S1, unofficial].
- **Camera:**
  - `h`, `w`: Image height and width [S1, unofficial].
  - `position`: Camera eye position in world space [S1, unofficial].
  - `target`: Look-at target point in world space [S1, unofficial].
  - `view_matrix`: $4 \times 4$ matrix transforming world coordinates to camera view space [S1, unofficial].
  - `projection_matrix`: $4 \times 4$ matrix transforming view space to Normalized Device Coordinates (NDC) [S1, unofficial].

**Algorithm Steps:**

1.  **Load Data:** Parse the `.ply` file. For each Gaussian, extract `xyz`, `scale`, `rot`, `opacity`, and `sh` [S1, unofficial]. Decode the stored values: scale is recovered by exponentiation ($s_i = e^{v_{scale, i}}$), and opacity is recovered via the sigmoid function ($\alpha_i = 1 / (1 + e^{-v_{opacity, i}})$) [S1, unofficial].
2.  **Initialize Camera:** Construct the view and projection matrices based on the camera's position, target, and resolution [S1, unofficial].
3.  **Sort Gaussians:** Compute the depth of each Gaussian relative to the camera (distance from camera origin to Gaussian center in view space) and sort the indices in back-to-front order [S1, unofficial].
4.  **Project and Compute Bounds:** For each Gaussian in the sorted list:
    a.  Transform the 3D center position $P_{world}$ to view space $P_{view}$ using the view matrix:
        $$ P_{view} = M_{view} \cdot [P_{world}, 1]^T $$
    b.  Transform $P_{view}$ to NDC space $P_{ndc}$ using the projection matrix, then divide by $P_{ndc}[3]$ to get screen coordinates $P_{screen\_xy}$ [S1, unofficial].
    c.  Compute the 2D Gaussian parameters (represented as a conic matrix) and the bounding box in screen coordinates [S1, unofficial].
    d.  Define the bounding box in NDC space using a size parameter `bboxsize_ndc` and base vertices $V_{base} = \{[-1, 1], [1, 1], [1, -1], [-1, -1]\}$:
        $$ B_{ndc} = V_{base} \cdot \text{bboxsize\_ndc} + P_{screen\_xy} $$
    e.  Scale the NDC bounding box by the screen resolution to obtain pixel coordinates for rasterization [S1, unofficial].
5.  **Rasterize:** For each pixel $(x, y)$ within the pixel-coordinate bounding box:
    a.  Sample the 2D Gaussian to obtain the opacity ($\alpha_{pixel}$) value at that location [S1, unofficial].
    b.  Compute the viewing direction vector from the camera to the Gaussian center [S1, unofficial].
    c.  Evaluate the Spherical Harmonics coefficients using the viewing direction to determine the RGB color [S1, unofficial].
    d.  Composite the pixel value into the output image using alpha blending [S1, unofficial].

**Pseudocode (Python-like):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def load_gaussians(filepath):
    """Load PLY data and decode scale/opacity per source specification."""
    # In practice, parse the PLY file to extract xyz, scale, rot, opacity, sh arrays
    raw_xyz = np.array([[0.0, 0.0, 0.0]]) 
    raw_scale = np.array([[0.0, 0.0, 0.0]])
    raw_opacity = np.array([[0.0]])
    raw_sh = np.array([[0.0, 0.0, 0.0]])
    raw_rot = np.array([[1.0, 0.0, 0.0, 0.0]]) 

    gaussians = []
    for i in range(len(raw_xyz)):
        # Decode scale: stored as log-scale, exponentiate to get physical scale
        scale = np.exp(raw_scale[i])
        # Decode opacity: stored as logit, apply sigmoid
        opacity = 1.0 / (1.0 + np.exp(-raw_opacity[i][0]))
        gaussians.append({
            'pos': raw_xyz[i],
            'scale': scale,
            'rot': raw_rot[i],
            'opacity': opacity,
            'sh': raw_sh[i]
        })
    return gaussians

def compute_view_matrix(position, target):
    """Construct a standard look-at view matrix [G]."""
    # Standard OpenGL/DirectX look-at matrix construction
    pass

def compute_projection_matrix(h, w, fov):
    """Construct a standard perspective projection matrix [G]."""
    # Standard perspective projection matrix construction
    pass

def project_and_rasterize(gaussians, camera_h, camera_w, position, target):
    """Core rendering loop matching the documented pipeline."""
    view_mat = compute_view_matrix(position, target)
    proj_mat = compute_projection_matrix(camera_h, camera_w, 60.0) # FOV assumed [G]

    # 1. Sort Gaussians by depth in view space
    depths = []
    for g in gaussians:
        pos_hom = np.append(g['pos'], 1.0)
        pos_view = view_mat @ pos_hom
        depth = np.linalg.norm(pos_view[:3])
        depths.append(depth)
    sorted_indices = np.argsort(depths)

    image = np.zeros((camera_h, camera_w, 3))
    alpha_buffer = np.zeros((camera_h, camera_w))

    for idx in sorted_indices:
        g = gaussians[idx]
        pos_hom = np.append(g['pos'], 1.0)
        pos_view = view_mat @ pos_hom
        pos_ndc_hom = proj_mat @ pos_view
        pos_ndc = pos_ndc_hom[:3] / pos_ndc_hom[3]
        pos_screen_xy = pos_ndc[:2]

        # 2. Compute 2D Gaussian parameters (conic matrix) and bounding box size
        # Sources do not specify the exact covariance-to-conic projection formula [G]
        conic = np.eye(2) # Placeholder for actual conic computation
        bboxsize_ndc = 3.0 # Placeholder for actual bounding box size calculation [G]

        # 3. Compute bounding box in NDC and convert to pixel coordinates
        vertices_ndc = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
        bbox_ndc = vertices_ndc * bboxsize_ndc + pos_screen_xy
        # Convert NDC [-1, 1] to pixel coordinates [0, width/height]
        bbox_pixels = (bbox_ndc + 1.0) * np.array([camera_w, camera_h]) / 2.0

        min_x, min_y = int(np.floor(np.min(bbox_pixels[:, 0]))), int(np.floor(np.min(bbox_pixels[:, 1])))
        max_x, max_y = int(np.ceil(np.max(bbox_pixels[:, 0]))), int(np.ceil(np.max(bbox_pixels[:, 1])))
        min_x, min_y = max(0, min_x), max(0, min_y)
        max_x, max_y = min(camera_w, max_x), min(camera_h, max_y)

        # 4. Rasterize pixels within bounding box
        # Compute viewing direction for SH evaluation
        view_dir = pos_ndc[:3]
        view_dir = view_dir / np.linalg.norm(view_dir)

        # Evaluate SH for color (simplified)
        color = np.array([1.0, 1.0, 1.0]) # Placeholder for actual SH evaluation [G]

        for y in range(min_y, max_y):
            for x in range(min_x, max_x):
                # Convert pixel to NDC
                ndc_x = (x + 0.5) * 2.0 / camera_w - 1.0
                ndc_y = (y + 0.5) * 2.0 / camera_h - 1.0

                # Sample 2D Gaussian for alpha
                diff = np.array([ndc_x - pos_screen_xy[0], ndc_y - pos_screen_xy[1]])
                # Alpha = opacity * exp(-0.5 * diff^T * conic * diff)
                alpha_pixel = g['opacity'] * np.exp(-0.5 * (diff @ conic @ diff))

                if alpha_pixel > 1e-4:
                    # Alpha blending
                    alpha_buffer[y, x] += alpha_pixel * (1.0 - alpha_buffer[y, x])
                    if alpha_buffer[y, x] < 1.0:
                        image[y, x] = image[y, x] * (1.0 - alpha_pixel) + color * alpha_pixel

    return image
```

## Operating characteristics
- **Performance:** On an M1 Max MacBook Pro, a Python implementation takes 2–3 minutes to render a 2560×1440 image for a scene with ~284,000 Gaussians [S1, unofficial]. A Rust implementation using a software rendering crate renders the same scene instantly [S1, unofficial].
- **Strengths:** No GPU dependency; portable to any environment with a CPU; straightforward to debug [S1, unofficial].
- **Limitations:** Not suitable for real-time interactive frame rates on large scenes; CPU-bound bottlenecks in interpreted languages make it impractical for high-resolution or high-Gaussian-count scenes without optimization [S1, unofficial].

## Background
3D Gaussian Splatting is a method of encoding scene information to synthesize novel views from a set of original photos [S1, unofficial]. The software renderer described here implements the core projection, sorting, and rasterization pipeline on the CPU, using the `euc` crate for software shaders in Rust and standard Python libraries for the prototype [S1, unofficial].

## Sources
[S1] Understanding 3D Gaussian Splats by writing a software renderer, https://www.thomasantony.com/posts/gaussian-splatting-renderer/, fetched 2026-11-02 (unofficial)
