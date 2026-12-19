# Multi-field Visualization Combination

Also called: Combined Scalar and Vector Field Visualization

## Overview
Multi-field Visualization Combination synthesizes dynamic visualizations by combining volumetric scalar fields (representing object structure) with vector field geometry (representing motion) [S1, unofficial]. It solves the problem of interpreting large video streams by simultaneously conveying static object location and dynamic motion status in a single view [S1, unofficial]. It differs from [Simultaneous Visualization](8143-simultaneous-visualization.md) by focusing on the specific combination of object volume with optical flow glyphs and streamlines, whereas the sibling category broadly covers multidimensional strategies including non-photorealistic strokes [S1, unofficial].

## How it works
The method integrates a scalar field volume rendering with a vector field geometric overlay [S1, unofficial].

**Inputs:**
1. Video frames representing object structure [S1, unofficial].
2. Estimated optical flow vectors [S1, unofficial].
3. Horseshoe layout deformation parameters [S1, unofficial].
4. Seeding parameters for the vector field [S1, unofficial].

**Outputs:**
A composite image displaying the deformed volume with overlaid flow geometry [S1, unofficial].

**Data Structures:**
* Video volume data: Scalar field representing object structure extracted from video frames [S1, unofficial].
* Flow field: 2D optical flow vector field $(u, v)$ [S1, unofficial].
* Seed points: List of 2D coordinates $\mathbf{s}_i$ derived from the flow field [S1, unofficial].
* Geometry: Primitives (arrows or lines) defined by seed points and vector directions [S1, unofficial].

**Steps:**
1. Optical Flow Estimation: Compute the optical flow field $\mathbf{v} = (u, v)$ for the input video frames [S1, unofficial]. This involves calculating local motion vectors using neighborhood averaging where $\bar{u}_k$ and $\bar{v}_k$ are averages of $u_k$ and $v_k$ in a neighborhood domain [S1, unofficial]. The source specifies 60 iteration steps for low-resolution videos [S1, unofficial].
2. Seed Point Generation: Determine a set of seed points for particle tracing or glyph positioning based on the estimated optical flow [S1, unofficial]. This is implemented as a CPU pre-processing step to provide flexibility in seeding density and distribution [S1, unofficial].
3. Volume Rendering: Render the object volume using the horseshoe layout [S1, unofficial]. This layout deforms the video volume to provide cost-effective space utilization and four visible sides [S1, unofficial]. Rendering is performed via ray casting [S1, unofficial].
4. Vector Field Overlay: Render the flow geometry (glyphs or streamlines) derived from the seed points and flow vectors, overlaid on the rendered volume [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_field_visualization_combination(video_frames, flow_params, volume_params, seed_params):
    H, W = video_frames.height, video_frames.width

    # Step 1: Optical Flow Estimation via neighborhood averaging
    flow_u = [[0.0] * W for _ in range(H)]
    flow_v = [[0.0] * W for _ in range(H)]
    for _ in range(flow_params.iterations):
        new_u = [[0.0] * W for _ in range(H)]
        new_v = [[0.0] * W for _ in range(H)]
        for y in range(H):
            for x in range(W):
                u_sum, v_sum, count = 0.0, 0.0, 0
                for dy in range(-flow_params.radius, flow_params.radius + 1):
                    for dx in range(-flow_params.radius, flow_params.radius + 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W:
                            u_sum += flow_u[ny][nx]
                            v_sum += flow_v[ny][nx]
                            count += 1
                new_u[y][x] = u_sum / count
                new_v[y][x] = v_sum / count
        flow_u, flow_v = new_u, new_v

    # Step 2: Seed Point Generation
    seed_points = []
    step_x, step_y = 1.0 / seed_params.density, 1.0 / seed_params.density
    for sy in range(int(H * seed_params.density)):
        for sx in range(int(W * seed_params.density)):
            x, y = sx * step_x, sy * step_y
            mag = (flow_u[int(y)][int(x)]**2 + flow_v[int(y)][int(x)]**2)**0.5
            if mag > seed_params.threshold:
                seed_points.append((x, y))

    # Step 3: Volume Rendering (Horseshoe Layout Ray Casting)
    # Source specifies ray casting over a deformed video volume [S1, unofficial].
    # Exact deformation mapping and transfer function are not specified in sources.
    volume_image = [[(0, 0, 0)] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            alpha, color = 0.0, (0.0, 0.0, 0.0)
            t = 0.0
            while t < volume_params.max_depth:
                # Sample scalar value at deformed ray position
                val = sample_deformed_volume(video_frames, x, y, t, volume_params.deformation)
                # Map to color and opacity
                c, a = apply_transfer_function(val)
                # Front-to-back compositing
                alpha += a * (1.0 - alpha)
                color = (color[0] + c[0] * a * (1.0 - alpha),
                         color[1] + c[1] * a * (1.0 - alpha),
                         color[2] + c[2] * a * (1.0 - alpha))
                t += volume_params.step_size
            volume_image[y][x] = color

    # Step 4: Vector Field Overlay
    flow_geometry = []
    for sx, sy in seed_points:
        if seed_params.mode == 'glyphs':
            # Draw geometric primitive (e.g., arrow) at seed point
            flow_geometry.append(('glyph', sx, sy, flow_u[int(sy)][int(sx)], flow_v[int(sy)][int(sx)]))
        else:
            # Trace characteristic lines (streamlines)
            pts = [(sx, sy)]
            cx, cy = sx, sy
            for _ in range(seed_params.steps):
                u = flow_u[int(cy)][int(cx)]
                v = flow_v[int(cy)][int(cx)]
                cx += u * seed_params.dt
                cy += v * seed_params.dt
                if 0 <= cx < W and 0 <= cy < H:
                    pts.append((cx, cy))
                else:
                    break
            flow_geometry.append(('streamline', pts))

    # Composite volume rendering with overlaid flow geometry
    return composite_with_geometry(volume_image, flow_geometry)
```

**Edge Cases:**
* Occlusion: A major problem in 3D flow visualization is the potential loss of visual information due to mutual occlusion of streamlines and glyphs [S1, unofficial].
* Resolution: The method was demonstrated on low-resolution videos; higher resolutions may require more iteration steps for flow estimation [S1, unofficial].

## Subtopics

### [Simultaneous Visualization](8143-simultaneous-visualization.md)
Presents multiple data properties in a single image by combining distinct rendering techniques, such as superimposing volumetric rendering of a scalar field with stroke-based rendering of a vector field. It differs by explicitly leveraging non-photorealistic rendering (NPR) strokes to convey vector direction, whereas the parent category focuses more broadly on combining volumetric objects with geometric glyphs or streamlines.

## Operating characteristics
* Performance: The method is resource-intensive for raw video viewing but aims to reduce time consumption by synthesizing a compact visualization [S1, unofficial]. Seed generation is implemented as a CPU pre-processing step [S1, unofficial].
* Scalability: The approach addresses scalability of data size by providing a cost-effective space utilization for video data [S1, unofficial].
* Strengths: Provides cost-effective space utilization and allows viewing four sides of a video volume simultaneously via the horseshoe layout [S1, unofficial]. Combines object location and motion status effectively [S1, unofficial].
* Limitations: Potential loss of visual information due to mutual occlusion in 3D flow visualization [S1, unofficial]. Requires appropriate seeding to mitigate occlusion [S1, unofficial].

## Background
The method was introduced in the context of video visualization, building on the idea of horseshoe layout for video rendering [S1, unofficial]. It addresses the problem that viewing videos, even in fast-forward, is time-consuming and resource-intensive (e.g., 4 hours for a day's CCTV recording) [S1, unofficial]. The approach combines techniques from scientific visualization of flow fields (glyphs, streamlines) with volume rendering of scalar fields (video frames) [S1, unofficial].

## Sources
[S1] GPU-assisted Multi-field Video Volume Visualization, https://www.semanticscholar.org/paper/b3eb5a9069e8d00fa52149b0ff85554801f0f917, fetched 2026-11-04 (unofficial)
