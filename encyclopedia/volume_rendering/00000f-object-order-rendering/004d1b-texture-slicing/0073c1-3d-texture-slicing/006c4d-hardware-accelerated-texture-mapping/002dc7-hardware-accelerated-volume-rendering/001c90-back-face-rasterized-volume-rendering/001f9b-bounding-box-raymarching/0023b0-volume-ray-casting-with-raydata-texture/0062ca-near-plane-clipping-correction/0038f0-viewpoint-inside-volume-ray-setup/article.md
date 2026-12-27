# Viewpoint Inside Volume Ray Setup

Also called: Endoscopic Raycasting, Hybrid ray setup, Polygonal geometry intersection

## Overview
This method enables volume ray casting when the camera viewpoint is located inside the volume (e.g., virtual colonoscopy), a scenario where standard bounding-box ray setups fail because the near clipping plane intersects the front faces of the volume, creating holes in the ray entry data [S1, unofficial][S2, unofficial]. It extends the image-based ray setup described in [Near Plane Clipping Correction](4848-near-plane-clipping-correction.md) by intersecting rays with explicit polygonal geometry to correctly determine entry points and clip internal surfaces, allowing for hybrid rendering of isosurfaces and direct volume rendering [S1, unofficial][S2, unofficial].

## How it works
The method builds on the image-based ray setup described in [Near Plane Clipping Correction](4848-near-plane-clipping-correction.md) [S1, unofficial][S2, unofficial]. It computes ray parameters per pixel using a pre-rendering step followed by the ray casting pass [S1, unofficial][S2, unofficial].

**Inputs:**
- Volume texture $V$.
- Polygonal geometry mesh $M$ representing internal surfaces or the volume boundary [S1, unofficial][S2, unofficial].
- Camera parameters (view and projection matrices) [G].
- Ray step size $s$ and maximum ray length $L_{max}$ [G].

**Outputs:**
- Final color image $C$.

**Data Structures:**
1. **Ray Start Position Image ($I_{start}$):** A 2D texture storing the 3D world-space starting position of the ray for each pixel [S1, unofficial][S2, unofficial].
2. **Ray Length Image ($I_{len}$):** A 2D texture storing the total length of the ray segment to be marched [S1, unofficial][S2, unofficial].
3. **Modified Ray Length Image ($I_{len}'$):** Intermediate texture storing the clipped ray length after polygon intersection [S1, unofficial][S2, unofficial].
4. **Compositing Buffer:** The final rendered image buffer [G].

**Steps:**
1. **Compute Starting Position Image ($I_{start}$):** For each pixel $(u, v)$, compute the ray origin based on the camera position and projection [S1, unofficial][S2, unofficial].
2. **Compute Ray Length Image ($I_{len}$):** For each pixel, compute the initial ray length, typically the distance from the ray origin to the far plane or bounding box exit point [S1, unofficial][S2, unofficial]. Store the length in $I_{len}$ [S1, unofficial][S2, unofficial].
3. **Render Polygonal Geometry to Modify Ray Length:** This step clips the rays at internal surfaces or corrects entry points [S1, unofficial][S2, unofficial].
    a. **Fill Holes:** If the near clipping plane clips into front faces, rasterize the near clipping plane geometry to fill gaps where no ray origin was defined [S1, unofficial][S2, unofficial].
    b. **Clip Internal Surfaces:** Rasterize the nearest back faces of the polygonal mesh using a depth buffer to clip the ray length image at internal boundaries [S2, unofficial].
4. **Raycasting:** For each pixel, retrieve $\mathbf{p}_0$ from $I_{start}$ and $L'$ from $I_{len}'$ [S1, unofficial][S2, unofficial]. March the ray from $\mathbf{p}_0$ along $\mathbf{d}$ for length $L'$, sampling the volume $V$ and compositing the result into the compositing buffer [S1, unofficial][S2, unofficial].
5. **Blending:** Composite the result into the final image [S1, unofficial][S2, unofficial]. If hybrid rendering is used, the polygonal geometry may be rendered separately as an opaque surface, and the volume ray casting is performed only for the interior or exterior regions as defined by the geometry [S1, unofficial][S2, unofficial].

**Parameters:**
- Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- The near clipping plane may clip into the front faces of the volume, creating holes that must be filled using the near clipping plane or depth buffer [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_viewpoint_inside_volume(volume, mesh, camera, step_size):
    # Step 1: Compute Starting Position Image
    I_start = np.zeros((height, width, 3))
    for u in range(width):
        for v in range(height):
            I_start[u, v] = camera.position

    # Step 2: Compute Ray Length Image
    I_len = np.zeros((height, width))
    for u in range(width):
        for v in range(height):
            ray_dir = unproject_direction(u, v, camera)
            I_len[u, v] = distance_to_far_plane(I_start[u, v], ray_dir, camera)

    # Step 3: Render Polygonal Geometry to Modify Ray Length
    I_len_mod = np.copy(I_len)
    depth_buffer = np.full((height, width), np.inf)

    # Fill holes from near clipping plane
    rasterize_near_clipping_plane(I_len_mod, depth_buffer, enable_depth=False)

    # Clip internal surfaces using nearest back faces
    rasterize_back_faces(mesh, I_len_mod, depth_buffer, I_start, camera)

    # Step 4: Raycasting
    comp_buffer = np.zeros((height, width, 3))
    for u in range(width):
        for v in range(height):
            p0 = I_start[u, v]
            L = I_len_mod[u, v]
            ray_dir = unproject_direction(u, v, camera)
            color = np.array([0.0, 0.0, 0.0])
            alpha = 0.0
            t = 0.0
            while t < L:
                sample = sample_volume(p0 + t * ray_dir, volume)
                color, alpha = composite(color, alpha, sample)
                t += step_size
            comp_buffer[u, v] = color

    # Step 5: Blending
    final_image = np.copy(comp_buffer)
    rasterize_mesh_to_image(final_image, mesh, camera)
    return final_image

# Helper definitions
def unproject_direction(u, v, camera):
    return normalize(camera.unproject(u, v))

def distance_to_far_plane(origin, direction, camera):
    return camera.far_plane_distance

def rasterize_near_clipping_plane(length_image, depth_buffer, enable_depth):
    for triangle in near_clipping_plane_triangles:
        for u, v in triangle.screen_projection():
            if enable_depth:
                depth_buffer[u, v] = min(depth_buffer[u, v], triangle.depth_at(u, v))
            length_image[u, v] = triangle.length_value

def rasterize_back_faces(mesh, length_image, depth_buffer, start_image, camera):
    for triangle in mesh:
        hit_dist = intersect_ray_triangle(start_image, unproject_directions, triangle)
        depth = project_depth(start_image + hit_dist * unproject_directions)
        for u in range(width):
            for v in range(height):
                if hit_dist[u, v] < length_image[u, v] and depth[u, v] < depth_buffer[u, v]:
                    length_image[u, v] = hit_dist[u, v]
                    depth_buffer[u, v] = depth[u, v]

def sample_volume(pos, volume):
    return volume.trilinear_interpolate(pos)

def composite(color, alpha, sample):
    c, a = sample
    new_alpha = alpha + (1.0 - alpha) * a
    new_color = color + (1.0 - alpha) * a * c
    return new_color, new_alpha

def rasterize_mesh_to_image(image, mesh, camera):
    for triangle in mesh:
        for u, v in triangle.screen_projection():
            image[u, v] = triangle.color_at(u, v)
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Enables realistic endoscopic visualization; allows hybrid rendering [S1, unofficial][S2, unofficial].
- **Limitations:** Requires explicit polygonal geometry [S1, unofficial][S2, unofficial].
- **When to use:** Virtual colonoscopy [S1, unofficial][S2, unofficial].
- **When not to use:** Not given in the sources.

## Background
The method was developed as an extension of image-based volume ray casting to support viewpoints inside the volume [S1, unofficial][S2, unofficial]. It was presented in the context of advanced illumination techniques for GPU-based volume ray casting [S1, unofficial][S2, unofficial]. The approach builds on earlier work by Scharsach et al. (2006) for handling near clipping plane issues [S1, unofficial][S2, unofficial]. It is particularly relevant for medical visualization, such as virtual colonoscopy, where the camera navigates inside the body [S1, unofficial][S2, unofficial].

## Sources
[S1] GPU-Based Volume Ray-Casting with Advanced Illumination, https://doi.org/10.2312/egt.20091069, fetched 2026-10-26 (unofficial)
[S2] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
