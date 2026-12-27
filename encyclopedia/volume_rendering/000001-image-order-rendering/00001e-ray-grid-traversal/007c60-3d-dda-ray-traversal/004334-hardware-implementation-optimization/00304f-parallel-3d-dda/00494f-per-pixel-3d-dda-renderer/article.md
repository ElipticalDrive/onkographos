# Per-pixel 3D-DDA Renderer

Also called: Brickmap 3D-DDA, CPU-based 3D-DDA Renderer

## Overview
A CPU-based rendering method that performs a 3D Digital Differential Analyzer (DDA) per pixel over a brickmap, serving as a clean-room alternative to column-coherent raycasting [S1]. It is distinct from its parent [Parallel 3D-DDA](6247-parallel-3d-dda.md) by processing pixels individually rather than in column batches, which allows for strict front-to-back traversal order [S1]. This ordering enables correct compositing of transparent voxels (alpha-blended, additive, and Beer–Lambert) without requiring depth sorting or Order-Independent Transparency (OIT) schemes [S1].

## How it works
**Inputs:**
- A brickmap data structure containing voxel densities and material indices [S1].
- Camera parameters defining the ray origin and direction for each pixel [S1].
- A 256-entry material palette defining per-instance, per-voxel properties including opacity and translucency models (opaque, glass, volumetric) [S1].

**Outputs:**
- A framebuffer with composited pixel colors [S1].

**Data Structures:**
- **Brickmap:** The spatial data structure storing voxel densities and material indices. Specific layout details are not given in the sources.
- **Material Palette:** A 256-entry lookup table driving per-voxel rendering properties [S1].

**Steps:**
1. **Frame Partitioning:** Split the frame into row strips to enable parallel processing using a thread pool (e.g., `rayon`) [S1].
2. **Ray Generation:** For each pixel in the assigned row strips, compute the ray origin and direction [S1].
3. **3D-DDA Traversal:** Traverse the brickmap along the ray using a 3D Digital Differential Analyzer [S1].
   - The traversal must visit voxels strictly front-to-back [S1].
   - Implement empty space skipping to optimize performance [S1].
4. **Voxel Sampling:** For each visited voxel, retrieve its density and material properties from the brickmap and palette [S1].
5. **Compositing:** Composite the voxel contribution into the pixel's color buffer.
   - For volumetric voxels, opacity is weighted by the ray's path length through the voxel, ensuring denser appearance at the core [S1].
   - Supported models include alpha-blended, additive, and Beer–Lambert [S1].
6. **Termination:** Stop traversal when the ray exits the brickmap or a termination condition (e.g., accumulated opacity threshold) is met [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_frame(brickmap, camera, material_palette, frame_width, frame_height, cell_size):
    # [G] Standard thread pool split; sequential here for clarity
    strip_count = 4
    strip_height = frame_height // strip_count

    for strip_id in range(strip_count):
        y_start = strip_id * strip_height
        y_end = y_start + strip_height
        framebuffer = [[(0.0, 0.0, 0.0, 0.0)] * frame_width for _ in range(strip_height)]

        for y in range(y_start, y_end):
            for x in range(frame_width):
                ray_o, ray_d = camera.get_ray(x, y)
                pixel_color = [0.0, 0.0, 0.0, 0.0]
                alpha_acc = 0.0

                # 3D-DDA Initialization
                ix = int(math.floor((ray_o[0] - brickmap.min_x) / cell_size))
                iy = int(math.floor((ray_o[1] - brickmap.min_y) / cell_size))
                iz = int(math.floor((ray_o[2] - brickmap.min_z) / cell_size))

                step_x = 1 if ray_d[0] > 0 else -1
                step_y = 1 if ray_d[1] > 0 else -1
                step_z = 1 if ray_d[2] > 0 else -1

                abs_dx = abs(ray_d[0])
                abs_dy = abs(ray_d[1])
                abs_dz = abs(ray_d[2])

                t_delta_x = cell_size / abs_dx if abs_dx > 1e-6 else float('inf')
                t_delta_y = cell_size / abs_dy if abs_dy > 1e-6 else float('inf')
                t_delta_z = cell_size / abs_dz if abs_dz > 1e-6 else float('inf')

                # Distance to next boundary
                t_max_x = ((ix + (1 if step_x > 0 else 0)) * cell_size + brickmap.min_x - ray_o[0]) / ray_d[0] if abs_dx > 1e-6 else float('inf')
                t_max_y = ((iy + (1 if step_y > 0 else 0)) * cell_size + brickmap.min_y - ray_o[1]) / ray_d[1] if abs_dy > 1e-6 else float('inf')
                t_max_z = ((iz + (1 if step_z > 0 else 0)) * cell_size + brickmap.min_z - ray_o[2]) / ray_d[2] if abs_dz > 1e-6 else float('inf')

                max_t = camera.max_distance
                if t_max_x > max_t: t_max_x = max_t
                if t_max_y > max_t: t_max_y = max_t
                if t_max_z > max_t: t_max_z = max_t

                while True:
                    if not brickmap.in_bounds(ix, iy, iz):
                        break

                    # Empty space skipping
                    if brickmap.is_empty(ix, iy, iz):
                        min_t = min(t_max_x, t_max_y, t_max_z)
                        if t_max_x == min_t: ix += step_x; t_max_x += t_delta_x
                        elif t_max_y == min_t: iy += step_y; t_max_y += t_delta_y
                        else: iz += step_z; t_max_z += t_delta_z
                        continue

                    voxel = brickmap.get_voxel(ix, iy, iz)
                    mat = material_palette[voxel.material_index]

                    min_t = min(t_max_x, t_max_y, t_max_z)
                    path_length = min_t

                    if mat.model == "volumetric":
                        alpha = 1.0 - math.exp(-mat.density * path_length)
                    elif mat.model == "alpha_blended":
                        alpha = mat.opacity
                    else:
                        alpha = 1.0

                    r, g, b, a = pixel_color
                    vr, vg, vb, va = voxel.color
                    new_a = alpha_acc + (1.0 - alpha_acc) * alpha
                    if new_a > 0.99:
                        pixel_color = [r, g, b, 1.0]
                        break
                    pixel_color = [
                        r + vr * alpha * (1.0 - alpha_acc),
                        g + vg * alpha * (1.0 - alpha_acc),
                        b + vb * alpha * (1.0 - alpha_acc),
                        new_a
                    ]
                    alpha_acc = new_a

                    if t_max_x == min_t: ix += step_x; t_max_x += t_delta_x
                    elif t_max_y == min_t: iy += step_y; t_max_y += t_delta_y
                    else: iz += step_z; t_max_z += t_delta_z

                    if min_t > max_t: break

                framebuffer[y - y_start][x] = pixel_color
        # [G] In production, strips are processed in parallel via rayon
    return framebuffer
```

**Edge Cases and Pitfalls:**
- **Empty Space Leaks:** Incorrect implementation of empty space skipping can lead to visual artifacts (leaks). A regression test is required to ensure leak-free handling [S1].
- **Traversal Order:** Deviating from strict front-to-back traversal breaks the correctness of transparent compositing without OIT [S1].
- **Precision & Boundaries:** Zero-direction components must be handled to avoid division-by-zero in `t_delta` and `t_max` calculations [G]. Floating-point precision near cell boundaries may cause double-sampling or gaps; using a small epsilon or robust boundary checks is required [G].

## Subtopics

### [Transparent Voxel Compositing](12487-transparent-voxel-compositing.md)
A rendering strategy for alpha-blended, additive, and Beer–Lambert volumetric voxels that relies on strict front-to-back traversal order to eliminate the need for depth sorting or Order-Independent Transparency (OIT) schemes. It is distinct from general OIT methods because it leverages the spatial coherence of voxel grids and the deterministic traversal of the parent [Per-pixel 3D-DDA Renderer](12466-per-pixel-3d-dda-renderer.md) to composite samples in a single pass.

## Operating characteristics
- **Parallelism:** The renderer splits the frame into row strips for parallel processing using `rayon`, enabling multicore CPU rendering out of the box [S1].
- **Performance:** Empty space skipping is implemented to optimize performance [S1].
- **Correctness:** CPU-render correctness is pinned by in-crate test suites, cross-checked against a dense per-voxel reference walk, including a leak-free empty-space-skip regression [S1].
- **Limitations:** The method is CPU-based, which may be slower than GPU implementations for high resolutions or complex scenes, though it offers deterministic results compared to the non-deterministic GPU backend [S1].

## Background
The Per-pixel 3D-DDA Renderer is part of the `roxlap` project, an independent Rust implementation inspired by Ken Silverman's original Voxlap engine [S1]. It was developed as a clean-room alternative to Voxlap's column-coherent raycaster, avoiding the global-state dependencies of the original engine [S1]. The implementation is feature-complete and published on crates.io as `roxlap-core`, `roxlap-formats`, `roxlap-cavegen`, `roxlap-scene`, and `roxlap-gpu` [S1]. The project is licensed under Apache License, Version 2.0 or MIT [S1].

## Sources
[S1] roxlap-cli 0.32.0, https://docs.rs/crate/roxlap-cli/latest, fetched 2026-10-29
