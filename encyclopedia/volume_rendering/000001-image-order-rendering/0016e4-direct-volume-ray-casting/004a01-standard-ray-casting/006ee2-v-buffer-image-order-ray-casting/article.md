# V-Buffer image order ray casting

Also called: V-Buffer

## Overview
V-Buffer image order ray casting is a volume rendering technique that generates interpretable representations of volumetric data for scientific and engineering analysis rather than photorealistic imagery [S1, unofficial]. It differs from standard image-order ray casting by explicitly traversing volume cells along each ray path, computing intersections and stepping through cell boundaries to accumulate optical properties in a front-to-back order [S1, unofficial].

## How it works
**Inputs and Outputs**:
- **Input**: A scalar volume dataset defined on a uniform grid; a camera position and viewing direction defining the image plane; a transfer function mapping scalar values to color and opacity [S1, unofficial].
- **Output**: A 2D pixel buffer storing accumulated color $\mathbf{C}_{acc}$ and accumulated opacity $\alpha_{acc}$ for each pixel [S1, unofficial].

**Data Structures**:
- **Volume Grid**: A 3D array of scalar values $V$ stored on a uniform Cartesian grid with spacing $s$ [S2].
- **Pixel Buffer**: An array of size $W \times H$ storing tuples $(\mathbf{C}_{acc}, \alpha_{acc})$ for each pixel $(x, y)$, initialized to $((0, 0, 0), 0)$ [G].
- **Ray Definition**: For each pixel, a ray $r(t) = \mathbf{o} + t\mathbf{d}$ is defined, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized viewing direction [G]. The ray is intersected with the volume bounding box to find entry $t_{near}$ and exit $t_{far}$ [G].

**Algorithm Steps**:
1. **Initialization**: Initialize the pixel buffer for all pixels in the image plane to $(\mathbf{0}, 0)$ [G].
2. **Ray Casting Loop**: For each pixel $(x, y)$ in the image plane:
    a. Compute the ray $\mathbf{o}, \mathbf{d}$ and intersect it with the volume bounding box to obtain $t_{near}$ and $t_{far}$ [G].
    b. Set current traversal parameter $t = t_{near}$ [G].
    c. While $t < t_{far}$:
        i. Determine the current cell boundaries along the ray.
        ii. Compute the intersection of the ray with the current cell to find $t_{start}$ and $t_{end}$ [S1, unofficial].
        iii. Step the ray from $t_{start}$ to $t_{end}$ using a fixed interval $\Delta t$. At each stepping point, retrieve the scalar value $V$ via trilinear interpolation [G].
        iv. Map $V$ to color $\mathbf{c}$ and opacity $\alpha$ using the transfer function [S1, unofficial]. Apply shading if required [G].
        v. Composite using front-to-back accumulation: $\mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c} \cdot \alpha$ and $\alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha$ [G].
        vi. If $\alpha_{acc} \ge 1.0$, terminate processing for this pixel [S1, unofficial].
    d. Store the final $\mathbf{C}_{acc}$ and $\alpha_{acc}$ for the pixel [S1, unofficial].
3. **Iteration**: Repeat for all pixels until the image is complete [S1, unofficial].

**Parameters**:
- **Transfer Function**: Defines the mapping from scalar value to color and opacity. Specific functions are not detailed in the sources but are essential for interpretability [S1, unofficial].
- **Stepping Interval**: The distance $\Delta t$ between sample points within a cell. Not explicitly defined in the sources, but must be small enough to accurately traverse the cell and approximate the volume rendering integral [S1, unofficial].

**Edge Cases and Pitfalls**:
- **Opacity Saturation**: If accumulated opacity reaches unity early, remaining cells for that pixel can be skipped, optimizing performance [S1, unofficial].
- **Cell Intersection**: Accurately determining which pixels are affected by a cell and computing cell entry/exit parameters requires robust geometric intersection tests between the ray and the cell's bounding box [S1, unofficial].
- **Degenerate Rays**: Rays parallel to grid planes or with zero direction components require careful handling of division by zero during slab intersection calculations [G].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def v_buffer_image_order_ray_casting(volume, vol_origin, vol_size, spacing, cam_origin, cam_dir, w, h, transfer_fn, step_size):
    # Initialize pixel buffer
    pixel_buf = [((0.0, 0.0, 0.0), 0.0) for _ in range(w * h)]
    vol_min = vol_origin
    vol_max = (vol_origin[0] + vol_size[0], vol_origin[1] + vol_size[1], vol_origin[2] + vol_size[2])

    for y in range(h):
        for x in range(w):
            # Ray for pixel
            ray_o = cam_origin + x * cam_dir + y * cam_dir
            ray_d = cam_dir

            # Ray-box intersection for volume
            t_near = max(((vol_min[i] - ray_o[i]) / ray_d[i] if ray_d[i] != 0 else -1e9) for i in range(3))
            t_far = min(((vol_max[i] - ray_o[i]) / ray_d[i] if ray_d[i] != 0 else 1e9) for i in range(3))
            if t_near >= t_far:
                continue

            t = t_near
            while t < t_far:
                # Current cell bounds
                c_min = (vol_origin[0] + int((ray_o[0] + t * ray_d[0] - vol_origin[0]) / spacing) * spacing,
                         vol_origin[1] + int((ray_o[1] + t * ray_d[1] - vol_origin[1]) / spacing) * spacing,
                         vol_origin[2] + int((ray_o[2] + t * ray_d[2] - vol_origin[2]) / spacing) * spacing)
                c_max = (c_min[0] + spacing, c_min[1] + spacing, c_min[2] + spacing)

                # Cell intersection
                t_c_near = max(((c_min[i] - ray_o[i]) / ray_d[i] if ray_d[i] != 0 else -1e9) for i in range(3))
                t_c_far = min(((c_max[i] - ray_o[i]) / ray_d[i] if ray_d[i] != 0 else 1e9) for i in range(3))
                t_start = max(t, t_c_near)
                t_end = min(t_far, t_c_far)

                if t_start >= t_end:
                    t = t_end
                    continue

                # Step through cell
                c_acc, a_acc = pixel_buf[y * w + x]
                st = t_start
                while st < t_end:
                    pos = ray_o + st * ray_d
                    val = trilinear_interpolate(volume, vol_origin, spacing, pos)
                    c, alpha = transfer_fn(val)

                    weight = (1.0 - a_acc) * alpha
                    c_acc = (c_acc[0] + weight * c[0], c_acc[1] + weight * c[1], c_acc[2] + weight * c[2])
                    a_acc += weight

                    st += step_size
                    if a_acc >= 1.0:
                        break

                pixel_buf[y * w + x] = (c_acc, a_acc)
                t = t_end

    return pixel_buf

def trilinear_interpolate(volume, origin, spacing, pos):
    # Standard trilinear interpolation [G]
    idx = [(pos[i] - origin[i]) / spacing for i in range(3)]
    ix, iy, iz = [int(i) for i in idx]
    fx, fy, fz = [i - int(i) for i in idx]
    # Clamp indices to volume bounds
    ix = max(0, min(ix, volume.shape[0] - 2))
    iy = max(0, min(iy, volume.shape[1] - 2))
    iz = max(0, min(iz, volume.shape[2] - 2))
    v000 = volume[ix, iy, iz]
    v100 = volume[ix + 1, iy, iz]
    v010 = volume[ix, iy + 1, iz]
    v110 = volume[ix + 1, iy + 1, iz]
    v001 = volume[ix, iy, iz + 1]
    v101 = volume[ix + 1, iy, iz + 1]
    v011 = volume[ix, iy + 1, iz + 1]
    v111 = volume[ix + 1, iy + 1, iz + 1]
    c00 = v000 * (1 - fx) + v100 * fx
    c01 = v010 * (1 - fx) + v110 * fx
    c10 = v001 * (1 - fx) + v101 * fx
    c11 = v011 * (1 - fx) + v111 * fx
    d0 = c00 * (1 - fy) + c01 * fy
    d1 = c10 * (1 - fy) + c11 * fy
    return d0 * (1 - fz) + d1 * fz
```

## Subtopics

### V-Buffer cell-by-cell processing
A variant where cells in the volume are processed in a strict front-to-back, plane-by-plane order relative to the viewpoint. Within each plane, processing begins with the cell closest to the viewpoint and continues in order of increasing distance. For each cell, the method determines which pixels in the image plane are affected by the cell's projection [S1, unofficial].

### Standard Ray Casting
The parent method, which typically samples along rays equidistantly without explicit cell-based intersection logic [12643-standard-ray-casting.md].

## Operating characteristics
- **Time Complexity**: Depends on the number of pixels, the number of cells intersected per ray, and the number of steps per cell. In the worst case, it processes all cells for all pixels, but early termination on opacity saturation can reduce this [S1, unofficial].
- **Memory Complexity**: Requires storage for the volume data and the pixel buffer. The method does not require additional complex data structures beyond the volume grid and frame buffer [S1, unofficial].
- **Strengths**: Provides interpretable results for scientific analysis; handles occlusion correctly via front-to-back processing; allows for cell-based optimizations and explicit boundary handling [S1, unofficial].
- **Limitations**: May be slower than equidistant ray casting if many cells are processed per pixel; requires efficient cell-pixel intersection tests and ray traversal logic [S1, unofficial].
- **When to Use**: When interpretability for scientists/engineers is prioritized over photorealism, and when explicit cell-based processing or boundary-aware traversal is beneficial [S1, unofficial].

## Background
The V-Buffer image order ray casting method was introduced as an alternative to techniques aimed at producing realistic images, focusing instead on data interpretability for scientific and engineering audiences [S1, unofficial]. It builds on the principles of ray casting, where rays are traversed from the eye point through each pixel into the volume to evaluate the volume rendering integral [S2]. The method explicitly processes cells in a front-to-back order along the ray path, distinguishing it from standard ray casting which samples along rays without explicit cell ordering [S1, unofficial].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28
