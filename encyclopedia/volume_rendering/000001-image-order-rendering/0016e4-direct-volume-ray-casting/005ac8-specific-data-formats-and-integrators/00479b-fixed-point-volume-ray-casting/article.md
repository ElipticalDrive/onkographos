# Fixed-Point Volume Ray Casting

Also called: Fixed-Point Arithmetic in Inner Loop, vtkFixedPointVolumeRayCastMapper

## Overview
Fixed-Point Volume Ray Casting is a direct volume rendering technique that replaces floating-point arithmetic with integer-based fixed-point arithmetic within the innermost rendering loop to improve computational efficiency [S1][S5, unofficial]. It is implemented in the Visualization Toolkit (VTK) via the `vtkFixedPointVolumeRayCastMapper` class [S1][S4, unofficial]. The method optimizes for integer throughput by precomputing scaling factors and using bit shifts for coordinate conversion, which avoids time-consuming floating-point operations and intercepts decimal parts [S1]. This approach is particularly useful on hardware where floating-point performance is limited, such as older ARM CPUs or embedded systems [S5, unofficial]. It builds on the core mechanism of [Direct volume ray casting](19-direct-volume-ray-casting.md) by using the `vtkVolumeRayCastCompositeFunction` class to implement the front-to-back synthetic algorithm [S1].

## How it works
### Inputs and Outputs
*   **Input:** A structured 3D volume dataset stored in `vtkImageData` containing scalar voxel values, spatial dimensions, spacing, and origin [S4, unofficial]. Transfer functions (color and opacity) mapping scalar values to RGBA components [S2, unofficial].
*   **Output:** A 2D image (framebuffer) with accumulated color and opacity values for each pixel [G].

### Data Structures
The method relies on standard VTK data structures for data representation, but modifies the internal ray casting loop to use fixed-point integers [S3, unofficial].

1.  **Volume Data (`vtkImageData`):**
    *   **Dimensions:** `(z, y, x)` corresponding to depth, rows, and columns [S4, unofficial].
    *   **Spacing:** `(spacing_z, spacing_y, spacing_x)` derived from physical pixel spacing and slice thickness [S4, unofficial].
    *   **Origin:** `(0, 0, 0)` or patient coordinate system origin [S4, unofficial].
    *   **Scalars:** 1-component array of the original pixel data type (e.g., `int16`, `float32`) [S4, unofficial].
2.  **MinMaxVolume:** A precomputed structure storing the minimum and maximum scalar values along each ray or in sub-volumes to enable early termination and empty space skipping [S1].
3.  **Fixed-Point State:**
    *   Coordinates and vectors are stored as integers scaled by a factor $S = 1024$ ($2^{10}$) [S5, unofficial].
    *   Intermediate depth calculations use a shift of 6 bits to prevent overflow during multiplication [S5, unofficial].

### Parameters
*   **Scale Factor:** $1024$ (10-bit fractional part) [S5, unofficial].
*   **Shift Amount:** 6 bits for depth multiplication to prevent overflow [S5, unofficial].
*   **Interpolation:** Linear interpolation is preferred over nearest neighbor to avoid aliasing artifacts, despite higher computational cost [S1][S4, unofficial].
*   **Sample Distance:** Often set to the pixel diagonal divided by 5, or a scalar opacity unit distance of 1.0 [S3, unofficial].
*   **Shading:** Can be enabled (`ShadeOn`) to calculate diffuse/specular lighting, enhancing depth perception [S2, S4, unofficial].
    *   Ambient coefficient: 0.2 [S2, unofficial].
    *   Diffuse coefficient: 0.9 [S2, unofficial].
    *   Specular coefficient: 0.2 [S2, unofficial].
    *   Specular Power: 10 [S2, unofficial].

### Algorithm Steps
1.  **Preprocessing (Outside Inner Loop):** Load volume data into `vtkImageData` [S4, unofficial]. Compute `MinMaxVolume` to identify empty regions and value ranges for optimization [S1]. Precompute floating-point ray vectors, view directions, and step sizes into fixed-point integers scaled by 1024 [S5, unofficial]. Example precomputation: `thisViewX1024 = round(thisView.x * 1024)` [S5, unofficial].
2.  **Ray Initialization (Per Ray):** Determine ray origin and direction based on camera parameters [G]. Calculate the number of samples based on the ray length and sample distance [G].
3.  **Inner Loop (Per Sample, Per Pixel):** Update the current world position using fixed-point arithmetic. The depth component is scaled to prevent overflow during multiplication with the view vector [S5, unofficial]. Formula: $P_{x,1024} = P_{start,x,1024} + ((depth \times V_{x,1024}) \gg 6)$ [S5, unofficial]. Map the fixed-point world coordinates to voxel indices [G]. Perform trilinear interpolation of the scalar value at the sampled position. Linear interpolation is used to smooth edges [S1][S4, unofficial]. Map the interpolated scalar value to color $(C)$ and opacity $(\alpha)$ using piecewise functions [S1][S4, unofficial]. Perform front-to-back alpha blending: $C_{out} = C_{in} + C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{in})$, $\alpha_{out} = \alpha_{in} + \alpha_{sample} \cdot (1 - \alpha_{in})$ [S1]. If $\alpha_{out}$ approaches 1 (e.g., $> 0.99$), terminate the ray casting for this pixel as subsequent voxels will not contribute significantly [S1]. If the current voxel is empty (value below threshold or in a known empty region from `MinMaxVolume`), skip ahead to the next non-empty voxel or boundary [S1].
4.  **Postprocessing:** Convert the final accumulated color and opacity to the framebuffer format [G]. Shift fixed-point results back to floating-point or integer pixel coordinates only when necessary for output [S5, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fixed_point_volume_ray_cast(volume_data, volume_dims, volume_spacing, volume_origin, 
                                camera_ray_dirs, camera_ray_origins, width, height, 
                                scale_factor=1024, shift_bits=6):
    """
    Simulates the fixed-point inner loop of VTK's vtkFixedPointVolumeRayCastMapper.
    volume_data: 3D list/array of scalar values [z][y][x]
    volume_dims: (dim_z, dim_y, dim_x)
    camera_ray_dirs: list of (dx, dy, dz) tuples for each pixel
    camera_ray_origins: list of (ox, oy, oz) tuples for each pixel
    """
    # Precompute fixed-point ray steps (outside inner loop) [S5, unofficial]
    ray_steps_fp = []
    for dir in camera_ray_dirs:
        dx_fp = int(round(dir[0] * scale_factor))
        dy_fp = int(round(dir[1] * scale_factor))
        dz_fp = int(round(dir[2] * scale_factor))
        ray_steps_fp.append((dx_fp, dy_fp, dz_fp))

    framebuffer = [[0.0, 0.0, 0.0, 0.0] for _ in range(height * width)]

    for y in range(height):
        for x in range(width):
            idx = y * width + x
            dx_fp, dy_fp, dz_fp = ray_steps_fp[idx]
            ray_orig = camera_ray_origins[idx]

            # Fixed-point current position (scaled by scale_factor) [S5, unofficial]
            curr_x_fp = int(round(ray_orig[0] * scale_factor))
            curr_y_fp = int(round(ray_orig[1] * scale_factor))
            curr_z_fp = int(round(ray_orig[2] * scale_factor))

            alpha_accum = 0.0
            color_accum = [0.0, 0.0, 0.0]
            depth_step = 0  # Integer counter to prevent float/int shift errors

            # Early termination threshold [S1]
            while alpha_accum < 0.99:
                # Update fixed-point coordinates using shift to prevent overflow [S5, unofficial]
                curr_x_fp = curr_x_fp + ((depth_step * dx_fp) >> shift_bits)
                curr_y_fp = curr_y_fp + ((depth_step * dy_fp) >> shift_bits)
                curr_z_fp = curr_z_fp + ((depth_step * dz_fp) >> shift_bits)

                # Convert to floating point for voxel lookup [G]
                curr_x = curr_x_fp / scale_factor
                curr_y = curr_y_fp / scale_factor
                curr_z = curr_z_fp / scale_factor

                # Check bounds [G]
                if not (0 <= curr_x < volume_dims[0] and 0 <= curr_y < volume_dims[1] and 0 <= curr_z < volume_dims[2]):
                    break

                # Check empty space (MinMaxVolume optimization) [S1]
                if volume_data[int(curr_z)][int(curr_y)][int(curr_x)] == 0:
                    depth_step += 1
                    continue

                # Trilinear interpolation [G]
                scalar = trilinear_interpolate(volume_data, volume_dims, volume_spacing, volume_origin, curr_x, curr_y, curr_z)

                # Transfer function mapping [G]
                color_sample, alpha_sample = transfer_function(scalar)

                # Front-to-back compositing [S1]
                weight = alpha_sample * (1.0 - alpha_accum)
                color_accum[0] += color_sample[0] * weight
                color_accum[1] += color_sample[1] * weight
                color_accum[2] += color_sample[2] * weight
                alpha_accum += alpha_sample * (1.0 - alpha_accum)

                depth_step += 1

            framebuffer[idx] = color_accum + [alpha_accum, 0.0]
    return framebuffer

def trilinear_interpolate(data, dims, spacing, origin, fx, fy, fz):
    """Standard trilinear interpolation [G]"""
    # Map world coords to voxel grid coords
    gx = (fx - origin[0]) / spacing[0]
    gy = (fy - origin[1]) / spacing[1]
    gz = (fz - origin[2]) / spacing[2]
    x0, y0, z0 = int(gx), int(gy), int(gz)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    # Clamp to bounds
    x0, x1 = max(0, min(x0, dims[0]-1)), max(0, min(x1, dims[0]-1))
    y0, y1 = max(0, min(y0, dims[1]-1)), max(0, min(y1, dims[1]-1))
    z0, z1 = max(0, min(z0, dims[2]-1)), max(0, min(z1, dims[2]-1))
    # Interpolation weights
    wx, wy, wz = gx - x0, gy - y0, gz - z0
    v000 = data[z0][y0][x0]; v100 = data[z0][y0][x1]
    v010 = data[z0][y1][x0]; v110 = data[z0][y1][x1]
    v001 = data[z1][y0][x0]; v101 = data[z1][y0][x1]
    v011 = data[z1][y1][x0]; v111 = data[z1][y1][x1]
    c00 = v000 * (1-wx) + v100 * wx; c10 = v010 * (1-wx) + v110 * wx
    c01 = v001 * (1-wx) + v101 * wx; c11 = v011 * (1-wx) + v111 * wx
    c0 = c00 * (1-wy) + c10 * wy; c1 = c01 * (1-wy) + c11 * wy
    return c0 * (1-wz) + c1 * wz

def transfer_function(val):
    """Piecewise mapping from scalar to color and opacity [G]"""
    # Simplified linear mapping for demonstration; real implementation uses vtkPiecewiseFunction
    alpha = max(0.0, min(1.0, val / 255.0))
    color = [val / 255.0, val / 255.0, val / 255.0]
    return color, alpha
```

### Edge Cases and Pitfalls
*   **Overflow:** Multiplication of fixed-point numbers can overflow standard integer types. The method uses a shift (e.g., 6 bits) on intermediate products to prevent this [S5, unofficial].
*   **Precision Loss:** Fixed-point arithmetic has limited precision compared to floating-point. The choice of scale factor (1024) balances precision and range [S5, unofficial].
*   **Non-Contiguous Slices:** When loading DICOM data, Z-spacing must be calculated carefully. If slices are not contiguous or ordered, `abs(dicomSlice[0].SliceLocation - dicomSlice[1].SliceLocation)` may yield incorrect depth, leading to distorted geometry [S4, unofficial].
*   **Aliasing:** Nearest neighbor interpolation causes visible edges. Linear interpolation is required for smooth results but increases computational load [S1].
*   **Large Data Sets:** Standard file I/O can be a bottleneck for large seismic or medical volumes. Memory-mapped files are recommended to map file segments to process address space efficiently [S1].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M \cdot S)$, where $N$ is the number of pixels, $M$ is the number of rays (typically equal to $N$), and $S$ is the average number of samples per ray [G]. Early termination and empty space skipping reduce the effective $S$ [S1].
*   **Memory Complexity:** $O(V)$ for the volume data, plus $O(V)$ for `MinMaxVolume` precomputation [S1].
*   **Performance:** Significantly faster on hardware with poor floating-point performance (e.g., older ARM CPUs, embedded systems) because integer arithmetic is cheaper [S5, unofficial]. On modern GPUs with strong FPUs, the advantage may be negligible due to conversion overhead and the prevalence of hardware-accelerated floating-point raymarching [G].
*   **Strengths:** High performance on integer-centric hardware; efficient memory usage via early termination; good image quality with linear interpolation [S1][S5, unofficial].
*   **Limitations:** Precision limitations compared to floating-point; complex implementation due to fixed-point math; less flexible than GPU-based raymarching which leverages texture units [S1][S5, unofficial].
*   **When to Use:** Embedded systems, legacy hardware, or specific VTK pipelines where integer throughput is critical [S5, unofficial]. Not recommended for modern GPU-based real-time rendering where floating-point raymarching is standard [G].

## Background
Fixed-Point Volume Ray Casting was developed as part of the Visualization Toolkit (VTK) to provide an efficient volume rendering method that does not rely heavily on floating-point hardware [S1][S4, unofficial]. The approach was notably highlighted in contexts where floating-point operations were expensive, such as on ARM-based processors or in specific embedded visualization systems for seismic data [S1][S5, unofficial]. It is often compared to OpenGL-based rendering, with VTK claimed to offer more advanced graphics processing in some aspects [S1]. The method has been applied in 3D seismic data visualization systems using MFC and VTK on Windows platforms [S1].

## Sources
[S1] Research on 3D Visualization Method of Seismic Data, https://doi.org/10.14257/ijsip.2016.9.5.39, fetched 2026-10-26
[S2] comedate/VolumeRendering, https://github.com/comedate/VolumeRendering, fetched 2026-10-27 (unofficial)
[S3] chapering/PyVolRender, https://github.com/chapering/PyVolRender, fetched 2026-10-27 (unofficial)
[S4] DannyRuijters/vtkSimpleVolumeRendering, https://github.com/DannyRuijters/vtkSimpleVolumeRendering, fetched 2026-10-27 (unofficial)
[S5] Building yet another 3D engine -- a devlog, of sorts - Playdate Developer Forum, https://devforum.play.date/t/building-yet-another-3d-engine-a-devlog-of-sorts/19197, fetched 2026-10-29 (unofficial)
