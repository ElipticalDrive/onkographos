# Reduced Resolution Ray Casting

Also called: Incremental Multi-resolution Ray Casting, Interaction-aware Resolution Scaling, incremental ray casting, multi-resolution ray casting

## Overview
Reduced Resolution Ray Casting is an interactive rendering technique that trades image accuracy for speed to enable low-latency, continuous feedback during 3D navigation [S1, unofficial][S2, book]. It achieves this by reducing the number of rays cast or the image resolution during interaction, then upscaling the result to full size [S2, book].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data, camera parameters (viewpoint, orientation, zoom), and interaction state (active or inactive) [S1, unofficial][S2, book].
*   **Output:** A full-resolution image displayed to the user [S2, book].

**Data Structures:**
*   **Depth Buffer (Z-buffer):** Maintains the current projection depth for each pixel to map cursor positions $(x, y)$ to 3D coordinates $(x, y, z)$ [S1, unofficial].
*   **Image Buffer:** Stores the rendered color or intensity values at the reduced resolution during interaction, and the upscaled full resolution after interpolation [S2, book].

**Steps:**
1.  **Determine Resolution:** If the user is interacting (moving camera or zooming), reduce the number of rays cast by a factor of two along each image dimension [S2, book].
2.  **Ray Casting:** Perform incremental ray casting in a multi-resolution fashion [S1, unofficial]. The rendering mode can be surface shaded (gradient shaded) or perspective Maximum Intensity Projection (MIP) [S1, unofficial].
3.  **Interpolation (Upsampling):** Generate the full-size image from the reduced-resolution ray casting results [S2, book]. If nearest neighbor interpolation is used, the reduced image is simply expanded [S2, book]. If bilinear interpolation is used, the reduced resolution image is upsampled to full size [S2, book].
4.  **Progressive Refinement (Optional):** If the number of samples along each ray is not reduced, only every $n^{th}$ ray is computed during interaction [S2, book]. The remaining pixels are filled via interpolation [S2, book]. When interaction stops, these interpolated pixels are progressively replaced with actual ray-cast values [S2, book].
5.  **Termination:** When interaction ceases, the system restores full resolution and full sampling density to produce the final high-quality image [S2, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(volume, camera, is_interacting, screen_width, screen_height):
    # Determine ray step based on interaction state
    if is_interacting:
        ray_step_x = 2
        ray_step_y = 2
    else:
        ray_step_x = 1
        ray_step_y = 1

    reduced_width = screen_width // ray_step_x
    reduced_height = screen_height // ray_step_y

    reduced_image = [[0.0] * reduced_width for _ in range(reduced_height)]
    depth_buffer = [[0.0] * reduced_width for _ in range(reduced_height)]

    for y in range(reduced_height):
        for x in range(reduced_width):
            full_x = x * ray_step_x
            full_y = y * ray_step_y
            ray = camera.generate_ray(full_x, full_y)
            # Incremental multi-resolution ray casting: surface shaded or perspective MIP [S1, unofficial]
            color, depth = cast_ray(volume, ray)
            reduced_image[y][x] = color
            depth_buffer[y][x] = depth

    # Progressive refinement: fill remaining pixels during interaction [S2, book]
    if is_interacting:
        full_image = nearest_neighbor_interpolate(reduced_image, screen_width, screen_height)
    else:
        full_image = reduced_image

    return full_image, depth_buffer

def cast_ray(volume, ray):
    # Incremental traversal through volume data [S1, unofficial]
    # Sources do not specify the exact traversal or shading algorithm [G]
    return 0.0, 0.0

def nearest_neighbor_interpolate(image, out_w, out_h):
    # Standard nearest-neighbor upsampling [G]
    out = [[0.0] * out_w for _ in range(out_h)]
    scale_y = out_h / len(image)
    scale_x = out_w / len(image[0])
    for y in range(out_h):
        for x in range(out_w):
            src_y = int(y / scale_y)
            src_x = int(x / scale_x)
            out[y][x] = image[src_y][src_x]
    return out

def bilinear_interpolate(image, out_w, out_h):
    # Standard bilinear upsampling [G]
    out = [[0.0] * out_w for _ in range(out_h)]
    scale_y = out_h / len(image)
    scale_x = out_w / len(image[0])
    for y in range(out_h):
        for x in range(out_w):
            src_y = y / scale_y
            src_x = x / scale_x
            y0, y1 = int(src_y), min(int(src_y) + 1, len(image) - 1)
            x0, x1 = int(src_x), min(int(src_x) + 1, len(image[0]) - 1)
            dy, dx = src_y - y0, src_x - x0
            out[y][x] = (1 - dy) * (1 - dx) * image[y0][x0] + \
                        (1 - dy) * dx * image[y0][x1] + \
                        dy * (1 - dx) * image[y1][x0] + \
                        dy * dx * image[y1][x1]
    return out
```

**Parameters:**
*   **Reduction Factor:** A factor of two along each dimension is typical, yielding a four-times speed-up [S2, book].
*   **Interpolation Method:** Nearest neighbor or bilinear [S2, book].

**Pitfalls:**
*   Further speed-ups with larger reductions result in blurry, less detailed images [S2, book].
*   Precision issues may arise if the depth buffer is not maintained correctly for cursor mapping [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Reducing rays by a factor of two along each dimension results in a four-times speed-up [S2, book].
*   **Memory Complexity:** Requires storage for a reduced-resolution image buffer and a depth buffer [S1, unofficial][S2, book].
*   **Strengths:** Enables low-latency, continuous feedback essential for effective 3D navigation [S1, unofficial]. Scales seamlessly over multi-processor SMP architectures [S1, unofficial].
*   **Limitations:** Image quality degrades with larger reductions, making it unsuitable for final publication-quality rendering during interaction [S2, book].
*   **When to use:** During active camera manipulation (pan, zoom, rotate) to maintain frame rate [S2, book].
*   **When not to use:** When static, high-quality visualization is required, as the technique intentionally degrades image quality for speed [S2, book].

## Background
The technique is used in the Angiotool project for interactive visualization of MRI vector and tensor fields [S1, unofficial]. It addresses the computational expense of brute-force ray casting by allowing temporary trade-offs in rendering accuracy [S1, unofficial]. It is also discussed in the context of advanced computer graphics techniques [S2, book].

## Sources
[S1] Angiotool : a tool for interactive visualization of MRI vector and tensor fields, https://doi.org/10.82444/warw.33642268, fetched 2026-10-26 (unofficial)
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
