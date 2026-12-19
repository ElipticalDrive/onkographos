# Silhouette Image Acquisition and Filtering

## Overview
Silhouette Image Acquisition and Filtering is a preprocessing pipeline that converts raw camera input into smooth, calibrated binary silhouette images used to define visual hulls in volume rendering [S1]. It solves the problem of generating accurate boundary representations from raw sensor data by combining geometric correction, color demosaicing, and spatial smoothing in a single GPU-accelerated pass [S1].

## How it works
**Inputs:** Raw 8-bit Bayer pattern image data; camera intrinsic parameters (focal length, principal point, radial distortion coefficients) [S1].
**Outputs:** Calibrated silhouette images $\mathcal{I}_i$ where foreground pixels are $0$ and background pixels are $1$; optionally, filtered versions with adjustable smoothness [S1].

**Data Structures:**
*   **Input Texture:** 2D texture array storing raw Bayer data [S1].
*   **Output Texture:** 2D texture array storing silhouette values (normalized float) [S1].
*   **Kernel:** 1D separable Gaussian kernel with unit integral [S1].

**Steps:**
1.  **Upload Data:** Transfer raw Bayer pattern data to GPU memory as a 2D texture array [S1].
2.  **Compute Kernel Launch:** Launch a single compute kernel using a thread block per image row (or column) strategy to fit an entire image row/column in shared memory for performance [S1].
3.  **Radial Distortion Correction:** For each pixel, apply inverse radial lens distortion to map pixel coordinates to undistorted coordinates [G].
4.  **Demosaicing:** Convert the Bayer pattern data to full luminance values [G].
5.  **Chroma Keying:** Segment foreground and background. Assign value $0$ to foreground pixels and value $1$ to background pixels [S1].
6.  **Filtering:** Convolve the resulting binary silhouette image with a separable Gaussian kernel [S1].
    *   The kernel has a unit integral to preserve the average value [S1].
    *   The width of the kernel is a parameter; increasing it increases blur and results in a smoother visual hull surface $S(\mathbf{p})$ [S1].
    *   Separability allows the 2D convolution to be performed as two 1D passes (row then column), fitting entire rows/columns in shared memory for performance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_silhouette_kernel(bayer_data, intrinsics, kernel_width):
    height, width = bayer_data.shape
    silhouette = [[0.0] * width for _ in range(height)]
    
    # 1. Generate 1D Gaussian kernel with unit integral [G]
    sigma = max(kernel_width / 2.0, 1.0)
    center = kernel_width
    kernel = [math.exp(-0.5 * ((i - center) / sigma) ** 2) for i in range(2 * kernel_width + 1)]
    k_sum = sum(kernel)
    kernel = [k / k_sum for k in kernel]

    for y in range(height):
        for x in range(width):
            # 2. Inverse radial distortion [G]
            nx = (x - intrinsics.cx) / intrinsics.fx
            ny = (y - intrinsics.cy) / intrinsics.fy
            r_d = math.sqrt(nx * nx + ny * ny)
            r_u = r_d * (1.0 + intrinsics.k1 * r_d * r_d + intrinsics.k2 * r_d ** 4)
            scale = r_u / r_d if r_d > 1e-6 else 1.0
            u_src = nx * scale * intrinsics.fx + intrinsics.cx
            v_src = ny * scale * intrinsics.fy + intrinsics.cy

            # 3. Bilinear demosaic from Bayer pattern [G]
            u_int, v_int = int(u_src), int(v_src)
            u_frac, v_frac = u_src - u_int, v_src - v_int
            lum = 0.0
            for dy in range(2):
                for dx in range(2):
                    uy = min(height - 1, max(0, v_int + dy))
                    ux = min(width - 1, max(0, u_int + dx))
                    w = (1.0 - v_frac) * (1.0 - u_frac) if dy == 0 and dx == 0 else 0.0
                    if dy == 1: w = v_frac * (1.0 - u_frac)
                    if dx == 1: w = (1.0 - v_frac) * u_frac
                    if dy == 1 and dx == 1: w = v_frac * u_frac
                    lum += w * bayer_data[uy][ux]

            # 4. Chroma keying [S1]
            silhouette[y][x] = 0.0 if lum < 0.5 else 1.0

    # 5. Separable Gaussian filtering [S1]
    row_filtered = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            acc = 0.0
            for j in range(-kernel_width, kernel_width + 1):
                idx = x + j
                if 0 <= idx < width:
                    acc += silhouette[y][idx] * kernel[j + kernel_width]
            row_filtered[y][x] = acc

    final = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            acc = 0.0
            for j in range(-kernel_width, kernel_width + 1):
                idx = y + j
                if 0 <= idx < height:
                    acc += row_filtered[idx][x] * kernel[j + kernel_width]
            final[y][x] = acc
    return final
```

**Parameters:**
*   **Kernel Width:** Controls the amount of blur. Larger values produce smoother surfaces $S(\mathbf{p})$ [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Raw Bayer data is 8-bit; demosaicing and distortion correction may introduce interpolation errors [S1].
*   **Boundaries:** Shared memory tiling requires careful boundary checks when processing rows/columns near image edges [G].

## Subtopics

### [Visual Hull Oracle Kernel](5503-visual-hull-oracle-kernel.md)
The Visual Hull Oracle Kernel performs binary culling of voxels to determine if they intersect the visual hull surface $S(\mathbf{p}) = 0.5$. It identifies which voxels in a sparse voxel grid contribute to the final volume by leveraging hierarchical mip pyramids over silhouette images to compute conservative bounds on voxel coverage. It is distinguished from sibling methods by its specific use of component-wise multiplication of conservative bounds across multiple camera views to make a definitive KEEP or CULL decision, building on the silhouette acquisition and filtering techniques described in [Silhouette Image Acquisition and Filtering](3754-silhouette-image-acquisition-and-filtering.md).

### [Pixel separation for bright foreground](9092-pixel-separation-for-bright-foreground.md)
Pixel separation for bright foreground is a technique used in silhouette image acquisition and filtering to correct the incorrect blurring of bright pixels located at low depths (foreground) against dark backgrounds. It solves the problem where standard luminance-weighted blurring causes bright foreground objects to lose intensity or blend incorrectly by splitting the input scattering image into two separate components: one for separated bright pixels ($L_{\text{ssc}}$) and one for the rest ($L_{\text{sc}}$).

### Slab Silhouette Maps with Early Depth Test
A technique exploiting slab silhouette maps and an early depth test to skip empty spaces along the direction normal to the texture slice [S2]. It exploits slab silhouette maps and an early depth test to skip empty spaces along the direction normal to the texture slice [S2].

### Hardware Silhouette Detection with Texture Slices
Uses a fragment program that accesses three texture units corresponding to adjacent texture slices to detect silhouettes via alpha tests in subsequent slices [S3]. Optionally, it broadens the resulting one-pixel wide silhouette image using a Fast Fourier Transform in image space to achieve an arbitrary width [S3]. The initial silhouette detection produces a one-pixel wide image, which may require post-processing for visibility [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Proportional to the size of the input Bayer data and the output silhouette images, stored in 2D texture arrays [S1]. Shared memory holds one row or column per thread block [S1].
*   **Performance:** High performance on GPUs due to parallel processing in a single compute kernel and efficient shared memory usage for filtering [S1]. Reduces camera bus and CPU/GPU data bandwidth by uploading raw 8-bit Bayer data instead of processed images [S1].
*   **Strengths:** Real-time capability; handles raw sensor data directly; produces smooth, calibrated silhouettes suitable for visual hull reconstruction [S1].
*   **Limitations:** Requires chroma key setup; Gaussian filtering inherently blurs high-frequency details if kernel width is too large [S1].
*   **When to Use:** When real-time visual hull reconstruction is needed from raw camera feeds and smooth surface boundaries are desired [S1].
*   **When Not to Use:** Not given in the sources.

## Background
The method was introduced in [S1] as part of a pipeline for real-time sparse voxelization using visual hulls [S1]. It builds on the concept of using silhouette images to define visual hulls, where the surface $S(\mathbf{p}) = 0.5$ represents the boundary [S1]. The use of chroma keying and raw Bayer data processing was proposed to reduce bandwidth and enable real-time performance on GPUs [S1]. The technique is part of a broader family of image-order rendering methods that use hierarchical structures like mip pyramids to accelerate voxel culling [S1].

## Sources
[S1] Real-time high-resolution sparse voxelization with application to image-based modeling, https://doi.org/10.1145/2492045.2492053, fetched 2026-11-01
[S2] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S3] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
