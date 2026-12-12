# Silhouette Image Acquisition and Filtering


## Overview
Silhouette Image Acquisition and Filtering is a preprocessing pipeline that converts raw camera input into smooth, calibrated binary silhouette images used to define visual hulls in volume rendering [S1]. It solves the problem of generating accurate, noise-free boundary representations from raw sensor data by combining geometric correction, color demosaicing, and spatial smoothing in a single GPU-accelerated pass [S1]. It differs from hardware silhouette detection methods by explicitly handling raw Bayer pattern data and applying separable Gaussian filtering to control surface smoothness, whereas hardware approaches typically operate on already textured slices and rely on alpha testing [S3].

## How it works
**Inputs:** Raw Bayer pattern image data (8 bits per pixel) from a camera; camera intrinsic parameters (for distortion correction) [S1].
**Outputs:** Calibrated silhouette images $\mathcal{I}_i$ where foreground pixels are 0 and background pixels are 1; optionally, filtered versions with adjustable smoothness [S1].

**Data Structures:**
*   **Input Texture:** 2D texture array storing raw Bayer data [S1].
*   **Output Texture:** 2D texture array storing silhouette values (float or normalized int) [S1].
*   **Kernel:** Separable Gaussian kernel with unit integral [S1].

**Steps:**
1.  **Upload Data:** Transfer raw Bayer pattern data to GPU memory as a 2D texture array [S1].
2.  **Compute Kernel Launch:** Launch a single compute kernel with one thread block per image row (or column) to maximize shared memory usage [S1].
3.  **Radial Distortion Correction:** For each pixel, apply inverse radial lens distortion to map pixel coordinates to undistorted coordinates [S1].
4.  **Demosaicing:** Convert the Bayer pattern data to full RGB or luminance values [S1].
5.  **Chroma Keying:** Segment foreground and background. Assign value 0 to foreground pixels and value 1 to background pixels [S1].
6.  **Filtering:** Convolve the resulting binary silhouette image with a separable Gaussian kernel [S1].
    *   The kernel has a unit integral to preserve the average value [S1].
    *   The width of the kernel is a parameter; increasing it increases blur and results in a smoother visual hull surface $S(\mathbf{p})$ [S1].
    *   Separability allows the 2D convolution to be performed as two 1D passes (row then column), fitting entire rows/columns in shared memory for performance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_silhouette_kernel(bayer_data, intrinsics, threshold, kernel_width):
    # bayer_data: 2D array of raw Bayer values
    # intrinsics: object with attributes fx, fy, cx, cy, k1, k2
    height, width = bayer_data.shape
    silhouette = [[0.0 for _ in range(width)] for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            # 1. Inverse radial distortion [G]
            nx = (x - intrinsics.cx) / intrinsics.fx
            ny = (y - intrinsics.cy) / intrinsics.fy
            r_d = (nx*nx + ny*ny)**0.5
            r_u = r_d * (1.0 + intrinsics.k1 * r_d*r_d + intrinsics.k2 * r_d**4)
            scale = r_u / r_d if r_d > 1e-6 else 1.0
            u_src = nx * scale * intrinsics.fx + intrinsics.cx
            v_src = ny * scale * intrinsics.fy + intrinsics.cy
            
            # 2. Sample Bayer pattern [G]
            raw = bayer_data[int(v_src) % height][int(u_src) % width]
            
            # 3. Demosaic to luminance [G]
            lum = raw * 0.299 + raw * 0.587 + raw * 0.114
            
            # 4. Chroma keying [S1]
            silhouette[y][x] = 0.0 if lum < threshold else 1.0
    
    # 5. Separable Gaussian filtering [S1]
    # Create 1D kernel with unit integral
    kernel = [(i/kernel_width)**2 for i in range(-kernel_width, kernel_width+1)]
    kernel = [2.71828**(-0.5 * k) for k in kernel]
    k_sum = sum(kernel)
    kernel = [k/k_sum for k in kernel]
    
    # Row pass
    row_filtered = [[0.0]*width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            acc = 0.0
            for j in range(-kernel_width, kernel_width+1):
                idx = x + j
                if 0 <= idx < width: acc += silhouette[y][idx] * kernel[j+kernel_width]
            row_filtered[y][x] = acc
    
    # Column pass
    final = [[0.0]*width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            acc = 0.0
            for j in range(-kernel_width, kernel_width+1):
                idx = y + j
                if 0 <= idx < height: acc += row_filtered[idx][x] * kernel[j+kernel_width]
            final[y][x] = acc
    return final
```

**Parameters:**
*   **Kernel Width:** Controls the amount of blur. Larger values produce smoother surfaces $S(\mathbf{p})$ [S1].
*   **Chroma Key Threshold:** Determines the boundary between foreground (0) and background (1) [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Raw Bayer data is 8-bit; demosaicing and distortion correction may introduce interpolation errors [S1].
*   **Boundaries:** Shared memory usage requires careful handling of image boundaries when tiling rows/columns [S1].
*   **Degenerate Input:** If the chroma key threshold is poorly chosen, the silhouette may be noisy or incomplete, affecting the smoothness of the resulting visual hull [S1].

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
*   **Memory Complexity:** Proportional to the size of the input Bayer data and the output silhouette images, stored in 2D texture arrays [S1]. Shared memory usage is limited to a single row or column per thread block [S1].
*   **Performance:** High performance on GPUs due to parallel processing in a single compute kernel and efficient shared memory usage for filtering [S1]. Reduces camera bus and CPU/GPU data bandwidth by uploading raw 8-bit Bayer data instead of processed images [S1].
*   **Strengths:** Real-time capability; handles raw sensor data directly; produces smooth, calibrated silhouettes suitable for visual hull reconstruction [S1].
*   **Limitations:** Requires chroma keying setup; sensitive to lighting conditions affecting chroma key accuracy; Gaussian filtering may blur fine details if kernel width is too large [S1].
*   **When to Use:** When real-time visual hull reconstruction is needed from raw camera feeds and smooth surface boundaries are desired [S1].
*   **When Not to Use:** When high-frequency detail preservation is critical and chroma keying is not feasible [S1].

## Background
The method was introduced by [S1] in "Real-time high-resolution sparse voxelization with application to image-based modeling" (2013) as part of a pipeline for real-time sparse voxelization using visual hulls [S1]. It builds on the concept of using silhouette images to define visual hulls, where the surface $S(\mathbf{p}) = 0.5$ represents the boundary [S1]. The use of chroma keying and raw Bayer data processing was proposed to reduce bandwidth and enable real-time performance on GPUs [S1]. The technique is part of a broader family of image-order rendering methods that use hierarchical structures like mip pyramids to accelerate voxel culling [S1].

## Sources
[S1] Real-time high-resolution sparse voxelization with application to image-based modeling, https://doi.org/10.1145/2492045.2492053, fetched 2026-11-01
[S2] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S3] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
