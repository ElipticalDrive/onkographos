# Texture-Mapped Parallel-Beam Backprojection

Also called: 2D image reconstruction using texture mapping, Parallel-Beam Texture Reconstruction, RM-based backprojection

## Overview
This method performs filtered backprojection of 2D tomographic data (sinograms) onto a 2D image grid by leveraging graphics hardware texture mapping and frame buffer accumulation, thereby avoiding CPU-based floating-point arithmetic [S1]. It distinguishes itself from CPU-based alternatives by generating the reconstructed image directly in frame-buffer memory, allowing intermediate results to be visible on the screen projection-by-projection without additional display operations [S1]. It builds on the shared principles of [Hardware-Accelerated Texture Mapping](21070-hardware-accelerated-texture-mapping.md) and targets tomographic sinogram resampling via parallel-beam geometry [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A filtered sinogram $p(s, \theta)$, where $s$ is the detector coordinate and $\theta$ is the projection angle [S1]. The sinogram consists of 512 samples per row and 804 rows (angles) representing 180 degrees of coverage [S1].
*   **Output:** A reconstructed 2D image grid (e.g., 512x512 pixels) stored in the frame buffer [S1].

**Data Structures**
*   **Texture:** All projection functions $p$ at a specific slice $z$ are treated as a single two-dimensional texture [S1].
*   **Frame Buffer:** Accumulates the backprojected values [S1]. The implementation uses 12-bit precision to match the Raster Manager frame memory configuration [S1].

**Parameters**
*   **Bit Depth:** 12 bits [S1].
*   **Image Resolution:** 512x512 pixels [S1].
*   **Projection Angles:** 804 angles covering 180 degrees [S1].

**Mathematical Formulation**
Each pixel in the reconstructed image $I(x, y)$ is calculated from the contribution of all projections [S1]. The backprojection is modeled as a resampling operation where the detector coordinate $s$ for angle $\theta_n$ is computed as $s_n = x \cos \theta_n + y \sin \theta_n$ [S1]. The accumulated value is $I(x, y) = \sum_{n=0}^{N-1} p(s_n, \theta_n)$, where $N$ is the total number of angles [S1].

**Algorithm Steps**
1.  **Filtering:** Filter the sinogram data by row on the main CPU [S1].
2.  **Initialization:** Initialize the frame buffer to zero [G].
3.  **Loop over Angles:** For each angle $\theta_n$:
    a.  **Rotate:** Rotate the entire filtered projection data by $\theta_n$ [S1].
    b.  **Setup Geometry:** Setup depth cueing for the parallel beam geometry [S1].
    c.  **Render:** Render a texture-mapped circle (representing the parallel projection) using the rotated texture $p(s_n, \theta_n)$ [S1].
    d.  **Accumulate:** Accumulate the rendered result into the frame buffer [S1].
4.  **Finalization:** Scale and remap the accumulated frame buffer to produce the final reconstructed image [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def texture_mapped_parallel_beam_backprojection(sinogram, num_angles, image_size):
    # Step 1: Filter sinogram by row on CPU [S1]
    # Note: Specific filter implementation not given in sources [G]
    filtered_sinogram = sinogram

    # Step 2: Initialize frame buffer to zero [G]
    frame_buffer = [[0.0] * image_size for _ in range(image_size)]

    # Step 3: Loop over all angles
    for n in range(num_angles):
        theta = math.radians(n * 180.0 / num_angles)

        # Step 3a: Rotate the entire filtered projection by theta_n [S1]
        # Note: Hardware texture coordinate rotation handles this [G]
        rotated_projection = sinogram[n]

        # Step 3b: Setup depth cueing for parallel beam geometry [S1]
        # Note: Depth queueing configuration handled by graphics API [G]

        # Step 3c & 3d: Render texture-mapped circle and accumulate into framebuffer [S1]
        # Hardware rasterizes the circle primitive, sampling the rotated texture
        # and adds values to the frame buffer via hardware blending [G]
        cx, cy = image_size / 2.0, image_size / 2.0
        radius = image_size / 2.0
        for y in range(image_size):
            for x in range(image_size):
                dist = math.sqrt((x - cx)**2 + (y - cy)**2)
                if dist <= radius:
                    s = int(dist)
                    if s < len(rotated_projection):
                        frame_buffer[y][x] += rotated_projection[s]

    # Step 4: Scale and remap the accumulation [S1]
    max_val = max(max(row) for row in frame_buffer)
    if max_val > 0:
        reconstructed_image = [[val / max_val for val in row] for row in frame_buffer]
    else:
        reconstructed_image = frame_buffer
    return reconstructed_image
```

**Edge Cases and Pitfalls**
*   **Precision:** The backprojection is implemented in 12-bit precision to match the Raster Manager frame memory configuration. This reduced precision causes no significant error in the reconstruction [S1].
*   **Filtering Location:** The filtering part of the algorithm is currently done on the main CPU, not the hardware [S1].

## Operating characteristics
*   **Performance:** On a four Raster Manager (RM) Reality Engine2 Onyx with a 150 MHz R4400 CPU, the RM implementation reconstructs a 512x512 image in 2.1 seconds [S1].
*   **Comparison:** This is approximately a 600x speedup compared to a CPU-based floating-point algorithm on an SGI Indigo2, which takes 20+ minutes [S1].
*   **Scalability:** The reconstruction algorithm shows linear speed improvement with the number of Raster Managers; removing half the RMs doubles the processing time [S1].
*   **Strengths:** Direct generation of the reconstructed 2D image in frame-buffer memory allows intermediate results to be visible on the screen projection-by-projection without an additional display operation [S1].
*   **Limitations:** The filtering step is performed on the CPU, which may become a bottleneck for very large datasets or if higher-performance filtering is required [S1].

## Background
This technique was developed for tomographic image reconstruction using texture-mapping hardware, specifically targeting Silicon Graphics Reality Engine2 systems with Raster Managers [S1]. It leverages the parallel processing capabilities of graphics hardware to accelerate the computationally intensive backprojection step of filtered backprojection algorithms [S1].

## Sources
[S1] Tomographic image reconstruction and rendering with texture-mapping hardware, https://doi.org/10.1117/12.179259, fetched 2026-10-26
