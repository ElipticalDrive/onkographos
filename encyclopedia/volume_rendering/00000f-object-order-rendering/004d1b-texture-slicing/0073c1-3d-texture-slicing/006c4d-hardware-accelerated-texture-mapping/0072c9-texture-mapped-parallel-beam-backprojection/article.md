# Texture-Mapped Parallel-Beam Backprojection

Also called: 2D image reconstruction using texture mapping, Parallel-Beam Texture Reconstruction, RM-based backprojection

## Overview
This method performs filtered backprojection of 2D tomographic data (sinograms) onto a 2D image grid by leveraging graphics hardware texture mapping and frame buffer accumulation, thereby avoiding CPU-based floating-point arithmetic [S1]. It differs from standard CPU-based reconstruction by treating the backprojection process as a resampling problem, mapping filtered projection data to a 2D texture and rotating it around a circle to accumulate results directly in the frame buffer [S1]. Unlike [Hardware-Accelerated Volume Rendering](5616-hardware-accelerated-volume-rendering.md) which typically uses ray casting or volume slicing for 3D visualization, this approach is specifically designed for 2D image reconstruction from parallel-beam projections, offering direct visibility of intermediate results on the display [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A filtered sinogram $p(s, \theta)$, where $s$ is the detector coordinate and $\theta$ is the projection angle. The sinogram consists of 804 angles and 512 samples per angle, representing 180 degrees of coverage [S1].
*   **Output:** A reconstructed 2D image grid of size $512 \times 512$ stored in the frame buffer [S1].

**Data Structures:**
*   **Texture:** All $p$ functions at each slice $z$ are treated as a single two-dimensional texture [S1]. The texture coordinates map the detector position $s$ and angle $\theta$ to the texture space [S1].
*   **Frame Buffer:** Accumulates the backprojected values. In the referenced implementation, the frame buffer uses 12-bit precision [S1].

**Steps:**
1.  **Filtering:** Filter the sinogram data by row on the main CPU [S1]. Let $p$ denote the filtered projection.
2.  **Initialization:** Clear the frame buffer to zero [G].
3.  **Loop over Angles:** For each projection angle $\theta_n$:
    a.  **Rotation:** Rotate the entire projection data $p$ by the angle $\theta_n$ [S1].
    b.  **Setup:** Configure the graphics hardware for parallel beam geometry [S1].
    c.  **Render:** Render a texture-mapped circle (representing the parallel projection) using the rotated filtered sinogram $p(s_n, \theta_n)$ as the texture [S1]. The texture mapping hardware interpolates the texels as they are mapped to the pixel grid [S1].
    d.  **Accumulate:** Add the rendered result to the frame buffer using hardware-supported accumulation (blending) [S1].
4.  **Finalization:** After all angles $\theta_n$ have been processed, scale and remap the accumulated frame buffer values to produce the final reconstructed image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: sinogram[angle_idx][sample_idx], num_angles, num_samples, image_size
# Outputs: reconstructed_image

# 1. Filter sinogram data by row on the main CPU
filtered_sinogram = [convolve_1d(sinogram[n], filter_kernel) for n in range(num_angles)]

# 2. Initialize frame buffer for accumulation
frame_buffer = [[0.0] * image_size for _ in range(image_size)]

# 3. Loop over all projection angles
for n in range(num_angles):
    theta = n * pi / num_angles  # 180-degree coverage
    
    # Rotate the projection data by theta
    rotated_proj = rotate_1d(filtered_sinogram[n], theta)
    
    # Render a texture-mapped circle with the rotated projection as texture
    # Hardware rasterization maps texture coordinates to pixel grid
    # and accumulates result into frame buffer using blending
    for y in range(image_size):
        for x in range(image_size):
            cx, cy = image_size / 2, image_size / 2
            dx, dy = x - cx, y - cy
            dist = sqrt(dx*dx + dy*dy)
            angle = atan2(dy, dx)
            # Map to texture coordinates
            s = dist * (num_samples / image_size)
            t = (angle - theta) / (2 * pi)
            # Sample texture (hardware interpolation)
            tex_val = sample_1d(rotated_proj, s)
            # Accumulate into frame buffer
            frame_buffer[y][x] += tex_val

# 4. Scale and remap the accumulation
final_image = scale_and_remap(frame_buffer)
return final_image

def convolve_1d(data, kernel):
    # Standard 1D convolution for filtering [G]
    return data

def rotate_1d(data, theta):
    # Rotate projection coordinates by theta [G]
    return data

def sample_1d(data, s):
    # Clamp s to valid range and return value [G]
    idx = int(s) % len(data)
    return data[idx]

def scale_and_remap(buffer):
    # Scale and remap accumulated values to output range [G]
    return buffer
```

**Parameters:**
*   **Bit Depth:** 12-bit precision is used for the backprojection accumulation to match the Raster Manager frame memory configuration [S1].
*   **Image Resolution:** Tested on $512 \times 512$ images [S1].
*   **Projection Coverage:** 180 degrees of coverage [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Using 12-bit precision for backprojection causes no significant error in the reconstruction despite the reduced precision [S1].
*   **Filtering Location:** The filtering part of the algorithm is currently done on the main CPU in the referenced implementation, though RM-based filter procedures are noted as future work [S1].

## Subtopics

### Fan-Beam Texture Reconstruction
A variant of this method adapted for divergent beam geometry. It uses a similar texture-mapping approach but requires setup of depth cueing to handle the $1/r^2$ attenuation term and uses a fan-shaped proxy geometry instead of a circle [S1].

### Cone-Beam Texture Reconstruction
An extension to 3D cone-beam geometry, following a similar form of texture mapping and frame-buffer accumulation, leveraging hardware acceleration for complex 3D backprojection [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm shows linear speed improvement with the number of Raster Managers (RMs) [S1]. Removing half the RMs doubles the processing time [S1].
*   **Measured Performance:** On a four Raster Manager (RM) Reality Engine2 Onyx with a 150 MHz R4400 CPU, the RM implementation reconstructs a $512 \times 512$ image in 2.1 seconds [S1].
*   **Comparison:** This is approximately a 600x speedup compared to a CPU-based floating-point algorithm on an SGI Indigo2, which takes 20+ minutes for the same task [S1].
*   **Strengths:**
    *   Significant performance improvement over CPU-based methods [S1].
    *   The reconstructed 2D image is generated directly in the frame-buffer memory, making intermediate results visible on the screen projection-by-projection without an additional display operation [S1].
    *   Rivals specialized hardware designed explicitly for these tasks [S1].
*   **Limitations:**
    *   The filtering step is performed on the CPU in the referenced implementation, creating a potential bottleneck if not optimized [S1].
    *   Limited to 2D image reconstruction in the tested implementation; 3D volume rendering algorithms are separate [S1].

## Background
This method was introduced in the context of using texture-mapping hardware for tomographic image reconstruction and rendering [S1]. It was developed by researchers at Silicon Graphics, Inc. (SGI) and presented in a paper titled "Tomographic image reconstruction and rendering with texture-mapping hardware" [S1]. The work leveraged the SGI Raster Manager (RM) and Reality Engine2 Onyx systems to demonstrate the feasibility of hardware-accelerated backprojection [S1]. The approach recasts the backprojection algorithm as a texture mapping problem, utilizing the graphics pipeline's ability to rotate and accumulate textures efficiently [S1].

## Sources
[S1] Tomographic image reconstruction and rendering with texture-mapping hardware, https://doi.org/10.1117/12.179259, fetched 2026-10-26
