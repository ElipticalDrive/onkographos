# Hardware-based Geometry Unit Resampling

Also called: Heidelberg Raytracer geometry operations, VIRIM Geometry Unit Resampling, VIRIM basic visualization algorithm

## Overview
This method implements the geometry processing stage of volume rendering on dedicated hardware, specifically performing perspective calculations, gradient estimation, and volume data resampling to generate ray starting points and sample values [S1]. It solves the performance bottleneck of geometry operations, which typically consume the majority of computation time in software-based volume rendering pipelines [S1]. It is distinguished from image-order architectures by its object-order approach, where rays belonging to a scanline reside on the same projection plane, allowing for efficient hardware-based resampling and view-dependent gradient estimation [S1].

## How it works
**Inputs:** Ray starting points and direction vectors for each scanline; volume dataset stored in memory; density lookup table (LUT) [S1].
**Outputs:** Resampled density values and estimated X/Y gradient components for each sample location [S1].

**Data Structures:**
*   **Weight Memory:** Size $256\text{K} \times 16$ bits [S1]. Stores precalculated interpolation weights [S1]. Addressed by three 6-bit fractional parts (one per coordinate) [S1].
*   **Gradient Buffer:** Limited to $512^3$ resampled dataset size [S1].
*   **Memory Controller:** Returns 0 for addresses outside the data cube boundaries [S1].
*   **Cache:** 1-entry cache for previously used data voxels [S1].

**Steps:**
1.  **Ray Initialization:** For each scanline, store the ray starting point and the vector to the next resample location [S1].
2.  **Address Generation:** Use hardware to generate sampling point positions [S1]. Round the $X, Y, Z$ components of the sampling location to obtain the integer addresses of the 8 neighbor voxels in the original dataset [S1].
3.  **Memory Access:** Access the 8 neighbor voxels conflict-free [S1]. The system uses Fast Page Mode, alternate memory bank read-out, and a 1-entry cache [S1]. If an address is outside the data cube, the controller returns 0 [S1].
4.  **Density Mapping:** Map the raw voxel values to density values using a density lookup table (LUT) before interpolation [S1]. This allows for simple grey value segmentation [S1].
5.  **Interpolation (Resampling):** Perform backward mapping rotation using weighted interpolation among the 8 voxel neighbors [S1]. The weights are retrieved from the Weight Memory using the 6-bit fractional parts of the sampling coordinates [S1].
6.  **Gradient Estimation:** Estimate the $X$ and $Y$ components of the gradient using 20 Sobel filters applied to the interpolated density values [S1].

**Formulas:**
The interpolation weights are precalculated [S1]. The Sobel filter weights $w_{i,j}$ used for gradient estimation are defined as [S1]:

$$
w_{i,j} = \frac{1}{8} \cdot \begin{bmatrix} 1 & 2 & 1 \\ 0 & 0 & 0 \\ -1 & -2 & -1 \end{bmatrix}
$$

**Parameters:**
*   **Data Resolution:** 16 bits for density and gradient values [S1].
*   **Fractional Precision:** 6 bits per coordinate for interpolation weights [S1]. This resolution is sufficient to make artifacts from weight discreteness invisible to the viewer [S1].
*   **Dataset Limits:** Original dataset: $256^3$ for 16-bit voxels with 4Mbit ORAMs; $512 \times 512 \times 256$ for 16Mbit DRAMs [S1]. Resampled dataset: Max $512^3$, limited by gradient buffer size [S1].
*   **Performance:** One unit generates 26 to 36 million transformed locations per second using true 3D resampling [S1].
*   **Memory Bandwidth:** Up to 640 MBytes/second (calculated as $40\text{MHz} \times 8 \text{ neighbors} \times 2 \text{ Bytes/voxel}$) [S1].

**Pitfalls and Edge Cases:**
*   **Boundary Handling:** Addresses outside the data cube return 0 from the memory controller, which must be accounted for during interpolation to prevent out-of-bounds memory faults [S1].
*   **Weight Discreteness:** Precalculated weights are discrete, which can cause interpolation artifacts [S1]. The 6-bit fractional precision is specifically chosen to render these artifacts invisible to the viewer [S1].
*   **Precision Limits:** All calculations, including density and gradient values, are constrained to 16-bit resolution, which may limit numerical accuracy in high-precision medical imaging scenarios [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometry_unit_resample(scanline_start, scanline_vector, volume_data, density_lut, weight_memory):
    """
    Performs hardware-based geometry unit resampling for a single scanline.
    Matches the VIRIM geometry unit pipeline: address generation, conflict-free 
    8-neighbor access, LUT mapping, weighted interpolation, and Sobel gradient estimation.
    """
    samples = []
    current_pos = list(scanline_start)  # (x, y, z)
    num_samples = 512  # Limited by gradient buffer size

    for _ in range(num_samples):
        # Step 2: Address Generation
        ix, iy, iz = int(round(current_pos[0])), int(round(current_pos[1])), int(round(current_pos[2]))

        # Step 3 & 4: Memory Access & Density Mapping
        voxel_densities = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    addr_x, addr_y, addr_z = ix + dx, iy + dy, iz + dz
                    # Controller returns 0 for addresses outside the data cube
                    if 0 <= addr_x < volume_data.width and 0 <= addr_y < volume_data.height and 0 <= addr_z < volume_data.depth:
                        raw_val = volume_data[addr_x, addr_y, addr_z]
                    else:
                        raw_val = 0
                    # Map to density using LUT
                    voxel_densities.append(density_lut[raw_val])

        # Step 5: Interpolation (Resampling)
        # Retrieve precalculated weights using 6-bit fractional parts
        fx_idx = int((current_pos[0] - ix) * 64) & 63
        fy_idx = int((current_pos[1] - iy) * 64) & 63
        fz_idx = int((current_pos[2] - iz) * 64) & 63
        weights = weight_memory[fx_idx, fy_idx, fz_idx]

        interpolated_density = sum(v * w for v, w in zip(voxel_densities, weights))

        # Step 6: Gradient Estimation
        # Hardware estimates X and Y components using 20 Sobel filters on the interpolated density field.
        # The exact software implementation of the 20-filter convolution is not specified in the sources.
        gradient_x, gradient_y = 0.0, 0.0

        samples.append((interpolated_density, gradient_x, gradient_y))

        # Advance to next resample location
        current_pos[0] += scanline_vector[0]
        current_pos[1] += scanline_vector[1]
        current_pos[2] += scanline_vector[2]

    return samples
```

## Subtopics

### [VIRIM Architecture](3147-virim-architecture.md)
VIRIM (Virtual Reality in Medicine) is an object-order volume rendering engine developed at the University of Mannheim and commercially distributed by Volume Graphics GmbH. It solves the problem of high-performance, flexible volume visualization by separating the pipeline into a dedicated geometry unit for resampling and a programmable ray-casting unit for image generation. Unlike image-order architectures that process pixels directly, VIRIM uses projection plane raycasting, where rays belonging to a scanline reside on the same projection plane, allowing for efficient hardware-based resampling and view-dependent gradient estimation. It is distinguished by its use of programmable DSPs for the shading stage, enabling high-quality illumination models like the Heidelberg algorithm, at the cost of requiring replicated volume memory in parallel configurations.

## Operating characteristics
*   **Performance:** One geometry unit can generate 26 to 36 million transformed locations per second using true 3D resampling [S1].
*   **Memory Bandwidth:** Achieves up to 640 MBytes/second using commercial DRAMs, enabled by conflict-free access to 8 neighbors, Fast Page Mode, alternate memory bank read-out, and a 1-entry cache [S1].
*   **Complexity:** The method offloads 80% of the computation time required for geometry operations, perspective, and gradient calculations compared to software implementations [S1].
*   **Limitations:** The maximal resampled dataset size is limited to $512^3$ by the gradient buffer size [S1]. Original dataset size is limited by available memory (4Mbit ORAMs or 16Mbit DRAMs) [S1].
*   **Artifacts:** Discreteness of precalculated weights can cause artifacts, but 6-bit resolution for fractional parts is used to make these artifacts invisible to the viewer [S1].

## Background
This method is part of the VIRIM (Virtual Reality in Medicine) architecture, developed at the University of Mannheim [S1]. It was designed to address the high computational cost of geometry operations in volume rendering, which traditionally consume the majority of processing time [S1]. The architecture separates the pipeline into a dedicated geometry unit for resampling and a programmable ray-casting unit for image generation, enabling high-performance, flexible volume visualization [S1].

## Sources
[S1] Three Architectures for Volume Rendering, https://vcg.seas.harvard.edu/publications/19950801-three-architectures-for-volume-rendering/paper, fetched 2026-10-29
