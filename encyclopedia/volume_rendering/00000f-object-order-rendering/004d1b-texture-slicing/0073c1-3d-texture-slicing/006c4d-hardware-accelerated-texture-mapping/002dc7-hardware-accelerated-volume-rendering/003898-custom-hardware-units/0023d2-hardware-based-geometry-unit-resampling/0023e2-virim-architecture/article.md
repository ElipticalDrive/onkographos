# VIRIM Architecture

Also called: VIRIM, Virtual Reality in Medicine

## Overview
VIRIM (Virtual Reality in Medicine) is an object-order volume rendering engine developed at the University of Mannheim and commercially distributed by Volume Graphics GmbH [S1]. It solves the problem of high-performance, flexible volume visualization by separating the pipeline into a dedicated geometry unit for resampling and a programmable ray-casting unit for image generation [S1][S3, unofficial]. Unlike image-order architectures that process pixels directly, VIRIM uses projection plane raycasting, where rays belonging to a scanline reside on the same projection plane, allowing for efficient hardware-based resampling and view-dependent gradient estimation [S1]. It is distinguished by its use of programmable DSPs for the shading stage, enabling high-quality illumination models like the Heidelberg algorithm, at the cost of requiring replicated volume memory in parallel configurations [S4][S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume dataset (up to $256^3$ voxels, 16-bit), viewing parameters (orientation, projection type), and user-defined classification/lighting parameters [S1, S4].
*   **Output:** Final 2D image frame [S1].

**Data Structures:**
1.  **Volume Memory:** 8-way interleaved memory system [S1, S4].
2.  **Density Lookup Tables (LUTs):** 8 LUTs (one per memory bank) mapping raw voxel values to classified density values [S1, S4].
3.  **Geometry Bus:** Transmits sample data from geometry unit to ray-casting unit. Width: 48 bits; Clock: 40 MHz; Peak Rate: 240 MB/s [S1].
4.  **FIFOs:** First-In-First-Out memories on DSP boards to decouple the high-speed geometry unit from the slower DSPs [S4].
5.  **DSP Memory:** Local memory on DSP boards storing scan lines of the final image [S1].

**Algorithm Steps:**

1.  **Rotation and Resampling (Geometry Unit):**
    The Rotator Board aligns the volume dataset with the viewing position using backward mapping [S4].
    *   The geometry processor generates addresses for the 8 memory banks using a rotation matrix [S4].
    *   Voxel values are retrieved from the 8-way interleaved memory [S1].
    *   Values are mapped to density values using the Density LUTs [S1, S4].
    *   Interpolation is performed on the classified density values using a weighted interpolation mask over the 8-voxel neighborhood [S4]. Arbitrary weights (e.g., Gaussian) can be used instead of trilinear interpolation [S4].

2.  **Gradient Estimation (Geometry Unit):**
    *   A modified 2D Sobel filter estimates the X- and Y-components of the gradient vector in the re-sampled coordinate system [S4].
    *   The gradient is 2D and view-dependent [S4].

3.  **Data Transfer:**
    *   Sample density, X-gradient, and Y-gradient values are transmitted from the geometry unit to the ray-casting unit via the Geometry Bus [S1].
    *   Data is stored in FIFOs on the DSP boards to handle speed differences between the geometry unit and DSPs [S4].

4.  **Ray Casting and Shading (Ray-Casting Unit):**
    *   The ray-casting unit consists of 16 programmable Digital Signal Processors (DSPs) [S1].
    *   DSPs cast rays through the resampled dataset according to user-programmable lighting and viewing parameters [S3, unofficial].
    *   The Heidelberg illumination model is typically implemented [S1, S4].
        *   The dataset is conceptually rotated so the viewer looks along a major axis [S4].
        *   Two light sources are used: one along the viewer's direction, and one 45 degrees from the viewer's direction [S4].
        *   Light intensity is calculated slice-by-slice [S4].
        *   The final illumination value per sample is the summation of all light intensity emitted in the viewer's direction [S4].
        *   This model accounts for reflection, absorption, emission, and shadows [S4].
    *   A local master processor on the ray-casting board collects all scan lines from DSP memories and transfers the result to the host [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def virim_render(volume_data, volume_dims, view_params, classification_luts, lighting_params):
    """
    volume_data: 3D list/array of raw voxel values, max 256^3, 16-bit
    volume_dims: (D, H, W) dimensions of the volume
    view_params: orientation matrix for backward mapping
    classification_luts: list of 8 LUTs (one per memory bank)
    lighting_params: light source directions, shading model parameters
    """
    height, width = view_params.image_height, view_params.image_width
    final_image = [[0.0] * width for _ in range(height)]
    
    # 1. Geometry Unit: Resampling and Gradient Estimation
    geometry_bus_queue = []
    for y in range(height):
        for x in range(width):
            # Backward mapping to find source voxel coordinates in original volume
            src_x, src_y, src_z = backward_map(x, y, view_params.orientation)
            
            # Identify the 8 neighboring voxels in the 8-way interleaved memory
            neighbors = []
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        nx = min(max(int(src_x) + dx, 0), volume_dims[2] - 1)
                        ny = min(max(int(src_y) + dy, 0), volume_dims[1] - 1)
                        nz = min(max(int(src_z) + dz, 0), volume_dims[0] - 1)
                        neighbors.append((nx, ny, nz))
            
            # Retrieve raw voxel values
            raw_values = [volume_data[nz][ny][nx] for nx, ny, nz in neighbors]
            
            # Map to density values using Density LUTs
            density_values = [classification_luts[i].lookup(raw_values[i]) for i in range(8)]
            
            # Interpolate using weights (default tri-linear, arbitrary weights supported [S4])
            weights = get_interpolation_weights(src_x, src_y, src_z)
            interpolated_density = sum(density_values[i] * weights[i] for i in range(8))
            
            # Estimate 2D gradient using modified Sobel filter in re-sampled coordinates [S4]
            gradient_x = compute_sobel_x(density_values)
            gradient_y = compute_sobel_y(density_values)
            
            # Transfer to Ray-Casting Unit via Geometry Bus
            geometry_bus_queue.append((interpolated_density, gradient_x, gradient_y))
            
    # 2. Ray-Casting Unit: DSP Processing
    # 16 DSPs process the stream of samples
    dsp_memory = []
    for density, grad_x, grad_y in geometry_bus_queue:
        # Calculate illumination using Heidelberg model [S4]
        light_dir_1 = view_params.view_direction
        light_dir_2 = rotate_vector(view_params.view_direction, math.radians(45))
        
        # Light intensity calculated slice-by-slice [S4]
        # Summation of light intensity emitted in viewer's direction [S4]
        illumination = heidelberg_slice_integration(density, grad_x, grad_y, light_dir_1, light_dir_2, lighting_params)
        
        # Store in DSP local memory
        dsp_memory.append(illumination)
        
    # 3. Final Assembly
    # Local master processor collects scan lines from DSP memories [S1]
    final_image = collect_scan_lines(dsp_memory, height, width)
    
    return final_image

def backward_map(screen_x, screen_y, orientation_matrix):
    """Projects screen coordinates back into volume space using the view orientation [S4]."""
    return orientation_matrix.inverse() * [screen_x, screen_y, 0.0, 1.0]

def get_interpolation_weights(src_x, src_y, src_z):
    """Returns 8 interpolation weights for the voxel neighborhood [S4]."""
    fx, fy, fz = src_x % 1, src_y % 1, src_z % 1
    weights = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (1 if dx == 0 else fx) * (1 if dy == 0 else fy) * (1 if dz == 0 else fz)
                weights.append(w)
    return weights

def compute_sobel_x(density_values):
    """Computes X-component of the 2D gradient using a modified Sobel operator [S4]."""
    # Standard Sobel kernel application on the 8-neighbor density values [G]
    # Adjusted for view-dependent coordinate system [S4]
    kernel_x = [1, 2, 1, 0, 0, 0, -1, -2, -1]
    return sum(density_values[i] * kernel_x[i] for i in range(8))

def compute_sobel_y(density_values):
    """Computes Y-component of the 2D gradient using a modified Sobel operator [S4]."""
    kernel_y = [0, 0, 0, 1, 2, 1, -1, -2, -1]
    return sum(density_values[i] * kernel_y[i] for i in range(8))

def heidelberg_slice_integration(density, grad_x, grad_y, light_dir_1, light_dir_2, params):
    """
    Placeholder for the Heidelberg illumination model's slice-by-slice ray-tracing.
    Sources describe the model conceptually (two lights, summation, shadows) but 
    do not provide the exact mathematical formulation for the slice integration [Comment].
    """
    normal = normalize([grad_x, grad_y, 0.0])
    diff_1 = max(0.0, dot(normal, light_dir_1))
    diff_2 = max(0.0, dot(normal, light_dir_2))
    return density * (diff_1 + diff_2) * params.ambient + params.emission

def normalize(v):
    length = math.sqrt(sum(c*c for c in v))
    return [c/length for c in v]

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def rotate_vector(v, angle):
    # Placeholder for 3D rotation logic [G]
    return v

def collect_scan_lines(dsp_memory, height, width):
    # Local master processor collects scan lines from DSP memories [S1]
    return dsp_memory
```

**Parameters:**
*   **Dataset Size:** Maximum $256^3$ voxels (16-bit) [S1, S4].
*   **Geometry Bus:** 48 bits, 40 MHz, 240 MB/s peak transfer rate [S1].
*   **Memory Read-out Rate:** Maximum 640 MB/s [S1].
*   **Sample Generation Rate:** Geometry unit generates max 36 million tri-linear samples per second [S1].
*   **Light Source Angle:** Second light source is 45 degrees from the viewer's direction [S4].

**Edge Cases and Pitfalls:**
*   **Polygon Intermixing:** VIRIM does not allow arbitrary intermixing of volumes and polygons [S1, S4].
*   **Parallel Scaling:** To circumvent data dependency problems in parallel configurations, the entire volume memory must be replicated in each parallel geometry unit [S4][S5, unofficial]. This contrasts with architectures like VOGUE that partition the dataset [S4][S5, unofficial].
*   **Gradient Limitation:** The gradient estimation is only 2D and view-dependent, which may limit shading accuracy compared to full 3D gradient methods [S4].
*   **Boundary Handling:** Backward mapping can produce coordinates outside the volume bounds; hardware typically clamps or reflects coordinates to prevent out-of-bounds memory access [G].

## Operating characteristics
*   **Time Complexity:** Not explicitly defined in asymptotic terms, but performance is measured in frames per second (fps) for specific dataset sizes [S1, S4].
*   **Memory Complexity:** Requires 8-way interleaved memory. In parallel setups, memory usage scales linearly with the number of modules due to full replication of the volume dataset [S4][S5, unofficial].
*   **Measured Performance:**
    *   Single module (4 boards): 10 Hz for $256^3$ datasets [S3, unofficial].
    *   Four modules (16 boards): 10 Hz for $256^3$ datasets [S3, unofficial].
    *   Eight modules (32 boards): 10 Hz for $256^3$ datasets [S3, unofficial].
    *   Existing hardware implementation (16 processing boards): 10 fps for $256 \times 256 \times 128$ datasets [S2, unofficial][S4].
    *   General performance: Up to 2.5 fps for $256 \times 256 \times 128$ datasets without parallelization [S1].
*   **Strengths:**
    *   High flexibility due to programmable DSPs for shading and classification [S1, S4].
    *   High-quality illumination models (Heidelberg algorithm) with shadows [S1, S4].
    *   Dedicated hardware for resampling and gradient estimation ensures speed [S4].
    *   Arbitrary interpolation weights supported [S4].
*   **Limitations:**
    *   No support for arbitrary volume-polygon intermixing [S1, S4].
    *   2D view-dependent gradient estimation limits shading fidelity [S4].
    *   Parallel scaling requires full memory replication, increasing hardware cost [S4][S5, unofficial].
*   **When to use:** When high-quality, flexible volume rendering with custom illumination models is required, and polygon integration is not a primary need [S1, S4].
*   **When not to use:** When arbitrary volume-polygon intermixing is required, or when memory efficiency in parallel scaling is critical [S1, S4].

## Background
VIRIM (Virtual Reality in Medicine) was developed at the University of Mannheim and is described in papers from the mid-1990s [S1, S4]. It was commercially distributed by Volume Graphics GmbH, Heidelberg, Germany [S1]. The architecture was designed to provide a flexible and programmable solution for volume visualization, contrasting with more rigid, fixed-function accelerators of the time [S3, unofficial][S4].

## Sources
[S1] Architectures for real-time volume rendering, https://doi.org/10.1016/s0167-739x(98)00051-x, fetched 2026-11-01
[S2] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] Ray Casting Architectures for Volume Visualization, https://vcg.seas.harvard.edu/publications/19990101-ray-casting-architetures-for-volume-visualization/paper, fetched 2026-10-27
[S5] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S6] Three Architectures for Volume Rendering, https://vcg.seas.harvard.edu/publications/19950801-three-architectures-for-volume-rendering/paper, fetched 2026-10-29
