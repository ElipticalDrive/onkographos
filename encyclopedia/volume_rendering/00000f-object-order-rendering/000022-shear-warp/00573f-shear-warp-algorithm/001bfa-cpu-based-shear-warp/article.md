# CPU-based Shear-Warp

Also called: CPU Shear-Warp

## Overview
CPU-based Shear-Warp is a software implementation of the Shear-Warp algorithm [S1, unofficial][S2, unofficial][S3, unofficial]. It accelerates volume rendering by compressing voxel data into run-length encoded (RLE) structures to skip empty voxels during the traversal phase [S1, unofficial][S2, unofficial][S3, unofficial]. Unlike the original Shear-Warp proposal which suggested 3D data structures like octrees, this method relies exclusively on 1D RLE compression per axis [S1, unofficial][S2, unofficial][S3, unofficial]. It is significantly slower than GPU-based counterparts, limiting its practical use to lower sampling rates [S2, unofficial].

## How it works
**Inputs:**
*   Volume data $V$ (e.g., DICOM CT scans).
*   Transfer function parameters: lower bound $L$, upper bound $U$, and linear mapping curve.
*   Hounsfield scale classification thresholds.
*   View direction vector $\vec{v_0} = (v_{0x}, v_{0y}, v_{0z})$.
*   Sampling rate $s$ (integer).

**Outputs:**
*   Rendered 2D image.

**Data Structures:**
Three separate data structures are created, one for each principal coordinate axis ($x, y, z$) [S1, unofficial][S2, unofficial][S3, unofficial].
Each data structure is a set of lists of runs [S1, unofficial][S2, unofficial][S3, unofficial].
*   Each list corresponds to one scan line of one slice [S1, unofficial][S2, unofficial][S3, unofficial].
*   Each run is defined by:
    *   Start index in the scan line.
    *   Length of the run.
    *   Type: `Transparent` (completely empty/transparent voxels) or `Opaque` (not completely transparent) [S1, unofficial][S2, unofficial][S3, unofficial].

**Steps:**

1.  **Classification:** Classify each voxel in $V$ using the Hounsfield scale and the transfer function [S1, unofficial][S2, unofficial][S3, unofficial]. The transfer function is a linear curve with lower bound $L$ and upper bound $U$ that converts input data values into opacities [S1, unofficial][S2, unofficial][S3, unofficial].
2.  **Compression (RLE):** For each coordinate axis (corresponding to a principal view direction) and for each slice, compress each scan line of voxels into a list of runs [S1, unofficial][S2, unofficial][S3, unofficial].
    *   Voxels with zero opacity are grouped into `Transparent` runs.
    *   Voxels with non-zero opacity are grouped into `Opaque` runs [S1, unofficial][S2, unofficial][S3, unofficial].
3.  **Shear Calculation:** Calculate the shear factors $s_x$ and $s_y$ based on the view direction $\vec{v_0}$ [S1, unofficial][S2, unofficial]:
    $$ s_x = -\frac{v_{0x}}{v_{0z}} $$
    $$ s_y = -\frac{v_{0y}}{v_{0z}} $$
    [S1, unofficial][S2, unofficial]
4.  **Rendering (Traversal):** Traverse the data structures slice by slice and line by line [S1, unofficial][S2, unofficial][S3, unofficial].
    *   For each scan line, iterate through the runs [S1, unofficial][S2, unofficial][S3, unofficial].
    *   Ignore (skip) all `Transparent` runs to skip empty voxels [S1, unofficial][S2, unofficial][S3, unofficial].
    *   Process `Opaque` runs using the Shear-Warp factorization (shear, project, warp) to accumulate color and opacity into the image buffer [S1, unofficial][S2, unofficial][S3, unofficial].
5.  **Lighting:** Apply Phong shading for direct lighting during the accumulation step [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_voxel(value, lower_bound, upper_bound):
    """
    Converts a voxel value to opacity using a linear transfer function.
    Returns opacity in [0, 1].
    """
    if value < lower_bound:
        return 0.0
    elif value > upper_bound:
        return 1.0
    else:
        # Linear interpolation between 0 and 1
        return (value - lower_bound) / (upper_bound - lower_bound)

def compress_volume_to_rle(volume, width, height, depth, lower_bound, upper_bound):
    """
    Compresses volume data into RLE structures for each axis.
    Returns a dictionary: {axis: {slice_id: [runs]}}
    Each run is a tuple: (start_index, length, is_transparent)
    """
    rle_data = {
        'x': {},
        'y': {},
        'z': {}
    }

    # Process for each axis
    for axis in ['x', 'y', 'z']:
        # Determine dimensions based on axis
        if axis == 'x':
            dim0, dim1, dim2 = width, height, depth
            # Iterate slices perpendicular to x
            for z in range(dim2):
                for y in range(dim1):
                    slice_id = z * dim1 + y
                    runs = []
                    current_val = None
                    current_len = 0
                    current_transparent = None
                    
                    for x in range(dim0):
                        # Get voxel value (example indexing for x-axis scanlines)
                        # Note: Actual indexing depends on memory layout. 
                        # Assuming standard row-major or similar, we access V[x, y, z]
                        val = volume[x, y, z]
                        opacity = classify_voxel(val, lower_bound, upper_bound)
                        is_transparent = (opacity == 0.0)
                        
                        if current_val is None:
                            current_val = val
                            current_transparent = is_transparent
                            current_len = 1
                        elif is_transparent == current_transparent:
                            current_len += 1
                        else:
                            runs.append((0 if len(runs) == 0 else runs[-1][0] + runs[-1][1], current_len, current_transparent))
                            current_val = val
                            current_transparent = is_transparent
                            current_len = 1
                    # Append last run
                    if current_val is not None:
                        runs.append((0 if len(runs) == 0 else runs[-1][0] + runs[-1][1], current_len, current_transparent))
                    
                    rle_data[axis][slice_id] = runs

        elif axis == 'y':
            dim0, dim1, dim2 = height, width, depth
            for z in range(dim2):
                for x in range(dim0):
                    slice_id = z * dim0 + x
                    runs = []
                    current_val = None
                    current_len = 0
                    current_transparent = None
                    
                    for y in range(dim1):
                        val = volume[x, y, z]
                        opacity = classify_voxel(val, lower_bound, upper_bound)
                        is_transparent = (opacity == 0.0)
                        
                        if current_val is None:
                            current_val = val
                            current_transparent = is_transparent
                            current_len = 1
                        elif is_transparent == current_transparent:
                            current_len += 1
                        else:
                            runs.append((0 if len(runs) == 0 else runs[-1][0] + runs[-1][1], current_len, current_transparent))
                            current_val = val
                            current_transparent = is_transparent
                            current_len = 1
                    if current_val is not None:
                        runs.append((0 if len(runs) == 0 else runs[-1][0] + runs[-1][1], current_len, current_transparent))
                    
                    rle_data[axis][slice_id] = runs

        elif axis == 'z':
            dim0, dim1, dim2 = depth, width * height, 1
            for y in range(height):
                for x in range(width):
                    slice_id = y * width + x
                    runs = []
                    current_val = None
                    current_len = 0
                    current_transparent = None
                    
                    for z in range(dim2): # dim2 is 1 in this loop structure logic, but depth varies
                        # Re-looping depth for z-axis scanlines
                        pass 
                    # Simplified Z-axis compression logic for clarity
                    for z in range(depth):
                        val = volume[x, y, z]
                        opacity = classify_voxel(val, lower_bound, upper_bound)
                        is_transparent = (opacity == 0.0)
                        
                        if current_val is None:
                            current_val = val
                            current_transparent = is_transparent
                            current_len = 1
                        elif is_transparent == current_transparent:
                            current_len += 1
                        else:
                            runs.append((0 if len(runs) == 0 else runs[-1][0] + runs[-1][1], current_len, current_transparent))
                            current_val = val
                            current_transparent = is_transparent
                            current_len = 1
                    if current_val is not None:
                        runs.append((0 if len(runs) == 0 else runs[-1][0] + runs[-1][1], current_len, current_transparent))
                    
                    rle_data[axis][slice_id] = runs

    return rle_data

def render_cpu_shear_warp(volume, width, height, depth, lower_bound, upper_bound, view_dir, sampling_rate):
    """
    Main rendering function.
    """
    # 1. Compress
    rle_data = compress_volume_to_rle(volume, width, height, depth, lower_bound, upper_bound)
    
    # 2. Shear Factors
    vx, vy, vz = view_dir
    sx = -vx / vz
    sy = -vy / vz
    
    # 3. Initialize Image Buffer
    image = [[0.0, 0.0, 0.0, 0.0] for _ in range(height)] # RGBA
    
    # 4. Traverse and Render
    # Note: The specific traversal order and projection/warping details 
    # are inherited from the parent Shear-Warp Algorithm [4304-shear-warp-algorithm.md].
    # Here we focus on the RLE skipping logic.
    
    for axis in ['x', 'y', 'z']: # In practice, one primary axis is chosen for the shear-warp factorization
        # Iterate slices
        for slice_id, runs in rle_data[axis].items():
            # Iterate runs
            for start, length, is_transparent in runs:
                if is_transparent:
                    continue # Skip empty voxels
                
                # Process opaque run
                # Apply shear, project, and warp to accumulate into image
                # This step involves the actual ray casting/marching within the run
                # using the sampling_rate to determine step count
                process_run(start, length, rle_data, axis, slice_id, image, sampling_rate, sx, sy)
                
    return image

def process_run(start, length, rle_data, axis, slice_id, image, sampling_rate, sx, sy):
    """
    Placeholder for the specific Shear-Warp projection and accumulation logic.
    The core innovation of CPU-based Shear-Warp is the skipping of transparent runs,
    not the projection math itself.
    """
    pass # Implementation details for projection/warp are in [4304-shear-warp-algorithm.md]
```

## Subtopics

### [Simple Shear-Warp Algorithm](6736-simple-shear-warp-algorithm.md)
The Simple Shear-Warp Algorithm is an optimization technique for ray casting that accelerates volume rendering by pre-computing and storing sheared and warped versions of the volume data. It speeds up ray casting by projecting the ray tracing process onto a set of 2D slices, differing from standard ray casting by using this 2D slice projection approach to reduce computational overhead. Unlike its sibling [Fast Shear-Warp with Runlength Encoding](6737-fast-shear-warp-with-runlength-encoding.md), which uses acceleration data structures (RLE) on the volume itself, the Simple Shear-Warp algorithm does not use acceleration data structures (except for the runlength-encoded intermediate image for early ray termination), resulting in a low memory footprint. It builds on the general [Shear-Warp Algorithm](52-shear-warp-algorithm.md) by decomposing the viewing transformation into permutation, shear, and warp components.

### [Fast Shear-Warp with Runlength Encoding](6737-fast-shear-warp-with-runlength-encoding.md)
Fast Shear-Warp with Runlength Encoding (RLE) is a high-performance software volume rendering algorithm that accelerates the Shear-Warp factorization by encoding voxel data and intermediate image pixels into run-length structures to skip transparent voxels and occluded pixels. It solves the performance bottleneck of standard shear-warp by exploiting spatial coherence in both object space (volume) and image space (screen), achieving sub-second rendering times for moderately sized datasets. Unlike standard shear-warp which processes every voxel, this method simultaneously traverses RLE-encoded voxel runs and pixel runs, skipping large blocks of empty or fully occluded data. It is distinct from [Simple Shear-Warp Algorithm](6736-simple-shear-warp-algorithm.md) by its explicit use of RLE compression for both volume and image data to enable early termination and skipping, whereas the simple version typically processes all voxels in the view direction.

## Operating characteristics
**Time Complexity:**
The preprocessing step (RLE compression) is $O(N)$ where $N$ is the number of voxels [S1, unofficial][S2, unofficial][S3, unofficial]. The rendering time depends on the number of opaque runs traversed. In the worst case (fully opaque volume), it is comparable to standard Shear-Warp. In sparse volumes, it is significantly faster due to skipping transparent runs [S1, unofficial][S2, unofficial][S3, unofficial].

**Memory Complexity:**
Requires storage for three RLE data structures, one for each axis [S1, unofficial][S2, unofficial][S3, unofficial]. The size depends on the compressibility of the volume data. It does not use 3D data structures like octrees [S1, unofficial][S2, unofficial][S3, unofficial].

**Measured Performance:**
Rendered on a 3.8GHz Pentium 4 with 2GB RAM [S2, unofficial].
*   **Skull Model (320x320x46):**
    *   Sampling rate $s=1$: 22s
    *   Sampling rate $s=2$: 43s
    *   Sampling rate $s=3$: 64s
    *   Sampling rate $s=4$: 86s
    *   Sampling rate $s=5$: 107s
    [S2, unofficial]
*   **Knee Model (512x512x73):**
    *   Sampling rate $s=1$: 110s
    *   Sampling rate $s=2$: 155s
    *   Sampling rate $s=3$: 226s
    *   Sampling rate $s=4$: 300s
    *   Sampling rate $s=5$: 370s
    [S2, unofficial]

**Strengths and Limitations:**
*   **Strengths:** Simple implementation; low memory footprint compared to octree-based methods; effective skipping of empty space in sparse volumes [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Limitations:** Far slower than GPU-based methods [S2, unofficial]. Limited to maximum sampling rate of 5 due to speed constraints [S2, unofficial]. Does not use 3D data structures like octrees, which may limit optimization potential for complex geometries compared to other methods [S1, unofficial][S2, unofficial][S3, unofficial].

**When to use:**
Use when GPU hardware is unavailable or when implementing a baseline for comparison [S2, unofficial]. Suitable for sparse medical volumes where transparency skipping provides significant gains.

**When not to use:**
Do not use for real-time interactive rendering or large dense volumes where GPU acceleration is required [S2, unofficial].

## Background
The CPU-based Shear-Warp algorithm was implemented as part of a study comparing CPU and GPU volume rendering techniques [S1, unofficial][S2, unofficial][S3, unofficial]. It was designed as a baseline to evaluate the performance gains of GPU-based implementations [S2, unofficial]. The method uses Hounsfield scale classification for medical imagery (CT scans) [S1, unofficial][S2, unofficial][S3, unofficial]. It explicitly deviates from the original Shear-Warp paper's suggestion to use octrees, opting instead for simpler RLE compression [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] GPU-Based Volume Rendering for Medical Imagery, https://inria.hal.science/inria-00461484v1, fetched 2026-10-26 (unofficial)
[S2] GPU-Based Volume Rendering for Medical Imagery, https://scholarly.org/pdf/display/gpu-based-volume-rendering-for-medical-imagery, fetched 2026-10-28 (unofficial)
[S3] (PDF) GPU-Based Volume Rendering for Medical Imagery - ResearchGate, https://www.researchgate.net/publication/228912978_GPU-Based_Volume_Rendering_for_Medical_Imagery, fetched 2026-10-28 (unofficial)
