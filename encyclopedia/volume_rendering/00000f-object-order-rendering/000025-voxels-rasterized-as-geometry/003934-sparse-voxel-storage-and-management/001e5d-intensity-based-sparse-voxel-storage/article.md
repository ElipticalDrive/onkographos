# Intensity-based Sparse Voxel Storage

Also called: Detail Coefficient Representation (8-byte), Histogram-based Voxel Buffer

## Overview
Intensity-based Sparse Voxel Storage is a method for rendering volumetric data by converting scalar field values into geometric primitives (voxels) submitted to the graphics pipeline, building on [Voxels rasterized as geometry](27-voxels-rasterized-as-geometry.md) [G]. It solves the problem of efficiently transmitting large volume datasets to the GPU by sorting voxels by intensity and using a histogram to manage rendering spans [S1]. It sets itself apart from siblings like [Value-sorted Voxel Storage](24099-value-sorted-voxel-storage.md) by explicitly leveraging the histogram as a run-length encoding mechanism to eliminate redundant intensity storage per voxel, thereby reducing memory bandwidth requirements [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset [S1].
*   **Output:** A sorted voxel buffer and a histogram structure submitted to the GPU for rendering [S1].

**Data Structures:**
1.  **Voxel Buffer:** A continuous region of memory created via the `ARB_vertex_buffer_object` extension, storing voxel positions sorted by intensity value [S1].
    *   *Layout:* Each voxel stores three 2-byte (short) coordinates for X, Y, and Z [S1]. Intensity is not stored per voxel [S1].
    *   *Size:* 6 bytes per voxel [S1].
2.  **Histogram:** An array storing the begin and end offsets (indices) into the Voxel Buffer for each unique intensity value [S1].
    *   *Layout:* For each intensity level $i$, the histogram stores `start_index[i]` and `end_index[i]` [S1].

**Steps:**
1.  **Segmentation and Sorting:** Analyze the volume data and group voxels by their scalar intensity value [S1]. Sort the voxels such that all voxels with the same intensity are contiguous in the Voxel Buffer [S1].
2.  **Histogram Construction:** Iterate through the sorted voxel buffer [S1]. For each unique intensity value, record the starting index and the ending index in the Histogram structure [S1].
3.  **Buffer Upload:** Upload the Voxel Buffer and Histogram to GPU memory using the `ARB_vertex_buffer_object` extension [S1].
4.  **Rendering Loop:** For each unique intensity value $i$ present in the histogram:
    a. Retrieve `start_index[i]` and `end_index[i]` from the Histogram [S1].
    b. Set a shader constant or texture coordinate to the intensity value $i$ [S1]. This value applies to the entire span of voxels being rendered [S1].
    c. Invoke `glDrawArrays` to render the voxels in the range `[start_index[i], end_index[i])` [S1]. The vertex shader interprets the 6-byte position data [S1].

**Formulas:**
*   Memory per voxel (optimized): $M_{voxel} = 2 \text{ bytes} \times 3 \text{ coordinates} = 6 \text{ bytes}$ [S1].
*   Theoretical Volume Support: With 16-bit coordinates ($0 \dots 65535$), the theoretical grid size is $65536^3$ voxels [S1].
*   Alternative 4-byte packing: Distribute 32 bits as $12+10+10$ bits for X, Y, Z respectively, supporting a $4096 \times 1024 \times 1024$ grid [S1]. This requires unpacking in the vertex program using multiplication by fractions and floor functions if bit shifts are unavailable [S1].

**Parameters:**
*   Coordinate precision: 16-bit shorts (default) [S1].
*   Intensity precision: Determined by the number of unique intensity levels stored in the histogram [S1].

**Edge Cases and Pitfalls:**
*   **Redundancy:** Storing intensity with each voxel is redundant because the histogram acts as run-length encoding; the intensity must be provided via shader constants or texture coordinates for each draw call span [S1].
*   **Memory Constraints:** While the theoretical support is $65536^3$, practical limits are lower due to available VRAM/RAM [S1].
*   **Bit Manipulation:** On GPUs lacking native bit shift/logical operators, unpacking 4-byte packed coordinates requires emulation via multiplication and floor functions, which results in a major speedup for large volumes rather than a performance penalty [S1].

## Subtopics

### [LiteVoxel](4712-litevoxel.md)
LiteVoxel is a self-tuning training framework for sparse-voxel rasterization that addresses edge-dominated gradients, depth-coupled sampling bias, and unstable sparsity updates without adding neural modules or heavy priors. It replaces fixed thresholds and myopic refinement with low-frequency-aware loss reweighting, depth-quantile pruning, and priority-driven subdivision to bound VRAM and improve low-frequency fidelity and boundary stability. It matches SVRaster’s perceptual quality at 40–60% of peak VRAM, with less than 1% loss in PSNR, SSIM, or LPIPS.

### Object-Voxel Set Storage for Time-Varying Data
This variant segments volume data into distinct objects and stores only voxels belonging to objects of interest in RAM, allowing multiple time-steps to be kept in memory simultaneously [S2, unofficial]. Animation phases are stored as separate volume objects (e.g., 12 phases for heart data) [S2, unofficial]. This approach avoids memory bandwidth limitations typical of hardware volume renderers by performing purely software rendering, enabling interactive visualization of animated data from simulations or CT systems [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Provides a major speedup for large volumes by reducing memory bandwidth requirements through sorted storage and reduced per-vertex data size [S1].
*   **Strengths:** Efficient memory usage (6 bytes/voxel); leverages GPU buffer objects; simple rendering loop [S1].
*   **Limitations:** Requires sorting; limited by the number of unique intensity levels (draw calls); theoretical grid size limited by coordinate bit-depth; practical volume size limited by available memory [S1].
*   **When to use:** Large static volumes where intensity levels are discrete or can be binned; hardware supporting `ARB_vertex_buffer_object` [S1].
*   **When not to use:** Highly continuous scalar fields requiring thousands of draw calls; scenes requiring dynamic per-voxel intensity updates without resorting to the buffer [G].

## Background
The method was introduced in the context of multiresolution MIP rendering of large volumetric data accelerated on graphics hardware [S1]. It utilizes the `ARB_vertex_buffer_object` extension to cache data in high-performance graphics memory [S1]. The approach was developed to reduce memory requirements and increase the rate of data transfers for large volumes [S1].

## Sources
[S1] Multiresolution MIP Rendering of Large Volumetric Data Accelerated on Graphics Hardware, https://doi.org/10.2312/vissym/eurovis07/243-250, fetched 2026-10-26
[S2] Distributed Software-Based Volume Visualization in a Virtual Environment, https://doi.org/10.2312/egve/ipt_egve2005/129-140, fetched 2026-10-26 (unofficial)
