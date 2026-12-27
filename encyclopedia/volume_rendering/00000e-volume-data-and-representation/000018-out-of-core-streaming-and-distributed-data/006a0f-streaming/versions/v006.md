# Streaming

Also called: Data Streaming, On-the-fly Processing

## Overview
Streaming is a technique where volume data is processed as it becomes available, allowing visualization to begin before the entire dataset is loaded or available [S1]. It solves the latency and memory bottlenecks of loading massive datasets by circumventing the need for full data availability, supporting both pull (request-driven) and push (event-driven) models [S1]. Unlike static out-of-core methods that pre-partition data, streaming dynamically feeds data to the renderer, often enabling interactive visualization of extreme-scale data such as electron microscopy volumes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A data source (file, network stream, simulation output) and a rendering request (view parameters, transfer function) [G].
*   **Output:** A rendered image or visual query result, updated incrementally as data arrives [G].

**Data Structures:**
The core structure is a stream buffer or queue that holds partial data blocks [G]. The specific layout depends on the variant (e.g., byte ranges for NIfTI, blocks for HAVS) [G]. Generally, it involves:
*   A buffer of size $B$ holding the current chunk of voxels [G].
*   Metadata indicating the spatial position (origin, dimensions) of the chunk [G].
*   A state flag indicating if the chunk is complete and ready for compositing [G].

**Steps:**
1.  **Initialize Pipeline:** Set up the rendering engine and define the streaming strategy (pull or push) [S1].
2.  **Fetch Data:** Retrieve the next chunk of data from the source [S1].
    *   In a **pull model**, the renderer requests specific data based on visibility or view frustum [S1].
    *   In a **push model**, the source pushes data to the renderer as it becomes available (e.g., from a simulation or file reader) [S1].
3.  **Process/Render:** Render the incoming chunk, which may involve on-the-fly registration or segmentation if the data is raw [S1].
4.  **Composite:** Integrate the rendered chunk into the final image by alpha compositing the new fragment contributions with the existing color/alpha buffers [G].
5.  **Repeat:** Continue until the dataset is exhausted or the user stops the stream [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Chunk Size:** Determined by memory constraints and I/O efficiency, though specific variants (e.g., NIfTI byte ranges) define it based on image dimensions [S2].
*   **Buffer Depth:** Typically small (1-2) to minimize latency [G].

**Edge Cases and Pitfalls:**
*   **Ordering:** In push models, the order of data arrival must respect the compositing order (e.g., front-to-back) to ensure correct alpha blending [G]. If data arrives out of order, buffering or reordering is required [G].
*   **Source Discontinuity:** If the stream pauses or fails, the renderer must handle missing data gracefully (e.g., by holding the last frame or displaying an error) [G].
*   **Incomplete Data:** Streaming circumvents the need for the entire dataset to be available before visualization starts [S1].

## Subtopics

### [Hardware-Assisted Volume Streaming](2119-hardware-assisted-volume-streaming.md)
Hardware-Assisted Volume Streaming (HAVS) is an irregular volume rendering technique that streams volume data to perform rendering, solving the problem of GPU memory limitations when handling large datasets that exceed available capacity. It distinguishes itself from sibling methods like HAPT by performing more accurate visibility sorting compared to centroid-based sort methods, while avoiding the performance loss associated with repeatedly uploading and downloading large volume chunks to GPU memory. When to choose it: When rendering large irregular volumes on GPUs with limited VRAM and requiring accurate visibility sorting.

### [Bandwidth-based Streaming Interval Calculation](3128-bandwidth-based-streaming-interval-calculation.md)
Bandwidth-based Streaming Interval Calculation is a method to calculate the minimum time interval between data fetches and the number of simulation slices to skip, based on system bandwidth limits to ensure real-time streaming from HDD to GPU. It solves the problem of managing large volumetric datasets that exceed GPU and RAM capacity by calculating a safe skip count ($N_{\text{skip}}$) that accounts for transfer latency and user-defined time multipliers. When to choose it: When streaming simulation data where bandwidth limits dictate fetch intervals.

### [Tide: Trajectory-Adaptive Differential Streaming](10150-tide-trajectory-adaptive-differential-streaming.md)
Tide is a residency-aware data transfer policy for out-of-core volume rendering that reduces PCIe traffic by transferring only changed or non-resident blocks per iteration, rather than retransmitting all visible blocks. It distinguishes itself from naive streaming by maintaining a capacity-bounded resident set and using a scoring mechanism to select which blocks to keep in VRAM, thereby minimizing redundant data movement during smooth camera motion. When to choose it: When camera motion is smooth and minimizing PCIe traffic is critical.

### [Out-Of-Core Techniques](23143-out-of-core-techniques.md)
Out-of-core techniques partition volumetric data and/or computation to process subsets independently, thereby lowering in-core memory requirements when datasets exceed available main memory. Unlike in-core methods, they are designed for batch processing of large sequences and solve the I/O bottleneck inherent in large-scale volume rendering by ensuring only necessary data blocks are loaded. When to choose it: For batch processing of large sequences where I/O bottlenecks must be avoided.

### Uncompressed NIfTI Byte-Range Streaming
Streaming 3D volume data via HTTP byte-range requests without downloading the full file, optimized for specific access patterns [S2]. It requests contiguous byte ranges corresponding to image planes based on volume dimensions ($n_x, n_y, n_z$) and bytes per voxel ($bpv$) [S2].
*   **Axial (k) slice cost:** One contiguous range of $n_x \cdot n_y \cdot bpv$ bytes [S2].
*   **Coronal (j) plane cost:** $n_z$ ranges of $n_x \cdot bpv$ each [S2].
*   **Sagittal (i) plane cost:** $n_y \cdot n_z$ ranges of $bpv$ bytes each [S2].
*   **Pitfalls:** Sagittal access requires $n_y \cdot n_z$ separate range requests, which is impractical due to server multipart range count caps [S2]. Reduced-resolution volumes cannot be fetched via byte ranges without reading the entire file [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Enables interactive visualization of datasets that do not fit in memory and reduces initial latency by allowing rendering of incomplete data [S1].
*   **Limitations:** Requires careful management of data ordering and compositing; performance can be bottlenecked by I/O bandwidth or network latency; complex to implement for irregular data structures [S1].
*   **When to use:** When datasets are too large for in-core rendering, or when data is generated in real-time (e.g., simulations, microscopy) [S1].
*   **When not to use:** When random access to the entire dataset is required for complex global operations (e.g., global illumination, full-volume segmentation) [G].

## Background
Streaming in volume visualization emerged as a solution to the growing size of scientific datasets, particularly in electron microscopy and large-scale simulations [S1]. Early work by Hadwiger et al. [HBJP12] described systems for streaming extreme-scale electron microscopy data for interactive visualization, later extended to include on-the-fly registration and multi-volume visualization [BHAA∗ 13] [S1]. The ConnectomeExplorer framework [BAaK∗ 13] implemented visual queries on top of a large-scale, visualization-driven system using streaming [S1]. Further frameworks, such as the dataflow visualization system by Vo et al. [VOS∗ 10], built on VTK, implemented both push and pull streaming models [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] docs(volume3d): analysis of the three Volume3D render paths and an improvement plan, https://github.com/cornerstonejs/cornerstone3D/pull/2853, fetched 2026-10-26
