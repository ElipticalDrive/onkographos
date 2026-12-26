# Wavelet-based Volume Rendering

Also called: Discrete Wavelet Transform (DWT) Volume Rendering, Hierarchical wavelet rendering, Inverse wavelet transform rendering, Multiresolution wavelet rendering, Wavelet Domain Rendering, Wavelet Volume Rendering, Wavelet compression rendering, Wavelet reconstruction

## Overview
Wavelet-based Volume Rendering is a compressed direct volume rendering technique that encodes volumetric data into a multiresolution representation using the Discrete Wavelet Transform (DWT) [S2, S3]. It solves the problem of rendering large volumetric datasets efficiently by allowing on-demand reconstruction of only necessary data blocks, thereby reducing memory bandwidth and storage requirements [S2, S3]. It sets itself apart from sibling methods like [Mipmap Generation](2602-mipmap-generation.md) by preserving spatial locality in the frequency domain, which enables block-wise processing and adaptive resolution selection without the global blurring artifacts associated with simple downsampling [S3].

## How it works
**Inputs:** Original volumetric data grid $V$ of size $N \times N \times N$; Wavelet basis function (e.g., Haar, Daubechies); Compression parameters (quantization threshold, entropy coding method) [S1, unofficial][S3].
**Outputs:** Rendered image; Compressed wavelet coefficient structure [S2].

**Data Structures:**
The data is stored as a hierarchy of coefficients [S3]. For a 3D volume, the DWT decomposes the data into subbands [S3]. At each level $l$, the data is split into approximation coefficients $A_l$ (low-pass in all dimensions) and detail coefficients $D_l^{xyz}$ (high-pass in one or more dimensions) [S3]. Specifically, there are 7 detail subbands per level: $f_{HHH}, f_{HHL}, f_{HLH}, f_{HLL}, f_{LHH}, f_{LHL}, f_{LLH}$ [S3][S5, unofficial]. The structure is typically organized in an octree or brick-based hierarchy where each node contains the coefficients for a specific spatial block at a specific resolution level [S3].

**Steps:**

1.  **Encoding (Compression):**
    1.  **Filtering:** Filter the input data along every data direction (x, y, z) using the chosen wavelet basis [S3]. This separates the data into low-pass and high-pass components [S3].
    2.  **Coefficient Assignment:** Assign low-pass filtered data to approximation coefficients ($A$) and high-pass filtered data to detail coefficients ($D$) [S3].
    3.  **Recursive Decomposition:** Recursively apply the DWT to the approximation coefficients $A$ to generate a multiresolution hierarchy (pyramid) [S3].
    4.  **Quantization (Optional):** If lossy compression is desired, threshold coefficients close to zero to create a sparse representation [S3]. This step determines the error bound [S1, unofficial].
    5.  **Entropy Encoding:** Apply entropy reduction algorithms (e.g., run-length, arithmetic, or Huffman encoding) to the coefficients to reduce data size [S1, unofficial][S3]. Note: Lossless decoding is serial because it requires previous information to make the next decoding decision [S1, unofficial].

2.  **Decoding and Reconstruction (Rendering):**
    1.  **Working Set Selection:** Traverse the multiresolution data structure (e.g., octree) to identify blocks belonging to the current working set based on view-dependent criteria (distance, error tolerance) [S3]. Filter out blocks not in the working set [S2].
    2.  **Decompression:** Decode the selected blocks [S3]. Parameters are decoded sequentially from the entropy coding method back to the wavelet coefficients [S3].
    3.  **Inverse Wavelet Transform (IWT):**
        -   *Block-wise Reconstruction:* Reconstruct a block of voxels by convolving the input coefficients with the wavelet kernel [S5, unofficial]. This is done in three passes (one for each dimension) [S5, unofficial].
        -   *Point-wise/On-the-fly Reconstruction:* For a specific target voxel $(x_0, y_0, z_0)$, find the corresponding coefficient at the coarsest level $k$ by mapping indices: $x_k = \lfloor x_0 / 2^k \rfloor$, $y_k = \lfloor y_0 / 2^k \rfloor$, $z_k = \lfloor z_0 / 2^k \rfloor$ [S5, unofficial]. This voxel lies in the LLL (approximation) region of level $k$ [S5, unofficial].
        -   To reconstruct the voxel, find the corresponding voxels in the other seven detail subbands at level $k$ by adding half the size of the current block dimensions to the indices [S5, unofficial].
        -   Apply the inverse wavelet transformation to these eight sub-cubes to reconstruct a sub-cube of double the size at level $k-1$ [S5, unofficial].
        -   Repeat until level 0 is reached, yielding the voxel value [S5, unofficial].
    4.  **Rendering:** Render the reconstructed voxels using standard volume rendering techniques (e.g., raycasting) [S2].

**Formulas:**
-   **Block-wise Complexity:** The computational cost for one pass of block-wise reconstruction is $mn^3$, where $m$ is the kernel size and $n$ is the dimension size. The total cost for three passes is $3mn^3$ [S5, unofficial].
-   **Efficiency Factor:** The block-wise method is more efficient than point-wise reconstruction ($m^3n^3$) by a factor of $k = \frac{m^3n^3}{3mn^3} = \frac{m^2}{3}$ [S5, unofficial].
-   **On-the-fly Index Mapping:** $x_k = x_0 / 2^k$ (integer division) [S5, unofficial].

**Parameters:**
-   **Wavelet Function:** Determines reversibility [S3]. Reversible wavelets (e.g., Haar, 5-3 integer filter) allow lossless reconstruction; irreversible wavelets (e.g., 9-7) result in lossy approximation [S3].
-   **Kernel Size ($m$):** For Haar wavelet, $m=2$; for Daubechies W6, $m=6$ [S5, unofficial].
-   **Quantization Threshold:** Controls the sparsity and error in lossy compression [S3].

**Edge Cases and Pitfalls:**
-   **Serial Decoding:** Lossless compression decoding is serial, making it difficult to implement efficiently on GPUs [S1, unofficial].
-   **Hierarchical Dependency:** Hierarchical wavelet representations have a decompression dependency where coarser levels must be decoded before finer levels, which can be inefficient [S2, S3].
-   **Redundant Computation:** In block-wise reconstruction, adjacent blocks have redundant computation because the wavelet kernel extends outside the target block boundary by approximately half the kernel length [S5, unofficial].
-   **Memory Access:** Without specific optimizations, whole volumetric data may need to be decompressed in main memory to allow access for parts of the data [S1, unofficial].

## Subtopics

### [Wavelet-based Adaptive Resolution Volume Rendering](1171-wavelet-based-adaptive-resolution-volume-rendering.md)
A parallel rendering technique that reduces reconstruction cost by storing reconstructed data at pre-selected wavelet tree nodes based on available storage resources. It traverses the wavelet tree according to a user-specified error tolerance to identify and decompress data blocks of varying resolutions, which are then rendered in parallel to compose the final image. It sets itself apart from its siblings by explicitly optimizing for parallel load balancing and minimizing run-time communication costs through hierarchical space-filling curve distribution and error-guided bucketization, rather than focusing solely on single-processor memory hierarchy or splatting optimization. Choose it when parallel execution and communication minimization are priorities.

### [Wavelet-based Multiresolution Rendering](1588-wavelet-based-multiresolution-rendering.md)
An interactive rendering method for isosurfaces in a voxel grid that represents the underlying trivariate function as a spline wavelet hierarchy. It enables adaptive, view-dependent selection of level-of-detail by superimposing appropriately weighted basis functions, allowing distant parts of the volume to be rendered at lower resolution to improve performance with minimal visual impact. It distinguishes itself from sibling methods by explicitly combining GPU-accelerated wavelet reconstruction with a view-dependent error metric to selectively activate octree chunks, ensuring continuity by reconstructing necessary neighbors. Choose it for interactive isosurface rendering with view-dependent LOD.

### [Hierarchical Wavelet Transform on Omnitrees](2216-hierarchical-wavelet-transform-on-omnitrees.md)
A compression strategy that transforms nodal omnitree data into wavelet coefficients to enable lossless or lossy compression via pruning and tree restructuring (downsplit). It solves the problem of minimizing storage size for 3D volumetric data by exploiting anisotropic refinement, setting itself apart from isotropic siblings like [Wavelet-based Multiresolution Rendering](1588-wavelet-based-multiresolution-rendering.md) by explicitly defining mathematical basis functions over the omnitree structure to achieve superior approximation rates. Choose it when anisotropic refinement and omnitree structures are used.

### [L2-optimal wavelet splatting](2816-l2-optimal-wavelet-splatting.md)
A volume rendering technique that decomposes volume data into a wavelet pyramid representation in the spline domain and computes splats via an orthogonal projection operator using least-squares approximation on an adaptive multiresolution grid. It sets itself apart from standard interpolation-based wavelet splatting (such as [Wavelet-based Multiresolution Rendering](1588-wavelet-based-multiresolution-rendering.md)) by ensuring the smallest possible approximation error for a given sampling step size and by adapting the grid resolution to the basis function size, which yields significant performance gains at coarse scales. Choose it when minimizing approximation error and adapting grid resolution to basis function size is required.

### Point-wise Inverse Discrete Wavelet Transform (PW-IDWT) via Generalized Projection
The Point-wise Inverse Discrete Wavelet Transform (PW-IDWT) via Generalized Projection (GP) reconstructs a single signal sample (or a set of samples) from a wavelet decomposition by determining the minimal set of subband coefficients required. It solves the problem of identifying which coefficients at a coarser level contribute to a specific sample at a finer level during synthesis, exploiting the recursive nature of the lifting scheme. Unlike methods that decode entire subbands, this approach calculates the exact Generalized Projection of a sample into the transformed domain, minimizing the number of subband images to decode. It builds on [Wavelet-based Volume Rendering](1052-wavelet-based-volume-rendering.md) by providing an efficient, sample-specific inverse transform mechanism [G]. Choose it for sample-specific reconstruction minimizing subband decoding.

### Block-wise Wavelet Reconstruction
A reconstruction method that processes wavelet coefficients in blocks rather than point-wise to reduce redundant computation during volume rendering [S5, unofficial]. It reconstructs a block of voxels along the z dimension by convolving the input with a wavelet kernel of size $m$ row by row, performing three passes (one for each dimension) to complete the reconstruction [S5, unofficial]. The computational cost for one pass is $mn^3$, where $m$ is the kernel size and $n$ is the dimension size. Total cost for three passes is $3mn^3$. Point-wise cost is $m^3n^3$. The efficiency factor is $k = m^2/3$ [S5, unofficial]. For Haar wavelet, $m=2$; for Daubechies W6, $m=6$ [S5, unofficial]. A pitfall is that adjacent blocks have redundant computation because the wavelet kernel extends outside the target block boundary by approximately half the kernel length [S5, unofficial].

### On-the-fly Voxel Reconstruction
A method to reconstruct voxel values on-the-fly from wavelet coefficients during rendering, avoiding pre-computation of the entire volume [S5, unofficial]. Given a wavelet coefficient with $k$ levels and a target voxel $(x_0, y_0, z_0)$, it finds the voxel from level $k$ by mapping indices $x_k, y_k, z_k$ by dividing $x_0, y_0, z_0$ by $2^k$ [S5, unofficial]. It finds the corresponding voxel in the other seven regions of the decomposed data (fHHH, fLLH, etc.) by adding half the size of the level $k$ dimensions to the indices [S5, unofficial]. It applies the inverse wavelet transformation to these eight sub-cubes to reconstruct a new sub-cube with size doubled in each axis, repeating until level 0 is reached [S5, unofficial].

### Wavelet Splatting Method 1
A wavelet-based volume rendering method with slower complexity decay compared to Method 2 [S6]. Time complexity Op1 decays with a factor of $2^j$ per scale $j$ [S6]. It is slower than Method 2, with Op2 decaying with up to $2^{3j}$ per scale $j$ whereas Op1 decays with only $2^j$ [S6].

### EZW-3-D
A 3-D wavelet-based coding algorithm used for comparison, including a context-modeling variant (3-D CB-EZW) [S7]. On MR-MRI data, 3-D CB-EZW achieved 2.285 bit/voxel (integer 5-3 filter) and 2.195 bit/voxel (two-level integer transform with (1,1) filter) [S7].

## Operating characteristics
**Time and Memory Complexity:**
- Encoding: $O(N^3)$ for the initial transform, followed by entropy coding [S2].
- Decoding/Rendering: Depends on the working set size [S2]. Block-wise reconstruction is $O(mn^3)$ per block, which is $m^2/3$ times faster than point-wise reconstruction [S5, unofficial].
- Memory: Significantly reduced compared to raw data due to compression. The size depends on the wavelet choice and quantization [S3].

**Measured Performance:**
- Implementations on NVIDIA GeForce Ti4600 GPU achieved nearly interactive rendering speeds [S1, unofficial].
- Complexity of Method 2 in wavelet splatting decays with up to $2^{3j}$ per scale $j$, while Method 1 decays with $2^j$ [S6].

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Efficient compression, support for multiresolution rendering, spatial locality preservation [S3].
- **Limitations:** Serial nature of lossless decoding makes GPU implementation difficult [S1, unofficial]. Hierarchical decompression dependency can be inefficient [S2, S3]. Redundant computation in block-wise reconstruction at boundaries [S5, unofficial].

**When to use it and when not:**
- Use when dealing with large volumetric datasets requiring compression and multiresolution rendering [S2, S3].
- Avoid when lossless compression is strictly required and GPU acceleration is critical, due to the serial decoding bottleneck [S1, unofficial].

## Background
Wavelet-based volume rendering was introduced for compressed volume rendering by Muraki in 1993 [S3]. This triggered a great many follow-up works [Wes94, GEA96, GLDH97, LGK97, IP99, Rod99, KS99, NS01, GWGS02, LLYM04, WSKW05, WQ05, She06, KLW*08, WM08] [S3]. The work of Westermann et al. [Wes94] indicated that the wavelet transform is particularly suited for multiresolution volume visualization [S3]. Guthe et al. [GWGS02] created a block-wise hierarchical decomposition (octree) of volume data followed by an entropy encoding of wavelet coefficients, introducing priority-based decompression using block caching and projective classification during rendering [S3]. This approach is currently shared by many compressed rendering systems [S3]. The method is used in frameworks like WTSP (Wavelet-based Time-Space Partitioning) tree for large-scale time-varying data visualization on PC clusters [S1, unofficial]. It was also implemented by Lamas-Rodriguez et al. [LRAH13] based on Ihm and Park's classic wavelet-based renderer [IP99] [S2].

## Sources
[S1] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S2] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S4] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S5] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S6] PDF Wavelet Projections for Volume Rendering, https://bigwww.epfl.ch/publications/horbelt9901.pdf, fetched 2026-10-28
[S7] Three-dimensional encoding/two-dimensional decoding of medical data, https://doi.org/10.1109/tmi.2003.809689, fetched 2026-10-26
