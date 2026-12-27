# Wavelet-based Volume Rendering

Also called: Compression Domain Volume Rendering, Guthe et al. wavelet rendering, Rendering on compressed domain, Wavelet Domain Rendering, Wavelet Volume Rendering, Wavelet pyramid rendering

## Overview
Wavelet-based Volume Rendering is a technique for visualizing large volumetric datasets that exceed available video or main memory by storing data in a compressed, hierarchical wavelet representation [S3, S4]. It solves the memory bottleneck by decompressing only the necessary data blocks on-the-fly during rendering, leveraging the sparsity of wavelet coefficients to achieve high compression ratios without full global reprojection [S4][S9, book]. It sets itself apart from spatial hierarchy methods like [Bricking](2775-window-level-volume-raycasting-with-bricking.md) by operating in the frequency domain, allowing for error-bounded lossy compression and adaptive resolution selection based on local signal variance rather than just geometric distance [S4][S9, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $f(x,y,z)$, typically stored as a compressed bitstream of wavelet coefficients.
*   **Output:** A 2D image intensity $I$ for each pixel, computed via the volume rendering integral.

**Data Structures:**
The data is organized in a multiresolution hierarchy, often an octree or block-wise decomposition [S7]. Each node in the hierarchy corresponds to a spatial block and contains:
1.  **Approximation Coefficients ($S_k^j$):** Low-pass filtered data representing the coarse average of the block at level $j$ [S7].
2.  **Detail Coefficients ($D_k^j$):** High-pass filtered data representing the difference between level $j$ and $j+1$ [S7].
3.  **Compression status:** Encoding method (e.g., Huffman/RLE/Rice coding) and lossless/lossy flag [S7].

**Mathematical Foundation:**
The volume rendering integral is defined as [S4]:
$$I(t_0, t_1) = \int_{t=t_0}^{t_1} q(t) e^{-\int_{s=t_0}^t \sigma(s) ds} dt$$
where $\sigma(s)$ is attenuation and $q(t)$ is the source term [S4].

The wavelet decomposition projects the function $f(x)$ into approximation space $V_j$ and difference space $W_j$ [S4]:
$$P^j f(x) = \sum_k S_k^j \Phi_k^j(x)$$
$$Q^j f(x) = \sum_k D_k^j \Psi_k^j(x)$$
Coefficients are computed via inner products with dual basis functions [S4]:
$$S_k^j = \langle f(y), \tilde{\Phi}_k^j(y) \rangle, \quad D_k^j = \langle f(y), \tilde{\Psi}_k^j(y) \rangle$$
The original signal is reconstructed locally [S4]:
$$f(x) = \sum_{j,k} D_k^j \Psi_k^j(x)$$
The vanishing moments $p$ of the wavelet determine how many polynomial degrees are reproduced without error in approximation spaces, influencing sparsity [S4]:
$$\langle x^n \rangle_{\Psi} = \int_{-\infty}^{\infty} \Psi(x) x^n dx \quad n = 0, \dots, p-1$$

**Algorithm Steps:**

1.  **Encoding (Pre-processing):**
    *   Apply 3D Discrete Wavelet Transform (DWT) to the volume data [S2, unofficial][S7].
    *   Filter data along each dimension to separate low-pass (approximation) and high-pass (detail) components [S7].
    *   Recursively process approximation coefficients for multilevel decomposition [S7].
    *   Threshold detail coefficients $D_k^j$ close to zero to exploit sparsity, neglecting those below a predefined error tolerance [S4, S7].
    *   Apply entropy reduction (e.g., run-length, Huffman, or Rice coding) to the coefficients [S2, unofficial][S7].

2.  **Rendering Loop (Per Frame):**
    *   **Ray Casting:** For each pixel, cast a ray through the volume [G].
    *   **LOD Selection:** Determine the required resolution for the current ray segment based on screen space error and local data variance [S9, book].
    *   **Working Set Filtering:** Traverse the multiresolution structure to select blocks belonging to the working set [S6].
    *   **Decompression:**
        *   Decode the compressed data using inverse transformation [S2, unofficial][S7].
        *   *Note:* Lossless compression decoding is serial because it requires previous information to make the next decoding decision, making it difficult to implement on GPU [S2, unofficial]. Hierarchical wavelet representations typically have a hierarchical decompression dependency [S6, S7].
    *   **Integration:** Evaluate the volume rendering integral using the reconstructed voxel values or directly using wavelet coefficients if the method supports wavelet-space integration [S4].
    *   **Caching:** Cache decompressed blocks for subsequent frames to amortize decompression cost [S3][S9, book].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wavelet_volume_rendering(volume_data, camera, frame_buffer, threshold, wavelet_tree, compressed_stream):
    # Pre-processing (Offline) is skipped here as tree/stream are passed as arguments
    # Rendering Loop
    for pixel in frame_buffer:
        # Cast ray through volume [G]
        ray_origin, ray_direction = compute_ray(camera, pixel)
        accumulated_color = [0.0, 0.0, 0.0]
        accumulated_opacity = 0.0
        
        # Traverse ray through wavelet hierarchy
        blocks_on_ray = filter_blocks_by_ray(ray_origin, ray_direction, wavelet_tree)
        
        for block in blocks_on_ray:
            # Decompress on-the-fly
            block_data = decode_compressed_block(block, compressed_stream)
            
            # Reconstruct voxels for this block using Inverse DWT
            voxels = inverse_wavelet_transform(block_data)
            
            # Sample voxels along ray segment within block
            t_start, t_end = compute_ray_block_intersection(ray_origin, ray_direction, block)
            step_size = (t_end - t_start) / block.num_samples
            t = t_start
            while t < t_end:
                pos = [ray_origin[i] + ray_direction[i] * t for i in range(3)]
                value = sample_volume(voxels, pos)
                
                # Map value to color/opacity (transfer function)
                color, opacity = apply_transfer_function(value)
                
                # Composite (front-to-back)
                alpha = opacity * (1.0 - accumulated_opacity)
                accumulated_color = [accumulated_color[i] + color[i] * alpha for i in range(3)]
                accumulated_opacity += alpha
                
                t += step_size
                if accumulated_opacity > 0.99:
                    break
        
        frame_buffer[pixel] = accumulated_color

def decompose_3d_wavelet(data):
    # Standard 3D DWT filter bank implementation separating low-pass and high-pass along each axis [S7]
    pass

def compute_error_threshold(data):
    # Standard thresholding based on desired error bounds [S4]
    pass

def compress(tree, threshold):
    # Standard entropy coding (Huffman/RLE/Rice) applied to thresholded coefficients [S2, unofficial][S7]
    pass

def compute_ray(camera, pixel):
    # Standard ray generation from camera projection matrix and pixel coordinates [G]
    pass

def filter_blocks_by_ray(origin, direction, tree):
    # Standard spatial traversal selecting blocks belonging to the working set [S6]
    pass

def decode_compressed_block(block, stream):
    # Standard inverse transformation decoding of compressed coefficients [S2, unofficial][S7]
    pass

def inverse_wavelet_transform(data):
    # Standard Inverse Discrete Wavelet Transform to reconstruct voxel values [S7]
    pass

def compute_ray_block_intersection(origin, direction, block):
    # Standard slab intersection algorithm to find t_start and t_end [G]
    pass

def sample_volume(voxels, pos):
    # Standard trilinear interpolation of voxel values at position pos [G]
    pass

def apply_transfer_function(value):
    # Standard mapping of scalar value to color and opacity using a transfer function [G]
    pass
```

**Parameters:**
*   **Threshold:** Controls lossy compression. A compression ratio of 30:1 can be used without introducing visually noticeable artifacts [S3].
*   **Wavelet Basis:** Choice determines reversibility. Reversible (lossless) vs. Irreversible (lossy) [S7].
*   **Vanishing Moments ($p$):** Number of vanishing moments affects polynomial reproduction and sparsity [S4].

**Edge Cases and Pitfalls:**
*   **Hierarchical Dependency:** Lossless compression decoding is serial because it requires previous information to make the next decoding decision, making it difficult to implement on GPU [S2, unofficial]. Hierarchical wavelet representations typically have a hierarchical decompression dependency [S6, S7].
*   **Boundary Artifacts:** Interpolation between bricks of different resolutions can introduce visual artifacts; careful handling of transitions is required [S1].
*   **Memory Access:** Without specific optimizations, whole volumetric data might need decompression in main memory for random access, unless block-based on-demand decompression is used [S2, unofficial].

## Subtopics

### [Wavelet-based Adaptive Resolution Volume Rendering](1171-wavelet-based-adaptive-resolution-volume-rendering.md)
Parallel technique optimizing load balancing via hierarchical space-filling curves and error-guided bucketization.

### [Wavelet-based Multiresolution Rendering](1588-wavelet-based-multiresolution-rendering.md)
Interactive isosurface rendering using spline wavelet hierarchies and CUDA-based root finding.

### [Hierarchical Wavelet Transform on Omnitrees](2216-hierarchical-wavelet-transform-on-omnitrees.md)
Compression strategy using omnitrees for anisotropic refinement and superior approximation rates.

### [L2-optimal wavelet splatting](2816-l2-optimal-wavelet-splatting.md)
Projects volume by accumulating scaled wavelet basis functions on an adaptive grid using least-squares approximation.

### [Wavelet Splatting Method 1](2848-wavelet-splatting-method-1.md)
Baseline wavelet splatting with slower operational decay rate per scale.

### [Wavelet-Based Adaptive Grid Volume Rendering](15663-wavelet-based-adaptive-grid-volume-rendering.md)
Visualizes data on adaptive meshes directly in wavelet space, suitable for time-dependent data.

### [Wavelet-space Volume Rendering with Newton-Cotes Quadrature](23728-wavelet-space-volume-rendering-with-newton-cotes-quadrature.md)
Integrates the rendering equation directly in the wavelet coefficient domain using Newton-Cotes rules.

### [Multiresolution B-Spline Volume Rendering](23729-multiresolution-b-spline-volume-rendering.md)
Uses cardinal B-spline basis functions and a two-level linked list for LOD control.

### [On-the-fly Reconstruction](23764-on-the-fly-reconstruction.md)
Computes voxel values directly from coefficients during rendering to avoid storing full grids.

### EZW-3-D
A 3-D wavelet-based coding algorithm used for comparison, including a context-modeling variant (3-D CB-EZW) [S10]. On MR-MRI data, 3-D CB-EZW achieved 2.285 bit/voxel (integer 5-3 filter) and 2.195 bit/voxel (two-level integer transform with (1,1) filter) [S10].

### Westermann lossy wavelet projection
A lossy wavelet projection scheme applied directly to the scalar field to speed up volume rendering integral calculation while maintaining accurate error bounds and reducing memory requirements [S11]. If separable bases are used, it can be applied directly to higher dimensional scalar fields [S11].

## Operating characteristics
*   **Time Complexity:** Encoding is $O(N)$ for $N$ voxels using the pyramid algorithm [S4]. Rendering complexity depends on the number of active blocks and their resolution [G].
*   **Memory Complexity:** Significantly reduced compared to raw voxel storage. A compression ratio of 30:1 can be used without introducing visually noticeable artifacts [S3].
*   **Measured Performance:** Interactive rendering of the 39 GB Visible Human female dataset was achieved on a single 2 GHz Pentium 4 PC with an nVidia GeForce 4, using run-length Huffman coding with a decompression rate of ~50 MB/s [S3].
*   **Strengths:** Handles datasets larger than main memory [S3]. Allows lossy compression with error bounds [S4]. Exploits sparsity in homogeneous areas [S9, book].
*   **Limitations:** Lossless compression decoding is serial because it requires previous information to make the next decoding decision, making it difficult to implement on GPU [S2, unofficial]. Hierarchical wavelet representations typically have a hierarchical decompression dependency [S6, S7].
*   **When to use:** Large static or time-varying volumes where memory is a constraint and interactive frame rates are needed [S3, S6].
*   **When not to use:** When lossless reconstruction is strictly required and entropy coding serializes performance, or when the data lacks sparsity in the wavelet domain [G].

## Background
*   **Origin:** Muraki [Mur93] first applied wavelet transforms to volumetric data sets [S5, S8, unofficial]. Westermann [Wes94] combined volume rendering with wavelet-based compression [S5, S8, unofficial].
*   **Development:** Gross et al. [71] found an approximate solution for the volume rendering equation using orthonormal wavelet functions [S5, S8, unofficial]. Guthe and Strasser [74] introduced pre-computed hierarchical representations with on-the-fly decompression for interactive rendering on texture mapping hardware [S1][S5, unofficial][S9, book].
*   **Usage:** Used in frameworks like WTSP (Wavelet-based Time-Space Partitioning) for large-scale time-varying data [S2, unofficial][S6]. Implemented in classic renderers like Ihm and Park's [IP99] [S6].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S3] Recent advances in hardware-accelerated volume rendering, https://doi.org/10.1016/s0097-8493(03)00146-8, fetched 2026-10-26
[S4] Compression domain rendering of time-resolved volume data, https://ieeexplore.ieee.org/document/480809/, fetched 2026-10-29
[S5] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S6] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S7] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S8] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S9] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S10] Three-dimensional encoding/two-dimensional decoding of medical data, https://doi.org/10.1109/tmi.2003.809689, fetched 2026-10-26
[S11] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
