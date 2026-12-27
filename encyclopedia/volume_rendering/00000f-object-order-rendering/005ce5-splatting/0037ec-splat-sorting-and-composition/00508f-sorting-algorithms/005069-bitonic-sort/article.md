# Bitonic Sort

Also called: ABisort, Bitonic Sort for GPGPU, GPU Bitonic Sort for Depth Sorting, GPU depth sorting, Govindaraju et al. Bitonic Sort, Particle Sorting (Bitonic Sort)

## Overview
Bitonic Sort is a data-independent network sorting algorithm implemented on the GPU to sort particles or voxels by depth, ensuring correct rendering order for splatting without CPU-GPU data exchange bottlenecks [S1, unofficial][S2]. Unlike Odd-Even Merge Sort, which provides only partial ordering suitable for spread-out frame processing, Bitonic Sort guarantees exact ordering at each frame, making it necessary for applications requiring strict depth coherence [S1, unofficial]. It is chosen over Adaptive Bitonic Sort (ABisort) in some implementations due to library accessibility and ease of adaptation, despite ABisort having potentially better complexity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An array of particles or voxels already transformed into view space on the GPU [S1, unofficial]. The sorting key is the depth value (e.g., voxel value $b$) [S1, unofficial].
*   **Output:** A depth-sorted array of particles or voxels ready for splatting or composition [S1, unofficial][S2].

**Data Structures:**
*   **Texture Storage:** The data is stored in a 2D texture where each texel holds depth and index information [S2].
*   **Multiple Render Targets (MRT):** The implementation uses the MRT extension to store keys and values in separate render targets with a one-to-one correspondence [S1, unofficial]. This allows packing four instances into one RGBA texel [S1, unofficial].
*   **Ping-Pong Buffering:** Sorting steps use a ping-pong strategy between two framebuffers or textures to read from one and write to the other [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** A fragment shader fills the render targets with the depth value as the key and the voxel index as the value [S1, unofficial].
2.  **Row Sorting:** The algorithm sorts the depth values of all rows of the texture simultaneously [S2].
3.  **Recursive Merging:** The rows are merged recursively [S2]. The sequence is divided into two equal subsequences [S2]. One subsequence is sorted ascending, and the other descending [S2]. For all positions $i$, the $i$-th value of the first subsequence is compared with the $i$-th value of the second subsequence, and they are swapped if necessary [S2].
4.  **GPU Implementation Details:**
    *   Compute particle index $i$ from texture coordinates [S3, unofficial].
    *   Determine comparison direction `compare` based on pass, stage, and index $j$ [S3, unofficial].
    *   Calculate partner address `adr = i + compare * uPass` and fetch partner data [S3, unofficial].
    *   Sort based on dot product with half vector: output `self` if `selfProjectedLength * compare < partnerProjectedLength * compare`, else `partner` [S3, unofficial].
5.  **Finalization:** After sorting, another fragment shader fills the Depth-Sorted Voxels Texture from the sorted render targets [S1, unofficial].

**Pseudocode:**
The following pseudocode implements the fragment shader logic for a single pass, following the steps described in the evidence [S3, unofficial]. Standard bitonic direction logic is used for `compare` [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bitonic_sort_shader_pass(i, uPass, uStage, uHalfVector, texture, width, height):
    # Compute linear index from texture coordinates [S3, unofficial]
    # i = x + y * width
    
    # Determine comparison direction based on pass, stage, and index [S3, unofficial]
    # Standard bitonic sort direction logic [G]
    compare = 1 if ((i // uPass) % 2 == 0) else -1
    
    # Calculate partner address [S3, unofficial]
    adr = i + compare * uPass
    
    # Boundary check [G]
    if adr < 0 or adr >= width * height:
        return texture[i // width][i % width]
        
    adr_y = adr // width
    adr_x = adr % width
    
    self_data = texture[i // width][i % width]
    partner_data = texture[adr_y][adr_x]
    
    # Compute projected lengths (scalars) [S3, unofficial]
    selfProjectedLength = dot(self_data, uHalfVector)
    partnerProjectedLength = dot(partner_data, uHalfVector)
    
    # Sort based on dot product with half vector [S3, unofficial]
    if selfProjectedLength * compare < partnerProjectedLength * compare:
        return self_data
    else:
        return partner_data
```

**Parameters:**
*   `uPass`: Current pass number in the sort algorithm [S3, unofficial].
*   `uStage`: Current stage number in the sort algorithm [S3, unofficial].
*   `uHalfVector`: The half-angle vector used for sorting particles [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Data Independence:** Bitonic Sort requires the number of elements to be a power of two [G]. If the number of particles is not a power of two, padding must be added [G].
*   **Precision:** Floating-point depth comparisons may suffer from precision issues in large scenes [G].
*   **Boundary Conditions:** Texture coordinate wrapping and boundary checks must be handled correctly when accessing partner elements [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Performance:** On an NVidia GeForce 7800, Govindaraju's Bitonic Sort is about twice as fast as the best quick sort CPU implementation [S1, unofficial].
*   **Strengths:** Exact ordering at each frame; fully GPU-based, avoiding CPU-GPU data exchange bottlenecks [S1, unofficial][S2].
*   **Limitations:** Data-independent nature means it performs the same number of operations regardless of input order; requires power-of-two data sizes [G].
*   **When to Use:** When exact depth ordering is required for every frame and GPU performance is critical [S1, unofficial].
*   **When Not to Use:** When partial ordering is sufficient (Odd-Even Merge Sort may be preferred) [S1, unofficial].

## Background
Bitonic Sort was originally developed as a parallel sorting algorithm suitable for SIMD architectures [G]. Its GPU implementation was significantly improved by Govindaraju et al. [GRHM05], who introduced cache-efficient memory accesses [S1, unofficial]. This implementation became a standard for GPU-based sorting in graphics applications, particularly for particle systems and volume rendering splatting [S1, unofficial][S2]. Adaptive Bitonic Sort (ABisort) was later designed by Gress and Zachmann [GZ06] to achieve optimal complexity $O((n \log n)/p)$, where $p$ is the number of stream processor units [S1, unofficial].

## Sources
[S1] Image-space sheet-buffered splatting on the GPU, https://openalex.org/W2419486389, fetched 2026-10-27 (unofficial)
[S2] Dense Geometric Flow Visualization, https://doi.org/10.2312/vissym/eurovis05/021-028, fetched 2026-10-26
[S3] GitHub - zk8085454/VolumeParticleShadows: Half angle slicing technique ..., https://github.com/zk8085454/VolumeParticleShadows/, fetched 2026-10-28 (unofficial)
