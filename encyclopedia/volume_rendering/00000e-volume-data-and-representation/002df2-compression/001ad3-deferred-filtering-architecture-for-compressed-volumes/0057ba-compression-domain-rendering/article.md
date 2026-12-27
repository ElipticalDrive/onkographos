# Compression Domain Rendering

Also called: Hardware accelerated texture decoding, On-chip decoding, Render from Compressed Data

## Overview
Compression Domain Rendering is a technique that reconstructs volumetric data on the GPU per-fragment by fetching indices from a compressed RGB index texture, using dependent texture fetches to retrieve difference vectors from codebook textures, and adding them to the mean value [S1, unofficial]. It differs from its siblings by performing this reconstruction directly within the rendering pipeline via hardware-accelerated texture mapping, minimizing data exchange between main memory and GPU memory [S1, unofficial]. Unlike [Stripe-based On-the-fly Decoding](5363-stripe-based-on-the-fly-decoding.md) which partitions data into units for on-the-fly decompression, or [CPU-Based Block Decompression](7197-cpu-based-block-decompression.md) which decompresses blocks on the CPU before transfer, this method keeps the data in compressed format until the final shading stage [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A compressed volumetric dataset represented as a set of 3D textures: an Index Texture ($I$), two dependent Codebook Textures ($C_1, C_2$), an Address Texture ($A$), and a 1D Color/Opacity Table. The original volume is partitioned into blocks (e.g., $4^3$ voxels) [S1, unofficial].
*   **Output:** A 2D framebuffer image with color and opacity values for each fragment.

**Data Structures:**
1.  **Index Texture ($I$):** A 3D texture map where each texel stores an RGB value [S1, unofficial].
    *   **R-component:** The mean value of the corresponding block [S1, unofficial].
    *   **G-component:** Index into Codebook Texture $C_1$ (difference vectors) [S1, unofficial].
    *   **B-component:** Index into Codebook Texture $C_2$ (difference vectors) [S1, unofficial].
    *   *Size:* $1/4$ the original size in every dimension (for $4^3$ blocks) [S1, unofficial].
2.  **Codebook Textures ($C_1, C_2$):** 2D textures storing the difference vectors (codebook entries) indexed by $I$'s G and B components [S1, unofficial].
3.  **Address Texture ($A$):** A 2D texture of the same size as the encoded texel region (e.g., $4^3$) [S1, unofficial]. It stores relative addresses to access particular components within one codeword [S1, unofficial].
    *   **R-component:** Stores 64 different addresses to index $C_1$ [S1, unofficial].
    *   **G-component:** Stores 8 different addresses to index $C_2$. Blocks of $2^3$ adjacent texels are assigned the same address [S1, unofficial].
4.  **Color/Opacity Table:** A 1D dependent texture map mapping scalar values to color and opacity [S1, unofficial].

**Parameters:**
*   **Texture Coordinate Wrap Mode:** `GL_REPEAT` for the index texture $I$ [S1, unofficial].
*   **Address Texture Interpolation:** Nearest neighbor [S1, unofficial].

**Algorithm Steps:**
1.  **Slice the Volume:** Render the 3D index texture $I$ sliced in back-to-front or front-to-back order via planes orthogonal to the viewing direction [S1, unofficial].
2.  **Fetch Index:** For each fragment, fetch the respective texture sample from the index texture $I$ [S1, unofficial].
3.  **Fetch Difference Vectors:**
    *   Use the G-component of $I$ to determine the $s$ texture coordinate for $C_1$ [S1, unofficial].
    *   Use the B-component of $I$ to determine the $s$ texture coordinate for $C_2$ [S1, unofficial].
    *   Use the Address Texture $A$ to determine the $t$ texture coordinate (relative address within the codeword) for both $C_1$ and $C_2$ [S1, unofficial].
    *   Fetch the difference vectors from $C_1$ and $C_2$ using dependent texture fetches [S1, unofficial].
4.  **Reconstruct Scalar Value:** Add the R-component of $I$ (mean value) to the fetched difference information from $C_1$ and $C_2$ to obtain the final scalar value [S1, unofficial].
5.  **Shade:** Map the final scalar value to color and opacity via the 1D dependent texture map (color table) [S1, unofficial].
6.  **Draw:** Draw the color and opacity to the framebuffer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard texture sampling operations
def sample_3d(tex, coords):
    return tex[coords]

def sample_2d(tex, coords):
    return tex[coords]

def sample_1d(tex, coord):
    return tex[coord]

# Coordinate mapping helpers
def map_to_index_texture(fragment_coords, slice_plane):
    # Maps fragment coordinates to the compressed index texture domain.
    # Uses GL_REPEAT wrap mode, so coordinates are taken modulo the texture dimensions.
    return fragment_coords % tex_dimensions(I)

def map_to_address_texture(fragment_coords):
    # Maps fragment coordinates to the address texture domain.
    # The address texture is periodically repeated over the domain.
    return fragment_coords % tex_dimensions(A)

# Fragment Shader Logic for Compression Domain Rendering
# Inputs:
#   I: 3D Texture (Index Texture)
#   C1: 2D Texture (Codebook 1)
#   C2: 2D Texture (Codebook 2)
#   A: 2D Texture (Address Texture)
#   ColorTable: 1D Texture (Color/Opacity Map)
#   ViewDir: Normalized viewing direction vector
#   SlicePlane: Current slice plane coordinate along ViewDir

def render_fragment(fragment_coords, slice_plane):
    # 1. Determine texture coordinates for Index Texture I
    idx_coords = map_to_index_texture(fragment_coords, slice_plane)
    
    # 2. Fetch the index sample
    index_sample = sample_3d(I, idx_coords)
    
    mean_value = index_sample.r
    
    # 3. Determine coordinates for Codebook Textures C1 and C2
    s_c1 = index_sample.g
    s_c2 = index_sample.b
    
    # 4. Determine relative address (t-coordinate) using Address Texture A
    addr_coords = map_to_address_texture(fragment_coords)
    address_sample = sample_2d(A, addr_coords)
    
    t_c1 = address_sample.r # 64 addresses for C1
    t_c2 = address_sample.g # 8 addresses for C2
    
    # 5. Fetch difference vectors from dependent textures
    diff_c1 = sample_2d(C1, (s_c1, t_c1))
    diff_c2 = sample_2d(C2, (s_c2, t_c2))
    
    # 6. Reconstruct scalar value
    reconstructed_scalar = mean_value + diff_c1 + diff_c2
    
    # 7. Map to color and opacity
    color_opacity = sample_1d(ColorTable, reconstructed_scalar)
    
    # 8. Return color and opacity for blending
    return color_opacity
```

**Edge Cases and Pitfalls:**
*   **Performance Loss:** Simultaneous decoding and rendering causes a performance loss of about a factor of 2-3 compared to rendering uncompressed data [S1, unofficial].
*   **Early Termination:** To mitigate performance loss, early shader termination can be used if opacity thresholds are met [S1, unofficial].
*   **Blocky Effects:** If the compression involves disjoint partitions, rendered images may exhibit blocky effects. Overlapping partitions to remove artifacts leads to storage overhead [S2, unofficial].

## Subtopics

### [GPU Decoder with Texture Mapping](1050-gpu-decoder-with-texture-mapping.md)
Reconstructs volumetric data on the GPU by mapping output coordinates to texture memory indices, retrieving codebook vectors via dependent texture fetches, and combining them with mean values. It differs from CPU-based decoding by moving the decoding process to the GPU to minimize data exchange between main memory and GPU memory, leveraging texture hardware for parallel reconstruction of compressed vector-quantized data.

### [Pure Random-Access Decompression](5361-pure-random-access-decompression.md)
Pure Random-Access Decompression is a compression-domain rendering strategy where volumetric data is transmitted to the GPU in compressed form and decompressed on-demand for each individual voxel access during the rendering process. Unlike methods that decompress a full working set into GPU memory before rendering, this approach never fully decompresses the dataset in GPU memory, thereby better exploiting memory bandwidth during transmission. It is distinguished from [Compression Domain Rendering](960-compression-domain-rendering.md) by its lack of pre-fetching or block-based reconstruction; instead, it relies on immediate, spatially independent decompression for every requested sample.

## Operating characteristics
*   **Time Complexity:** The per-fragment cost involves multiple dependent texture fetches (index, codebooks, address, color table). This results in a performance loss of 2-3x compared to uncompressed rendering [S1, unofficial].
*   **Memory Complexity:** The index texture is $1/4$ the size of the original volume in each dimension (for $4^3$ blocks), significantly reducing memory usage compared to the naive scheme [S1, unofficial].
*   **Strengths:** Reduces disk storage and run-time memory requirements. Avoids the long start-up latency of naive decompression schemes [S2, unofficial]. Leverages GPU texture hardware for parallel reconstruction [S1, unofficial][S2, unofficial].
*   **Limitations:** Performance is slower than uncompressed rendering. Quality may suffer if compression artifacts are significant [G]. Blocky effects can occur if partitions are disjoint [S2, unofficial].
*   **When to Use:** When memory bandwidth is a bottleneck and the GPU has efficient texture mapping hardware. Suitable for large datasets where full decompression is not feasible [S2, unofficial].
*   **When Not to Use:** When maximum rendering speed is required and memory is sufficient for uncompressed data [G]. When high fidelity is critical and compression artifacts are unacceptable [G].

## Background
Compression Domain Rendering was developed to address the limitations of naive volume rendering, which requires decompressing the entire dataset before rendering, leading to long start-up latency and high memory usage [S2, unofficial]. Early work by Ning and Hesselink applied vector quantization in the spatial domain to compress the volume and directly rendered the quantized blocks using regular spatial domain volume rendering algorithms [S3, unofficial][S4, unofficial]. Fowler and Yagel developed a lossless volume compression algorithm combining differential pulse-code modulation and Huffman coding, though it was not coupled with rendering [S3, unofficial][S4, unofficial]. Yeo and Liu applied discrete cosine transform based compression on overlapping blocks of data [S3, unofficial][S4, unofficial]. Chiueh et al. applied the 3D Hartley transform to extend JPEG for subcubes, performing frequency domain rendering on subcubes before compositing sub-images in the spatial domain, alleviating lack of attenuation/occlusion in frequency domain rendering [S3, unofficial][S4, unofficial]. Guthe et al. and Sohn and Bajaj used principles from MPEG encoding to render time-varying datasets in the compression domain [S3, unofficial][S4, unofficial]. The specific hardware-accelerated texture decoding method described in [S1, unofficial] utilizes RGB index textures and dependent texture fetches to perform on-chip decoding.

## Sources
[S1] Compression Domain Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Compression_Domain_Volume_Rendering/vis03-vq.pdf, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S5] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
