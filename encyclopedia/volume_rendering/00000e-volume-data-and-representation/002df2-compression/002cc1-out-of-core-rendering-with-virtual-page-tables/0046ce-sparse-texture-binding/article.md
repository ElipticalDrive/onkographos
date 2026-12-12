# Sparse Texture Binding

Also called: Hardware Page Tables, Hardware-managed page tables for sparse volumes, Partially resident textures, Virtual texturing (GPU hardware)

## Overview
Sparse Texture Binding is a technique that leverages graphics API extensions (such as OpenGL `GL_ARB_sparse_texture` or Vulkan `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT`) to allow the GPU hardware to manage page tables and physical storage for textures [S1][S3, unofficial]. It decouples the virtual volume size from the physical memory footprint by allocating physical pages only for subregions actively being sampled [S2]. This method sets itself apart from software-managed virtual texturing [Virtual Multi-Resolution Volume with Page Table Hierarchy](16071-virtual-multi-resolution-volume-with-page-table-hierarchy.md) by offloading address translation and page table management to the GPU hardware texture unit, reducing CPU overhead and simplifying the rendering pipeline [S1][S3, unofficial].

## How it works
Sparse Texture Binding operates by defining a virtual texture space that may exceed available GPU memory, mapping it to a smaller set of physical pages resident in VRAM. The GPU hardware handles the translation from virtual coordinates to physical addresses during texture sampling [S2].

### Inputs and Outputs
*   **Inputs:**
    *   Virtual volume dimensions ($W_v, H_v, D_v$).
    *   Brick size ($B$), defining the granularity of page allocation [S4].
    *   Sparse texture resource created with residency flags (e.g., `GL_TEXTURE_SPARSE` or `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT`) [S1][S3, unofficial].
    *   Page table entries mapping virtual brick indices to physical memory pointers [S3, unofficial].
*   **Outputs:**
    *   Rendered image using only resident data.
    *   Missing data handled via shader logic (e.g., transparency or fallback values) [S3, unofficial].

### Data Structures
The hardware maintains an internal page table. The software must populate this table or use the API to bind physical pages to virtual regions.

1.  **Virtual Address:** A coordinate $(x, y, z)$ in the virtual volume space.
2.  **Brick Index:** The virtual address is divided by the brick size $B$ to determine the page index:
    $$ P_x = \lfloor x / B \rfloor, \quad P_y = \lfloor y / B \rfloor, \quad P_z = \lfloor z / B \rfloor $$
3.  **Page Table Entry (PTE):** Maps a virtual brick index $(P_x, P_y, P_z)$ to a physical memory block. If the brick is not resident, the PTE indicates non-residency [S3, unofficial].

### Steps
1.  **Texture Creation:** Create a sparse texture object with dimensions matching the virtual volume. The texture is initially empty (no physical storage) [S1][S3, unofficial].
2.  **Page Allocation:** For each brick of data to be rendered, allocate physical memory pages on the GPU [S2].
3.  **Binding:** Bind the allocated physical pages to the corresponding virtual brick indices in the sparse texture. This updates the hardware page table [S1][S3, unofficial].
4.  **Rendering:**
    *   The fragment shader samples the sparse texture [S3, unofficial].
    *   The GPU hardware performs virtual-to-physical address translation [S2].
    *   If the requested brick is resident, the hardware returns the data [S3, unofficial].
    *   If the requested brick is not resident, the hardware returns a default value (often 0 or transparent) or triggers a page fault if supported (though current hardware often lacks automatic fault handling) [S1][S3, unofficial].
5.  **Residency Query (Optional):** The fragment shader can query page residency status to decide how to handle missing pages (e.g., blending with background or skipping) [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
virtual_width = 32000
virtual_height = 32000
virtual_depth = 4000
brick_size = 64  # Device dependent, typically larger than block size [S4]

# 1. Create Sparse Texture
# OpenGL: glCreateTextures with GL_TEXTURE_SPARSE
# Vulkan: vkCreateImage with VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
texture = create_sparse_texture(virtual_width, virtual_height, virtual_depth)

# 2. Load and Bind Bricks
# Assume 'data_bricks' is a list of (x, y, z, data) tuples for occupied regions
for brick in data_bricks:
    # Calculate virtual brick coordinates
    bx = brick.x // brick_size
    by = brick.y // brick_size
    bz = brick.z // brick_size
    
    # Allocate physical memory for this brick
    physical_page = allocate_gpu_memory(brick_size^3 * voxel_size)
    
    # Copy data to physical page
    copy_to_gpu(physical_page, brick.data)
    
    # Bind physical page to virtual brick index
    # OpenGL: glTexPageCommitmentARB or glTexBuffer
    # Vulkan: vkBindImageMemory2 with sparse binding
    bind_sparse_page(texture, bx, by, bz, physical_page)

# 3. Rendering Loop
for each frame:
    # Set up ray casting or volume rendering shader
    # The shader samples texture at virtual coordinates
    color = sample_sparse_texture(texture, ray_origin, ray_direction)
    # Hardware handles translation; if page missing, returns default/transparent
    render(color)
```

### Parameters and Typical Values
*   **Brick Size:** Device dependent. Must be larger than the block size used for occupancy/distance maps [S4]. Typical values depend on GPU architecture but are often powers of 2 (e.g., 64, 128, 256 voxels per side) [S4].
*   **Maximum Texture Size:** Limited by hardware. Common limits are 32k for 2D and 16k for 3D dimensions [S1][S3, unofficial].

### Edge Cases and Pitfalls
*   **Size Limits:** Current hardware limits partially resident textures to 16K pixels/voxels in 3D and 32K in 2D [S1][S3, unofficial]. Volumes exceeding this require tiling or multi-level page tables [S3, unofficial].
*   **No Automatic Page Faults:** Most current hardware does not support automatic page fault handling. The application must ensure pages are bound before sampling, or handle missing data in the shader [S1].
*   **Performance with Translucency:** Highly translucent rendering on sparse images can result in low frame rates due to the large number of texture samples required for occupied space. For example, opaque rendering of a 'pig heart' image achieved 157 fps, while translucent rendering dropped to 7 fps [S4].

## Subtopics

### Virtual Texturing
Virtual texturing is the conceptual precursor to hardware sparse binding, applying CPU virtual memory concepts to 2D/3D texture space [S3, unofficial]. It defines a virtual image extent, decomposes it into pages, stores the working set in a cache texture, and uses a software-managed page table to map virtual to physical pages [S3, unofficial]. Concepts were introduced by Kraus and Ertl (2002) and Hadwiger et al. (2005) [S3, unofficial]. Hardware Virtual Textures implement this via OpenGL `ARB_sparse_texture` and Vulkan `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` [S3, unofficial]. CUDA supports similar concepts via unified memory but only for global memory, not textures [S3, unofficial].

### Sparse Partially-Resident Image Storage
This variant specifically utilizes Vulkan's sparse partially-resident image functionality to store only occupied bricks on the GPU, enabling rendering of large-scale sparse images that do not fit in VRAM [S4]. It uses device-dependent brick sizes much larger than occupancy map blocks [S4]. Performance overhead is less than 1% frame rate reduction, and memory reduction can be significant (e.g., ~11GB to ~7.5GB for a 'pig heart' image) [S4].

## Operating characteristics
*   **Time Complexity:** Address translation is $O(1)$ in hardware [S2]. Rendering time depends on the number of resident bricks sampled and the transfer function complexity [S4].
*   **Memory Complexity:** Memory usage is proportional to the number of resident bricks, not the total virtual volume size [S2].
*   **Measured Performance:** On an NVIDIA GeForce GTX 1070, sparse binding introduced less than 1% frame rate reduction compared to dense storage for tested images [S4]. However, translucent rendering can suffer significant performance drops (e.g., 157 fps opaque vs 7 fps translucent for 'pig heart') due to extensive sampling [S4].
*   **Strengths:** Lossless hardware-level solution [S2]; decouples virtual size from physical memory [S2]; reduces CPU overhead by offloading page table management to GPU [S1].
*   **Limitations:** Hardware size limits (16K/32K) [S1][S3, unofficial]; no automatic page fault handling [S1]; performance degradation with high translucency [S4].
*   **When to Use:** Ideal for large-scale sparse volumes where the active working set fits in VRAM and automatic page faulting is not required [S1, S4]. Not suitable for volumes exceeding hardware texture size limits without tiling [S3, unofficial].

## Background
Sparse Texture Binding originated from the need to render large-scale volumes that exceed GPU memory. Early approaches used software-managed virtual texturing [S1]. Hardware support was introduced via OpenGL extensions `GL_ARB_sparse_texture` and `GL_ARB_sparse_texture2` [S3, unofficial], and later standardized in Vulkan with `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` [S3, unofficial]. The concept builds on CPU virtual memory principles, adapted for GPU texture units [S3, unofficial]. It has been successfully integrated into game engines and scientific visualization tools [S1, S4].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] A Hybrid CPU-GPU Approach for Memory-Efficient Volume Rendering of Medical Image Data, https://doi.org/10.24132/csrn.2026-d53, fetched 2026-10-26
[S3] GPU-Based Large-Scale Scientific Visualization, https://johanna-b.github.io/LargeSciVis2018/slides/LargeScaleVisualization_Architectures.pdf, fetched 2026-10-29 (unofficial)
[S4] Accelerated Volume Rendering with Chebyshev Distance Maps, https://doi.org/10.1145/3355088.3365164, fetched 2026-11-06
