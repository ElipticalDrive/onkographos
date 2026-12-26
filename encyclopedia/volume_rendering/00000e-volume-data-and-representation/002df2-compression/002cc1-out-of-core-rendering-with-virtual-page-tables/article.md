# Out-of-Core Rendering with Virtual Page Tables

Also called: Virtual Page Table Out-of-Core

## Overview
Out-of-core rendering with virtual page tables is a technique for visualizing volume datasets that exceed the capacity of GPU and CPU memory by loading only the visible or active "bricks" (sub-volumes) on demand [S1, unofficial][S2]. It solves the memory bottleneck of large-scale simulations by maintaining a virtual address space that maps voxel requests to physical GPU memory pages via a dynamically updated page table texture [S2][S4, unofficial]. Unlike in-core methods that require the entire dataset to reside in memory, this approach minimizes CPU-GPU communication bottlenecks by managing the caching system entirely on the GPU, allowing interactive navigation of data far larger than the available VRAM [S4, unofficial].

## How it works
The method operates by decoupling the logical volume structure from physical storage, using a page table to track which bricks are resident in the GPU cache [S2].

**Inputs and Outputs:**
*   **Input:** A preprocessed volume dataset organized into bricks (typically $64^3$ voxels per brick, resulting in ~4-1 MB per brick [S4, unofficial]), often mipmapped to support Level of Detail (LOD) [S5, unofficial].
*   **Output:** Rendered image from the GPU, with the page table texture and cache texture updated to reflect the current working set [S2].

**Data Structures:**
1.  **Page Table Texture:** A 2D or 3D texture acting as the virtual address table [S2]. Each entry in a single array [S3] manages a physical page, which may include multiple pages depending on the LOD level [S3]. It stores the physical GPU memory address (or cache index) of the brick if loaded, and a flag indicating its mapped state (Mapped/Not Mapped) [S2][S3][S4, unofficial].
2.  **Cache Texture:** The physical storage in GPU memory holding the actual voxel data for the currently loaded bricks [S2].
3.  **Addressing Data Structure (BFAT):** A GPU-resident structure that maps voxel coordinates to page table entries [S4, unofficial]. It handles the translation from logical voxel coordinates (including time steps and LOD levels) to the specific page table index [S4, unofficial].

**Numbered Steps:**
1.  **Preprocessing:** The volume is divided into bricks and mipmapped [S5, unofficial]. These bricks are stored on disk or CPU memory.
2.  **Voxel Request:** The rendering application sends a voxel request (3D position, potentially including time step $\gamma$ and LOD level) to the GPU addressing structure [S4, unofficial].
3.  **Address Translation:**
    *   The addressing structure identifies the finest available LOD for the requested time step (e.g., if LOD3 is empty, it selects LOD2) [S4, unofficial].
    *   It calculates the offset in the addressing structure using the time step (Y-axis) and LOD (X-axis) [S4, unofficial].
    *   It locates the brick using a Space-Filling Curve (SFC) index [S4, unofficial].
    *   It checks the corresponding entry in the page table texture for the 3D GPU position and the Mapped/Not Mapped flag [S4, unofficial].
4.  **Cache Check:**
    *   If the data is already in GPU memory (Flag = Mapped), the addressing structure returns the result directly to the application [S4, unofficial].
    *   If the data is not in GPU memory (Flag = Not Mapped), the system proceeds to load it [S4, unofficial].
5.  **Asynchronous Loading:**
    *   The GPU sends an asynchronous request to the CPU to load the required brick from disk (if not already in CPU memory) [S4, unofficial].
    *   The CPU loads the brick and sends it back to the GPU via Zero-Copy communication [S4, unofficial].
6.  **Page Table Update:** The addressing structure updates the state of the cache entry and updates the page table texture to reference the new cache location, marking it as Mapped [S2][S4, unofficial].
7.  **Rendering:** The rendering engine receives tasks and samples data uploaded to the GPU with dynamic requests throughout the visualization process [S5, unofficial].

**Formulas and Parameters:**
*   **Brick Size:** Typically $64^3$ voxels [S4, unofficial].
*   **LOD Thresholds:** Transitions between detail levels are adjusted at run-time based on the used-to-free memory ratio, targeting 50-80% usage [S3].
    *   If usage is outside the 50-80% range, thresholds are moved [S3].
    *   Step size increases by 1% after successive similar adjustments or decreases by 1% if direction changes quickly [S3].
*   **Working Set Determination:**
    *   For **isosurface ray-casting**: The working set consists of pages (bricks) potentially intersected by the iso-surface [S2].
    *   For **direct volume rendering**: The working set is determined by the transfer function, identifying active bricks based on opacity/value thresholds [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global structures representing GPU memory
PAGE_TABLE = [None] * (MAX_TIME_STEPS * MAX_LODS)
CACHE_TEXTURE = [None] * MAX_CACHE_SLOTS
FREE_CACHE_INDICES = list(range(MAX_CACHE_SLOTS))

def handle_voxel_request(voxel_pos, time_step, target_lod):
    # 1. Identify finest available LOD
    lod = target_lod
    while lod >= 0 and not lod_exists(time_step, lod):
        lod -= 1
    if lod < 0:
        return None

    # 2. Calculate page table index using LOD and time step [S4, unofficial]
    # BFAT layout: X-axis = LOD, Y-axis = Time step
    page_table_idx = lod * MAX_TIME_STEPS + time_step

    # 3. Check page table texture for GPU position and Mapped/Not Mapped flag [S4, unofficial]
    page_entry = PAGE_TABLE[page_table_idx]

    if page_entry is not None and page_entry.is_mapped:
        # Data is in cache, return result directly [S4, unofficial]
        cache_idx = page_entry.cache_index
        return CACHE_TEXTURE[cache_idx][voxel_pos]
    else:
        # Data is not in GPU memory, trigger load [S4, unofficial]
        # Calculate SFC index for brick location [S4, unofficial]
        sfc_idx = compute_sfc_index(voxel_pos, lod)

        # Asynchronous request to CPU to load data from disk [S4, unofficial]
        send_cpu_load_request(sfc_idx)

        # Wait for Zero-Copy transfer completion [S4, unofficial]
        wait_for_transfer_completion()

        # Update page table and cache entry state [S4, unofficial]
        new_cache_idx = allocate_cache_space()
        PAGE_TABLE[page_table_idx] = {'cache_index': new_cache_idx, 'is_mapped': True}

        return CACHE_TEXTURE[new_cache_idx][voxel_pos]

def update_lod_thresholds(current_usage_ratio, last_direction, current_step):
    # Adjust LOD thresholds to maintain 50-80% memory usage [S3]
    if current_usage_ratio < 0.5:
        # Memory too full, lower LODs
        if last_direction == 'down':
            current_step += 0.01  # Increase step size by 1% after successive similar adjustments
        else:
            current_step -= 0.01  # Decrease step size by 1% if direction changes quickly
        decrease_thresholds(current_step)
        return 'down', current_step
    elif current_usage_ratio > 0.8:
        # Memory too empty, raise LODs
        if last_direction == 'up':
            current_step += 0.01
        else:
            current_step -= 0.01
        increase_thresholds(current_step)
        return 'up', current_step
    return last_direction, current_step

# Helper functions
def lod_exists(time_step, lod):
    # Checks metadata to see if brick data exists for this time step and LOD
    # Not given in the sources.
    return True

def compute_sfc_index(voxel_pos, lod):
    # Maps 3D voxel coordinates to a Space-Filling Curve index at given LOD
    # Standard SFC mapping (e.g., Morton/Z-order) [G]
    x, y, z = voxel_pos
    return (x | (y << 1) | (z << 2))

def send_cpu_load_request(sfc_idx):
    # Triggers asynchronous CPU disk read for the specified brick
    # Not given in the sources.
    pass

def wait_for_transfer_completion():
    # Blocks until Zero-Copy transfer from CPU to GPU completes
    # Not given in the sources.
    pass

def allocate_cache_space():
    # Finds an empty slot in the cache texture using a free list [G]
    if FREE_CACHE_INDICES:
        return FREE_CACHE_INDICES.pop(0)
    return 0

def decrease_thresholds(step):
    # Lowers the LOD transition thresholds
    # Not given in the sources.
    pass

def increase_thresholds(step):
    # Raises the LOD transition thresholds
    # Not given in the sources.
    pass
```

**Edge Cases and Pitfalls:**
*   **Blending:** LOD transitions require both the old and new LOD levels to be in memory simultaneously, necessitating modification of page table entries to support linked pages [S3].
*   **Priority:** LOD transitions and adding linked pages are less urgent than rendering visible pages. The copy budget is limited by staging buffer size and time, so important copies are prioritized and LOD transitions may be delayed to later frames [S3].
*   **Synchronization:** Strict synchronization during frame rendering causes pipeline stalls. Asynchronous task separation is required to speed up data copying [S3].
*   **Early Approaches:** Initial implementations determined the working set independently of view-dependent occlusions, leading to unnecessary data loading [S2].

## Subtopics

### [Out-of-Core Volume Rendering Pipeline](5386-out-of-core-volume-rendering-pipeline.md)
An adaptive, modular architecture for interactive visualization of large-scale 3D temporal multivariate (3D+t+w) gas and fluid datasets. It solves the problem of managing simultaneous multivariate and temporal data access without HPC systems by employing out-of-core brick-based storage and on-demand GPU transfers. Unlike AMR-based bricking approaches, it leverages prestructured datasets to enable parallel brick loading with a shared ID across different variables. It builds on the virtual page table strategy, extending it to handle temporal and multivariate dimensions.

### [Sparse Texture Binding](11857-sparse-texture-binding.md)
A technique leveraging graphics API extensions (e.g., `GL_ARB_sparse_texture`, `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT`) to allow GPU hardware to manage page tables and physical storage for textures. It decouples virtual volume size from physical memory footprint by allocating physical pages only for actively sampled subregions. It differs from software-managed virtual texturing by offloading address translation and page table management to the GPU hardware texture unit, reducing CPU overhead and simplifying the pipeline.

### [Virtual Multi-Resolution Volume with Page Table Hierarchy](16071-virtual-multi-resolution-volume-with-page-table-hierarchy.md)
A virtual memory architecture that replaces explicit tree structures (octrees/kD-trees) with a virtual multi-resolution volume addressed via normalized coordinates and translated to physical cache blocks via a hierarchy of page tables. It differs from the parent method by explicitly defining resolution hierarchy as discrete levels with arbitrary, axis-dependent down-sampling ratios, managed through a recursive page table structure rather than a single flat table. It avoids tree traversal overhead, offering higher efficiency for deep hierarchies where all visible data of a specific resolution are resident in cache.

### Dynamic VRAM Pruning
A memory optimization technique that integrates an intelligent algorithm to prune points that do not lie in the camera's field of view (Frustum Culling) or points hidden behind opaque surfaces (Occlusion Culling) before sending data to CUDA cores, saving VRAM space [S6, unofficial].

### 2D Optimized Rendering
A rendering pipeline optimized for 2D hypertree grid data, offering smoother interaction and significantly reduced video memory usage compared to naive full-scene rendering [S7, unofficial]. On a 3440x1440 screen, the Shock100 dataset achieves 8-20 fps with 1 GB VRAM compared to 2 fps with 4 GB VRAM [S7, unofficial]. Memory is the limiting factor: Shock wave data (~2 GB) requires a 32 GB RAM workstation or 128 GB node, while Mandelbrot data (~200 GB) requires 1-2 Tera-1000-1 supercomputer nodes [S7, unofficial].

### Virtual Memory Sampling
A method using `CreateFileMapping` API with uniformly sampled random coordinates [S8]. Pitfall: Uniformly random coordinate access causes many page faults, leading to high I/O overhead. Comparison: Virtual memory sampling took 12.7 hours to complete 10k training steps, compared to 54 minutes for out-of-core sampling [S8].

## Operating characteristics
*   **Time Complexity:** Depends on the frequency of page faults. If the working set fits in cache, rendering is near real-time [G]. If not, performance is bounded by disk I/O latency and CPU-GPU transfer bandwidth [G].
*   **Memory Complexity:** Scales with the size of the working set (visible/active bricks) rather than the total dataset size [G]. Target usage is 50-80% of available VRAM [S3].
*   **Measured Performance:** Specific benchmarks depend on hardware and dataset. For example, on the Shock100 dataset, optimized rendering achieves 8-20 fps with 1 GB VRAM compared to 2 fps with 4 GB VRAM [S7, unofficial].
*   **Strengths:** Enables interactive visualization of datasets exceeding GPU/CPU capacity; minimizes CPU-GPU communication bottlenecks by managing caching on GPU [S4, unofficial].
*   **Limitations:** Requires preprocessed brick-based storage; early versions ignored view-dependent occlusions; LOD transitions require simultaneous memory for both levels [S1, unofficial][S2][S3].
*   **When to use:** Large-scale volume visualization where the entire dataset cannot fit in memory, and interactive navigation is required [G].
*   **When not to use:** Small datasets that fit in memory (overhead of page table management is unnecessary); scenarios requiring strict, low-latency access to all data simultaneously without streaming [G].

## Background
The technique was introduced by [HSSB05] in the context of isosurface ray-casting [S2]. It was later adapted to direct volume rendering by [SHN* 06] and [BHMF08] [S2]. Initially demonstrated for 3D datasets on GPUs [6], it has since been adapted for Adaptive Mesh Refinement (AMR) data in 3D + t contexts [S5, unofficial]. The approach differs from in-core methods by using a GPU-managed caching system that handles data exceeding GPU/CPU capacity [S4, unofficial].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S3] Virtual memory for 3D Gaussian Splatting, https://zenodo.org/records/19690968, fetched 2026-10-26
[S4] GPU-based out-of-core architecture for interactive volume visualization of AMR time series., https://www.youtube.com/watch?v=pbikH-Rd9hI, fetched 2026-10-27 (unofficial)
[S5] Towards Scalable Out-of-Core Volume Rendering for High- ..., https://hal.science/hal-05141659v1/file/1030-file-i7.pdf, fetched 2026-10-30 (unofficial)
[S6] Optimizing Real-Time Neural Radiance Fields (NeRF) for Dynamic 3D Scene Rendering on Consumer GPUs, https://doi.org/10.5281/zenodo.21889839, fetched 2026-10-26 (unofficial)
[S7] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
[S8] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
