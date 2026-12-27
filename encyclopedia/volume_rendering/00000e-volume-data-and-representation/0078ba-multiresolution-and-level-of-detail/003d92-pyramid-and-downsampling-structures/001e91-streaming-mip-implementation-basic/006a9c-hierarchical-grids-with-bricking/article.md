# Hierarchical Grids with Bricking

Also called: Mipmaps with bricking

## Overview
Hierarchical grids with bricking is a multi-resolution volume representation that treats the entire pyramid as a virtual texture, allowing direct voxel access via address translation rather than tree traversal [S1]. It differs from octrees by eliminating traversal overhead and from standard hardware mipmaps by supporting varying downsampling ratios between levels, which is essential for anisotropic data [S1].

## How it works
**Inputs:** A 3D volume dataset [S1].
**Outputs:** A multi-resolution pyramid where each resolution level is stored as a grid of fixed-size 3D bricks [S1].

**Data Structures:**
1.  **Brick:** A fixed-size 3D sub-volume partitioning a resolution level [S1].
2.  **Level:** A grid of bricks representing one resolution of the volume [S1].
3.  **Page Table:** A GPU texture (or set of textures) mapping virtual coordinates to physical brick locations [S1]. For extremely large data, a multi-level page table hierarchy can be used [S1].

**Steps:**
1.  **Pyramid Construction:** Generate resolution levels where each level is bricked individually [S1]. Unlike standard hardware mipmaps, the downsampling ratio between consecutive levels can vary to accommodate anisotropic data [S1].
2.  **Virtual Address Space:** The entire hierarchy is treated as a single virtual address space [S1]. Any voxel at any resolution is identified by a virtual coordinate [S1].
3.  **Address Translation:** The virtual coordinate is translated to a physical memory location using the page table(s) [S1]. The page table texture stores the physical location of the brick containing the requested voxel [S1]. On GPUs, this translation is performed via GPU texture lookups [S1].
4.  **Rendering:** During ray casting, the renderer samples the virtual texture [S1]. The hardware or shader performs the address translation to fetch the appropriate brick and voxel value [S1].

**Parameters:**
*   **Brick Size:** Not given in the sources.
*   **Downsampling Ratio:** Can vary per level [S1].

**Edge Cases and Pitfalls:**
*   **Interpolation Artifacts:** Transitions between different resolution levels can introduce visual artifacts [S1]. Methods must handle correct interpolation between different resolution levels [S1].
*   **Anisotropy:** Standard hardware mipmaps enforce uniform downsampling, which fails for anisotropic data [S1]. This method allows varying ratios to mitigate this [S1].

## Subtopics

### [Brick-based Volume Pyramid Viewer](24933-brick-based-volume-pyramid-viewer.md)
A WebGL2 technique that streams a server-side multi-resolution pyramid of fixed-size 3D bricks to a client, using a texture atlas and page table to select the finest level of detail that fits in the atlas. It differs from NiiVue by using a custom brick-based pyramid with server-side mean downsampling and WebGL2 texture atlas rendering.

## Operating characteristics
*   **Time Complexity:** Address translation is performed via GPU texture lookups, avoiding tree traversal overhead [S1].
*   **Memory Complexity:** Storage consists of the bricked data at each resolution level and the page table textures mapping virtual to physical addresses [S1].
*   **Strengths:** No tree traversal overhead; supports varying downsampling ratios for anisotropic data; scalable to extremely large data via multi-level page tables [S1].
*   **Limitations:** Interpolation artifacts at level transitions; requires careful handling of interpolation between bricks of different resolutions [S1].
*   **When to use:** Large-scale volume visualization where traversal overhead is prohibitive or data is anisotropic [S1].
*   **When not to use:** When standard hardware mipmaps are sufficient and data is isotropic [S1].

## Background
The approach contrasts with clipmaps, which assume a restrictive moving window unsuitable for general volume rendering [S1]. Hierarchical grids with bricking have become a powerful alternative to octrees in recent ray-guided volume visualization approaches [S1]. The address translation mechanism was formalized in subsequent works, with specific interpolation techniques detailed in related literature [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
