# 3D Texture Storage and Sampling


## Overview
3D Texture Storage and Sampling stores volumetric voxel data in a GPU 3D texture resource, leveraging hardware-accelerated caching and interpolation to enable efficient data access by rendering shaders [S1, unofficial][S2, unofficial]. It solves the problem of transferring host-side volumetric representations into device-local memory structures that shaders can efficiently sample [G]. Unlike [Z-order Curve Flattening](4433-z-order-curve-flattening.md), which manually optimizes memory layout for cache locality, this method relies on the GPU's internal texture unit optimizations, which are described as "heavily optimized for data locality using sophisticated methods beyond Z-order curves" [S1, unofficial].

## How it works
**Inputs:**
1. Volumetric dataset (scalar field, e.g., density or material ID) [S2, unofficial][G].
2. Optional auxiliary data: segmentation masks, gradients, or transfer functions [S2, unofficial].
3. Grid dimensions $(D_x, D_y, D_z)$ defining the voxel lattice [G].

**Outputs:**
1. A GPU 3D texture object bound to a texture unit [G].
2. Interpolated values $V(\mathbf{p})$ at arbitrary query positions $\mathbf{p}$ during rendering [G].

**Data Structures:**
* **3D Texture Object:** A hardware-managed resource with dimensions $(D_x, D_y, D_z)$ [G]. The internal memory layout is optimized for spatial locality [S1, unofficial].
* **Voxel Data:** Stored as discrete values. Common formats include 8-bit unsigned integers for material IDs or 32-bit floats for density/pressure [G].
* **Cube Tiling Structure (Specific Variant):** In example-based illustration systems, cube textures are grouped into a grid of $4C \times 4C \times MC$, where $M$ is the number of cube sets and $C$ is the cube side length. Each cube is stored as a volume to allow tri-linear interpolation [S2, unofficial].

**Steps:**
1. **Texture Allocation and Population:** The host-side voxel data is uploaded to the GPU as a 3D texture [S1, unofficial]. The grid dimensions $(D_x, D_y, D_z)$ are passed to the graphics API [G]. The memory layout optimization is explicitly handled by the software implementation rather than automatically by hardware [S1, unofficial].
2. **Coordinate Transformation (Rendering Phase):** For each sample point $\mathbf{p}$ along a ray or slice:
   a. Determine the voxel center coordinates $(i, j, k)$ corresponding to $\mathbf{p}$ [G].
   b. If using cube tiling [S2, unofficial], calculate the cube index from the cube tiling using the voxel center position and a render scale parameter [S2, unofficial].
   c. Calculate the relative position within the cube using the render scale [S2, unofficial].
3. **Sampling:** The GPU texture unit performs tri-linear interpolation to retrieve the value $V(\mathbf{p})$ from the 3D texture [G]. The formula is:
   $$ V(\mathbf{p}) = \sum_{i,j,k \in \{0,1\}} w_i w_j w_k V_{ijk} $$
   where $V_{ijk}$ are the eight corner voxel values and $w_i, w_j, w_k$ are the interpolation weights derived from the fractional part of the coordinates [G].
4. **Post-Sampling Processing (Optional):** If auxiliary data (e.g., segmentation masks) is stored in the same or bound texture units [S2, unofficial]:
   a. Retrieve the segmentation mask for the current position [S2, unofficial].
   b. Use the mask to retrieve a render scale parameter for the object [S2, unofficial].
   c. Apply transfer functions, lighting effects, and silhouette enhancement to the sampled value to calculate the final color [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_3d_texture(texture, voxel_center, render_scale, segmentation_mask):
    # Calculate cube index from cube tiling using voxel center position and render scale [S2, unofficial]
    cube_idx = floor(voxel_center / render_scale)
    # Calculate relative position within the cube [S2, unofficial]
    rel_pos = (voxel_center - cube_idx * render_scale) / render_scale
    # Retrieve color of current position in the cube using relative position [S2, unofficial]
    cube_color = texture.sample_trilinear(rel_pos)
    # Use segmentation mask to retrieve render scale for the object [S2, unofficial]
    scale = segmentation_mask.sample_nearest(voxel_center)
    # Calculate final color using silhouette enhancement, lighting, and transfer functions [S2, unofficial]
    return apply_lighting_and_transfer(cube_color, scale)
```

**Parameters:**
* **Filtering Mode:** Typically `GL_LINEAR` for tri-linear interpolation. `GL_NEAREST` can be used for discrete material IDs [G].
* **Render Scale (Cube Tiling Variant):** A parameter for each cube set corresponding to the voxel numbers in each direction, used to scale the cube textures [S2, unofficial].
* **Boundary Handling:** `GL_CLAMP_TO_EDGE` is standard to prevent sampling artifacts at volume boundaries [G].

**Edge Cases and Pitfalls:**
* **Memory Limits:** Standard 3D textures have maximum dimension limits (e.g., 2048 voxels per dimension on older hardware) [G]. Datasets exceeding these limits require tiling or sparse techniques like [Sparse Volume Texture (SVT)](7011-sparse-volume-texture-svt.md) [G].
* **Sparsity:** 3D textures allocate memory for the entire bounding box, which can be inefficient for sparse data [G].
* **Precision:** Not given in the sources.

## Subtopics

### [Volume Texture Creation](1857-volume-texture-creation.md)
Allocates GPU memory and populates it with volumetric data for efficient sampling. It sets itself apart by focusing on the host-to-device transfer pipeline. Choose it when initializing rendering resources.

### [3D Texture Representation (CPU/GPU Indexing)](2393-3d-texture-representation-cpu-gpu-indexing.md)
Maps voxel grid dimensions directly to texture dimensions, leveraging hardware caching. It sets itself apart by defining the coordinate mapping strategy. Choose it when configuring texture dimensions.

### [PixelFlow Volume Rendering](3443-pixelflow-volume-rendering.md)
Uses 3D textures for on-the-fly Phong lighting calculations in the PixelFlow system. It sets itself apart by replacing precomputed shading with dynamic lighting. Choose it for real-time image-space lighting.

### [Texture Array Sampling with Alpha Discard](3993-texture-array-sampling-with-alpha-discard.md)
Samples 3D texture arrays and discards low-alpha fragments. It sets itself apart by implementing alpha-based fragment rejection. Choose it for rendering transparent volumes.

### [Ambient Occlusion Volume](4341-ambient-occlusion-volume.md)
Stores baked ambient occlusion factors in a 3D texture. It sets itself apart by baking near-field occlusion into the texture. Choose it to avoid runtime occlusion reconstruction.

### [Hardware Volume Rendering Pipeline with Pixel Textures](5641-hardware-volume-rendering-pipeline-with-pixel-textures.md)
Uses 3D textures for classification and shading lookups in fixed-function pipelines. It sets itself apart by relying on fixed-function extensions rather than custom shaders. Choose it for legacy hardware support.

### [3D Transfer Function Texture Layout](5646-3d-transfer-function-texture-layout.md)
Stores multidimensional transfer functions in GPU texture memory. It sets itself apart by keeping lookup tables resident in texture memory. Choose it for complex multi-dimensional transfer functions.

### [Sparse Volume Texture (SVT)](7011-sparse-volume-texture-svt.md)
Trades speed for compression by storing only non-empty tiles in a physical texture. It sets itself apart by using a page table for sparse lookup. Choose it for datasets exceeding maximum texture dimensions.

### [Memory Organization and Layout](7154-memory-organization-and-layout.md)
Defines strategies for mapping voxel coordinates to physical memory to optimize cache locality. It sets itself apart by focusing on memory module interleaving. Choose it for bandwidth-critical applications.

### [OpenGL Texture Output](9255-opengl-texture-output.md)
Outputs rendering results using OpenGL texture objects. It sets itself apart by treating final images as texture resources. Choose it for efficient screen display mapping.

### [Texture Packing and Atlas Organization](11925-texture-packing-and-atlas-organization.md)
Consolidates multiple datasets into unified memory structures. It sets itself apart by operating on dense, contiguous layouts rather than hierarchical sparse structures. Choose it to reduce state transitions and improve cache locality.

## Operating characteristics
* **Time Complexity:** Sampling is $O(1)$ per voxel access due to hardware interpolation [G].
* **Memory Complexity:** Cube textures are grouped into a grid of $4C \times 4C \times MC$ [S2, unofficial].
* **Performance:** Storing voxels in a 3D texture can yield significant performance improvements over linear arrays. For example, switching from a linear layout to a 3D texture improved rendering speed from 12 FPS to 121 FPS at a $2048^3$ grid resolution and $1000 \times 1000$ screen resolution, a 10x improvement [S1, unofficial].
* **Strengths:** High data locality [S1, unofficial].
* **Limitations:** Memory consumption is optimized by combining cube tiling, volume data, and segmentation masks into a single texture unit [S2, unofficial].
* **When to Use:** Dense volumetric datasets requiring high-throughput sampling on the GPU [S1, unofficial].
* **When Not to Use:** Sparse datasets; datasets exceeding maximum texture dimensions [G].

## Background
The method is used in GPU-based volume rendering systems, particularly for slicing and direct volume rendering [S2, unofficial].

## Sources
[S1] This Tiny Algorithm Can Render BILLIONS of Voxels in Real Time, https://www.youtube.com/watch?v=ztkh1r1ioZo, fetched 2026-10-25 (unofficial)
[S2] Example-based volume illustrations, https://ieeexplore.ieee.org/abstract/document/1532854/, fetched 2026-10-31 (unofficial)
