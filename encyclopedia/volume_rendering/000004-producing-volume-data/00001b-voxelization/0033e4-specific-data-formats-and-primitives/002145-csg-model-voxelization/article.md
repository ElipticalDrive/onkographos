# CSG Model Voxelization

Also called: Basic CSG Voxelization by Frame Buffer Pixel Mapping, Boolean CSG voxelization, Boolean Voxel Operations, CSG Object Modelling, Hardware-Assisted Frame Buffer Pixel Mapping for CSG Voxelization

## Overview
CSG Model Voxelization is a hardware-accelerated algorithm that generates a binary voxelization of a Constructive Solid Geometry (CSG) model by encoding primitive classifications into frame buffer pixel colors and using logical operations to compute the final CSG classification implicitly via the Point-Classification Map (PCM) [S1]. It differs from [SDF-based Voxelization](6595-sdf-based-voxelization.md) by operating in image space via rasterization rather than distance field evaluation, and from [Sequential CSG](7629-sequential-csg.md) by leveraging GPU blending and logical operations for parallel boolean combination rather than linear CPU iteration [S1]. The method implements set operations (union, intersection, difference) by mapping them to bitwise logical operations on framebuffers [S2].

## How it works
**Inputs:** A CSG tree with $n$ leaf nodes (primitives), where each primitive is either a geometric boundary surface or a volume data set [S1].
**Outputs:** A binary volume representation stored in texture memory, where each voxel indicates inclusion in the final CSG model [S1].

**Data Structures:**
*   **Classification Index:** An $n$-bit binary number where the $j$-th bit is 1 if the point is inside the $j$-th primitive, and 0 otherwise [S1].
*   **Primitive Color ($C_j$):** For the $j$-th primitive, the color assigned to a pixel is the $j$-th color bit if the point is inside the primitive, and 0 otherwise [S1]. The $j$-th primitive's color code is a binary number with the $j$-th bit set to 1 and all other bits set to 0 [S1].
*   **Point-Classification Map (PCM):** A hardware-implemented look-up table (LUT) that maps the $n$-bit classification index (pixel color) to the final CSG classification (binary 0 or 1) [S1]. The PCM is defined by the CSG tree structure, denoted as $CSG\_PCM(root)$ [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Generate cumulative transformation matrices for each primitive [S1].
    *   Define texture objects for all volume primitives [S1].
    *   Assign color codes to all primitives such that the $j$-th primitive has only the $j$-th bit set [S1].
    *   Compute the PCM from the CSG root node using the recursive procedure below [S1].
    *   Clear the frame buffer [S1].

2.  **Loop over Z-planes (Slices):**
    For each Z-plane (slice) within the volume boundary:
    *   Define the thin viewing volume between two adjacent Z-planes [S1].
    *   **Loop over primitives:** For each primitive $j$:
        *   Define the system transformation matrix for the primitive [S1].
        *   **If Geometric Primitive (Boundary Surface):**
            *   Set the logical operation to **XOR** [S1].
            *   Set the primitive's color ($C_j$) [S1].
            *   Render the boundary surfaces. The clipping hardware ensures only parts within the thin viewing volume are displayed [S1].
            *   The frame buffer is **not** cleared between slices or primitives [S1]. The XOR operation toggles the $j$-th bit: entering the primitive sets the bit to 1, exiting sets it to 0 [S1].
        *   **If Volume Data Set Primitive:**
            *   Clear the frame buffer's color bit for this primitive (specifically the $j$-th bit) for all pixels on the frame buffer [S1]. This must be done selectively to retain bits for other geometric primitives [S1].
            *   Bind the 3D texture object defined by the volume data set [S1].
            *   Set a Color Look-Up Table (CLUT) to map intensity values within the threshold interval $[s, t]$ to the primitive's color ($C_j$) and other values to 0 [S1].
            *   Set the logical operation to **OR** [S1].
            *   Draw the Z-plane using 3D texture mapping [S1].
    *   **Post-Processing for Slice:**
        *   Define the frame buffer pixel map using the computed PCM [S1].
        *   Copy the frame buffer to texture memory [S1]. The PCM is automatically applied during this copy operation, mapping the classification index to the final binary CSG classification [S1].

**PCM Construction Procedure:**
The PCM is constructed recursively based on the CSG tree structure [S1]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def csg_voxelization(root, primitives, z_planes):
    # Initialization
    for p in primitives:
        p.transform_matrix = compute_cumulative_transform(p)
    for p in primitives if p.is_volume:
        p.texture_object = define_3d_texture(p.data)
    for j, p in enumerate(primitives):
        p.color_code = 1 << j  # j-th bit set to 1
    pcm = csg_pcm(root)
    frame_buffer = clear_frame_buffer()

    # Loop over Z-planes
    for z in z_planes:
        viewing_volume = define_thin_viewing_volume(z)
        for p in primitives:
            p.system_transform = compute_system_transform(p, viewing_volume)
            if p.is_geometric:
                set_logical_operation(XOR)
                set_pixel_color(p.color_code)
                render_boundary_surfaces(p)
                # Frame buffer is not cleared between slices or primitives [S1]
            else:
                clear_frame_buffer_bit(frame_buffer, bit_index=p.index)
                bind_3d_texture(p.texture_object)
                set_color_lookup_table(threshold_interval=p.threshold)
                set_logical_operation(OR)
                draw_z_plane_3d_texture_mapping()
        # Post-processing for slice
        set_frame_buffer_pixel_map(pcm)
        texture_memory.append(copy_frame_buffer_to_texture(frame_buffer))
    return texture_memory

def csg_pcm(node):
    """Computes the Point-Classification Map for a CSG node."""
    if node.is_leaf:
        return get_primitive_pcm(node)
    else:
        pcm_left = csg_pcm(node.left)
        pcm_right = csg_pcm(node.right)
        return combine_pcms(pcm_left, pcm_right, node.op)

def get_primitive_pcm(leaf_node):
    # Not given in the sources.
    pass

def combine_pcms(pcm_left, pcm_right, op):
    # Not given in the sources.
    pass
```

**Parameters:**
*   $n$: The number of primitives in the CSG tree. The algorithm assumes $n$ distinct colors are assigned [S1].
*   $[s, t]$: The threshold interval for volume data set primitives [S1].

**Edge Cases and Pitfalls:**
*   **Frame Buffer Bit Depth:** Standard RGBA frame buffers have 8 bits per component (32 bits total) [S1]. The basic algorithm is limited to 8 primitives if using only one color component (e.g., Red) because the frame buffer pixel map only has separate look-up tables for individual RGBA components, not cross-combinations [S1].
*   **Large CSG Trees:** For CSG trees with more than 8 primitives, the basic algorithm must be modified using a multi-pass approach or bit-packing strategies, which are not detailed in the primary source [S1].
*   **Volume Primitive Bit Clearing:** When rendering volume primitives, the specific bit for that primitive must be cleared before rendering [S1]. Clearing the entire frame buffer is incorrect as it would erase bits for previously rendered geometric primitives [S1].

## Subtopics

### [CSG and Inter-object Intersection](4703-csg-and-inter-object-intersection.md)
Performs general CSG operations by voxelizing each object into a separate slicemap and rendering them over one another using GPU blending to achieve boolean operations. It differs from this method by explicitly focusing on the intersection and boolean combination of multiple distinct objects rather than single-object voxelization, and from [SDF-based Voxelization](6595-sdf-based-voxelization.md) by operating in image space via rasterization rather than distance field evaluation.

### [SDF-based Voxelization](6595-sdf-based-voxelization.md)
Visualizes CSG meshes or analytic primitives as voxel chunks by sampling a 3D grid and querying Signed Distance Fields. It differs from this method by performing voxelization on the CPU and storing results in a packed bitmap, which is later rendered as analytic box primitives via an existing path tracer without requiring shader changes.

### [Sequential CSG](7629-sequential-csg.md)
A CPU-based algorithm for performing boolean operations on two voxel grids using word-level parallelism. It differs from this method by iterating linearly through the grid data structure, applying bitwise operations to chunks of voxels (words) rather than individual voxels, ensuring simplicity and deterministic execution at the cost of parallel throughput.

## Operating characteristics
*   **Time Complexity:** Interactive performance is achieved due to hardware acceleration [S1]. The algorithm avoids generating intermediate texture objects for each Boolean operation node, which was a bottleneck in previous methods [S1].
*   **Memory Complexity:** Requires frame buffer space proportional to the resolution of the display window and Z-resolution [S1]. Texture memory is used to store the resulting binary volume slices [S1].
*   **Strengths:** No pre-processing is required for changes to the CSG tree, making it effective for volumetric CSG modeling environments [S1]. It provides a multi-resolution rendering solution through dynamic voxelization of viewing regions [S1].
*   **Limitations:** Limited by frame buffer bit depth (typically max 8 primitives per pass without multi-pass strategies) [S1]. The frame buffer pixel map limitation restricts cross-component look-ups [S1].
*   **When to use:** When interactive CSG voxelization is required for volume rendering or layered manufacturing, and the CSG tree has a manageable number of primitives (or multi-pass can be employed) [S1].
*   **When not to use:** When the CSG tree has a very large number of primitives and hardware multi-pass support is unavailable [S1].

## Background
The method was introduced to overcome the limitations of previous hardware-accelerated CSG voxelization algorithms that used blending functions and intermediate textures for each Boolean operation node, which were limited by hardware restrictions on blending function combinations [S1]. The new method employs a Point-Classification Map (PCM) for Boolean operations based on a frame buffer color encoding scheme, resulting in faster performance [S1]. It is applicable to regions of interest for multi-resolution rendering and is used in volumetric CSG modeling environments, medical image analysis, and layered manufacturing [S1].

## Sources
[S1] Fast CSG voxelization by frame buffer pixel mapping, https://doi.org/10.1145/353888.353896, fetched 2026-11-04
[S2] Hardware Support for the Display and Manipulation of Binary Voxel Models, https://doi.org/10.2312/eggh/eggh88/103-117, fetched 2026-10-26
[S3] PDF Real-time Voxelization for Complex Models - GitHub Pages, https://wo1fsea.github.io/files/About_NavMesh/P2_Real-time_Voxelization_for_Complex_Models.pdf, fetched 2026-10-29 (unofficial)
[S4] (PDF) Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
