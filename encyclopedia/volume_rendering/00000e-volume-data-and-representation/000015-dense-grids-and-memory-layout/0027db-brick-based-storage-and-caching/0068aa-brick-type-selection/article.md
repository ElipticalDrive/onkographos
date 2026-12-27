# Brick Type Selection

Also called: Choosing Optimal Brick Types, Hybrid Adaptive Bricking, Hybrid Bricking, Hybrid Bricking Construction, Hybrid Bricking with Elemental Brick Types, Hybrid Volume Bricking

## Overview
Brick Type Selection constructs a memory-efficient volumetric data structure by partitioning a volume into constant-sized bricks and independently assigning one of four elemental representations (Empty, Dense, Voxel List, or Octree) to each brick based on local sparsity [S1, unofficial]. Unlike conventional bricking, which only distinguishes between empty and non-empty regions and stores full dense data for any non-empty brick, this approach adapts to varying sparsity levels to significantly reduce memory footprint while maintaining high-performance access [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset (3D grid of values), a brick side-length $m$ (power-of-two), and a data type size $d$ (bytes) [S1, unofficial].
*   **Output:** A global root array containing tuples of `(type, pointer)` for each brick, and memory regions holding the elemental data for each brick type [S1, unofficial].

**Data Structures:**
1.  **Root Array:** An array where each element corresponds to a brick [S1, unofficial]. Each element is a struct containing:
    *   `type`: A 4-byte integer identifier for the brick type (Empty, Dense, Voxel List, Octree) [S1, unofficial]. Although 2 bits suffice for 4 types, 4 bytes are used for struct alignment [S1, unofficial].
    *   `pointer`: A 4-byte unsigned integer pointing to the start of the elemental data [S1, unofficial]. If the volume exceeds $2^{32}$ values, this pointer size is insufficient [S1, unofficial].
2.  **Elemental Data Regions:**
    *   **Dense:** A 1D array storing $m^3 \times d$ bytes per dense brick in row-major order [S1, unofficial].
    *   **Voxel List:** A 1D array of elements, each containing a 6-byte Morton code (three 2-byte coordinates) and a $d$-byte data value [S1, unofficial]. A separate offset array stores a 4-byte pointer to the last element of each voxel list [S1, unofficial].
    *   **Octree:** A global pointer array for internal nodes (each storing eight 4-byte pointers) and a separate data array for leaf nodes (each storing eight $d$-byte values) [S1, unofficial]. Empty nodes in the octree are encoded with a special pointer value [S1, unofficial].
    *   **Empty:** No data storage required [S1, unofficial].

**Numbered Steps:**
1.  **Sparsity Analysis (Parallel Reductions):** For each brick, calculate the memory requirement for all four elemental types using three parallel reductions on the GPU [S1, unofficial].
    *   **Empty/Voxel List Count:** Perform a pyramidal summation reduction on a binary mask of the brick (1 for non-zero, 0 for zero) to count non-zero voxels $n$ [S1, unofficial]. If $n=0$, the brick is Empty [S1, unofficial].
    *   **Octree Reduction:** Count internal and leaf octree nodes separately using distinct arrays on GPU to determine final octree size [S1, unofficial].
2.  **Memory Calculation:** Calculate the size in bytes for each type using the formulas below [S1, unofficial].
3.  **Type Selection (Memory Optimal):** Select the brick type with the minimal calculated size for each brick [S1, unofficial].
4.  **Memory Allocation:** Allocate GPU memory based on the known memory requirements for each elemental region [S1, unofficial].
5.  **Initialization and Upload:** Sequentially initialize and upload each brick [S1, unofficial]. For non-empty bricks, populate the elemental data structures (dense array, voxel list with Morton codes, or octree nodes) and store the resulting pointers in the root array [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def select_brick_types(volume_data, global_dims, brick_size, data_type_size):
    """
    volume_data: 3D array of shape (Sx, Sy, Sz)
    global_dims: tuple (Sx, Sy, Sz)
    brick_size: int m (power-of-two)
    data_type_size: int d (bytes)
    Returns: root_array, elemental_regions
    """
    Sx, Sy, Sz = global_dims
    m = brick_size
    d = data_type_size
    
    num_bricks_x = (Sx + m - 1) // m
    num_bricks_y = (Sy + m - 1) // m
    num_bricks_z = (Sz + m - 1) // m
    
    root_array = []
    dense_data = []
    voxel_list_data = []
    voxel_list_offsets = []
    octree_pointers = []
    octree_data = []
    
    for k in range(num_bricks_z):
        for j in range(num_bricks_y):
            for i in range(num_bricks_x):
                x_start, y_start, z_start = i * m, j * m, k * m
                x_end, y_end, z_end = min(x_start + m, Sx), min(y_start + m, Sy), min(z_start + m, Sz)
                
                # Extract brick data
                brick = volume_data[z_start:z_end, y_start:y_end, x_start:x_end]
                n = count_non_zero(brick)  # Pyramidal reduction on binary mask
                
                if n == 0:
                    brick_type = 0  # Empty
                    ptr = None
                else:
                    # Octree reduction on GPU arrays
                    n_internal, n_leaf = count_octree_nodes(brick)
                    
                    # Calculate memory requirements
                    mem_empty = 0
                    mem_dense = d * (m ** 3)
                    mem_octree = 32 * n_internal + 8 * d * n_leaf
                    mem_voxel_list = (6 + d) * n
                    
                    # Select minimal memory type
                    if mem_dense <= mem_octree and mem_dense <= mem_voxel_list:
                        brick_type = 1  # Dense
                        dense_data.extend(brick.flatten())
                        ptr = len(dense_data) * d
                    elif mem_octree <= mem_voxel_list:
                        brick_type = 2  # Octree
                        octree_ptr = build_octree(brick)
                        octree_pointers.extend(octree_ptr)
                        ptr = len(octree_pointers) * 4
                    else:
                        brick_type = 3  # Voxel List
                        voxel_list_offsets.append(len(voxel_list_data))
                        for coord, val in enumerate_non_zero(brick):
                            morton = compute_morton(coord, brick_size)
                            voxel_list_data.append((morton, val))
                        voxel_list_offsets.append(len(voxel_list_data))
                        ptr = len(voxel_list_data) * (6 + d)
                        
                root_array.append((brick_type, ptr))
                
    return root_array, {'dense': dense_data, 'voxel_list': voxel_list_data, 
                       'voxel_offsets': voxel_list_offsets, 'octree_ptr': octree_pointers, 
                       'octree_data': octree_data}
```

**Formulas:**
*   **Empty:** $0$
*   **Dense:** $d \times m^3$
*   **Octree:** $32 \times n_{internal} + 8 \times d \times n_{leaf}$
*   **Voxel List:** $(6 + d) \times n$
Variables: $d$ (data type size in bytes), $m$ (brick side-length), $n$ (non-zero values in brick), $n_{leaf}$ (number of internal octree nodes at the deepest internal node level, i.e., the parent node of the leaves), $n_{internal}$ (number of remaining internal nodes) [S1, unofficial].

**Parameters:**
*   **Brick Size:** Optimal brick sizes are typically $8 \times 8 \times 8$ or $16 \times 16 \times 16$ [S1, unofficial]. Smaller bricks increase overhead [S1, unofficial]. Larger bricks reduce adaptability [S1, unofficial].
*   **Pointer Size:** Unsigned 4-byte integers are used for all pointers, allowing indexing up to $2^{32} - 1$ values [S1, unofficial].
*   **Power-of-Two Constraint:** $m$ must be a power-of-two to avoid special cases for dense and octree representations and ensure hardware memory alignment [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Pointer Overflow:** If the volume has more than $2^{32}$ values, 4-byte pointers fail, which is critical during GPU upload where the octree might theoretically require more pointers than volume values [S1, unofficial].
*   **Lookup Overhead:** The method introduces type checks and branching overhead on the GPU due to differing lookup routines for each brick type [S1, unofficial].
*   **Homogeneous Regions:** The approach assumes the dataset does not contain large homogeneous non-empty regions besides empty regions, and does not use image compression techniques for value range encoding [S1, unofficial].

**Lookup Procedure:**
1.  Perform address translation to retrieve the `(type, pointer)` tuple for the target brick [S1, unofficial].
2.  If `type` is Empty, return 0 [S1, unofficial].
3.  If `type` is Dense, perform $O(1)$ array access using the pointer [S1, unofficial].
4.  If `type` is Voxel List, use the offset array to find the range, then perform binary search on Morton codes ($O(\log n)$) [S1, unofficial].
5.  If `type` is Octree, traverse from the root pointer to a leaf ($O(\log m)$ depth), checking for special empty pointers [S1, unofficial].

**Performance Optimization Strategies (Optional):**
If a balance between memory and performance is desired, the memory-optimal selection can be adjusted using the following strategies [S1, unofficial]:
*   **max(ms):** Replace the slowest non-dense brick with Dense first [S1, unofficial].
*   **max(ms - ms_dense):** Replace bricks with the largest performance gain (difference between actual run time and expected dense run time) [S1, unofficial].
*   **min(byte_dense - byte):** Replace bricks with the smallest memory increase first (globally largest `byte_dense - byte`) [S1, unofficial].
*   **min((byte_dense - byte) / (ms - ms_dense)):** Replace the brick with the smallest slope in the (memory, time) space [S1, unofficial]. This theoretically optimizes the trade-off [S1, unofficial].

## Subtopics

### Dense Volume Brick
A brick type storing all data values (including zeros) in a single 1D array using row-major order [S1, unofficial]. It offers $O(1)$ access time and zero bit overhead per data entry in the best case (full volume), but high overhead in sparse cases [S1, unofficial]. It can be stored as a 3D texture for hardware trilinear interpolation [S1, unofficial].

### Empty Brick
A brick type used when a brick contains only zero values [S1, unofficial]. It stores only its type identifier and returns zero on access, providing the highest access performance and lowest overhead among the four types [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Construction:** Requires three parallel reductions per brick for sparsity analysis [S1, unofficial].
*   **Lookup:** $O(1)$ for Dense/Empty, $O(\log n)$ for Voxel List, $O(\log m)$ for Octree [S1, unofficial].
*   **Memory:** Significantly lower than dense storage for sparse data [S1, unofficial]. The total size never exceeded three times the theoretical lower bound (percentage of non-zero values) [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Adapts to local sparsity [S1, unofficial]. Outperforms dense bricking and traditional empty/non-empty bricking for most sparse datasets [S1, unofficial]. Allows hardware-friendly dense regions [S1, unofficial].
*   **Limitations:** Introduces branching overhead on the GPU due to type checks [S1, unofficial]. Pointer size is fixed at 4 bytes (limiting addressable space to $2^{32}$ values) [S1, unofficial]. Assumes no large homogeneous non-empty regions (no compression for constant values) [S1, unofficial].
*   **Brick Size:** Optimal brick sizes are typically $8 \times 8 \times 8$ or $16 \times 16 \times 16$ [S1, unofficial]. Smaller bricks increase overhead [S1, unofficial]. Larger bricks reduce adaptability [S1, unofficial].

## Background
The method was introduced in a thesis [S1, unofficial] to address the memory inefficiency of traditional bricking, which wastes space on sparse non-empty regions [S1, unofficial]. It combines dense grids, octrees, and voxel lists within a bricking framework to optimize memory consumption and performance for sparse and dense volume data [S1, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
