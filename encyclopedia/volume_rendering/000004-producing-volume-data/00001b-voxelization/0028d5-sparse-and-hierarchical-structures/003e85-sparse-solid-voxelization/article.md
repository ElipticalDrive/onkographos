# Sparse Solid Voxelization
## Overview
Sparse Solid Voxelization is a method for converting a triangular mesh into a solid, hierarchical voxel representation using a sparse octree [S1]. It solves the problem of efficiently generating large-scale voxel data by avoiding a dense intermediate grid, instead constructing the octree structure up-front and populating it directly [S1]. Unlike methods that voxelize a dense grid and then compress it, this approach determines active nodes based on a coarse surface voxelization and builds the hierarchy bottom-up, ensuring that uniform regions are represented by single nodes without further refinement [S1].
## How it works
The method operates in four main phases: determination of active level-1 nodes, bottom-up octree construction, voxelization of finest-level nodes, and hierarchical parity propagation [S1].

### Inputs and Outputs
**Inputs:**
- A triangular mesh representing the input object [S1].
- The desired maximum depth of the octree (typically stopping two levels below the root) [S1].
- The resolution of the level-1 grid (coarse resolution) [S1].

**Outputs:**
- A sparse octree where each node stores a voxel state (inside/outside) [S1].
- Level-0 nodes store a $4^3$ sub-grid (SG) representing two finer levels [S1].
- The final voxelization boundary consists solely of level-0 nodes [S1].

### Data Structures
The octree is stored in a flat, contiguous array structure sorted by Morton order [S1].

**Node Layout:**
Each node maintains the following fields:
- `first_child`: Pointer (index) to the first child node [S1].
- `parent`: Pointer (index) to the parent node [S1].
- `x_neighbors`: Pointers (indices) to neighbors in the x-direction [S1].
- `voxel_data`: For level-0 nodes, a $4^3$ sub-grid of voxel states. For higher levels, a single bit or small integer representing the uniform state of the region [S1].

**Memory Layout:**
- All nodes of a specific level are stored contiguously [S1].
- Nodes are sorted according to the Morton space-filling curve [S1].
- A node's eight children are stored contiguously in memory, and the index of the first child is a multiple of eight [S1].

**Morton Code:**
The Morton code for a node at grid position $(i, j, k)$ is derived by interleaving the bits of its coordinates:
$$ \text{Morton}(i, j, k) = k_{n-1} j_{n-1} i_{n-1} \dots k_0 j_0 i_0 $$
where $n$ is the number of bits required to represent the maximum coordinate [S1].

### Parameters
- **Level-0 Sub-grid Size:** $4 \times 4 \times 4$ voxels [S1].
- **Block Extent for Parallel Processing:** $4 \times 4 \times 2$ voxels [S1].
- **Triangle Shift:** Half a level-0 sub-grid voxel in the $+x$ direction [S1].
- **Bounding Box Enlargement:** One SG voxel in the $-x$ direction [S1].

### Steps

#### 1. Determine Active Level-1 Nodes
To identify which level-1 nodes are overlapped by the mesh, a conservative surface voxelization is performed on a grid with level-1 resolution [S1].

1.  **Preprocess Triangles:**
    - Shift each triangle in the $+x$ direction by $0.5$ level-0 sub-grid (SG) voxels to account for sampling at the voxel center [S1].
    - Enlarge the triangle's bounding box in the $-x$ direction by one SG voxel [S1].
    - Adapt the 2D edge functions accordingly, shifting all critical points on the voxel's max $x$ face in the $+x$ direction by one SG voxel [S1].
    - *Pitfall:* These modifications ensure that the final voxelization boundary consists solely of level-0 nodes [S1].

2.  **Conservative Voxelization:**
    - Perform conservative voxelization of the modified triangles into the level-1 resolution grid [S1].

3.  **Extract Active Nodes:**
    - Generate a list of active level-1 nodes sorted in Morton order [S1].
    - Launch one thread per 32-bit block of the voxelization grid. Each thread counts the number of set bits (active voxels) and writes the count to a buffer [S1].
    - Run an exclusive scan (prefix sum) on the buffer to derive offsets into the list of active level-1 nodes (`ActNodes1`) and determine the list's length [S1].
    - Launch one thread per block again. Each thread writes the Morton codes of its block's set voxels into `ActNodes1`, starting at its designated offset from the scan result [S1].
    - To ensure the list is sorted in Morton order, use blocks of extent $4 \times 4 \times 2$. Access the buffer and scan result using the block's index in Morton order, and traverse the bits within the block in Morton order [S1].

#### 2. Octree Construction
Construct the sparse octree bottom-up based on the list `ActNodes1` [S1].

1.  **Allocate Level-0 Nodes:**
    - Allocate and initialize $8 \times \text{length}(\text{ActNodes1})$ child nodes (level-0 nodes), stored in an array `Nodes0` [S1].
    - Set the x-neighbor pointers between adjacent level-0 nodes that share the same parent [S1].

2.  **Determine Level-2 Parents:**
    - For each active level-1 node in `ActNodes1`, determine if the next node in the list has a different level-2 parent [S1].
    - Write `1` to a buffer `Flag1` if the parent changes, `0` otherwise [S1].

3.  **Scan for Parent Indices:**
    - Perform an exclusive scan on `Flag1` to yield `ParentIndex1` [S1].
    - The last entry of `ParentIndex1` plus one equals the number of active level-2 nodes, $N_a^2$ [S1].

4.  **Allocate Level-2 Nodes:**
    - Allocate and initialize $8 \times N_a^2$ level-1 nodes (Nodes1) similar to the level-0 nodes [S1].
    - Establish child and parent pointers:
        - The $i$-th entry in `ActNodes1` corresponds to `Nodes1[j]`, where:
          $$ j = 8 \times \text{ParentIndex1}[i] + (\text{ActNodes1}[i] \mod 8) $$
        - `Nodes1[j]` has `Nodes0[8*i]` as its first child [S1].

5.  **Iterate for Higher Levels:**
    - Derive a list of active level-2 nodes (`ActNodes2`) from `ActNodes1` by stripping the three least significant bits of the Morton codes and performing compaction using `Flag1` and `ParentIndex1` [S1].
    - Process `ActNodes2` analogously to `ActNodes1` to establish level-2 nodes [S1].
    - Repeat this process for remaining levels, stopping two levels below the root node to avoid a single root node containing all data [S1].

#### 3. Voxelize Input Object
Voxelize the input mesh into the finest-level (level-0) nodes [S1].

1.  **Iterate Nodes:**
    - Iterate over the allocated level-0 nodes directly from the construction phase [S1].

2.  **Rasterize:**
    - For each level-0 node, rasterize the intersecting triangles into its $4^3$ sub-grid [S1].
    - Use the conservative voxelization technique described in Step 1 to determine the inside/outside state of each voxel in the sub-grid [S1].

#### 4. Propagate Parity
Propagate the inside/outside parity flips hierarchically to obtain a solid voxelization [S1].

1.  **Bottom-Up Propagation:**
    - Starting from the level-0 nodes, propagate the voxel states to parent nodes [S1].
    - If all voxels in a child node's sub-grid have the same state, the parent node adopts that state and is marked as uniform (not further refined) [S1].
    - If the states differ, the parent node remains non-uniform, and its children are processed individually [S1].

2.  **Solidification:**
    - Ensure that the final representation is solid by filling any inside regions that were not explicitly voxelized due to sparse traversal [S1].
    - The boundary of the voxelization is defined by the level-0 nodes [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def exclusive_scan(arr):
    """Compute exclusive prefix sum."""
    if not arr: return []
    res = [0] * len(arr)
    for i in range(1, len(arr)):
        res[i] = res[i-1] + arr[i-1]
    return res

def count_set_bits(block_data):
    """Count set bits in a 32-bit integer."""
    return bin(block_data).count('1')

def get_block_morton_index(bx, by, bz, num_x, num_y, num_z):
    """Map 3D block index to Morton order for 4x4x2 blocks."""
    # For 4x4x2 blocks: z has 1 bit, y has 2 bits, x has 2 bits.
    # Morton interleaving: z0 y1 y0 x1 x0
    return (bz & 1) | ((by & 3) << 1) | ((bx & 3) << 3)

def write_morton_codes(grid, bx, by, bz, block_size, res, act_nodes, offset, morton_idx):
    """Write Morton codes of set voxels in a block to act_nodes."""
    x0, y0, z0 = bx * block_size[0], by * block_size[1], bz * block_size[2]
    x1, y1, z1 = min(x0 + block_size[0], res[0]), min(y0 + block_size[1], res[1]), min(z0 + block_size[2], res[2])
    count = 0
    # Traverse bits in Morton order for 4x4x2 block
    for z in range(z0, z1):
        for y in range(y0, y1):
            for x in range(x0, x1):
                if grid[z][y][x]:
                    act_nodes[offset + count] = (z << 10) | (y << 5) | x
                    count += 1

def shift_triangle_x(tri, dx):
    """Shift triangle vertices in +x direction."""
    return [(v[0] + dx, v[1], v[2]) for v in tri]

def enlarge_bbox_x(tri, dx):
    """Enlarge bounding box in -x direction by 1 unit."""
    min_x = min(v[0] for v in tri) - 1.0
    max_x = max(v[0] for v in tri)
    min_y, max_y = min(v[1] for v in tri), max(v[1] for v in tri)
    min_z, max_z = min(v[2] for v in tri), max(v[2] for v in tri)
    return [(min_x, min_y, min_z), (max_x, max_y, max_z)]

def adapt_edge_functions(bbox):
    """Shift critical points on max x face in +x direction by 1 unit."""
    # Simplified: adjust bounding box max x for edge function evaluation
    return (bbox[0][0], bbox[0][1], bbox[0][2], bbox[1][0] + 1.0, bbox[1][1], bbox[1][2])

def allocate_nodes(count):
    """Allocate array of node dictionaries."""
    return [{'first_child': None, 'parent': None, 'x_neighbors': [None]*2, 'voxel_data': None} for _ in range(count)]

def set_x_neighbors(nodes, parent_indices):
    """Set x-neighbor pointers between adjacent nodes with same parent."""
    for i in range(len(nodes) - 1):
        if parent_indices[i] == parent_indices[i+1]:
            nodes[i]['x_neighbors'][1] = nodes[i+1]
            nodes[i+1]['x_neighbors'][0] = nodes[i]

def compact_morton_codes(act_nodes, flag1, parent_index):
    """Strip 3 LSBs and filter by flag to get next level active nodes."""
    next_act = []
    for i, code in enumerate(act_nodes):
        if flag1[i]:
            next_act.append(code >> 3)
    return next_act

def get_uniform_state(sub_grid):
    """Check if all voxels in 4x4x4 sub-grid have same state."""
    if not sub_grid: return None
    first = sub_grid[0][0][0]
    for z in range(4):
        for y in range(4):
            for x in range(4):
                if sub_grid[z][y][x] != first:
                    return None
    return first

def intersects_node(tri_bbox, node_bbox):
    """Check if triangle bounding box overlaps node bounding box."""
    return (tri_bbox[0][0] <= node_bbox[1][0] and tri_bbox[1][0] >= node_bbox[0][0] and
            tri_bbox[0][1] <= node_bbox[1][1] and tri_bbox[1][1] >= node_bbox[0][1] and
            tri_bbox[0][2] <= node_bbox[1][2] and tri_bbox[1][2] >= node_bbox[0][2])

def sparse_solid_voxelization(mesh, level1_res, max_depth):
    # Step 1: Determine Active Level-1 Nodes
    processed_triangles = [adapt_edge_functions(enlarge_bbox_x(shift_triangle_x(tri, 0.5), -1.0)) for tri in mesh]
    grid = conservative_rasterize(processed_triangles, level1_res)
    
    block_size = (4, 4, 2)
    num_blocks_x = (level1_res[0] + block_size[0] - 1) // block_size[0]
    num_blocks_y = (level1_res[1] + block_size[1] - 1) // block_size[1]
    num_blocks_z = (level1_res[2] + block_size[2] - 1) // block_size[2]
    num_blocks = num_blocks_x * num_blocks_y * num_blocks_z
    
    count_buffer = [0] * num_blocks
    for b in range(num_blocks):
        bx, by, bz = b % num_blocks_x, (b // num_blocks_x) % num_blocks_y, b // (num_blocks_x * num_blocks_y)
        block_data = 0
        for z in range(bz*2, min((bz+1)*2, level1_res[2])):
            for y in range(by*4, min((by+1)*4, level1_res[1])):
                for x in range(bx*4, min((bx+1)*4, level1_res[0])):
                    if grid[z][y][x]:
                        block_data |= 1 << ((z%2)*4 + (y%4)*2 + (x%4))
        count_buffer[b] = count_set_bits(block_data)
        
    offsets = exclusive_scan(count_buffer)
    total_active = offsets[-1] + count_buffer[-1] if count_buffer else 0
    act_nodes_1 = [0] * total_active
    
    for b in range(num_blocks):
        bx, by, bz = b % num_blocks_x, (b // num_blocks_x) % num_blocks_y, b // (num_blocks_x * num_blocks_y)
        block_morton_idx = get_block_morton_index(bx, by, bz, num_blocks_x, num_blocks_y, num_blocks_z)
        offset = offsets[b]
        write_morton_codes(grid, bx, by, bz, block_size, level1_res, act_nodes_1, offset, block_morton_idx)
    act_nodes_1 = act_nodes_1[:total_active]

    # Step 2: Octree Construction
    octree = build_octree(act_nodes_1, max_depth)

    # Step 3: Voxelize Input Object
    voxelize_mesh(mesh, octree)

    # Step 4: Propagate Parity
    propagate_parity(octree)
    return octree

def build_octree(act_nodes_1, max_depth):
    """Construct sparse octree bottom-up."""
    octree = []
    current_act_nodes = act_nodes_1
    current_level = 1
    
    while current_level < max_depth - 2:
        num_nodes = len(current_act_nodes)
        nodes_0 = allocate_nodes(8 * num_nodes)
        parent_indices_0 = [i // 8 for i in range(8 * num_nodes)]
        set_x_neighbors(nodes_0, parent_indices_0)
        
        flag1 = [0] * num_nodes
        for i in range(num_nodes - 1):
            flag1[i] = 1 if (current_act_nodes[i] >> 3) != (current_act_nodes[i+1] >> 3) else 0
        flag1[-1] = 1
        
        parent_index = exclusive_scan(flag1)
        num_next_level = parent_index[-1] + 1
        
        nodes_1 = allocate_nodes(8 * num_next_level)
        for i in range(num_nodes):
            j = 8 * parent_index[i] + (current_act_nodes[i] % 8)
            nodes_1[j]['first_child'] = nodes_0[8 * i]
            nodes_0[8 * i]['parent'] = nodes_1[j]
            nodes_1[j]['morton_code'] = current_act_nodes[i]
            
        octree.extend(nodes_1)
        
        act_nodes_next = compact_morton_codes(current_act_nodes, flag1, parent_index)
        current_act_nodes = act_nodes_next
        current_level += 1
        
    return octree

def voxelize_mesh(mesh, octree):
    """Rasterize mesh into level-0 sub-grids."""
    for node in octree:
        if node.get('voxel_data') is None:
            node['voxel_data'] = [[[False]*4 for _ in range(4)] for _ in range(4)]
        node_bbox = node.get('bbox', (0,0,0,1,1,1))
        for tri in mesh:
            if intersects_node(tri, node_bbox):
                rasterize_triangle_into_subgrid(tri, node['voxel_data'])

def propagate_parity(octree):
    """Propagate inside/outside parity flips hierarchically."""
    for node in octree:
        if node.get('voxel_data'):
            state = get_uniform_state(node['voxel_data'])
            node['state'] = state
            node['is_uniform'] = state is not None
            
    for level in range(0, len(octree) - 2):
        for node in octree.get_nodes_at_level(level):
            if node['is_uniform']: continue
            children_states = [child['state'] for child in node['children'] if child['is_uniform']]
            if children_states and all(s == children_states[0] for s in children_states):
                node['state'] = children_states[0]
                node['is_uniform'] = True
```
## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** The method is optimized for massive parallelism, using one thread per 32-bit block for voxelization and construction [S1].
- **Strengths:** Efficient for large-scale scenes with sparse geometry; avoids the memory overhead of dense voxelization; parallel-friendly construction [S1].
- **Limitations:** Requires up-front determination of active nodes, which may be challenging for highly dynamic scenes; the conservative voxelization modifications add complexity to the rasterization step [S1].
- **When to Use:** Suitable for applications requiring solid voxel representations of static or slowly changing meshes, such as volume rendering or physics simulation, where memory efficiency is critical [S1].
## Background
The method was introduced in the paper "Fast parallel surface and solid voxelization on GPUs" [S1]. It addresses the limitations of traditional voxelization methods that rely on dense grids, which are memory-intensive and inefficient for sparse data [S1]. The approach leverages the properties of octrees and parallel computing to achieve efficient solid voxelization [S1].
## Sources
[S1] Fast parallel surface and solid voxelization on GPUs, https://doi.org/10.1145/1882261.1866201, fetched 2026-11-03
