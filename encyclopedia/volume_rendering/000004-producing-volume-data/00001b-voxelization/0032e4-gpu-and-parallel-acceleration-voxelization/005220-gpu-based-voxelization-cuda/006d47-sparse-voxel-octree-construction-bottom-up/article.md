# Sparse Voxel Octree Construction (Bottom-Up)
Also called: Bottom-Up SVO, SVO Construction
## Overview
This method constructs a Sparse Voxel Octree (SVO) from surface voxels using a bottom-up approach [S1, unofficial]. It groups adjacent surface voxels into parent nodes to reduce memory overhead and accelerate ray traversal [S1, unofficial]. Unlike top-down methods that recursively subdivide empty space, this approach starts with the leaf voxels and merges them into higher-level nodes based on Morton code adjacency, making it suitable for GPU-based parallel pipelines where voxelization is already complete [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
- A list of occupied surface voxels, typically represented as Morton codes [S1, unofficial].
- A validity mask indicating which voxels are part of the surface [S1, unofficial].

**Outputs:**
- A Sparse Voxel Octree structure stored in device memory, consisting of internal nodes and leaf nodes [S1, unofficial].
- The tree is indexed using Morton codes, with a specific flag bit to distinguish valid nodes [S1, unofficial].

### Data Structures
The implementation relies on several device arrays to facilitate the bottom-up construction [S1, unofficial]:
1. **`d_isValidArray`**: Boolean array indicating if a voxel at a given index is valid (part of the surface) [S1, unofficial].
2. **`d_pactDataArray`**: Compact array storing the Morton codes of only the valid surface voxels [S1, unofficial].
3. **`d_esumDataArray`**: Exclusive sum array used for compacting the voxel list [S1, unofficial].
4. **`d_parentMortonArray`**: Array storing the Morton codes of identified parent nodes [S1, unofficial].
5. **`d_nNodesArray`**: Array storing the number of children for each node (8 for internal nodes, 0 for leaves or unused slots) [S1, unofficial].
6. **`d_sumNodesArray`**: Prefix sum array used to calculate offsets when creating the final node structure [S1, unofficial].

**Morton Code Layout:**
- Morton codes are 32-bit unsigned integers [S1, unofficial].
- **Flag Bit**: Bit 31 (`E_MORTON_32_FLAG`) is used to indicate that a Morton code represents a valid surface voxel or a valid node in the tree [S1, unofficial].

### Parameters
- **`E_MORTON_32_FLAG`**: A constant mask for bit 31 (value `0x80000000`) [S1, unofficial].

### Algorithm Steps
The construction proceeds in four main phases [S1, unofficial]:

1. **Compact Surface Voxels**:
    - Use a `compactArray` kernel to gather valid voxels [S1, unofficial].
    - For each thread `tid`, if `d_isValidArray[tid]` is true, write the voxel's Morton code to `d_pactDataArray` at the position determined by the exclusive sum `d_esumDataArray[tid]` [S1, unofficial].

2. **Identify Parent Nodes**:
    - Iterate through the compacted voxel array `d_pactDataArray` [S1, unofficial].
    - For each voxel at index `tid > 0`, check if it shares a parent with the previous voxel (`tid - 1`) [S1, unofficial].
    - Two voxels share a parent if their parent Morton codes are identical [S1, unofficial]. The parent Morton code is derived by shifting the child's Morton code right by 3 bits and masking the lower 31 bits:
      $$ \text{parentMorton} = (\text{morton} \gg 3) \ \& \ 0x7FFFFFFF $$
    - If `getParentMorton(d_pactDataArray[tid]) == getParentMorton(d_pactDataArray[tid - 1])`, they share a parent [S1, unofficial].

3. **Mark and Count Parents**:
    - If a new parent is identified (i.e., the current voxel does not share a parent with the previous one, or it is the first voxel), compute its Morton code [S1, unofficial].
    - Write the parent's Morton code (with the flag bit set) to `d_parentMortonArray` [S1, unofficial].
    - Set `d_nNodesArray[tid] = 8` to indicate that this parent node has 8 children [S1, unofficial].
    - If the voxel shares a parent with the previous one, set `d_nNodesArray[tid] = 0` to indicate it is a child, not a new parent [S1, unofficial].

4. **Create Node Structure**:
    - Use a `createNode_1` kernel to build the final SVO structure [S1, unofficial].
    - Iterate through the compacted data and parent information [S1, unofficial].
    - Use `d_sumNodesArray` to calculate the memory offsets for each node in the final tree structure [S1, unofficial].
    - Link leaf voxels to their respective parent nodes [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
E_MORTON_32_FLAG = 0x80000000

# Helper functions
def get_thread_id():
    """Simulates CUDA thread ID calculation."""
    return (block_idx * block_dim) + thread_idx

def get_parent_morton(morton: int) -> int:
    """Returns the Morton code of the parent node."""
    return (morton >> 3) & 0x7FFFFFFF

def is_same_parent(morton_1: int, morton_2: int) -> bool:
    """Checks if two voxels share the same parent node."""
    return get_parent_morton(morton_1) == get_parent_morton(morton_2)

# Step 1: Compact Array Kernel
def compact_array_kernel(d_isValidArray, d_esumDataArray, d_pactDataArray, morton_codes, num_voxels):
    tid = get_thread_id()
    if tid < num_voxels:
        if d_isValidArray[tid]:
            index = d_esumDataArray[tid]
            d_pactDataArray[index] = morton_codes[tid]

# Step 2 & 3: Identify and Mark Parents Kernel
def identify_parents_kernel(d_pactDataArray, d_parentMortonArray, d_nNodesArray, num_compacted, parent_write_idx):
    tid = get_thread_id()
    if tid < num_compacted:
        current_morton = d_pactDataArray[tid]
        d_nNodesArray[tid] = 0
        if tid == 0 or not is_same_parent(current_morton, d_pactDataArray[tid - 1]):
            parent_morton = get_parent_morton(current_morton)
            parent_morton_with_flag = parent_morton | E_MORTON_32_FLAG
            write_pos = atomic_add(parent_write_idx, 1)
            d_parentMortonArray[write_pos] = parent_morton_with_flag
            d_nNodesArray[tid] = 8

# Step 4: Create Node Structure
def create_node_structure_kernel(d_pactDataArray, d_parentMortonArray, d_nNodesArray, d_sumNodesArray, num_compacted, tree_nodes):
    tid = get_thread_id()
    if tid < num_compacted:
        offset = d_sumNodesArray[tid]
        if d_nNodesArray[tid] == 8:
            tree_nodes[offset].is_internal = True
            tree_nodes[offset].children_count = 8
        else:
            tree_nodes[offset].is_internal = False
            tree_nodes[offset].morton = d_pactDataArray[tid]
```

### Edge Cases and Pitfalls
- **Precision**: Morton codes must be handled as unsigned 32-bit integers to avoid sign extension issues during bit shifts [S1, unofficial].
- **Boundaries**: The first voxel (`tid == 0`) must always be treated as a new parent to ensure the root of the local group is created [S1, unofficial].
- **Degenerate Input**: If the input voxel array is empty, the algorithm should handle this gracefully by returning an empty tree [G].

## Operating characteristics
- **Time Complexity**: The algorithm is linear with respect to the number of surface voxels, $O(N)$, where $N$ is the number of valid voxels [S1, unofficial]. Each step involves a single pass over the data [S1, unofficial].
- **Memory Complexity**: Requires additional memory for the compacted arrays and prefix sums [S1, unofficial]. The final SVO structure size depends on the sparsity of the input [S1, unofficial].
- **Strengths**: Efficient for GPU parallel execution; avoids recursive overhead; suitable for dynamic scenes where voxelization is performed per frame [S1, unofficial].
- **Limitations**: Requires pre-voxelized data; memory overhead for intermediate arrays; may not be optimal for highly sparse volumes where top-down construction would skip empty regions entirely [S1, unofficial].
- **Measured Performance**: Not given in the sources.
- **Scaling**: Not given in the sources.

## Background
This method is derived from GPU-based voxelization pipelines that utilize Sparse Voxel Octrees for efficient ray marching and rendering [S1, unofficial]. The bottom-up approach is particularly relevant in contexts where surface voxelization is performed on the GPU, and the resulting voxel data needs to be converted into a hierarchical structure for further processing [S1, unofficial]. The use of Morton codes for indexing is a standard technique in spatial data structures to maintain locality [G].

## Sources
[S1] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
