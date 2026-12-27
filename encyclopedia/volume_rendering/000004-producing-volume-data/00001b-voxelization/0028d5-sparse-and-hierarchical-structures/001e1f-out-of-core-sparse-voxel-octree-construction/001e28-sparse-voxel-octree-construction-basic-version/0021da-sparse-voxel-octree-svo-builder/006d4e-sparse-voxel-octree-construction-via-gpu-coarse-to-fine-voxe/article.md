# Sparse Voxel Octree Construction via GPU Coarse-to-Fine Voxelization

Also called: GPU Coarse-to-Fine SVO Construction, Iterative Coarse-to-Fine SVO Builder

## Overview
An algorithm to construct a Sparse Voxel Octree (SVO) from a mesh by iteratively voxelizing the scene at increasing resolutions (coarse nodes), compacting occupied nodes, and building the octree hierarchy level by level on the GPU using thrust scans and custom CUDA kernels [S1, unofficial]. It differs from standard SVO builders by starting with a coarse voxelization of the entire bounding box and refining only occupied regions, reducing memory overhead for sparse scenes compared to dense voxelization approaches [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `surfaceVoxelGridSize` (initial coarse grid resolution, `Eigen::Vector3i`, must be $\ge 1$ in all dimensions), `modelBBox` (model bounding box, used to compute grid origin and unit voxel size), and a mesh [S1, unofficial].
*   **Output:** A complete Sparse Voxel Octree stored in a flat device array `d_SVONodeArray` [S1, unofficial].

**Data Structures:**
*   `SVONode`: Contains `mortonCode` (`uint32_t`), `origin` (`Vector3f`), `width` (`float`), `isLeaf` (`bool`), `childs` (array of 8 `uint32_t` indices), and `parent` (`uint32_t` index) [S1, unofficial].
*   `d_CNodeMortonArray`: Device array of `uint32_t` storing Morton codes of occupied coarse voxels [S1, unofficial].
*   `d_isValidCNodeArray`: Device array of `uint32_t` indicating valid nodes [S1, unofficial].
*   `d_esumCNodesArray`: Device array of `size_t` for exclusive scan results [S1, unofficial].
*   `d_pactCNodeArray`: Device array of `uint32_t` storing compacted, valid Morton codes with flags [S1, unofficial].
*   `d_numTreeNodesArray`: Device array of `size_t`, one entry per compacted node, storing the number of children (8) or 0 [S1, unofficial].
*   `d_sumTreeNodesArray`: Device array of `size_t` for inclusive scan results [S1, unofficial].
*   `d_nodeArray`: Device array of `SVONode`, storing the current level's nodes [S1, unofficial].
*   `d_begMortonArray`: Device array of `uint32_t`, storing the base Morton code for each parent node's children block [S1, unofficial].
*   `d_SVONodeArray`: Global device array accumulating all tree nodes [S1, unofficial].
*   `d_esumTreeNodesArray`: Device array of `size_t`, storing cumulative sums of nodes per depth level [S1, unofficial].

**Constants:**
*   `E_MORTON_32_FLAG`: `0x80000000` (Sign bit, indicates valid/parent node) [S1, unofficial].
*   `D_MORTON_32_FLAG`: `0x7FFFFFFF` (Mask for lower 31 bits) [S1, unofficial].
*   `LOWER_3BIT_MASK`: `0x00000007` (Mask for child index 0–7) [S1, unofficial].

**Steps:**

1.  **Initialization:**
    *   Calculate initial coarse grid size: `gridCNodeSize = mortonEncode_LUT(x-1, y-1, z-1) + 1` for the bounding box dimensions [S1, unofficial].
    *   Align `gridTreeNodeSize` to the next multiple of 8 [S1, unofficial].
    *   Allocate device memory for `gridCNodeSize`, `gridTreeNodeSize`, `gridOrigin`, `unitVoxelSize`, and `unitNodeWidth`. Copy host values to device [S1, unofficial].
    *   Initialize `d_CNodeMortonArray` of size `gridCNodeSize` with zeros [S1, unofficial].
    *   Launch `meshVoxelize` kernel to populate `d_CNodeMortonArray` with Morton codes of occupied coarse voxels [S1, unofficial].

2.  **Compaction Loop (Per Depth Level):**
    *   Resize `d_isValidCNodeArray` to `gridCNodeSize` [S1, unofficial].
    *   Transform `d_CNodeMortonArray` to `d_isValidCNodeArray` using `scanMortonFlag<uint32_t>()` [S1, unofficial].
    *   Perform exclusive scan on `d_isValidCNodeArray` into `d_esumCNodesArray` [S1, unofficial].
    *   Calculate `numCNodes = last element of d_esumCNodesArray + last element of d_isValidCNodeArray`. If `numCNodes` is 0, break loop and print `treeDepth` [S1, unofficial].
    *   (Debug) Copy `d_pactCNodeArray` to host vector `h_pactCNodeArray` if `NDEBUG` is not defined [S1, unofficial].
    *   If `numCNodes > 1`:
        *   Resize `d_numTreeNodesArray` to `numCNodes` with 0 [S1, unofficial].
        *   Clear and resize `d_CNodeMortonArray` to `gridTreeNodeSize` [S1, unofficial].
        *   Get first parent Morton code from `d_pactCNodeArray[0]` and set `d_CNodeMortonArray[firstMortonCode] = firstMortonCode | E_MORTON_32_FLAG` [S1, unofficial].
        *   Launch `cpNumNodes` kernel to populate `d_numTreeNodesArray` [S1, unofficial].
    *   Perform inclusive scan on `d_numTreeNodesArray` into `d_sumTreeNodesArray` [S1, unofficial].
    *   Calculate `numNodes = last element of d_sumTreeNodesArray + 8`. Push `numNodes` to `depthNumNodes` [S1, unofficial].
    *   Clear and resize `d_nodeArray` to `numNodes` with default `SVONode()` [S1, unofficial].
    *   Get `maxMortonCode` from last element of `d_pactCNodeArray` [S1, unofficial].
    *   Clear and resize `d_begMortonArray` to `numCNodes` [S1, unofficial].

3.  **Node Creation:**
    *   If `treeDepth < 2`:
        *   Launch `createNode_1` kernel with `numCNodes` threads. Pass `d_sumTreeNodesArray`, `d_pactCNodeArray`, `d_gridOrigin`, `unitNodeWidth`, `d_begMortonArray`, `d_nodeArray` [S1, unofficial].
        *   Push 0 to `d_esumTreeNodesArray` [S1, unofficial].
    *   If `treeDepth >= 2`:
        *   Launch `createNode_2` kernel with `numCNodes` threads. Pass `d_preChildDepthTreeNodes` (second to last of `d_esumTreeNodesArray`), `d_preDepthTreeNodes` (last of `d_esumTreeNodesArray`), `d_sumTreeNodesArray`, `d_pactCNodeArray`, `d_gridOrigin`, `unitNodeWidth`, `d_begMortonArray`, `d_nodeArray`, and `d_SVONodeArray` offset by `d_preChildDepthTreeNodes` [S1, unofficial].
    *   Append `d_nodeArray` to `d_SVONodeArray` [S1, unofficial].
    *   Push cumulative sum of `numNodes` to `d_esumTreeNodesArray` [S1, unofficial].

4.  **Termination Check:**
    *   Find max element in `d_CNodeMortonArray` [S1, unofficial].
    *   Check if bit 31 is set (`E_MORTON_32_FLAG`). Calculate `numParentCNodes = (max & D_MORTON_32_FLAG) + isValidMorton`. If `numParentCNodes != 0`:
        *   Resize `d_CNodeMortonArray` to `numParentCNodes` [S1, unofficial].
        *   Double `unitNodeWidth`. Copy new `unitNodeWidth` to device [S1, unofficial].
        *   Update `gridCNodeSize` and `gridTreeNodeSize` [S1, unofficial].
        *   If `numNodes/8 == 0`, break. Else continue loop [S1, unofficial].
    *   After loop, set `numTreeNodes` to last element of `d_esumTreeNodesArray` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
E_MORTON_32_FLAG = 0x80000000
D_MORTON_32_FLAG = 0x7FFFFFFF
LOWER_3BIT_MASK = 0x00000007

def morton_encode_3d(x, y, z):
    """Standard 3D Morton code using bit interleaving (LUT-based in GPU implementation)."""
    x = (x | (x << 16)) & 0x000F000000000000
    x = (x | (x << 8))  & 0x0000FF0000000000
    x = (x | (x << 4))  & 0x00000F0000000000
    x = (x | (x << 2))  & 0x0000000000000000
    y = (y | (y << 16)) & 0x000F000000000000
    y = (y | (y << 8))  & 0x0000FF0000000000
    y = (y | (y << 4))  & 0x00000F0000000000
    y = (y | (y << 2))  & 0x0000000000000000
    z = (z | (z << 16)) & 0x000F000000000000
    z = (z | (z << 8))  & 0x0000FF0000000000
    z = (z | (z << 4))  & 0x00000F0000000000
    z = (z | (z << 2))  & 0x0000000000000000
    return (x | y | z)

def build_svo_coarse_to_fine(mesh, surfaceVoxelGridSize, modelBBox):
    # 1. Initialization
    gridOrigin = modelBBox.min
    unitVoxelSize = (modelBBox.max - modelBBox.min) / surfaceVoxelGridSize
    unitNodeWidth = unitVoxelSize.x  # Initialized as unitVoxelSize.x() [S1, unofficial]
    
    # Calculate initial coarse grid size based on bounding box and voxel size [S1, unofficial]
    gridCNodeSize = morton_encode_3d(surfaceVoxelGridSize.x - 1, 
                                     surfaceVoxelGridSize.y - 1, 
                                     surfaceVoxelGridSize.z - 1) + 1
    gridTreeNodeSize = (gridCNodeSize + 7) // 8 * 8  # Align to next multiple of 8 [S1, unofficial]
    
    # Allocate device arrays [S1, unofficial]
    d_CNodeMortonArray = [0] * gridCNodeSize
    d_gridOrigin = gridOrigin
    d_unitNodeWidth = unitNodeWidth
    
    # Voxelize mesh into coarse grid [S1, unofficial]
    # launch_kernel(meshVoxelize, gridCNodeSize, d_CNodeMortonArray, mesh, gridOrigin, unitVoxelSize)
    
    treeDepth = 0
    d_SVONodeArray = []
    d_esumTreeNodesArray = []
    
    while True:
        # 2. Compaction [S1, unofficial]
        d_isValidCNodeArray = [0] * gridCNodeSize
        
        # Flag valid nodes and scan [S1, unofficial]
        # launch_kernel(scanMortonFlag, gridCNodeSize, d_CNodeMortonArray, d_isValidCNodeArray)
        # Simulate flagging: 1 if morton code is valid, 0 otherwise
        d_isValidCNodeArray = [1 if m != 0 else 0 for m in d_CNodeMortonArray]
        
        # Exclusive scan [S1, unofficial]
        d_esumCNodesArray = [0] * gridCNodeSize
        for i in range(1, gridCNodeSize):
            d_esumCNodesArray[i] = d_esumCNodesArray[i-1] + d_isValidCNodeArray[i-1]
        
        last_valid = d_isValidCNodeArray[gridCNodeSize - 1]
        last_esum = d_esumCNodesArray[gridCNodeSize - 1]
        numCNodes = last_esum + last_valid
        
        if numCNodes == 0:
            break  # Break loop and print treeDepth [S1, unofficial]
            
        # Compact valid nodes into d_pactCNodeArray [S1, unofficial]
        d_pactCNodeArray = [m for m in d_CNodeMortonArray if m != 0]
        
        if numCNodes > 1:
            d_numTreeNodesArray = [0] * numCNodes
            # cpNumNodes kernel sets 8 for each parent node [S1, unofficial]
            d_numTreeNodesArray = [8] * numCNodes
            
            # Inclusive scan [S1, unofficial]
            d_sumTreeNodesArray = [0] * numCNodes
            d_sumTreeNodesArray[0] = d_numTreeNodesArray[0]
            for i in range(1, numCNodes):
                d_sumTreeNodesArray[i] = d_sumTreeNodesArray[i-1] + d_numTreeNodesArray[i]
                
            numNodes = d_sumTreeNodesArray[numCNodes - 1] + 8  # Calculate numNodes [S1, unofficial]
        else:
            numNodes = 8
            d_sumTreeNodesArray = [numNodes]
            
        # Resize and clear arrays for current level [S1, unofficial]
        d_nodeArray = [None] * numNodes
        d_begMortonArray = [0] * numCNodes
        
        # 3. Node Creation [S1, unofficial]
        if treeDepth < 2:
            # Launch createNode_1 kernel [S1, unofficial]
            for tid in range(numCNodes):
                sumNodes = d_sumTreeNodesArray[tid]
                pactData = d_pactCNodeArray[tid]
                
                key = pactData & LOWER_3BIT_MASK
                morton = pactData & D_MORTON_32_FLAG
                
                address = sumNodes + key
                tNode = SVONode()
                tNode.mortonCode = morton
                x, y, z = morton3D_32_decode(morton)
                tNode.origin = d_gridOrigin + d_unitNodeWidth * Vector3f(x, y, z)
                tNode.width = d_unitNodeWidth
                d_nodeArray[address] = tNode
                
                d_begMortonArray[tid] = (morton // 8) * 8
                
            d_esumTreeNodesArray.append(0)  # Push 0 [S1, unofficial]
        else:
            preChildDepthTreeNodes = d_esumTreeNodesArray[-2] if len(d_esumTreeNodesArray) >= 2 else 0
            preDepthTreeNodes = d_esumTreeNodesArray[-1]
            
            # Launch createNode_2 kernel [S1, unofficial]
            for tid in range(numCNodes):
                sumNodes = d_sumTreeNodesArray[tid]
                pactData = d_pactCNodeArray[tid]
                
                key = pactData & LOWER_3BIT_MASK
                morton = pactData & D_MORTON_32_FLAG
                
                address = sumNodes + key
                tNode = SVONode()
                tNode.mortonCode = morton
                x, y, z = morton3D_32_decode(morton)
                tNode.origin = d_gridOrigin + d_unitNodeWidth * Vector3f(x, y, z)
                tNode.width = d_unitNodeWidth
                tNode.isLeaf = False
                d_nodeArray[address] = tNode
                
                d_begMortonArray[tid] = (morton // 8) * 8
                
                for i in range(8):
                    childIdx = preChildDepthTreeNodes + tid * 8 + i
                    parentIdx = preDepthTreeNodes + sumNodes + key
                    # d_childArray[childIdx].parent = parentIdx
                    # tNode.childs[i] = childIdx
                    pass  # Child/parent linking handled by kernel logic [S1, unofficial]
            
        # Append current level nodes to global array [S1, unofficial]
        d_SVONodeArray.extend(d_nodeArray)
        d_esumTreeNodesArray.append(numNodes)  # Push cumulative sum [S1, unofficial]
        
        # 4. Termination Check [S1, unofficial]
        maxMorton = max(d_CNodeMortonArray) if d_CNodeMortonArray else 0
        isValidMorton = 1 if (maxMorton & E_MORTON_32_FLAG) else 0
        numParentCNodes = (maxMorton & D_MORTON_32_FLAG) + isValidMorton
        
        if numParentCNodes == 0:
            break  # Prevent infinite loop if max morton is 0 [S1, unofficial]
            
        # Prepare for next level [S1, unofficial]
        d_CNodeMortonArray = [0] * numParentCNodes
        unitNodeWidth *= 2
        d_unitNodeWidth = unitNodeWidth
        
        # Update grid sizes [S1, unofficial]
        gridCNodeSize = numParentCNodes
        gridTreeNodeSize = (gridCNodeSize + 7) // 8 * 8
        
        if numNodes // 8 == 0:
            break  # Termination condition [S1, unofficial]
            
        treeDepth += 1
        
    numTreeNodes = d_esumTreeNodesArray[-1]  # After loop [S1, unofficial]
    return d_SVONodeArray

def morton3D_32_decode(morton, x, y, z):
    """Decode 32-bit Morton code to x, y, z coordinates."""
    x = morton & 0x00000001
    y = (morton & 0x00000002) >> 1
    z = (morton & 0x00000004) >> 2
    x |= (morton & 0x00000010) >> 4
    y |= (morton & 0x00000020) >> 5
    z |= (morton & 0x00000040) >> 6
    x |= (morton & 0x00000100) >> 8
    y |= (morton & 0x00000200) >> 9
    z |= (morton & 0x00000400) >> 10
    x |= (morton & 0x00001000) >> 12
    y |= (morton & 0x00002000) >> 13
    z |= (morton & 0x00004000) >> 14
    x |= (morton & 0x00010000) >> 16
    y |= (morton & 0x00020000) >> 17
    z |= (morton & 0x00040000) >> 18
    x |= (morton & 0x00100000) >> 20
    y |= (morton & 0x00200000) >> 21
    z |= (morton & 0x00400000) >> 22
    x |= (morton & 0x01000000) >> 24
    y |= (morton & 0x02000000) >> 25
    z |= (morton & 0x04000000) >> 26
    return x, y, z

class SVONode:
    def __init__(self):
        self.mortonCode = 0
        self.origin = Vector3f(0, 0, 0)
        self.width = 0.0
        self.isLeaf = True
        self.childs = [0] * 8
        self.parent = 0

class Vector3f:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __add__(self, other):
        return Vector3f(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar):
        return Vector3f(self.x * scalar, self.y * scalar, self.z * scalar)
```

## Operating characteristics
*   **Time Complexity:** Dominated by the voxelization step and the hierarchical scan operations. Each level requires a scan and kernel launches proportional to the number of occupied nodes. The number of levels is logarithmic with respect to the resolution [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of nodes in the SVO. The algorithm uses temporary arrays for scans and flags, roughly doubling the memory requirement per level during construction [S1, unofficial].
*   **Performance:** Efficient for sparse scenes as it avoids allocating memory for empty coarse voxels. Performance scales with the number of occupied voxels and the depth of the tree [S1, unofficial].
*   **Strengths:** Reduces memory overhead for sparse data; leverages GPU parallelism for voxelization and tree construction [S1, unofficial].
*   **Limitations:** Requires careful management of device memory and synchronization. The termination condition must be robust to avoid infinite loops if the max Morton code is 0 [S1, unofficial].

## Background
This method is described in the GitHub repository "GPU-SVO" by Alan-Leo-Wong [S1, unofficial]. It implements a coarse-to-fine voxelization strategy to build an SVO, optimizing for sparse datasets by only refining occupied regions [S1, unofficial].

## Sources
[S1] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
