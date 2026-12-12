# Naive CSG Voxel Operations

Also called: ApplyVoxelVolumeCSGOperations, NaiveCSG, ProcessingNaive, Voxel Volume CSG Operations

## Overview
Naive CSG Voxel Operations is a brute-force GPU kernel that performs Constructive Solid Geometry (CSG) boolean operations on voxel grids by processing every voxel independently [S1, S2, unofficial]. It differs from optimized CSG methods by iterating through all voxels without skipping empty regions or using hierarchical structures [S1, unofficial]. The method implements the GPU kernel for CSG operations described in the parent [Sequential CSG](7629-sequential-csg.md) article [S1, S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
1. `grid1`: The primary `VoxelsGrid` structure containing the base voxel data [S1, unofficial].
2. `grid2`: The secondary `VoxelsGrid` structure [S1, unofficial]. *Note: Source [S1, unofficial] describes a two-grid operation, while source [S2, unofficial] describes a grid-to-primitive operation where `grid2` is implicitly defined by the CSG primitives buffer [S1, S2, unofficial].*
3. `voxelVolumeCSGOperations`: A `StructuredBuffer<VoxelVolumeCSGOperation>` containing the list of CSG operations to apply [S2, unofficial].
4. `numberOfVoxelVolumeCSGOperations`: A `uint` specifying the number of active CSG operations in the buffer [S2, unofficial].

**Outputs:**
* Modified `grid1`: The voxel data is updated in place with the results of the CSG operations [S2, unofficial].

### Data Structures
**VoxelsGrid<T, true>** [S1, unofficial]:
* Inherits from `Grid<T>` [S1, unofficial].
* Contains `mGrid`: A span of type `T` (likely `uint` or `bool` packed into words) [S1, unofficial].
* Contains `mSizeX`, `mSizeY`, `mSizeZ`: Dimensions of the grid [S1, unofficial].
* Contains `mVoxelSize`: Size of a single voxel [S1, unofficial].
* Contains `mOriginX`, `mOriginY`, `mOriginZ`: World space origin [S1, unofficial].
* Accesses voxels via a `Bit` struct which uses `atomicOr`, `atomicAnd`, `atomicXor` for device writes [S1, unofficial].

**VoxelVolumeCSGOperation** [S2, unofficial]:
* `CSGOperator csgOperator`: Enum representing the boolean operation (Union=0, Intersection=1, Difference=2, SmoothUnion=3, SmoothIntersection=4, SmoothDifference=5) [S2, unofficial].
* `CSGPrimitive csgPrimitive`: Enum representing the primitive type (Sphere=0, Cuboid=1) [S2, unofficial].
* `uint materialIndex`: The material ID to assign if the voxel is inside the primitive [S2, unofficial].
* `float4x4 transformMatrix`: The transformation matrix to convert world space to the primitive's local space [S2, unofficial].
* Layout: The total size is 4 + 4 + 4 + 64 = 76 bytes, padded to 80 bytes depending on alignment [S2, unofficial].

### Numbered Steps
1. **Calculate Total Words:** Compute the total number of words in the grid: `numWord = grid1.Size() * grid1.WordSize()` [S1, unofficial].
2. **Dispatch Kernel:** Dispatch the `ApplyVoxelVolumeCSGOperations` compute kernel with thread groups of size `[4, 4, 4]` [S2, unofficial].
3. **Calculate Block Size:** Determine the CUDA block size as the next power of 2 of `numWord`, capped at half the device's max threads dimension: `blockSize = NextPow2(numWord, prop.maxThreadsDim[0] / 2)` [S1, unofficial].
4. **Calculate Grid Size:** Determine the number of blocks: `gridSize = (numWord + blockSize - 1) / blockSize` [S1, unofficial].
5. **Thread Indexing:** Each thread calculates its linear word index: `wordIndex = (blockIdx.x * blockDim.x) + threadIdx.x` [S1, unofficial].
6. **Bounds Check:** If `wordIndex >= numWord`, return immediately [S1, unofficial].
7. **Voxel Index:** Calculate the linear voxel index: `voxelIndex = wordIndex * grid1.WordSize()` [S1, unofficial].
8. **World Position:** Calculate the world position from the voxel ID: `worldPosition = VoxelVolumeToWorldSpace(VoxelToVoxelVolumeSpace(voxelID))` [S2, unofficial].
9. **Read Voxel:** Read the current voxel from the volume: `voxel = GetVoxel(voxelID)` [S2, unofficial].
10. **Iterate Operations:** Loop through all pending CSG operations from index `0` to `numberOfVoxelVolumeCSGOperations - 1` [S2, unofficial].
    a. **Retrieve Operation:** Get the operation: `voxelVolumeCSGOperation = voxelVolumeCSGOperations[index]` [S2, unofficial].
    b. **Transform Position:** Transform the world position into the primitive's local space: `position = mul(voxelVolumeCSGOperation.transformMatrix, float4(worldPosition, 1.0f)).xyz` [S2, unofficial].
    c. **Evaluate Primitive:** Evaluate the CSG primitive at the local position: `evaluatedPrimitive = EvaluateCSGPrimitive(position, voxelVolumeCSGOperation.csgPrimitive)` [S2, unofficial].
    d. **Create Primitive Voxel:** Create a voxel from the evaluation result and the material index: `primitiveVoxel = Voxel::Create(evaluatedPrimitive, voxelVolumeCSGOperation.materialIndex)` [S2, unofficial].
    e. **Apply CSG Operator:** Combine the current voxel and the primitive voxel: `voxel = ApplyCSGOperator(voxel, primitiveVoxel, voxelVolumeCSGOperation.csgOperator)` [S2, unofficial].
11. **Write Voxel:** After the loop, write the final voxel back to the volume: `SetVoxel(voxelID, voxel)` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ApplyVoxelVolumeCSGOperations(grid1, voxelVolumeCSGOperations, numberOfVoxelVolumeCSGOperations):
    # Calculate total words to process
    numWord = grid1.Size() * grid1.WordSize()
    
    # Calculate block size (next power of 2, capped at half device max threads)
    # Source [S1, unofficial] specifies dynamic calculation, [S2, unofficial] uses fixed 64.
    # We implement the dynamic calculation from [S1, unofficial] for completeness.
    maxThreadsDim = 1024  # Standard CUDA limit [G]
    blockSize = 1
    while blockSize * 2 <= numWord and blockSize * 2 <= maxThreadsDim // 2:
        blockSize *= 2
    if blockSize == 0:
        blockSize = 1
        
    # Calculate grid size (number of blocks)
    gridSize = math.ceil(numWord / blockSize)
    
    # Simulate kernel dispatch and thread execution
    for blockIdx_x in range(gridSize):
        for threadIdx_x in range(blockSize):
            # Calculate linear word index from thread/block indices
            wordIndex = (blockIdx_x * blockSize) + threadIdx_x
            
            # Bounds check
            if wordIndex >= numWord:
                continue
            
            # Calculate linear voxel index
            voxelIndex = wordIndex * grid1.WordSize()
            
            # Calculate 3D coordinates (z, y, x) from linear voxel index
            # Source [S1, unofficial] mentions division and modulo on grid1.VoxelsPerSide()
            voxelsPerSide = grid1.VoxelsPerSide()
            z = voxelIndex // (voxelsPerSide * voxelsPerSide)
            y = (voxelIndex // voxelsPerSide) % voxelsPerSide
            x = voxelIndex % voxelsPerSide
            voxelID_3D = (z, y, x)
            
            # Calculate world position
            # VoxelToVoxelVolumeSpace and VoxelVolumeToWorldSpace are standard transforms [G]
            localPos = (x * grid1.VoxelSize() + grid1.OriginX(),
                        y * grid1.VoxelSize() + grid1.OriginY(),
                        z * grid1.VoxelSize() + grid1.OriginZ())
            worldPosition = localPos
            
            # Read current voxel
            voxel = GetVoxel(voxelID_3D)
            
            # Iterate through CSG operations
            for i in range(numberOfVoxelVolumeCSGOperations):
                op = voxelVolumeCSGOperations[i]
                
                # Transform world position to primitive local space
                # Matrix multiplication: position = mul(op.transformMatrix, float4(worldPosition, 1.0f)).xyz
                w = 1.0
                px = op.transformMatrix[0][0]*worldPosition[0] + op.transformMatrix[0][1]*worldPosition[1] + op.transformMatrix[0][2]*worldPosition[2] + op.transformMatrix[0][3]*w
                py = op.transformMatrix[1][0]*worldPosition[0] + op.transformMatrix[1][1]*worldPosition[1] + op.transformMatrix[1][2]*worldPosition[2] + op.transformMatrix[1][3]*w
                pz = op.transformMatrix[2][0]*worldPosition[0] + op.transformMatrix[2][1]*worldPosition[1] + op.transformMatrix[2][2]*worldPosition[2] + op.transformMatrix[2][3]*w
                position = (px, py, pz)
                
                # Evaluate primitive
                isInside = EvaluateCSGPrimitive(position, op.csgPrimitive)
                
                # Create primitive voxel
                primitiveVoxel = Voxel_Create(isInside, op.materialIndex)
                
                # Apply CSG operator
                voxel = ApplyCSGOperator(voxel, primitiveVoxel, op.csgOperator)
            
            # Write back
            SetVoxel(voxelID_3D, voxel)
```

### Parameters
* `blockSize`: The CUDA block size, calculated as the next power of 2 of `numWord`, capped at half the device's max threads dimension [S1, unofficial]. *Note: The actual kernel code in [S2, unofficial] uses a fixed `[numthreads(4, 4, 4)]`.*
* `voxelVolumeCSGOperations`: A `StructuredBuffer<VoxelVolumeCSGOperation>` [S2, unofficial].
* `numberOfVoxelVolumeCSGOperations`: A `uint` [S2, unofficial].

### Edge Cases and Pitfalls
* **Grid Dimensions:** The two input grids must have identical dimensions and voxel sizes, enforced by assertions [S1, unofficial].
* **Precision:** World space to local space transformation involves matrix multiplication, which may introduce floating-point precision errors [S2, unofficial].
* **Empty Regions:** The naive approach processes every voxel, even if the grid is sparse, leading to inefficiency [S1, unofficial].

## Operating characteristics
* **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of voxels and $M$ is the number of CSG operations [S1, S2, unofficial].
* **Memory Complexity:** $O(N)$ for the voxel grid storage, plus $O(M)$ for the CSG operations buffer [S1, S2, unofficial].
* **Performance:** Performance is limited by memory bandwidth and the cost of evaluating CSG primitives for every voxel [S1, unofficial].
* **Strengths:** Simple implementation, no need for hierarchical data structures, easy to parallelize [S1, unofficial].
* **Limitations:** Inefficient for sparse grids or large grids with few primitives [S1, unofficial].
* **When to Use:** Small grids, few primitives, or when simplicity is prioritized over performance [S1, unofficial].
* **When Not to Use:** Large grids, many primitives, or when performance is critical [S1, unofficial].

## Background
* **Origin:** The method is part of the `cuda-mesh-voxelization` project by bigmat18 [S1, unofficial] and the `Voxels` project by Tantenfisch [S2, unofficial].
* **History:** It represents a straightforward GPU-based approach to CSG voxelization, contrasting with more complex CPU-based sequential CSG methods [S1, S2, unofficial].
* **Usage:** Used in real-time voxel rendering applications where simplicity and GPU parallelism are key [S1, S2, unofficial].

## Sources
[S1] bigmat18/cuda-mesh-voxelization, https://github.com/bigmat18/cuda-mesh-voxelization, fetched 2026-10-26 (unofficial)
[S2] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
