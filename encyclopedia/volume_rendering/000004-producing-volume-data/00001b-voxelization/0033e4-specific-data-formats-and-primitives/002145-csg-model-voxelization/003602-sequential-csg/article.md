# Sequential CSG

Also called: Constructive Solid Geometry (CSG), SequentialCSG

## Overview
Sequential CSG performs boolean operations (Union, Intersection, Difference) on two voxel grids by iterating through data sequentially and utilizing word-level parallelism to process multiple voxels per CPU instruction [S2, unofficial]. It differs from hierarchical methods like VDB by treating the grid as a flat array of words, applying operations without skipping empty regions or leveraging tree structures for acceleration [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Two voxel grids (`grid1V`, `grid2V`) of identical dimensions and structure [S2, unofficial].
- Input: A boolean operation function `Op` (Union, Intersection, or Difference) [S2, unofficial].
- Output: `grid1V` modified in-place to contain the result of `Op(grid1V, grid2V)` [S2, unofficial].

**Data Structures:**
The method operates on `HostVoxelsGrid` structures [S2, unofficial].
- `grid1V.Size()`: Total number of voxels in the grid [S2, unofficial].
- `grid1V.WordSize()`: Number of voxels packed into a single word [S2, unofficial].
- `grid1V.VoxelsPerSide()`: Side length of the cubic grid, denoted as $S$ [S2, unofficial].
- `grid1V.Word(x, y, z)`: Returns a reference to the word containing the voxel at coordinates $(x, y, z)$ [S2, unofficial].

**Steps:**
1. Calculate the total number of words to process:
   $$ \text{numWord} = \lceil \frac{\text{grid1V.Size()}}{\text{grid1V.WordSize()}} \rceil $$
   In integer arithmetic:
   ```python
   numWord = (grid1V.Size() + grid1V.WordSize() - 1) // grid1V.WordSize()
   ```
2. Iterate through each word index `i` from `0` to `numWord - 1` [S2, unofficial].
3. Calculate the linear voxel index for the start of the current word:
   ```python
   voxelIndex = i * grid1V.WordSize()
   ```
4. Derive the 3D coordinates $(z, y, x)$ from the linear voxel index using the grid's side length $S$:
   ```python
   z = voxelIndex // (S * S)
   y = (voxelIndex % (S * S)) // S
   x = voxelIndex % S
   ```
5. Apply the operation function `Op` to the words at the calculated coordinates:
   ```python
   Op(grid1V.Word(x, y, z), grid2V.Word(x, y, z))
   ```

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sequential_csg(grid1V, grid2V, Op):
    """
    Perform boolean operation Op on grid1V and grid2V sequentially.
    Op is a functor that modifies the first argument using the second.
    """
    S = grid1V.VoxelsPerSide()
    word_size = grid1V.WordSize()
    total_voxels = grid1V.Size()
    
    # Calculate number of words
    num_word = (total_voxels + word_size - 1) // word_size
    
    for i in range(num_word):
        # Calculate linear voxel index for the start of the current word
        voxel_index = i * word_size
        
        # Derive 3D coordinates (z, y, x)
        z = voxel_index // (S * S)
        y = (voxel_index % (S * S)) // S
        x = voxel_index % S
        
        # Apply the operation to the words at (x, y, z)
        Op(grid1V.Word(x, y, z), grid2V.Word(x, y, z))
```

**Parameters:**
- `Op`: A function object or lambda that takes two word values and returns the result of the boolean operation [S2, unofficial].
- Template parameter `Types::SEQUENTIAL` selects this implementation variant in some libraries [S2, unofficial].

**Edge Cases and Pitfalls:**
- Grids must have identical dimensions and word layouts to prevent out-of-bounds access [S2, unofficial].
- The method processes every word regardless of sparsity, leading to unnecessary computation on empty regions [S2, unofficial].

## Subtopics

### [Naive CSG Voxel Operations](8926-naive-csg-voxel-operations.md)
Naive CSG Voxel Operations is a brute-force GPU kernel that performs Constructive Solid Geometry (CSG) boolean operations on voxel grids by processing every voxel independently[unofficial]. It differs from optimized CSG methods by iterating through all voxels without skipping empty regions or using hierarchical structures[unofficial]. The method implements the GPU kernel for CSG operations described in the parent [Sequential CSG](7629-sequential-csg.md) article[unofficial].

### Hierarchical CSG Union (Internal Nodes)
**Definition:** A boolean union operation performed on the tree structure of VDB grids, processing whole branches rather than voxel-by-voxel [S1, unofficial]. It acts as an acceleration structure for CSG by scaling complexity with the number of intersecting LeafNodes [S1, unofficial].
**Steps:** Iterate through all child indices `n` of the current `InternalNode` [S1, unofficial]. If the current node's child `n` is already inside (`isChildInside`), skip it [S1, unofficial]. If the other node's child `n` is inside, mark the current node's child `n` as inside (`makeChildInside`) [S1, unofficial]. If the current node's child `n` is outside, check if the other node's child `n` exists (`isChild`) [S1, unofficial]. If it exists, transfer the child pointer from `other` to `this`, unsetting the child in `other` [S1, unofficial]. If the current node's child `n` is outside but the other node's child `n` exists, recursively call `csgUnion` on the child pointers of both nodes [S1, unofficial]. After recursion, if the resulting child in `this` is empty, mark the child `n` as inside (`makeChildInside`) to prune the empty subtree [S1, unofficial].
**Layout:** `InternalNode` contains an array `InternalDAT` of child pointers [S1, unofficial]. Methods `isChildInside(n)`, `makeChildInside(n)`, `isChildOutside(n)`, `setChild(n, child)`, `unsetChild(n)`, and `isEmpty()` are used to manage child state and pointers [S1, unofficial].

## Operating characteristics
**Time Complexity:** $O(W)$, where $W$ is the total number of words, as the algorithm iterates through every word regardless of content [S2, unofficial].
**Memory Complexity:** $O(1)$ auxiliary space, as the operation is performed in-place on `grid1V` [S2, unofficial].
**Measured Performance:** For CSG Union at $2,048^3$ resolution, VDB[6,5,4,3] takes $< 0.01$s while DT-Grid takes $0.37$s [S1, unofficial]. For CSG Intersection at $8,192^3$ resolution, VDB[6,5,4,3] takes $0.02$s while DT-Grid takes $2.46$s [S1, unofficial]. For CSG Difference at $8,192^3$ resolution, VDB[6,5,4,3] takes $0.03$s while DT-Grid takes $4.53$s [S1, unofficial].
**Scaling:** Performance scales linearly with grid resolution [S2, unofficial].
**Strengths and Limitations:** Strengths include simple implementation and efficient word-level parallelism on CPU without tree traversal overhead [S2, unofficial]. Limitations include processing all words regardless of sparsity, making it slower than hierarchical methods for sparse data [S1, unofficial][S2, unofficial].
**When to Use:** Small, dense grids where overhead of hierarchical structures is not justified [S2, unofficial]. CPU-based implementations where word-level parallelism is desired [S2, unofficial].
**When Not to Use:** Large, sparse datasets where hierarchical acceleration structures are preferred [S1, unofficial].

## Background
Sequential CSG serves as a baseline for boolean operations on voxel grids, often implemented for dense data structures like DT-Grid [S1, unofficial][S2, unofficial]. It contrasts with hierarchical methods such as VDB, which use tree structures to accelerate operations by processing whole branches of nodes rather than individual voxels [S1, unofficial]. The sequential approach is detailed in CPU-based voxelization libraries [S2, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
[S2] bigmat18/cuda-mesh-voxelization, https://github.com/bigmat18/cuda-mesh-voxelization, fetched 2026-10-26 (unofficial)
