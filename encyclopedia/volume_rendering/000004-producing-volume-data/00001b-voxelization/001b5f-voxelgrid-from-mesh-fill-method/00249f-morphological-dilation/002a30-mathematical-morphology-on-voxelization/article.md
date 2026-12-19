# Mathematical Morphology on Voxelization

Also called: Separable Morphological Operations on Voxels, Voxel Erosion/Dilation

## Overview
Mathematical Morphology on Voxelization performs erosion and dilation on solid voxel grids to modify topology for applications such as pathfinding and visibility culling [S1, unofficial]. It relies on separable logical operations (AND/OR) on binary voxel data, allowing arbitrary kernel sizes to be constructed via iteration along axes [S1, unofficial].

## How it works
**Inputs:** A binary voxel grid $V$ of dimensions $X \times Y \times Z$, where $V(x,y,z) \in \{0, 1\}$ [G].
**Outputs:** A modified voxel grid $V'$ representing the eroded or dilated volume [G].

### Data Structures
*   **Storage:** Voxels are packed into 32-bit integers to leverage bitwise operations [S1, unofficial]. A single integer stores a column of voxels along the Z-axis (or another axis, depending on the memory layout) [S1, unofficial].
*   **Bit Packing:** If the grid depth $Z$ exceeds the integer width $W$ (e.g., 32 bits), multiple integers are required per column, or the operation is performed in slices [S1, unofficial]. For 8192×8192 XY resolution, the Z-resolution can theoretically reach 1024 bits using 32-bit RGBA textures, though driver limitations may reserve some bits [S1, unofficial].
*   **Boundary Handling:** Boundary planes (e.g., $x=0, x=X-1$) must be explicitly handled to prevent edge artifacts, typically by zeroing them out or clamping neighbors [S4, unofficial].

### Algorithm Steps
The core method relies on the separability of morphological operations on binary data [S1, unofficial].

1.  **Separate Axis Processing:** The operation is decomposed into three sequential 1D passes: first along the X and Y directions, then along the Z direction [S1, unofficial]. For a binary voxel $v$, the 1D erosion along an axis with neighborhood radius $r$ is defined as:
    $$ v_{out} = \bigwedge_{i=-r}^{r} v_{neighbor}(i) $$
    The 1D dilation is defined as:
    $$ v_{out} = \bigvee_{i=-r}^{r} v_{neighbor}(i) $$
    where $\wedge$ is logical AND and $\vee$ is logical OR [S1, unofficial].

2.  **Bitwise Implementation (GPU/Vectorized):** The 1D passes are implemented using bitwise shifts on packed integer columns [S1, unofficial].
    *   Let $C$ be an integer representing a column of voxels.
    *   To dilate by 1 voxel along the packed axis: $C_{out} = C \mid (C \ll 1) \mid (C \gg 1)$.
    *   To erode by 1 voxel: $C_{out} = C \& (C \ll 1) \& (C \gg 1)$.
    *   **Cross-Integer Boundary:** Care must be taken when the voxel column spans multiple integers. Bits shifted out of one integer must be combined with bits shifted into it from the adjacent integer in the memory layout [S1, unofficial].

3.  **Iterative Expansion:** To achieve a kernel size larger than 1 (e.g., radius $R$), the 1-pass operation is iterated $R$ times [S1, unofficial]. This allows arbitrary rectangular or cubic kernels without increasing the complexity of the shader/loop logic [S1, unofficial].

4.  **Boundary Zeroing (Erosion Specific):** When eroding, voxels on the grid boundaries (e.g., $x=0, x=X-1$) are typically set to 0 to avoid assuming implicit background values or creating artifacts [S4, unofficial].

### Pseudocode
The following Python-like pseudocode demonstrates the separable erosion on a dense 3D grid. It assumes a standard array layout for clarity; a production GPU implementation would use bitwise operations on packed integers as described in [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def morphological_erosion_separable(grid, radius):
    """
    Performs separable erosion on a 3D binary voxel grid.
    grid: numpy array or list of lists of lists of shape (X, Y, Z) with values 0 or 1.
    radius: int, the erosion radius along each axis.
    """
    X, Y, Z = grid.shape
    # Create output buffer initialized to 0 [G]
    result = [[[0]*Z for _ in range(Y)] for _ in range(X)]

    # Pass 1: Erode along X
    temp_x = [[[0]*Z for _ in range(Y)] for _ in range(X)]
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                all_ones = True
                for r in range(-radius, radius + 1):
                    nx = x + r
                    if 0 <= nx < X:
                        if grid[nx][y][z] == 0:
                            all_ones = False
                            break
                    else:
                        all_ones = False
                        break
                temp_x[x][y][z] = 1 if all_ones else 0

    # Pass 2: Erode along Y
    temp_y = [[[0]*Z for _ in range(Y)] for _ in range(X)]
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                all_ones = True
                for r in range(-radius, radius + 1):
                    ny = y + r
                    if 0 <= ny < Y:
                        if temp_x[x][ny][z] == 0:
                            all_ones = False
                            break
                    else:
                        all_ones = False
                        break
                temp_y[x][y][z] = 1 if all_ones else 0

    # Pass 3: Erode along Z
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                all_ones = True
                for r in range(-radius, radius + 1):
                    nz = z + r
                    if 0 <= nz < Z:
                        if temp_y[x][y][nz] == 0:
                            all_ones = False
                            break
                    else:
                        all_ones = False
                        break
                result[x][y][z] = 1 if all_ones else 0
                
    return result

def morphological_dilation_separable(grid, radius):
    """
    Performs separable dilation on a 3D binary voxel grid.
    Uses logical OR instead of AND.
    """
    X, Y, Z = grid.shape
    result = [[[0]*Z for _ in range(Y)] for _ in range(X)]

    # Pass 1: Dilate along X
    temp_x = [[[0]*Z for _ in range(Y)] for _ in range(X)]
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                any_one = False
                for r in range(-radius, radius + 1):
                    nx = x + r
                    if 0 <= nx < X:
                        if grid[nx][y][z] == 1:
                            any_one = True
                            break
                temp_x[x][y][z] = 1 if any_one else 0

    # Pass 2: Dilate along Y
    temp_y = [[[0]*Z for _ in range(Y)] for _ in range(X)]
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                any_one = False
                for r in range(-radius, radius + 1):
                    ny = y + r
                    if 0 <= ny < Y:
                        if temp_x[x][ny][z] == 1:
                            any_one = True
                            break
                temp_y[x][y][z] = 1 if any_one else 0

    # Pass 3: Dilate along Z
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                any_one = False
                for r in range(-radius, radius + 1):
                    nz = z + r
                    if 0 <= nz < Z:
                        if temp_y[x][y][nz] == 1:
                            any_one = True
                            break
                result[x][y][z] = 1 if any_one else 0
                
    return result
```

### Parameters
*   **Radius ($R$):** The number of voxels to expand/contract. Larger radii require more iterations ($R$ passes of the 1D kernel) [S1, unofficial].
*   **Structuring Element Shape:** While the basic method uses a cubic kernel (equal radius in all axes), separability allows for rectangular kernels by using different radii for X, Y, and Z passes [S1, unofficial]. Specific variants use spherical or cubic elements for specific topological goals [S3].

### Edge Cases and Pitfalls
*   **Boundary Artifacts:** Erosion naturally shrinks the object. If the grid boundaries are not handled (e.g., by zeroing boundary voxels or assuming a background of 0), the result may incorrectly preserve or destroy voxels at the edges [S4, unofficial].
*   **Precision/Bit Packing:** When implementing on GPUs using integer textures, shifting bits across integer boundaries requires reading from adjacent texture coordinates or memory words, which can be costly if not optimized [S1, unofficial].
*   **Thin Structures:** Erosion removes isolated voxels and thin structures (e.g., single-voxel wide bridges), which may be undesirable if the topology must be preserved [S4, unofficial].

## Subtopics

### [Voxel Erosion / Fracture](10370-voxel-erosion-fracture.md)
Voxel Erosion / Fracture is a GPU-accelerated iterative process that removes voxels from a voxelized model using configurable convolution masks, noise, and probability thresholds to simulate fracture or weathering. It builds on [Mathematical Morphology on Voxelization](4702-mathematical-morphology-on-voxelization.md) by introducing stochasticity and boundary-aware removal, distinguishing it from deterministic morphological operations. Unlike [Sparse Voxel Morphology (Dilate/Erode)](20127-sparse-voxel-morphology-dilate-erode.md), which typically operates on sparse data structures, this method is designed for dense voxel grids processed via OpenGL compute shaders, specifically targeting the generation of fragmented datasets for training machine learning models.

### [Sparse Voxel Morphology (Dilate/Erode)](20127-sparse-voxel-morphology-dilate-erode.md)
Sparse Voxel Morphology performs topological dilation and erosion on voxel sets represented as sparse integer coordinate arrays, avoiding dense grid allocation. It solves the problem of efficiently modifying voxel geometry (expanding or shrinking boundaries) for applications like pathfinding, visibility culling, or noise reduction, where memory usage must scale with object size rather than bounding box volume. Unlike dense morphological operations which require allocating memory for the entire bounding box, this method uses sorted-array lookups on packed keys to operate only on occupied voxels.

### Morphological Refinement of Segmentation
Applies morphological opening (erosion followed by dilation) and closing (dilation followed by erosion) to binary segmentation masks to remove small noise and fill small holes [S2, unofficial]. Typically uses a 3x3x3 structuring element of ones [S2, unofficial]. The result is often converted to uint8 (multiplying by 255) for visualization or further processing [S2, unofficial].

### Morphological Simplification
Applies morphological operators to simplify the topology of a selected binary grid, removing gaps and smoothing the shape [S3]. Specifically, it performs dilation using a cube as the structuring element, followed by erosion using a sphere as the structuring element [S3]. This combination helps achieve a grid free of gaps, simplifying downstream mesh extraction (e.g., via Marching Cubes) [S3]. The radii of the structuring elements are user-adjustable parameters [S3].

### Structural Erosion for Center of Mass Calculation
Computes the center of mass for each unique voxel ID after applying two passes of morphological erosion to remove surface noise and thin structures [S4, unofficial]. The erosion kernel checks all 6 immediate neighbors (±x, ±y, ±z); if all neighbors equal the center value, the voxel is kept, otherwise it is set to 0 [S4, unofficial]. Boundary planes are explicitly zeroed [S4, unofficial]. The center of mass is then calculated by accumulating coordinates weighted by the remaining voxel IDs [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(X \cdot Y \cdot Z \cdot R)$, where $R$ is the erosion/dilation radius [G]. Because the operation is separable, the constant factor is small (3 passes per radius unit) [S1, unofficial]. Iteration allows arbitrary kernel sizes without increasing the per-voxel computational complexity significantly [S1, unofficial].
*   **Memory Complexity:** $O(X \cdot Y \cdot Z)$ for dense grids [G]. Bit-packing reduces memory bandwidth requirements when voxels are packed into 32-bit integers [S1, unofficial].
*   **Performance:** The method is significantly faster than lengthy preprocesses because it is purely image-based and relies on the solid voxelization as the only step involving actual scene geometry [S1, unofficial]. It is highly parallelizable and well-suited for GPU implementation using OpenGL/DirectX compute shaders or fragment shaders with MRTs [S1, unofficial].
*   **Strengths:** Fast, simple implementation, arbitrary kernel sizes via iteration, effective for pathfinding and visibility culling [S1, unofficial].
*   **Limitations:** Dense memory allocation makes it inefficient for very sparse scenes compared to sparse methods [S1, unofficial]. Erosion can remove thin structures and isolated voxels, potentially altering topology undesirably [S4, unofficial].

## Background
The method originates from the application of mathematical morphology to solid voxelization for real-time graphics applications [S1, unofficial]. It was highlighted in research on single-pass GPU solid voxelization, where erosion and dilation were used to find eroded interiors for pathfinding and visibility queries, avoiding lengthy preprocesses [S1, unofficial]. The separability of these operations on binary data allows for efficient implementation using bitwise operations on packed voxel columns [S1, unofficial].

## Sources
[S1] Single-pass GPU Solid Voxelization and Applications, https://inria.hal.science/inria-00345291, fetched 2026-10-26 (unofficial)
[S2] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
[S3] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
[S4] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
