# MulAdd Grid Transform

Also called: MulAdd Functor, Scale and Offset

## Overview
The MulAdd Grid Transform applies a linear scaling and offset operation to every voxel in a volume grid, computing $out = src \times scale + offset$ [S1, unofficial]. It modifies the scalar data values while preserving the underlying grid topology [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A source grid (`src`) containing voxel values.
- Parameters: A scalar `scale` and a scalar `offset`.
- Output: A destination grid (`dest`) with the same tree structure and topology as `src`, containing transformed values.

**Data Structures:**
The method operates on a grid containing a background value (the default for empty voxels) and a collection of active voxels. The transformation preserves the tree's topology but updates the values.

**Steps:**
1. **Identity Check:** Determine if the transformation is an identity operation. If $|scale - 1.0| < 1.0 \times 10^{-6}$ and $|offset| < 1.0 \times 10^{-6}$, the operation is considered identity [S1, unofficial].
2. **Identity Handling:** If the operation is identity, perform a deep copy of the source grid [S1, unofficial].
3. **Non-Identity Setup:** If the operation is not identity, create a new destination grid (`dest`) with the same tree structure as the source [S1, unofficial].
4. **Background Transformation:** Compute the new background value by applying the functor to the source grid's background value: $bg_{dest} = bg_{src} \times scale + offset$ [S1, unofficial].
5. **Background Update:** Update `dest`'s background value to $bg_{dest}$ [S1, unofficial].
6. **Voxel Transformation:** Apply the functor to all voxels using `combine2` with `prune=false` [S1, unofficial]. For each voxel with value $v_{src}$, compute $v_{dest} = v_{src} \times scale + offset$ and write it to the corresponding position in `dest` [S1, unofficial].

**Formula:**
$$ out = a \times scale + offset $$
Where:
- $out$: The transformed voxel value.
- $a$: The source voxel value.
- $scale$: The multiplicative factor.
- $offset$: The additive constant.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import copy

def mul_add_grid_transform(src_grid, scale, offset, epsilon=1e-6):
    # Step 1: Check if transformation is identity
    is_identity = abs(scale - 1.0) < epsilon and abs(offset) < epsilon
    if is_identity:
        # Step 2: Deep copy source grid
        dest_grid = Grid()
        dest_grid.tree = copy.deepcopy(src_grid.tree)
        dest_grid.background = src_grid.background
        dest_grid.voxels = copy.deepcopy(src_grid.voxels)
        return dest_grid

    # Step 3: Create new destination grid with same tree structure
    dest_grid = Grid()
    dest_grid.tree = copy.deepcopy(src_grid.tree)

    # Step 4: Compute new background value
    new_background = src_grid.background * scale + offset

    # Step 5: Update destination grid's background
    dest_grid.background = new_background

    # Step 6: Apply functor to all voxels (equivalent to combine2 with prune=false)
    dest_grid.voxels = []
    for voxel in src_grid.voxels:
        transformed_value = voxel.value * scale + offset
        dest_grid.voxels.append(Voxel(voxel.position, transformed_value))

    return dest_grid
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point precision errors may accumulate if the transformation is applied repeatedly [G]. Use double precision for intermediate calculations if high accuracy is required [G].

## Subtopics

### [Table-Driven Transformation](24019-table-driven-transformation.md)
An optimization technique that replaces coordinate-by-matrix multiplication with look-up table accesses during the transformation stage. It exploits the observation that volume transformation involves multiplying matrix elements with integer values bounded by the volume resolution. This method computes each voxel's position independently via direct memory access, contrasting with incremental transformation which computes subsequent positions by adding deltas to the previous voxel's transformed position.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] NVIDIA-Omniverse/ext-openvdb, https://github.com/NVIDIA-Omniverse/ext-openvdb, fetched 2026-10-27 (unofficial)
