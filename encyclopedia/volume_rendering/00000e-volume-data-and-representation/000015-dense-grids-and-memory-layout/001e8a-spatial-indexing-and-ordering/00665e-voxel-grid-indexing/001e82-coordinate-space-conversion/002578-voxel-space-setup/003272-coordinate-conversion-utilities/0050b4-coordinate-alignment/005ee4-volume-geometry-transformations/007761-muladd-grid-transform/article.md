# MulAdd Grid Transform

Also called: MulAdd Functor, Scale and Offset

## Overview
The MulAdd Grid Transform applies a linear scaling and offset operation to every voxel in a volume grid, computing $out = src \times scale + offset$ [S1, unofficial]. It modifies the scalar data values while preserving the underlying grid topology, unlike spatial transformations that alter geometric coordinates.

## How it works
**Inputs and Outputs:**
- Input: A source grid (`src`) containing voxel values of type `T`.
- Parameters: A scalar `scale` and a scalar `offset` of type `T`.
- Output: A destination grid (`dest`) with the same tree structure and topology as `src`, containing transformed values.

**Data Structures:**
The method operates on a grid containing a background value (the default for empty voxels) and a set of active voxels [S1, unofficial]. The transformation preserves the tree's topology but updates the values [S1, unofficial].

**Steps:**
1. **Identity Check:** Determine if the transformation is an identity operation. If $|scale - 1.0| < 1.0 \times 10^{-6}$ and $|offset| < 1.0 \times 10^{-6}$, the operation is considered identity [S1, unofficial].
2. **Identity Handling:** If the operation is identity, perform a deep copy of the source grid to create the destination grid [S1, unofficial].
3. **Non-Identity Setup:** If the operation is not identity, create a new destination grid (`dest`) with the same tree structure as the source if it does not exist [S1, unofficial].
4. **Background Transformation:** Compute the new background value by applying the functor to the source grid's background value: $bg_{dest} = bg_{src} \times scale + offset$ [S1, unofficial]. Update `dest`'s background value to $bg_{dest}$ [S1, unofficial].
5. **Voxel Transformation:** Apply the functor to all voxels using `combine2` with `prune=false` [S1, unofficial]. For each voxel with value $v_{src}$, compute $v_{dest} = v_{src} \times scale + offset$ and write it to the corresponding position in `dest` [S1, unofficial].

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
def mul_add_grid_transform(src_grid, scale, offset, epsilon=1e-6):
    # Step 1: Check identity
    is_identity = (abs(scale - 1.0) < epsilon) and (abs(offset) < epsilon)
    if is_identity:
        # Step 2: Deep copy
        dest_grid = Grid()
        dest_grid.tree = copy_tree_structure(src_grid.tree)
        dest_grid.values = copy_array(src_grid.values)
        dest_grid.background = src_grid.background
        return dest_grid
    
    # Step 3: Create new grid with same tree structure
    dest_grid = Grid()
    dest_grid.tree = copy_tree_structure(src_grid.tree)
    
    # Step 4: Transform background
    src_bg = src_grid.background
    dest_grid.background = src_bg * scale + offset
    
    # Step 5: Apply functor to all voxels using combine2 with prune=false
    def transform_functor(src_val):
        return src_val * scale + offset
    
    # combine2 iterates over all voxels in the source tree, applies the functor,
    # and writes the result to the destination grid while preserving topology
    dest_grid.values = apply_functor_to_all_voxels(src_grid.tree, src_grid.values, transform_functor, prune=False)
    
    return dest_grid

def copy_tree_structure(src_tree):
    # Returns a deep copy of the tree topology (nodes and leaves) without copying values
    return src_tree.copy()

def apply_functor_to_all_voxels(tree, values, functor, prune):
    # Iterates over all active voxels in the tree, applies the functor, and returns the transformed values
    new_values = []
    for voxel in tree.active_voxels():
        new_values.append(functor(values[voxel.index]))
    return new_values
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point precision errors may accumulate if the transformation is applied repeatedly. [G] Use double precision for intermediate calculations if high accuracy is required.

## Subtopics

### [Table-Driven Transformation](24019-table-driven-transformation.md)
An optimization technique that replaces matrix-vector multiplication with pre-computed look-up tables for voxel coordinate transformation. It is distinct from incremental transformation and is chosen when performance is critical and the volume resolution is known and bounded.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] NVIDIA-Omniverse/ext-openvdb, https://github.com/NVIDIA-Omniverse/ext-openvdb, fetched 2026-10-27 (unofficial)
