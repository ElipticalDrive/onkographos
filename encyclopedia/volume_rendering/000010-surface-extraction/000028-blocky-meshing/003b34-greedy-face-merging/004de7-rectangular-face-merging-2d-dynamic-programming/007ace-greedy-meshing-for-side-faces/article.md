# Greedy Meshing for Side Faces
Also called: SideGreedyMeshing

## Overview
Greedy Meshing for Side Faces is a blocky meshing algorithm that merges exposed side faces (X+, X-, Z+, Z-) of voxels into larger rectangular quads to minimize triangle count [S1, unofficial]. It operates on 2D slices of the voxel data, processing each of the four side orientations separately [S1, unofficial]. It builds on [Rectangular Face Merging (2D Dynamic Programming)](13629-rectangular-face-merging-2d-dynamic-programming.md) by applying similar greedy expansion logic specifically to the vertical side surfaces of a voxel chunk [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A voxel chunk of size `SIZE x effectiveHeight x SIZE` (typically `SIZE=16`) [S1, unofficial].
- Input: A block registry or ID map to determine block types and air [S1, unofficial].
- Output: A list of rectangular quads representing the merged side faces, or a mesh buffer populated with these quads [S1, unofficial].

**Data Structures:**
- `maskXPos`, `maskXNeg`, `maskZPos`, `maskZNeg`: 2D integer arrays of size `[SIZE, effectiveHeight]` [S1, unofficial]. Each cell stores a unique block ID if a face exists, or 0 if empty [S1, unofficial].
- `usedXPos`, `usedXNeg`, `usedZPos`, `usedZNeg`: 2D boolean arrays of size `[SIZE, effectiveHeight]` [S1, unofficial]. Tracks which cells have already been merged into a quad [S1, unofficial].
- `aExtendXPos`, `aExtendXNeg`, `aExtendZPos`, `aExtendZNeg`: 2D integer arrays of size `[SIZE, effectiveHeight]` [S1, unofficial]. Stores the length of continuous segments of identical block IDs in the 'A' direction (X for X-sides, Z for Z-sides) [S1, unofficial].

**Steps:**

1. **Initialize Masks and Used Arrays:**
   Create the four mask arrays and four used arrays, all initialized to 0/false [S1, unofficial].

2. **Populate Masks:**
   Iterate `a` from `0` to `SIZE-1` and `b` from `0` to `effectiveHeight-1` [S1, unofficial].
   - **X+ Face:** Check block at `(a, b, SIZE-1)` [S1, unofficial]. If block is not air and neighbor `(a, b, SIZE)` is air, set `maskXPos[a, b] = id`, else 0 [S1, unofficial].
   - **X- Face:** Check block at `(0, b, a)` [S1, unofficial]. If block is not air and neighbor `(-1, b, a)` is air, set `maskXNeg[a, b] = id`, else 0 [S1, unofficial].
   - **Z+ Face:** Check block at `(a, b, SIZE-1)` [S1, unofficial]. If block is not air and neighbor `(a, b, SIZE)` is air, set `maskZPos[a, b] = id`, else 0 [S1, unofficial].
   - **Z- Face:** Check block at `(a, b, 0)` [S1, unofficial]. If block is not air and neighbor `(a, b, -1)` is air, set `maskZNeg[a, b] = id`, else 0 [S1, unofficial].

3. **Compute 1D Extent Arrays:**
   For each mask, compute the corresponding `aExtend` array using `ComputeExtend` [S1, unofficial]. This calculates the length of continuous segments of identical block IDs in the 'A' direction (X for X-sides, Z for Z-sides) [S1, unofficial].

4. **Process Each Side:**
   Call `ProcessSideLayer` for each of the four sides, passing the respective mask, extent array, used array, dimensions, and a `faceType` integer (3 for +X, 2 for -X, 4 for +Z, 5 for -Z) [S1, unofficial].

5. **ProcessSideLayer Logic:**
   For a given side, iterate `b` (height) from `0` to `sizeB-1` and `a` (width) from `0` to `sizeA-1` [S1, unofficial].
   - Skip if `mask[a, b] == 0` or `used[a, b]` is true [S1, unofficial].
   - Let `id = mask[a, b]` and `w = aExtend[a, b]` [S1, unofficial].
   - **Expand in B direction (height):** Initialize `h = 1` [S1, unofficial]. While `b + h < sizeB`:
     - Set `canExpand = true` [S1, unofficial].
     - Check all `da` from `0` to `w-1` [S1, unofficial].
     - If `mask[a+da, b+h] != id` OR `aExtend[a+da, b+h] < (w - da)` OR `used[a+da, b+h]`, set `canExpand = false` and break [S1, unofficial].
     - If `canExpand` is true, increment `h` [S1, unofficial].
   - **Mark as Used:** Mark rectangle `[a, a+w) x [b, b+h)` as used in the `used` array [S1, unofficial].
   - **Create Face:** Generate a quad for the rectangle `[a, a+w) x [b, b+h)` with the appropriate face type and block ID [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def greedy_mesh_side_faces(blocks, effective_height, size=16):
    # Initialize masks and used arrays
    mask_xpos = [[0] * effective_height for _ in range(size)]
    mask_xneg = [[0] * effective_height for _ in range(size)]
    mask_zpos = [[0] * effective_height for _ in range(size)]
    mask_zneg = [[0] * effective_height for _ in range(size)]
    
    used_xpos = [[False] * effective_height for _ in range(size)]
    used_xneg = [[False] * effective_height for _ in range(size)]
    used_zpos = [[False] * effective_height for _ in range(size)]
    used_zneg = [[False] * effective_height for _ in range(size)]
    
    # Populate masks
    for a in range(size):
        for b in range(effective_height):
            # X+ Face
            if is_not_air(blocks, a, b, size-1) and is_air(blocks, a, b, size):
                mask_xpos[a][b] = get_block_id(blocks, a, b, size-1)
            # X- Face
            if is_not_air(blocks, 0, b, a) and is_air(blocks, -1, b, a):
                mask_xneg[a][b] = get_block_id(blocks, 0, b, a)
            # Z+ Face
            if is_not_air(blocks, a, b, size-1) and is_air(blocks, a, b, size):
                mask_zpos[a][b] = get_block_id(blocks, a, b, size-1)
            # Z- Face
            if is_not_air(blocks, a, b, 0) and is_air(blocks, a, b, -1):
                mask_zneg[a][b] = get_block_id(blocks, a, b, 0)
    
    # Compute 1D extent arrays
    a_extend_xpos = compute_extend(mask_xpos, size, effective_height)
    a_extend_xneg = compute_extend(mask_xneg, size, effective_height)
    a_extend_zpos = compute_extend(mask_zpos, size, effective_height)
    a_extend_zneg = compute_extend(mask_zneg, size, effective_height)
    
    faces = []
    
    # Process each side
    process_side_layer(mask_xpos, a_extend_xpos, used_xpos, size, effective_height, 3, faces)
    process_side_layer(mask_xneg, a_extend_xneg, used_xneg, size, effective_height, 2, faces)
    process_side_layer(mask_zpos, a_extend_zpos, used_zpos, size, effective_height, 4, faces)
    process_side_layer(mask_zneg, a_extend_zneg, used_zneg, size, effective_height, 5, faces)
    
    return faces

def compute_extend(mask, size_a, size_b):
    extend = [[0] * size_b for _ in range(size_a)]
    for a in range(size_a):
        for b in range(size_b):
            if mask[a][b] == 0:
                continue
            length = 0
            while a + length < size_a and mask[a + length][b] == mask[a][b]:
                length += 1
            extend[a][b] = length
    return extend

def process_side_layer(mask, a_extend, used, size_a, size_b, face_type, faces):
    for b in range(size_b):
        for a in range(size_a):
            if mask[a][b] == 0 or used[a][b]:
                continue
            
            id_val = mask[a][b]
            w = a_extend[a][b]
            h = 1
            
            # Expand in B direction (height)
            while b + h < size_b:
                can_expand = True
                for da in range(w):
                    if mask[a + da][b + h] != id_val or a_extend[a + da][b + h] < (w - da) or used[a + da][b + h]:
                        can_expand = False
                        break
                if can_expand:
                    h += 1
                else:
                    break
            
            # Mark as used
            for da in range(w):
                for db in range(h):
                    used[a + da][b + db] = True
            
            # Create face
            faces.append(create_quad(a, b, w, h, face_type, id_val))

def is_not_air(blocks, x, y, z):
    # [G] Check if block at (x,y,z) is not air. Implementation depends on block storage.
    return blocks.get((x, y, z)) != 0

def is_air(blocks, x, y, z):
    # [G] Check if block at (x,y,z) is air. Implementation depends on block storage.
    return blocks.get((x, y, z)) == 0

def get_block_id(blocks, x, y, z):
    # [G] Get block ID at (x,y,z). Implementation depends on block storage.
    return blocks.get((x, y, z))

def create_quad(a, b, w, h, face_type, block_id):
    # [G] Create a quad geometry object. Implementation depends on rendering API.
    return {'a': a, 'b': b, 'w': w, 'h': h, 'face_type': face_type, 'block_id': block_id}
```

**Parameters:**
- `SIZE`: Chunk width/depth, typically 16 [S1, unofficial].
- `effectiveHeight`: Chunk height, varies by implementation [S1, unofficial].
- `faceType`: Integer identifier for the face orientation (3 for +X, 2 for -X, 4 for +Z, 5 for -Z) [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Block ID comparisons must be exact [S1, unofficial].
- Boundaries: Neighbor checks must handle out-of-bounds coordinates (e.g., `x=-1`, `x=SIZE`) as air [S1, unofficial].
- Degenerate Input: Empty chunks or chunks with no exposed side faces result in no quads generated [S1, unofficial].

## Operating characteristics
- Time Complexity: $O(N)$ where $N$ is the number of voxels in the chunk, as each voxel is processed a constant number of times [S1, unofficial].
- Memory Complexity: $O(N)$ for the masks, used arrays, and extent arrays [S1, unofficial].
- Measured Performance: Not given in the sources [S1, unofficial].
- Scaling: Scales linearly with chunk size [S1, unofficial].
- Strengths: Reduces triangle count by merging adjacent side faces [S1, unofficial].
- Limitations: Only merges side faces, not top/bottom [S1, unofficial].
- When to use: When optimizing side face rendering for voxel chunks [S1, unofficial].
- When not to use: Not given in the sources.

## Background
- Origin: The method is implemented in a voxel game project by gera310 [S1, unofficial].
- History: Part of the ongoing development of voxel rendering techniques [S1, unofficial].
- Usage: Used in voxel-based games for efficient mesh generation [S1, unofficial].

## Sources
[S1] gera310/Godot4.6-voxel-with-Csharp-and-GDScript, https://github.com/gera310/Godot4.6-voxel-with-Csharp-and-GDScript, fetched 2026-10-26 (unofficial)
