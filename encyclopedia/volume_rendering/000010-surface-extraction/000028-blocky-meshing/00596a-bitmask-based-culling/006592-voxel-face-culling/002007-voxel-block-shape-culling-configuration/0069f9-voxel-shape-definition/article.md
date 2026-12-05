# Voxel Shape Definition

Also called: AABB Voxel Shape, Block Voxel Shape

## Overview
Voxel Shape Definition is a method for defining complex block boundaries using one or more axis-aligned bounding boxes (AABBs) aligned to the 3-D world grid [S1]. It solves the problem of determining which faces of adjacent blocks are occluded and which require rendering, as well as handling collision detection for block connectivity [S1]. It is distinct from general geometry definitions by operating on a discrete pixel grid (1/16th of a block) with an origin at the block corner, rather than a continuous space with an origin at the block center [S1].

## How it works
### Inputs and Outputs
- **Input**: A JSON definition file containing `format_version`, an `identifier`, and an array of `boxes` (AABBs) [S1].
- **Output**: A registered voxel shape used by the renderer for face culling and by the physics engine for collision detection [S1].

### Data Structures
The voxel shape is defined by a JSON structure [S1]. The core data structure is an array of AABBs [S1].

**JSON Layout:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```json
{
  "format_version": "1.21.110",
  "minecraft:voxel_shape": {
    "description": {
      "identifier": "namespace:name"
    },
    "shape": {
      "boxes": [
        { "min": [x, y, z], "max": [x, y, z] }
      ]
    }
  }
}
```

**AABB Definition:**
Each box is defined by two 3D vectors, `min` and `max` [S1].
- `min`: `[x_min, y_min, z_min]`
- `max`: `[x_max, y_max, z_max]`
- Constraint: `min[i] < max[i]` for all axes $i \in \{X, Y, Z\}$ [S1].

### Culling Logic
The renderer uses voxel shapes to determine if a face of a block should be rendered [S1]. The logic proceeds as follows [S1]:
1. **Face Slice Computation**: For a given face of a block, compute a "face slice" from the block's voxel shape at the specific boundary coordinate [S1].
2. **Neighbor Comparison**: Compute the opposite face slice from the neighboring block's voxel shape [S1].
3. **Coverage Check**: If the neighbor's face slice fully covers the current block's face slice, the face is culled (hidden) [S1].
4. **Fallback**: If voxel shape comparison indicates the face should remain visible, the renderer still checks standard culling rules (e.g., transparency layers) [S1]. A shared layer may still cull the face [S1].

**Face Slice Boundaries:**
The six faces correspond to specific axis boundaries in the 0–16 pixel space [S1]:
- **North**: Z = 0
- **South**: Z = 16
- **West**: X = 0
- **East**: X = 16
- **Down**: Y = 0
- **Up**: Y = 16

### Pseudocode
The following pseudocode implements the face culling check for a single face between two blocks [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_face_culled(shape_a, shape_b, face_axis, boundary):
    """
    Determines if the face of block A at `boundary` along `face_axis`
    is fully occluded by block B.
    """
    slice_a = compute_face_slice(shape_a, face_axis, boundary)
    slice_b = compute_face_slice(shape_b, face_axis, boundary)
    if not slice_a or not slice_b:
        return False
    return is_subset_2d(slice_a, slice_b)

def compute_face_slice(shape, axis, boundary):
    """
    Projects the voxel shape onto the 2D plane of the face boundary.
    Returns a list of 2D rectangles [x_min, y_min, x_max, y_max].
    """
    slices = []
    for box in shape:
        mn = box['min']
        mx = box['max']
        if mn[axis] <= boundary <= mx[axis]:
            axes = [i for i in range(3) if i != axis]
            slices.append([mn[axes[0]], mn[axes[1]], mx[axes[0]], mx[axes[1]]])
    return slices

def is_subset_2d(rects_a, rects_b):
    """
    Checks if the union of rectangles in rects_a is fully contained
    within the union of rectangles in rects_b.
    Uses a grid-based coverage check for integer pixel coordinates.
    """
    if not rects_a:
        return False
    min_x = min(r[0] for r in rects_a)
    min_y = min(r[1] for r in rects_a)
    max_x = max(r[2] for r in rects_a)
    max_y = max(r[3] for r in rects_a)
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    coverage = [[False] * width for _ in range(height)]
    for r in rects_a:
        x0, y0, x1, y1 = r
        for y in range(y0 - min_y, y1 - min_y + 1):
            for x in range(x0 - min_x, x1 - min_x + 1):
                if 0 <= y < height and 0 <= x < width:
                    coverage[y][x] = True
    for r in rects_b:
        x0, y0, x1, y1 = r
        for y in range(y0 - min_y, y1 - min_y + 1):
            for x in range(x0 - min_x, x1 - min_x + 1):
                if 0 <= y < height and 0 <= x < width:
                    coverage[y][x] = False
    return not any(coverage)
```

### Parameters and Constraints
- **format_version**: Must be `"1.21.110"` or later [S1].
- **identifier**: String in `namespace:name` format. The namespace cannot be `minecraft` [S1].
- **boxes**: Array of up to 32 AABBs [S1].
- **Units**: Coordinates are in pixels, where 1 pixel = 1/16th of a block [S1].
- **Range**: A standard block spans 0 to 16 on each axis. Boxes can extend from -30 to 30 pixels globally [S1].
- **Volume**: Boxes must have positive volume and overlap the base 16×16×16 block region by at least 1 pixel [S1].

### Edge Cases and Pitfalls
1. **Default Shape**: If `culling_shape` is omitted in the geometry component, the default `minecraft:empty` is used, which is non-occluding [S1].
2. **Full Block Override**: If `minecraft:geometry.full_block` is specified, `minecraft:unit_cube` (16×16×16) is automatically selected as the culling shape, and any custom shape is ignored [S1].
3. **Registry Limit**: The system stores up to 4,500 unique custom shapes [S1]. If this limit is reached, subsequent shapes are not loaded, and their `culling_shape` is set to `minecraft:empty` [S1].
4. **Skip Conditions**: A block can skip voxel shape comparisons by setting `culling_shape` to `minecraft:empty` or providing a non-default condition (e.g., for foliage) [S1].
5. **Coordinate System Difference**: Voxel shape origin is at the block corner (0,0,0) with range 0–16 [S1]. Geometry origin is at the block center (-8 to 8) with range -8 to 8 [S1].
6. **Culling Rules Interaction**: Even if voxel shape comparison indicates a face is visible, the renderer still checks culling rules (e.g., transparency layers) [S1]. A shared layer may still cull the face [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Reduces rendering load by hiding occluded faces [S1]. Performance gain depends on the density of occluding shapes in the scene [S1].
- **Limitations**: Limited to axis-aligned boxes [S1]. Complex curved surfaces must be approximated by multiple AABBs [S1].

## Background
Voxel shapes were introduced in Minecraft: Bedrock Edition to improve rendering performance through face culling and to provide a standardized method for collision detection [S1]. They are part of the behavior pack system, defined in JSON files within the `shapes/` folder [S1]. The system was formalized around version 1.21.110 [S1].

## Sources
[S1] Voxel Shapes, https://learn.microsoft.com/ga-ie/minecraft/creator/documents/voxelshapes?view=minecraft-bedrock-stable, fetched 2026-10-27
