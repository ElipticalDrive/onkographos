# AccuTile Slice Intersection
Also called: processTiles

## Overview
AccuTile Slice Intersection is an algorithm that iterates through tile slices along a specified axis to compute the exact range of tiles touched by a 2D Gaussian ellipse, emitting key-value pairs for sorting [S1, unofficial]. It builds on [SNUGBOX Tile Culling](24734-snugbox-tile-culling.md) by refining bounding box estimates into precise tile indices.

## How it works
The algorithm iterates through tile boundaries along one axis (determined by `isY`) to find the exact vertical or horizontal span of the ellipse [S1, unofficial]. It uses the ellipse's geometric properties (minimum/maximum coordinates and argument indices) to determine the precise tile range [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `isY`: Boolean flag indicating whether to iterate along the Y-axis (true) or X-axis (false) [S1, unofficial].
- `rect_min`, `rect_max`: The bounding box of the tile grid region to consider (in tile coordinates) [S1, unofficial].
- `bbox_min`, `bbox_max`: The minimum and maximum coordinates of the ellipse in the respective axis space [S1, unofficial].
- `bbox_argmin`, `bbox_argmax`: The indices or coordinates corresponding to the ellipse's extrema [S1, unofficial].
- `BLOCK_U`, `BLOCK_V`: The width and height of a tile in pixel coordinates [S1, unofficial].
- `grid.x`: The total width of the grid in tiles (used for key generation) [S1, unofficial].
- `gaussian_keys_unsorted`, `gaussian_values_unsorted`: Output arrays for storing sorted keys and values [S1, unofficial].
- `idx`: The unique identifier for the current Gaussian [S1, unofficial].
- `depth`: The depth value associated with the Gaussian (used for sorting stability) [S1, unofficial].
- `tiles_count`: Accumulator for the number of intersected tiles [S1, unofficial].
- `off`: Output array offset index [S1, unofficial].
- `u`: The current tile index along the iteration axis [G].

**Outputs:**
- `tiles_count`: Updated count of tiles intersected by the ellipse [S1, unofficial].
- `gaussian_keys_unsorted`: Array of keys, where each key encodes the tile index and depth [S1, unofficial].
- `gaussian_values_unsorted`: Array of values, storing the Gaussian index `idx` [S1, unofficial].

### Data Structures
The algorithm operates on standard floating-point and integer types [S1, unofficial]. The key format is a 64-bit integer constructed from a 32-bit tile index and a 32-bit depth value, calculated as `key = (tile_index << 32) | depth_bits` [S1, unofficial].

### Steps
1. **Axis Swap**: If `isY` is true, swap the x and y components of `rect_min`, `rect_max`, `bbox_min`, `bbox_max`, `bbox_argmin`, and `bbox_argmax` [S1, unofficial]. This normalizes the problem to always iterate along the X-axis of the transformed coordinate system [G].
2. **Initialize Lines**: Set `intersect_max_line` to `(bbox_max.y, bbox_min.y)` and `intersect_min_line` to `(bbox_max.y, bbox_min.y)` [G]. Set `min_line` to `rect_min.x * BLOCK_U` and `max_line` to `rect_max.x * BLOCK_U` [G].
3. **Compute Max Intersection**: If `max_line <= bbox_max.x`, compute `intersect_max_line` using `computeEllipseIntersection` at `max_line` [S1, unofficial].
4. **Determine Ellipse Minimum (y)**: If `min_line <= bbox_argmin.y < max_line`, set `ellipse_min = bbox_min.y`; otherwise, set `ellipse_min = min(intersect_min_line.x, intersect_max_line.x)` [S1, unofficial].
5. **Determine Ellipse Maximum (y)**: If `min_line <= bbox_argmax.y < max_line`, set `ellipse_max = bbox_max.y`; otherwise, set `ellipse_max = max(intersect_min_line.y, intersect_max_line.y)` [S1, unofficial].
6. **Calculate Tile Range**: Compute `min_tile_v = max(rect_min.y, min(rect_max.y, (int)(ellipse_min / BLOCK_V)))` and `max_tile_v = min(rect_max.y, max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1)))` [S1, unofficial].
7. **Update Count**: Add `max_tile_v - min_tile_v` to `tiles_count` [S1, unofficial].
8. **Emit Keys**: If `gaussian_keys_unsorted` is not null, loop `v` from `min_tile_v` to `max_tile_v - 1`: compute `key = (u * grid.x + v) << 32 | depth` (cast to `uint32_t`), set `gaussian_keys_unsorted[off] = key`, set `gaussian_values_unsorted[off] = idx`, and increment `off` [S1, unofficial].
9. **Update Lines for Next Iteration**: Set `intersect_min_line = intersect_max_line` and `min_line = max_line` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def accuTileSliceIntersection(isY, rect_min, rect_max, bbox_min, bbox_max,
                              bbox_argmin, bbox_argmax, BLOCK_U, BLOCK_V,
                              grid_x, gaussian_keys_unsorted, gaussian_values_unsorted,
                              idx, depth, tiles_count, off, u):
    # Step 1: Axis Swap
    if isY:
        rect_min = (rect_min.y, rect_min.x)
        rect_max = (rect_max.y, rect_max.x)
        bbox_min = (bbox_min.y, bbox_min.x)
        bbox_max = (bbox_max.y, bbox_max.x)
        bbox_argmin = (bbox_argmin.y, bbox_argmin.x)
        bbox_argmax = (bbox_argmax.y, bbox_argmax.x)

    # Step 2: Initialize Lines
    max_line = rect_max.x * BLOCK_U
    intersect_max_line = (bbox_max.y, bbox_min.y)
    intersect_min_line = (bbox_max.y, bbox_min.y)
    min_line = rect_min.x * BLOCK_U

    # Step 3: Compute Max Intersection
    if max_line <= bbox_max.x:
        # computeEllipseIntersection(max_line) [G: sources do not provide implementation]
        intersect_max_line = (bbox_max.y, bbox_min.y)

    # Step 4: Determine Ellipse Minimum (y)
    if min_line <= bbox_argmin.y < max_line:
        ellipse_min = bbox_min.y
    else:
        ellipse_min = min(intersect_min_line.x, intersect_max_line.x)

    # Step 5: Determine Ellipse Maximum (y)
    if min_line <= bbox_argmax.y < max_line:
        ellipse_max = bbox_max.y
    else:
        ellipse_max = max(intersect_min_line.y, intersect_max_line.y)

    # Step 6: Calculate Tile Range
    min_tile_v = max(rect_min.y, min(rect_max.y, int(ellipse_min / BLOCK_V)))
    max_tile_v = min(rect_max.y, max(rect_min.y, int(ellipse_max / BLOCK_V + 1)))

    # Step 7: Update Count
    tiles_count += max_tile_v - min_tile_v

    # Step 8: Emit Keys
    if gaussian_keys_unsorted is not None:
        for v in range(min_tile_v, max_tile_v):
            key = ((u * grid_x + v) << 32) | (depth & 0xFFFFFFFF)
            gaussian_keys_unsorted[off] = key
            gaussian_values_unsorted[off] = idx
            off += 1

    # Step 9: Update Lines for Next Iteration
    intersect_min_line = intersect_max_line
    min_line = max_line
```

### Parameters
- `BLOCK_U`, `BLOCK_V`: Tile dimensions in pixels [S1, unofficial].
- `grid.x`: Grid width in tiles [S1, unofficial].

### Edge Cases and Pitfalls
- **Precision**: Floating-point division and casting to integer can introduce off-by-one errors. The use of `+1` in `ellipse_max / BLOCK_V + 1` helps ensure coverage [S1, unofficial].
- **Boundaries**: The algorithm clamps `min_tile_v` and `max_tile_v` to `rect_min.y` and `rect_max.y` to stay within the valid tile grid [S1, unofficial].
- **Degenerate Input**: If `bbox_argmin` or `bbox_argmax` are outside the range `[min_line, max_line]`, the algorithm falls back to the computed intersection points [S1, unofficial].

## Operating characteristics
- **Time Complexity**: O(1) per Gaussian for the arithmetic steps, plus O(N) for emitting keys where N is the number of intersected tiles [G].
- **Memory Complexity**: O(1) auxiliary space, plus output storage for keys and values [G].
- **Strengths**: Precise tile coverage calculation, efficient for sparse scenes [G].
- **Limitations**: Requires accurate ellipse intersection computation; performance depends on the cost of `computeEllipseIntersection` [G].

## Background
AccuTile Slice Intersection is part of the Speedy Splat Rasterizer, an optimized implementation of 3D Gaussian Splatting [S1, unofficial]. It was developed to improve the efficiency of tile-based rasterization by accurately determining which tiles a Gaussian splat affects [S1, unofficial]. The method is designed to work in conjunction with SNUGBOX Tile Culling to minimize the number of tiles processed [S1, unofficial].

## Sources
[S1] j-alex-hanson/speedy-splat-rasterizer, https://github.com/j-alex-hanson/speedy-splat-rasterizer, fetched 2026-11-06 (unofficial)
