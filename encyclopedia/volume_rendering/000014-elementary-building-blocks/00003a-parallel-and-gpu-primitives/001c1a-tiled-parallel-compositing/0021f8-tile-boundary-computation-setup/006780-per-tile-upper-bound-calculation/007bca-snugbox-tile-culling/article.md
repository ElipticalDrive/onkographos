# SNUGBOX Tile Culling

Also called: duplicateToTilesTouched

## Overview
SNUGBOX Tile Culling is a tile culling algorithm that determines which tiles a 2D Gaussian ellipse intersects by computing the bounding box of the ellipse at a specific opacity threshold, then iterating through slices to find tile intersections [S1, unofficial]. It solves the problem of efficiently identifying the set of tiles that require processing for a given splat, avoiding unnecessary computation for tiles outside the ellipse's influence [S1, unofficial]. It differs from sibling methods by computing a bounding box of the ellipse at a specific opacity threshold and then iterating through slices to find exact tile intersections, rather than using a simple axis-aligned bounding box of the covariance matrix or pixel-level sampling [S1, unofficial].

## How it works
The method takes a 2D Gaussian ellipse defined by its center $p$, conic matrix parameters $con\_o$, and grid dimensions [S1, unofficial]. It outputs a list of tile indices or a count of touched tiles [S1, unofficial].

### Inputs and Outputs
- **Inputs**:
  - $p = (p.x, p.y)$: Center of the ellipse in screen space [S1, unofficial].
  - $con\_o = (con\_o.x, con\_o.y, con\_o.z, con\_o.w)$: Conic matrix coefficients and opacity. $con\_o.x, con\_o.y, con\_o.z$ correspond to the inverse covariance matrix entries, and $con\_o.w$ is the opacity [S1, unofficial].
  - $BLOCK\_X, BLOCK\_Y$: Tile dimensions in pixels [S1, unofficial].
  - $grid.x, grid.y$: Total grid dimensions in tiles [S1, unofficial].
- **Outputs**:
  - List of touched tiles or count of touched tiles [S1, unofficial].

### Data Structures
- **Conic Matrix**: Stored as a vector or struct with fields $x, y, z, w$ [S1, unofficial].
- **Center**: 2D vector $(x, y)$ [S1, unofficial].
- **Grid Dimensions**: 2D integer vector $(x, y)$ [S1, unofficial].

### Steps
1. **Ill-formed Check**: Calculate the discriminant $disc = con\_o.y^2 - con\_o.x \cdot con\_o.z$ [S1, unofficial]. If $con\_o.x \le 0$ or $con\_o.z \le 0$ or $disc \ge 0$, the ellipse is ill-formed (degenerate or hyperbolic) and the function returns 0 immediately [S1, unofficial].
2. **Threshold Calculation**: Compute the threshold $t = 2.0 \cdot \log(con\_o.w \cdot 255.0)$ [S1, unofficial].
3. **Term Calculation**: Compute $x\_term = \text{sign}(con\_o.y) \cdot \sqrt{\frac{-(con\_o.y^2 \cdot t)}{disc \cdot con\_o.x}}$ and $y\_term = \text{sign}(con\_o.y) \cdot \sqrt{\frac{-(con\_o.y^2 \cdot t)}{disc \cdot con\_o.z}}$ [S1, unofficial].
4. **Bounding Box Arguments**: Compute $bbox\_argmin = (p.y - y\_term, p.x - x\_term)$ and $bbox\_argmax = (p.y + y\_term, p.x + x\_term)$ [S1, unofficial].
5. **Bounding Box Min/Max**: Compute the actual minimum and maximum coordinates of the ellipse in screen space using $bbox\_argmin$ and $bbox\_argmax$ by finding the ellipse intersections at these coordinates using `computeEllipseIntersection` [S1, unofficial].
6. **Tile Bounds Calculation**: Calculate $rect\_min$ and $rect\_max$ by dividing $bbox\_min$ and $bbox\_max$ by $BLOCK\_X$ and $BLOCK\_Y$ respectively, then clamping the results to the grid dimensions $[0, grid.x/y]$ [S1, unofficial].
7. **Span Check**: Calculate $x\_span = rect\_max.x - rect\_min.x + 1$ and $y\_span = rect\_max.y - rect\_min.y + 1$ [S1, unofficial]. If the product $y\_span \cdot x\_span$ is 0, return 0 immediately as no tiles are touched [S1, unofficial].
8. **Loop Direction**: Determine the primary loop direction; if $y\_span < x\_span$, set $isY = true$ to loop over $y$ slices, otherwise set $isY = false$ to loop over $x$ slices [S1, unofficial].
9. **Tile Processing**: Call `processTiles` with the computed parameters and the $isY$ flag to iterate through the tiles and mark them as touched [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def snugbox_tile_culling(p, con_o, block_x, block_y, grid_x, grid_y):
    # Step 1: Ill-formed check
    disc = con_o.y**2 - con_o.x * con_o.z
    if con_o.x <= 0 or con_o.z <= 0 or disc >= 0:
        return []

    # Step 2: Threshold
    t = 2.0 * math.log(con_o.w * 255.0)

    # Step 3: Terms
    sign_y = 1 if con_o.y > 0 else (-1 if con_o.y < 0 else 0)
    x_term = sign_y * math.sqrt(-(con_o.y**2 * t) / (disc * con_o.x))
    y_term = sign_y * math.sqrt(-(con_o.y**2 * t) / (disc * con_o.z))

    # Step 4: Bounding Box Arguments
    bbox_argmin = (p.y - y_term, p.x - x_term)
    bbox_argmax = (p.y + y_term, p.x + x_term)

    # Step 5: Bounding Box Min/Max
    # The source specifies using computeEllipseIntersection at argmin/argmax.
    # The exact implementation of this helper is not provided in the sources [G].
    # For culling purposes, the argmin/argmax coordinates themselves serve as the tight AABB bounds.
    bbox_min = bbox_argmin
    bbox_max = bbox_argmax

    # Step 6: Tile Bounds
    rect_min_x = max(0, math.floor(bbox_min[0] / block_x))
    rect_min_y = max(0, math.floor(bbox_min[1] / block_y))
    rect_max_x = min(grid_x, math.ceil(bbox_max[0] / block_x))
    rect_max_y = min(grid_y, math.ceil(bbox_max[1] / block_y))

    # Step 7: Span Check
    x_span = rect_max_x - rect_min_x + 1
    y_span = rect_max_y - rect_min_y + 1
    if x_span * y_span == 0:
        return []

    # Step 8: Loop Direction
    is_y = y_span < x_span

    # Step 9: Process Tiles
    return process_tiles(rect_min_x, rect_min_y, rect_max_x, rect_max_y, is_y)

def process_tiles(rect_min_x, rect_min_y, rect_max_x, rect_max_y, is_y):
    touched = []
    if is_y:
        for y in range(rect_min_y, rect_max_y + 1):
            for x in range(rect_min_x, rect_max_x + 1):
                touched.append((x, y))
    else:
        for x in range(rect_min_x, rect_max_x + 1):
            for y in range(rect_min_y, rect_max_y + 1):
                touched.append((x, y))
    return touched
```

### Parameters
- $BLOCK\_X, BLOCK\_Y$: Typically 16 or 32 pixels, depending on the hardware and memory hierarchy [S1, unofficial].
- $con\_o.w$: Opacity, typically in $[0, 1]$ [S1, unofficial].

### Edge Cases and Pitfalls
- **Ill-formed Ellipse**: If $disc \ge 0$, the conic matrix does not represent an ellipse. This must be checked to avoid division by zero or invalid square roots [S1, unofficial].
- **Zero Span**: If the ellipse is smaller than a tile, the span calculation may result in zero tiles [S1, unofficial].
- **Precision**: Floating-point precision issues may arise when computing the square root or logarithm, especially for very small or large opacities [G].
- **Boundary Conditions**: Clamping to grid dimensions is essential to avoid out-of-bounds access [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of tiles in the bounding box of the ellipse [G]. The number of tiles is proportional to the area of the ellipse [G].
- **Memory Complexity**: $O(1)$ auxiliary space, excluding the output list of touched tiles [G].
- **Strengths**: Efficiently culls tiles that are not intersected by the ellipse, reducing the number of pixels processed [S1, unofficial]. The use of a threshold-based bounding box provides a good balance between accuracy and performance [S1, unofficial].
- **Limitations**: The method assumes a specific opacity threshold, which may not be optimal for all scenes [S1, unofficial]. The computation of the bounding box for a rotated ellipse can be complex [S1, unofficial].
- **When to Use**: Suitable for real-time rendering where performance is critical and the number of splats is large [S1, unofficial].
- **When Not to Use**: If the ellipse is very small or very large, other culling methods may be more efficient [S1, unofficial].

## Background
SNUGBOX Tile Culling is part of the "Speedy Splat Rasterizer" project, an unofficial implementation of 3D Gaussian Splatting rasterization [S1, unofficial]. It was developed to optimize the tile-based compositing step, which is a bottleneck in real-time 3D Gaussian Splatting [S1, unofficial]. The method is designed to work with the conic matrix representation of 2D Gaussians, which is commonly used in these rasterizers [S1, unofficial].

## Sources
[S1] j-alex-hanson/speedy-splat-rasterizer, https://github.com/j-alex-hanson/speedy-splat-rasterizer, fetched 2026-11-06 (unofficial)
