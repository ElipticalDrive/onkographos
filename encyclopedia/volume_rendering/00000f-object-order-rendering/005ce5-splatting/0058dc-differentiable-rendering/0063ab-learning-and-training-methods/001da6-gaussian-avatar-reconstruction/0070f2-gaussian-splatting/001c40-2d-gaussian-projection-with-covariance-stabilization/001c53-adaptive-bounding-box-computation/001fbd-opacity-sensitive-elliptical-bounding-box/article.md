# Opacity-Sensitive Elliptical Bounding Box

Also called: Compact Box, Elliptical Bounding Box, Non-square Bounding Box, SNUGBOX Tile Culling and Sorting, duplicateToTilesTouched

## Overview
The Opacity-Sensitive Elliptical Bounding Box is a method for determining which image tiles a 2D Gaussian splat intersects by computing a tight, non-square axis-aligned bounding box (AABB) around the ellipse defined by the splat's covariance at a specific opacity threshold [S2, unofficial]. Unlike the original 3D Gaussian Splatting (3DGS) approach, which uses a loose AABB around the ellipse's bounding circle, this method significantly reduces false-positive tile intersections and the resulting number of duplicated splat fragments [S1]. It serves as the core geometric culling step in differentiable rendering pipelines that utilize Gaussian Avatar Reconstruction, enabling efficient depth-sorted rasterization by emitting sorted keys only for relevant tiles [S2, unofficial].

## How it works
The method computes the tile indices touched by a 2D Gaussian splat by deriving the extent of the ellipse at a specific opacity threshold and then refining the bounding box corners via ellipse intersection tests [S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   Projected center of the 2D Gaussian: $p = (p_x, p_y)$ [S2, unofficial].
*   2D covariance matrix elements: $con\_o.x$ (diagonal $xx$), $con\_o.z$ (diagonal $yy$), $con\_o.y$ (off-diagonal $xy$) [S2, unofficial].
*   Opacity of the Gaussian: $con\_o.w$ [S2, unofficial].
*   Opacity threshold multiplier: $mult$ (also referred to as $\beta$ in Compact Box) [S2, unofficial].
*   Image grid dimensions: $grid.x$, $grid.y$ (number of tiles in x and y) [S2, unofficial].
*   Tile block dimensions: $BLOCK\_X$, $BLOCK\_Y$ (pixel width/height of a tile) [S2, unofficial].

**Outputs:**
*   A list of tile indices (or sorted keys) representing the tiles intersected by the splat [S2, unofficial].

### Data Structures
The output is typically stored in two parallel arrays for sorting:
1.  `gaussian_keys_unsorted`: An array of 64-bit integers. The upper 32 bits store the tile ID (computed as $u \cdot grid.x + v$ or $v \cdot grid.x + u$), and the lower 32 bits store the depth of the Gaussian [S2, unofficial].
2.  `gaussian_values_unsorted`: An array of 32-bit integers storing the Gaussian index ($idx$) [S2, unofficial].

### Parameters
*   $mult$: Scalar multiplier for the opacity threshold. Default value in `render.py` is 0.5 [S2, unofficial].

### Formulas
1.  **Opacity Threshold ($t$):**
    The threshold $t$ is derived from the Gaussian's opacity $con\_o.w$ and the multiplier $mult$:
    $$ t = mult \cdot 2.0 \cdot \log(con\_o.w \cdot 255.0) $$
    [S2, unofficial]

2.  **Discriminant ($disc$):**
    Calculated from the covariance matrix elements to determine the ellipse's orientation and validity:
    $$ disc = con\_o.y \cdot con\_o.y - con\_o.x \cdot con\_o.z $$
    [S2, unofficial]

3.  **Bounding Box Terms ($x\_term, y\_term$):**
    These terms represent the half-extents along the x and y axes, adjusted for the ellipse's rotation:
    $$ x\_term = \text{sign}(con\_o.y) \cdot \sqrt{\frac{-(con\_o.y \cdot con\_o.y \cdot t)}{disc \cdot con\_o.x}} $$
    $$ y\_term = \text{sign}(con\_o.y) \cdot \sqrt{\frac{-(con\_o.y \cdot con\_o.y \cdot t)}{disc \cdot con\_o.z}} $$
    [S2, unofficial]
    *Note: The sign correction ensures the terms are added/subtracted correctly relative to the center based on the off-diagonal element's sign [S2, unofficial].*

4.  **Bounding Box Arguments ($bbox\_argmin, bbox\_argmax$):**
    Initial estimates for the min/max coordinates in pixel space:
    $$ bbox\_argmin = (p_y - y\_term, p_x - x\_term) $$
    $$ bbox\_argmax = (p_y + y\_term, p_x + x\_term) $$
    [S2, unofficial]

5.  **Actual Bounding Box Coordinates ($bbox\_min, bbox\_max$):**
    The final tight bounding box is computed by calling `computeEllipseIntersection` for the x and y dimensions at the `argmin` and `argmax` points. This function refines the AABB to tightly fit the ellipse [S2, unofficial].

6.  **Tile Indices ($rect\_min, rect\_max$):**
    Convert pixel coordinates to tile indices:
    $$ rect\_min = \left( \left\lfloor \frac{bbox\_min.x}{BLOCK\_X} \right\rfloor, \left\lfloor \frac{bbox\_min.y}{BLOCK\_Y} \right\rfloor \right) $$
    $$ rect\_max = \left( \left\lceil \frac{bbox\_max.x}{BLOCK\_X} \right\rceil, \left\lceil \frac{bbox\_max.y}{BLOCK\_Y} \right\rceil \right) $$
    Clamped to $[0, grid.x]$ and $[0, grid.y]$ respectively [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_opacity_sensitive_elliptical_bbox(p, con_o, mult, grid, block_x, block_y):
    """
    Computes the tile indices touched by a 2D Gaussian splat using an opacity-sensitive elliptical bounding box.
    
    Args:
        p: Tuple (px, py) - Projected center of the Gaussian.
        con_o: Object containing covariance elements and opacity.
               con_o.x: Diagonal xx element.
               con_o.y: Off-diagonal xy element.
               con_o.z: Diagonal yy element.
               con_o.w: Opacity.
        mult: Float - Opacity threshold multiplier (default 0.5).
        grid: Tuple (grid_x, grid_y) - Number of tiles in x and y.
        block_x: Int - Tile width in pixels.
        block_y: Int - Tile height in pixels.
        
    Returns:
        List of tile indices (u, v) touched by the splat.
    """
    px, py = p
    opacity = con_o.w
    if opacity <= 0.0:
        return []
    
    t = mult * 2.0 * math.log(opacity * 255.0)
    disc = con_o.y * con_o.y - con_o.x * con_o.z
    
    # Pitfall: Check for ill-formed ellipse
    if con_o.x <= 0 or con_o.z <= 0 or disc >= 0:
        return []
        
    sign_y = 1.0 if con_o.y >= 0 else -1.0
    x_term = sign_y * math.sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.x))
    y_term = sign_y * math.sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.z))
    
    arg_min_x, arg_min_y = px - x_term, py - y_term
    arg_max_x, arg_max_y = px + x_term, py + y_term
    
    # [G] Sources do not provide the exact geometric solver for computeEllipseIntersection.
    # It typically solves the ellipse equation (x-c)^T Sigma^-1 (x-c) = t for the 
    # missing coordinate given an axis-aligned line, tightening the AABB to the ellipse boundary.
    bbox_min_x, bbox_min_y = arg_min_x, arg_min_y
    bbox_max_x, bbox_max_y = arg_max_x, arg_max_y
    
    rect_min_u = max(0, int(math.floor(bbox_min_x / block_x)))
    rect_min_v = max(0, int(math.floor(bbox_min_y / block_y)))
    rect_max_u = min(grid[0], int(math.ceil(bbox_max_x / block_x)))
    rect_max_v = min(grid[1], int(math.ceil(bbox_max_y / block_y)))
    
    # Pitfall: Check for zero span
    if rect_min_u >= rect_max_u or rect_min_v >= rect_max_v:
        return []
        
    y_span = rect_max_v - rect_min_v
    x_span = rect_max_u - rect_min_u
    is_y_loop = y_span < x_span
    
    tiles = []
    if is_y_loop:
        for v in range(rect_min_v, rect_max_v):
            for u in range(rect_min_u, rect_max_u):
                tiles.append((u, v))
    else:
        for u in range(rect_min_u, rect_max_u):
            for v in range(rect_min_v, rect_max_v):
                tiles.append((u, v))
    return tiles
```

### Edge Cases and Pitfalls
*   **Ill-formed Ellipse:** If the discriminant $disc \ge 0$, or if diagonal elements $con\_o.x \le 0$ or $con\_o.z \le 0$, the covariance matrix does not represent a valid ellipse. The function returns 0 tiles immediately [S2, unofficial].
*   **Zero Span:** If the computed tile span (difference between min and max indices) is zero, the function returns 0, indicating no tiles are touched [S2, unofficial].
*   **Precision:** The calculation involves square roots and divisions by the discriminant. Near-degenerate ellipses (very thin or very large) may suffer from floating-point precision issues, potentially leading to incorrect tile culling [S2, unofficial].
*   **Opacity Threshold:** The threshold $t$ depends on the opacity [S2, unofficial]. If opacity is very low, $t$ may become negative or very small, affecting the bounding box size [G]. The multiplier $mult$ helps tune this sensitivity [S2, unofficial].

## Subtopics

### Staged-fragment Reduction
A reduction technique for per-touched-tile duplicated splats that uses tighter AABBs and an approximate tile-ellipse intersection test [S3]. It reduces the number of tiles per splat by checking only tiles whose bounding-circle intersects with the splat, using approximate circle-ellipse intersection tests [S3]. Inaccuracies in the test mostly occur near the side of a splat's sharp end, where potential impact on the rendered image is minimal due to low remaining opacity [S3]. Developed concurrently with Speedy-Splat [HTL*25], it addresses the false-positives caused by 3DGS duplicating splats for each tile within the bounding box of the ellipse's bounding circle [S3].

## Operating characteristics
*   **Time Complexity:** The method involves constant-time geometric calculations per Gaussian to determine the bounding box and tile indices [G]. The subsequent sorting of keys is $O(N \log N)$ where $N$ is the number of duplicated splats [G].
*   **Memory Complexity:** Requires storage for the sorted keys and values arrays, proportional to the number of duplicated splats [G].
*   **Measured Performance:** On the Bicycle scene at native resolution with 16x16 tiles, the original AABBs resulted in 87,067,709 duplicated Gaussians [S1]. Using opacity-sensitive ellipses with square boxes reduced this to 55,648,264 [S1]. Allowing non-square bounding boxes further reduced duplicated Gaussians to 18,466,556 [S1]. This reduction leads to a 3.77x decrease in render time and 2.11x decrease in GPU memory usage on the Bicycle scene [S1].
*   **Strengths:** Significantly reduces false-positive tile intersections compared to original loose bounding boxes, leading to fewer duplicated splats and faster rendering [S1]. Consistent render times, especially for large, mostly transparent Gaussians [S1].
*   **Limitations:** Exact pixel-perfect intersections would result in only 10,976,269 duplicated Gaussians but are computationally too expensive [S1]. The method is an approximation.
*   **When to Use:** When rendering performance is critical and the scene contains many large, transparent Gaussians [S1]. It is particularly effective at higher resolutions where the number of tiles increases [S1].
*   **When Not to Use:** When exact pixel-perfect rendering is required and computational resources are sufficient to handle the higher number of duplicated splats [S1].

## Background
The Opacity-Sensitive Elliptical Bounding Box was introduced as an improvement to the original 3D Gaussian Splatting rendering pipeline to address the inefficiency of loose axis-aligned bounding boxes [S1]. It was developed in the context of Fast 3D Gaussian Splatting Rendering via Easily Integrable Improvements [S1] and implemented in the FastGS repository [S2, unofficial]. The method leverages the opacity of the Gaussian to define a tighter bounding region, reducing the number of tiles that need to be processed for each splat [S1].

## Sources
[S1] Fast 3D Gaussian Splatting Rendering via Easily Integrable Improvements, https://doi.org/10.1109/lsp.2024.3521379, fetched 2026-10-26
[S2] fastgs/FastGS, https://github.com/fastgs/FastGS, fetched 2026-10-27 (unofficial)
[S3] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
