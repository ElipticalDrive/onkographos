# Connected Component Labeling via Union-Find

Also called: Union-Find Connected Component Labeling

## Overview
This method groups same-color pixels into connected components using a Union-Find data structure, where connectivity is defined by a Chebyshev (chessboard) distance search radius [S1, unofficial]. It builds on [Connected Component Segmentation](10882-connected-component-segmentation.md) and differs from [Level-Set Graph Traversal for IV Decomposition](19443-level-set-graph-traversal-for-iv-decomposition.md) by using a configurable neighborhood radius with array-based union operations instead of explicit graph traversal on level sets [S1, unofficial].

## How it works
**Inputs:** An input image with pixel data containing RGBA values [S1, unofficial].
**Outputs:** A list of `Component` objects, each containing a `Color` and a list of pixel coordinates `(X, Y)` [S1, unofficial].

**Data Structures:**
1. **Parent Array:** `int[] parent` of size `totalPixels = width * height` [S1, unofficial].
2. **Rank Array:** `int[] rank` of size `totalPixels` [S1, unofficial].
3. **Component Class:**
   * `Color Color` (readonly) [S1, unofficial]
   * `List<(int X, int Y)> Pixels` (mutable list of pixel coordinates) [S1, unofficial]

**Parameters:**
* `searchRadius`: Maximum Chebyshev distance in pixels to search for same-color neighbors. Default value is 4. A radius of 1 is equivalent to 8-connectivity [S1, unofficial].

**Algorithm Steps:**

1. **Initialize Union-Find:**
   Create `parent` and `rank` arrays of size `totalPixels` [S1, unofficial]. Set `parent[i] = i` for all `i` in `[0, totalPixels)` [S1, unofficial]. Set `rank[i] = 0` for all `i` [G].

2. **Precompute Neighbor Offsets:**
   Create a list of `(dx, dy)` tuples [S1, unofficial]. Iterate `dy` from `-searchRadius` to `0` [S1, unofficial]. For each `dy`, iterate `dx` from `-searchRadius` to `searchRadius` [S1, unofficial].
   * Constraint: If `dy == 0`, only include offsets where `dx <= -1` [S1, unofficial].
   * This covers previously visited pixels in raster scan order (y ascending, x ascending) within the Chebyshev distance [S1, unofficial].

3. **Union Phase (Raster Scan):**
   Iterate pixels in raster order: `y` from `0` to `height-1`, `x` from `0` to `width-1` [S1, unofficial].
   * Calculate `currentIndex = y * width + x` [S1, unofficial].
   * Skip if `alpha < 255` [S1, unofficial].
   * For each neighbor offset `(dx, dy)` in precomputed list:
     * Calculate `nx = x + dx`, `ny = y + dy` [S1, unofficial].
     * Skip if `(nx, ny)` is out of bounds.
     * Skip if neighbor `alpha < 255` [S1, unofficial].
     * If neighbor `RGB` values equal current pixel `RGB` values:
       * Call `Union(parent, rank, currentIndex, ny * width + nx)` [S1, unofficial].

4. **Collection Phase:**
   Create a dictionary `rootMap` mapping `root index` to `Component` object [S1, unofficial].
   Iterate pixels in raster order again: `y` from `0` to `height-1`, `x` from `0` to `width-1` [S1, unofficial].
   * Calculate `currentIndex = y * width + x` [S1, unofficial].
   * Find `root = FindRoot(parent, currentIndex)` [S1, unofficial].
   * If `root` not in `rootMap`:
     * Create new `Component` with `Color` from current pixel [S1, unofficial].
     * Add to `rootMap`.
   * Add `(x, y)` to `component.Pixels` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def connected_component_labeling(image, search_radius=4):
    width = image.width
    height = image.height
    total_pixels = width * height
    
    # Step 1: Initialize Union-Find
    parent = list(range(total_pixels))
    rank = [0] * total_pixels  # [G]
    
    # Helper: Find with path compression
    def find_root(i):
        if parent[i] != i:
            parent[i] = find_root(parent[i])
        return parent[i]
    
    # Helper: Union by rank
    def union(i, j):
        root_i = find_root(i)
        root_j = find_root(j)
        if root_i != root_j:
            if rank[root_i] < rank[root_j]:
                parent[root_i] = root_j
            elif rank[root_i] > rank[root_j]:
                parent[root_j] = root_i
            else:
                parent[root_j] = root_i
                rank[root_i] += 1

    # Step 2: Precompute neighbor offsets
    offsets = []
    for dy in range(-search_radius, 1):
        for dx in range(-search_radius, search_radius + 1):
            if dy == 0 and dx >= 0:
                continue
            offsets.append((dx, dy))
            
    # Step 3: Union Phase
    for y in range(height):
        for x in range(width):
            current_index = y * width + x
            current_color = image.get_pixel(x, y)
            
            # Skip non-opaque pixels
            if current_color.alpha < 255:
                continue
                
            for dx, dy in offsets:
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    neighbor_index = ny * width + nx
                    neighbor_color = image.get_pixel(nx, ny)
                    
                    # Skip non-opaque neighbors
                    if neighbor_color.alpha < 255:
                        continue
                        
                    # Check color match (RGB only, ignoring alpha as it's checked)
                    if current_color.rgb == neighbor_color.rgb:
                        union(current_index, neighbor_index)
                        
    # Step 4: Collection Phase
    components = {}
    
    for y in range(height):
        for x in range(width):
            current_index = y * width + x
            current_color = image.get_pixel(x, y)
            
            # Skip non-opaque pixels
            if current_color.alpha < 255:
                continue
                
            root = find_root(current_index)
            
            if root not in components:
                components[root] = Component(color=current_color.rgb)
                
            components[root].pixels.append((x, y))
            
    return list(components.values())

class Component:
    def __init__(self, color):
        self.color = color
        self.pixels = []
```

**Edge Cases and Pitfalls:**
* Non-opaque pixels (`alpha < 255`) must be skipped during both the union phase and the collection phase to avoid including transparent background pixels in components [S1, unofficial].
* The neighbor offset generation must strictly follow the raster scan order constraint (only checking `dy <= 0` and `dx < 0` when `dy=0`) to ensure each connection is processed exactly once without redundant checks [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is implemented in the `jsonger/voxelizer` project, which parses images and outputs 3D Manufacturing Format (3MF) files compatible with Bambu Studio [S1, unofficial]. It uses Union-Find to efficiently group pixels into components before mesh generation [S1, unofficial].

## Sources
[S1] jsonger/voxelizer, https://github.com/jsonger/voxelizer, fetched 2026-10-26 (unofficial)
