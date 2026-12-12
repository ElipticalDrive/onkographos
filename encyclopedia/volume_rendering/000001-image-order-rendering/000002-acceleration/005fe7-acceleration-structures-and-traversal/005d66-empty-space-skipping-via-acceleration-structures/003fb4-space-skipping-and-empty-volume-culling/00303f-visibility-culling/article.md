# Visibility Culling

Also called: Single-pass Visibility Culling

## Overview
Visibility culling is an image-order optimization that reduces rendering work by identifying and skipping volume blocks (or cells) that are occluded by previously rendered geometry or do not intersect the active transfer function range [S1, S3]. It solves the problem of processing data that does not contribute to the final pixel colors, thereby lowering the load on the rasterization and shading stages [S1, S3]. Unlike [Empty-space skipping](1002-empty-space-skipping.md), which uses acceleration structures to jump over empty data in volume space, visibility culling operates in screen space or via scalar range checks to reject blocks based on their projected coverage or value bounds [S1, S3].

## How it works
Visibility culling generally operates in two distinct modes: screen-space occlusion culling for geometric iso-surfaces [S1] and scalar-range culling for cell-based ray casting [S3]. Both methods aim to prevent the extraction and rendering of blocks that are either hidden behind closer geometry or contain no data relevant to the current transfer function [S1, S3].

### Screen-Space Occlusion Culling
This method uses a 2D occlusion map to track which pixels in the image have already been covered by rendered polygons [S1].

**Inputs:**
- A set of volume blocks $\mathcal{S}_B$ that have been identified as potentially visible (e.g., via frustum culling or coarse traversal) [S1].
- A transfer function or iso-value $v$ defining the visible data range [S1].
- An image resolution $W \times H$ [S1].

**Outputs:**
- A rendered image containing only the visible portions of the blocks [S1].

**Data Structures:**
- **Occlusion Map ($M$):** A 2D bitmap of size $W \times H$ where $M[i, j] = 1$ if pixel $(i, j)$ is covered, $0$ otherwise [S1].
- **Block List ($\mathcal{L}$):** A list of all remaining blocks not in $\mathcal{S}_B$ [S1].

**Steps:**
1. **Initial Render:** Extract and render polygons from all blocks in $\mathcal{S}_B$ [S1].
2. **Construct Occlusion Map:** Generate $M$ from the rendered image, setting entries to $1$ if covered and $0$ otherwise [S1].
3. **Initialize List:** Create $\mathcal{L}$ containing all remaining blocks [S1].
4. **Iterate Blocks:** For each block $b$ in $\mathcal{L}$:
   a. **Range Check:** If $b \notin \mathcal{S}_B$ and $\min(b) \leq v \leq \max(b)$, proceed [S1].
   b. **Project:** Compute the screen-space bounding box `rect` of $b$'s projection [S1].
   c. **Occlusion Test:** Check if $\exists (i, j) \in \text{rect}$ such that $M[i, j] == 0$ [S1].
   d. **Render:** If the test passes, extract and render polygons from $b$ [S1].
   e. **Next Block:** Advance to the next block in $\mathcal{L}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Visibility Culling Pseudocode [S1]
# Inputs: S_B (set of initial blocks), v (iso-value), W, H (image dimensions), all_blocks (list of all blocks)
# Data: M (2D array WxH initialized to 0)

def construct_occlusion_map(rendered_image, W, H):
    M = [[0] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            if rendered_image[y, x] is not empty:
                M[y][x] = 1
    return M

def list_of_all_remaining_blocks(S_B, all_blocks):
    return [b for b in all_blocks if b not in S_B]

# 1. Render initial set
rendered_image = render_polygons(S_B)

# 2. Construct occlusion map M
M = construct_occlusion_map(rendered_image, W, H)

# 3. Initialize list of remaining blocks
L = list_of_all_remaining_blocks(S_B, all_blocks)

# 4. Iterate through blocks
idx = 0
while idx < len(L):
    b = L[idx]
    # Check range condition
    if b not in S_B and b.min_val <= v <= b.max_val:
        # Project block to screen bounding box
        rect = b.projected_bounding_box()
        # Check for any uncovered pixel in rect
        has_visible_pixel = False
        for y in range(rect.y_min, rect.y_max + 1):
            for x in range(rect.x_min, rect.x_max + 1):
                if M[y][x] == 0:
                    has_visible_pixel = True
                    break
            if has_visible_pixel:
                break

        if has_visible_pixel:
            render_polygons([b])

    idx += 1
```

**Edge Cases and Pitfalls:**
- **Hierarchical Maps:** For real-time view-dependent rendering, single-level occlusion maps may be insufficient due to update costs; hierarchical maps are necessary [S1].
- **Range Exclusion:** Blocks whose scalar ranges do not contain the iso-value $v$ are skipped entirely, which is a critical optimization for sparse data [S1].

### Visibility Culling via Scalar Range Lookup Table
This GPU-based method culls cells that do not intersect the transfer function's opacity range using a precomputed lookup table [S3].

**Inputs:**
- Cell corner scalar values (8 values per cell) [S3].
- Transfer function opacity range [S3].
- Number of scalar bins $D$ [S3].

**Outputs:**
- A visibility flag for each cell [S3].

**Data Structures:**
- **Visibility Lookup Table:** A 2D Boolean table indexed by scalar bins $D$. Entry $[s_1, s_2]$ is $1$ if there exists at least one non-zero opacity for scalar values in $[s_1, s_2]$, otherwise $0$ [S3].

**Steps:**
1. **Compute Bounds:** The geometry shader computes the minimum ($min\_val$) and maximum ($max\_val$) of the 8 cell corner values [S3].
2. **Lookup:** Use $min\_val$ and $max\_val$ as indices to fetch a visibility value from the lookup table [S3].
3. **Cull/Instantiate:** If the fetched value is $0$, the cell is culled. If $1$, the geometry shader instantiates the cell's 6 faces [S3].
4. **Rasterization:** Standard OpenGL pipeline culls back faces; front faces are rasterized [S3].

**Parameters:**
- $D$: Number of scalar value bins in the transfer function [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Scalar Range Lookup Table Culling Pseudocode [S3]
# Inputs: cell (object with 8 corner values), lookup_table (2D array), num_bins (D)

def is_cell_visible(cell, lookup_table, num_bins):
    # 1. Compute min and max of 8 corner values
    min_val = min(cell.corners)
    max_val = max(cell.corners)
    
    # 2. Map values to bin indices
    # Binning logic is implementation-specific; assuming direct index mapping for clarity
    idx_min = min_val  # Mapped to bin index
    idx_max = max_val  # Mapped to bin index
    
    # 3. Lookup visibility
    # Table holds 1 if any opacity > 0 in range [min_val, max_val]
    visible = lookup_table[idx_min][idx_max]
    
    return visible

def render_cell(cell, lookup_table, num_bins):
    if is_cell_visible(cell, lookup_table, num_bins):
        # Instantiate 6 faces in geometry shader
        cell.instantiate_faces()
```

**Performance Data:**
- On a PC with two Xeon E5345 processors, 4 GB memory, GeForce 8800 GTX, using the 'meteorite' dataset (2,377,878 cells):
  - Without lookup table: 0.76 fps [S3].
  - With lookup table: 3.48 fps [S3].
  - With lookup table + hybrid CPU-GPU mesh traversal: 3.62 fps [S3].

## Subtopics

### Screen Regions
An optimization that divides image space into equal-sized squares of $n \times n$ pixels to reduce overhead from per-pixel visibility testing [S2, unofficial]. If a screen region is full (all pixels covered), rasterization skips to the next boundary [S2, unofficial]. This approach saves approximately 3% of overall rendering time on average [S2, unofficial].

### Scalar Range Lookup Table Variant
A GPU-based visibility test using a $2 \times D$ Boolean lookup table to cull cells that do not intersect the transfer function's opacity range, reducing load on the rendering stage [S3]. It sets itself apart from screen-space methods by operating directly on scalar value bounds rather than projected pixel coverage [S3]. It is chosen when transfer function sparsity allows aggressive pre-culling before rasterization [S3].

## Operating characteristics
- **Time Complexity:** Depends on the number of blocks and the cost of projection and occlusion testing [S1]. Scalar range culling performs an $O(1)$ lookup per cell [S3].
- **Memory Complexity:** Screen-space culling requires an $O(W \times H)$ occlusion map [S1]. Scalar range culling requires an $O(D^2)$ lookup table [S3].
- **Performance:** Scalar range culling can improve frame rates from 0.76 fps to ~3.48 fps on large datasets like 'meteorite' [S3].
- **Strengths:** Reduces rasterization load by skipping occluded or irrelevant data [S1, S3].
- **Limitations:** Requires an initial render pass for screen-space culling [S1]. Lookup table size grows quadratically with the number of bins $D$ [S3].

## Background
Visibility culling is a standard technique in volume rendering and iso-surface visualization to optimize rendering performance [S1, S3]. It builds on the principle of reducing work units by identifying regions that do not contribute to the final image [G]. The screen-space occlusion method is described in [S1], while the scalar range lookup table method is described in [S3].

## Sources
[S1] Parallel and Out-of-core View-dependent Isocontour Visualization Using Random Data Distribution, https://doi.org/10.2312/vissym/vissym02/009-018, fetched 2026-10-30
[S2] (PDF) Cell-Based First-Hit Ray Casting - ResearchGate, https://www.researchgate.net/publication/2521319_Cell-Based_First-Hit_Ray_Casting, fetched 2026-10-27 (unofficial)
[S3] High-Quality, Semi-Analytical Volume Rendering for AMR ..., https://people.freedesktop.org/~marcheu/vis09-amr.pdf, fetched 2026-10-26
