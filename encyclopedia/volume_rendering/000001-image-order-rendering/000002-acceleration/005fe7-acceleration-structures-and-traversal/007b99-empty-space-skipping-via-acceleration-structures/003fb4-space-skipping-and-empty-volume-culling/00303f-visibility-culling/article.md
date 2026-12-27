# Visibility Culling

Also called: Single-pass Visibility Culling

## Overview
Visibility culling reduces rendering workload by determining which volume blocks or cells are potentially visible from the current camera view before performing expensive extraction or ray-casting operations [S1, S3]. It solves the problem of processing geometry that is either occluded by closer surfaces or whose scalar data falls outside the active opacity range of the transfer function [S1, S3]. Unlike [Space Skipping and Empty Volume Culling](10063-space-skipping-and-empty-volume-culling.md), which relies on spatial acceleration structures to skip empty regions, visibility culling operates on the projected image space or scalar ranges to reject entire blocks or cells based on occlusion masks or transfer function bounds [S1, S3].

## How it works
Visibility culling generally operates in two distinct modes: occlusion-based culling using screen-space masks [S1], and scalar-range culling using lookup tables [S3]. Both methods aim to prevent the rasterization of primitives that do not contribute to the final image [S1, S3].

### Occlusion-Based Visibility Culling
This method uses a rendered occlusion map to determine if a block's projection overlaps with already-rendered, opaque geometry [S1].

**Inputs:**
- $S_B$: Set of blocks already extracted and rendered.
- $\mathcal{L}$: List of remaining blocks not in $S_B$.
- $v$: The target iso-value or scalar range threshold.
- $M$: 2D occlusion map (bitmap) corresponding to the image resolution.
- $W, H$: Image width and height in pixels.

**Data Structures:**
- **Occlusion Map ($M$):** A 2D array of integers of size $H \times W$. $M[i, j] = 1$ if the pixel $(i, j)$ is covered by a rendered polygon; $0$ otherwise [S1].

**Steps:**
1. **Initial Render:** Extract and render polygons for all blocks in $S_B$ [S1].
2. **Construct Mask:** Construct an occlusion map $M$ from the rendered image, where entries are 1 if covered and 0 otherwise [S1].
3. **Initialize List:** Create list $\mathcal{L}$ containing all blocks not in $S_B$ [S1].
4. **Iterate Blocks:** For each block $b$ in $\mathcal{L}$:
   a. **Scalar Check:** If $b \notin S_B$ and $\min(b) \leq v \leq \max(b)$, proceed. Otherwise, skip $b$ [S1].
   b. **Project:** Project block $b$ onto the screen to find its bounding box `rect` [S1].
   c. **Occlusion Test:** Check if there exists any pixel $(i, j) \in \text{rect}$ such that $M[i, j] == 0$ [S1].
   d. **Render:** If such a pixel exists, extract and render polygons from $b$ [S1].
   e. **Update:** Move to the next block in $\mathcal{L}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def visibility_culling_occlusion(S_B, L, v, W, H):
    # Step 1: Render initial blocks
    for b in S_B:
        render_block_polygons(b)

    # Step 2: Construct occlusion map from the rendered image
    # M is a 2D array of size H x W, initialized to 0
    M = [[0] * W for _ in range(H)]
    # After rendering S_B, M[i, j] is set to 1 if covered, else 0

    # Step 3: Iterate through remaining blocks
    for b in L:
        # Scalar range check
        if b not in S_B and min(b) <= v <= max(b):
            # Project block to screen space and get bounding box
            rect = get_projection_bounding_box(b)
            x_min, y_min, x_max, y_max = rect

            # Check if any part of the projection is not occluded
            is_visible = False
            for i in range(x_min, x_max + 1):
                for j in range(y_min, y_max + 1):
                    if M[i, j] == 0:
                        is_visible = True
                        break
                if is_visible:
                    break

            if is_visible:
                render_block_polygons(b)

def render_block_polygons(b):
    # Extract and render polygons for block b
    pass # Implementation depends on geometry extraction pipeline

def get_projection_bounding_box(b):
    # Project block b onto the screen and return its bounding box coordinates
    return (0, 0, 0, 0) # Implementation depends on camera projection matrix
```

### Visibility Culling via Scalar Range Lookup Table
This GPU-based method culls cells that do not intersect the transfer function's opacity range using a precomputed boolean lookup table [S3].

**Inputs:**
- Cell corner scalar values.
- Transfer function opacity range.
- Lookup Table $T$.

**Data Structures:**
- **Visibility Lookup Table ($T$):** A 2D boolean table of size $D \times D$, where $D$ is the number of scalar value bins. $T[s_1, s_2] = 1$ if there exists at least one non-zero opacity for scalar values in the interval $[s_1, s_2]$; otherwise $T[s_1, s_2] = 0$ [S3].

**Steps:**
1. **Compute Bounds:** In the geometry shader, compute the minimum ($s_{min}$) and maximum ($s_{max}$) of the 8 corner values of the current cell [S3].
2. **Lookup:** Use $s_{min}$ and $s_{max}$ as indices to fetch the visibility value from $T[s_{min}, s_{max}]$ [S3].
3. **Cull or Instantiate:** If the fetched value is 1, the cell is deemed visible. The geometry shader instantiates its 6 faces [S3]. If 0, the cell is culled [S3].
4. **Rasterization:** Standard back-face culling and rasterization proceed for instantiated faces [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_cell_scalar_culling(cell_corners, T):
    # Step 1: Compute min and max of 8 corners
    s_min = min(cell_corners)
    s_max = max(cell_corners)

    # Step 2: Lookup visibility
    is_visible = T[s_min, s_max]

    if is_visible:
        # Step 3: Instantiate 6 faces
        faces = instantiate_cell_faces(cell_corners)
        return faces
    else:
        return [] # Cull cell

def instantiate_cell_faces(corners):
    # Generate 6 polygonal faces from the 8 cell corner coordinates
    return [] # Implementation depends on mesh generation pipeline
```

## Subtopics

### Screen Regions
An optimization that divides image space into equal-sized squares of $n \times n$ pixels to reduce per-pixel visibility testing overhead [S2, unofficial]. If a screen region is already full (all pixels covered), rasterization skips to the next boundary [S2, unofficial]. This saves approximately 3% of overall rendering time on average [S2, unofficial].

### Scalar Range Lookup Table Optimization
A GPU-based visibility test using a 2D boolean lookup table to cull cells that do not intersect the transfer function's opacity range [S3]. It reduces the load on the rendering stage by preventing the instantiation of invisible cells in the geometry shader [S3].

## Operating characteristics
**Measured Performance:**
- In the scalar range method, removing the lookup table drops performance to 0.76 fps on a dataset with 2,377,878 cells [S3]. Adding the lookup table increases framerate to ~3.48 fps [S3]. Adding a hybrid CPU-GPU mesh traversal mechanism further increases it to 3.62 fps [S3].
- Screen regions save another 3% of overall rendering time on average [S2, unofficial].
- Early termination of computation when all pixels are covered saves another 5% of overall rendering time on average [S2, unofficial].

**Strengths and Limitations:**
- **Strengths:** Significantly reduces the number of primitives sent to the rasterizer [S1, S3]. Effective for large datasets with sparse iso-surfaces [S3].
- **Limitations:** Occlusion maps require an additional render pass [S1]. Scalar range culling is conservative; if a cell's min/max spans the opacity range, the entire cell is rendered even if only a small part is visible [S3].

## Background
Visibility culling in volume rendering and isocontour visualization has been developed to handle the computational cost of large datasets [G]. The occlusion-based single-pass method uses a single-level occlusion map for simplicity, while hierarchical maps are noted as necessary for the faster demands of real-time view-dependent rendering [S1]. The scalar range lookup table method was developed for high-quality, semi-analytical volume rendering of Adaptive Mesh Refinement (AMR) data [S3]. Screen regions were proposed as an optimization for cell-based first-hit ray casting [S2, unofficial].

## Sources
[S1] Parallel and Out-of-core View-dependent Isocontour Visualization Using Random Data Distribution, https://doi.org/10.2312/vissym/vissym02/009-018, fetched 2026-10-30
[S2] (PDF) Cell-Based First-Hit Ray Casting - ResearchGate, https://www.researchgate.net/publication/2521319_Cell-Based_First-Hit_Ray_Casting, fetched 2026-10-27 (unofficial)
[S3] High-Quality, Semi-Analytical Volume Rendering for AMR ..., https://people.freedesktop.org/~marcheu/vis09-amr.pdf, fetched 2026-10-26
