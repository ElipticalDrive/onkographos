# ExaBricks Hierarchy

Also called: ExaBricks, ExaBricks data structure

## Overview
ExaBricks is a rendering method for Block-Structured Adaptive Mesh Refinement (BS-AMR) data that re-organizes input cells into compact, non-overlapping bricks and uses a spatial partitioning structure called Active Brick Regions (ABRs) to enable high-quality smooth interpolation across level boundaries [S1]. It solves the problem where standard interpolation fails at refinement boundaries due to missing or misaligned neighbors, while avoiding the costly per-sample cell location kernels required by prior basis-method approaches [S1]. Unlike its siblings, it decouples storage (bricks) from traversal (ABR BVH), allowing hardware-accelerated ray marching with adaptive sampling [S1].

## How it works
**Inputs:** A set of AMR cells, each defined by lower-left unit coordinates $(i, j, k)$, level $l$, and a scalar data value $C_v$ [S1]. Level 0 is the finest level with implicit cell size $1^3$; level $l$ has cell size $2^l$ [S1]. Coordinates are multiples of $2^l$ [S1].
**Outputs:** A set of Bricks, a hierarchy of Active Brick Regions (ABRs), and an RTX Bounding Volume Hierarchy (BVH) over the ABRs [S1].

**Data Structures:**
1. **Brick:** Stores the lower-left corner coordinates $(i, j, k)$, the AMR level $l$, and the number of cells in each dimension $(N, M, K)$ [S1]. Scalar values are stored in a separate 3D array indexed by brick-local coordinates [S1].
2. **Active Brick Region (ABR):** Stores a list of Brick IDs active in the region, the region's bounding box, the minimum scalar value of any cell whose support overlaps the region, the maximum scalar value of any cell whose support overlaps the region, and the cell width of the finest level influencing the region [S1].

**Numbered Steps:**
1. **Brick Generation:** Build a k-d tree top-down from the input AMR cells [S1]. For a current node, if all cells are on the same AMR level and completely fill their combined bounding box, create a leaf node (a Brick) [S1]. If not, split the node along the longest axis of its bounding box [S1]. Round split positions to an integer multiple of the current coarsest cell width [S1]. Limit leaf dimensions to at most 32 cells wide on any axis to ensure fine granularity for space skipping [S1]. Discard the hierarchy; store only the leaf bricks [S1].
2. **ABR Construction:** Create a list of "brick support fragments" [S1]. For each brick $B$, the support is a box extending exactly half the brick's cell width beyond the brick's bounds [S1]. Each fragment stores the brick's support box and its Brick ID [S1]. Compute the bounding box of all fragments [S1]. Recursively subdivide the space: for the current region and its overlapping fragments, find a partitioning plane from the fragment boundaries closest to the region's spatial center (prefer the widest dimension) [S1]. If no plane exists (all fragments overlap the entire region), create a leaf ABR containing the current list of Brick IDs [S1]. Else, partition the region, sort fragments into left/right subtrees, and recurse [S1]. For each leaf ABR, compute the min/max scalar values of all cells in the referenced bricks that overlap the region, and the finest cell width influencing the region [S1].
3. **BVH Construction:** Build an RTX BVH over the leaf ABRs [S1]. Each leaf node in the BVH corresponds to an ABR [S1].
4. **Ray Marching and Reconstruction:** Trace rays using the RTX BVH [S1]. When a ray enters an ABR leaf, iterate over the Brick IDs stored in that ABR [S1]. For each brick, iterate over its cells to find those with non-zero support at the sample point $p$ [S1]. Reconstruct the value using the basis function [S1].

**Formulas:**
The basis function for a cell $C$ of width $C_w$ is:
$$ \hat{H}_C(p) = \hat{h}\left(\frac{|C_{p_x} - p_x|}{C_w}\right) \hat{h}\left(\frac{|C_{p_y} - p_y|}{C_w}\right) \hat{h}\left(\frac{|C_{p_z} - p_z|}{C_w}\right) $$
where $C_{p_x}$ denotes the center coordinate of cell $C$ along the x-axis, and $\hat{h}(x) = \max(1 - x, 0)$ [S1].

The reconstruction at position $p$ is:
$$ B(p) = \frac{\sum_{C_i} \hat{H}_{C_i}(p) C_{v_i}}{\sum_{C_i} \hat{H}_{C_i}(p)} $$
where $C_i$ are cells with non-zero support at $p$, and $C_{v_i}$ is the data value [S1].

**Parameters:**
* Brick size: Bricks can be extremely small, e.g., 1, 2, or 4 cells are common at level boundaries [S1].
* Maximum brick dimension: 32 cells wide on any axis [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Brick:
    def __init__(self, i, j, k, level, n, m, k_cells, scalars):
        self.i, self.j, self.k = i, j, k
        self.level = level
        self.N, self.M, self.K = n, m, k_cells
        self.scalars = scalars  # 3D array [N, M, K]

class ABRLeaf:
    def __init__(self, brick_ids, bbox, min_val, max_val, finest_cw):
        self.brick_ids = brick_ids
        self.bbox = bbox
        self.min_val = min_val
        self.max_val = max_val
        self.finest_cw = finest_cw

def reconstruct_sample(p, aabr_leaf, bricks):
    """
    Reconstructs the scalar value at point p using the Active Brick Region leaf.
    p: tuple (x, y, z)
    aabr_leaf: ABRLeaf object
    bricks: dict mapping brick_id to Brick object
    """
    numerator = 0.0
    denominator = 0.0
    
    for brick_id in aabr_leaf.brick_ids:
        brick = bricks[brick_id]
        cw = 2 ** brick.level
        
        bx, by, bz = brick.i, brick.j, brick.k
        
        # Determine the range of cells in the brick that could influence p.
        # Cell ix covers [bx + ix*cw, bx + (ix+1)*cw). Its support covers [bx + ix*cw - 0.5*cw, bx + (ix+1)*cw + 0.5*cw).
        min_ix = max(0, math.ceil((p[0] - bx - 0.5 * cw) / cw))
        max_ix = min(brick.N - 1, math.floor((p[0] - bx + 0.5 * cw) / cw))
        
        min_iy = max(0, math.ceil((p[1] - by - 0.5 * cw) / cw))
        max_iy = min(brick.M - 1, math.floor((p[1] - by + 0.5 * cw) / cw))
        
        min_iz = max(0, math.ceil((p[2] - bz - 0.5 * cw) / cw))
        max_iz = min(brick.K - 1, math.floor((p[2] - bz + 0.5 * cw) / cw))
        
        for ix in range(min_ix, max_ix + 1):
            for iy in range(min_iy, max_iy + 1):
                for iz in range(min_iz, max_iz + 1):
                    cx = bx + (ix + 0.5) * cw
                    cy = by + (iy + 0.5) * cw
                    cz = bz + (iz + 0.5) * cw
                    
                    hx = max(1.0 - abs(cx - p[0]) / cw, 0.0)
                    hy = max(1.0 - abs(cy - p[1]) / cw, 0.0)
                    hz = max(1.0 - abs(cz - p[2]) / cw, 0.0)
                    
                    weight = hx * hy * hz
                    
                    if weight > 0:
                        val = brick.scalars[ix, iy, iz]
                        numerator += weight * val
                        denominator += weight
                        
    if denominator == 0:
        return 0.0
    return numerator / denominator
```

**Edge Cases:**
* Precision: Coordinates are integers, but ray positions are floats. Division by cell width must handle varying levels [G].
* Boundaries: The support extends 0.5 cell width outside the brick. The ABR construction must correctly handle these overlapping supports to ensure no gaps in reconstruction [S1].
* Degenerate Input: Bricks are only created when cells completely fill their bounding box, preventing empty or partially filled bricks [S1].

## Subtopics

### [Octant Method](2648-octant-method.md)
A reconstruction strategy for BS-AMR data that maps sample points to scalar values using non-overlapping rectilinear octants. It ensures $C^0$ continuity across level boundaries without crossing them, unlike dual cell methods. Choose it when strict geometric tiling without overlap is required for implicit ray-isosurface intersections.

## Operating characteristics
* Time Complexity: Brick generation is $O(N \log N)$ where $N$ is the number of cells, due to k-d tree construction [S1]. ABR construction is also recursive partitioning [S1]. Ray traversal is accelerated by the RTX BVH [S1]. Reconstruction per sample is proportional to the number of overlapping cells with non-zero support at the sample point [S1].
* Memory Complexity: Stores bricks (compact) and ABRs [S1]. ABRs may have overhead due to overlapping support regions, but they avoid storing the full AMR hierarchy [S1].
* Performance: Enables interactive high-quality direct volume rendering [S1]. The use of RTX BVH allows for hardware-accelerated ray marching and space skipping [S1]. Adaptive sampling guarantees sampling frequency adapts to the finest level cell size [S1].
* Strengths: Avoids costly per-sample k-d tree traversals for cell location [S1]. Supports smooth interpolation across level boundaries [S1]. Efficient storage via bricks [S1].
* Limitations: The basis function's support is not truncated, leading to larger support overlap between cells from neighboring blocks compared to some prior methods [S1]. This increases the number of bricks to check per sample compared to nearest-neighbor, but is mitigated by the ABR structure [S1].
* When to use: When rendering BS-AMR data with smooth interpolation requirements and hardware ray tracing support is available [S1].

## Background
ExaBricks was introduced in 2020 by Wald et al. in the paper "Ray Tracing Structured AMR Data Using ExaBricks" [S1]. It builds on the brick organization concept by Kähler et al. [17] and the basis reconstruction method by Wald et al. [37]. The method is designed for high-performance rendering of large-scale AMR data, such as that generated by fluid dynamics simulations (e.g., Exajet) [S1].

## Sources
[S1] Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30
