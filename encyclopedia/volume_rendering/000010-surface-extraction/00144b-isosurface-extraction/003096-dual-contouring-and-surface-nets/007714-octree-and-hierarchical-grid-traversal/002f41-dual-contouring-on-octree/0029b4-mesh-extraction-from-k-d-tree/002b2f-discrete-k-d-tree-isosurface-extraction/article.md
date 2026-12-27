# Discrete k-d tree isosurface extraction

Also called: Direct Isosurface Extraction from Scattered Volume Data, KD-Tree Isosurface Extraction, KD-tree contour edge traversal

## Overview
This method extracts an isosurface directly from scattered volume data (unstructured samples with no known connectivity) without resampling onto a structured grid or generating a global/local polyhedral mesh [S2]. It computes points on the isosurface by linearly interpolating between neighboring pairs of samples and renders the result as a point cloud [S2]. It differs from standard gridded methods like Marching Cubes by avoiding grid construction, and from Delaunay tetrahedrization by being approximately one order of magnitude faster [S2]. It differs from [Hierarchical Iso-Surface Extraction](18683-hierarchical-iso-surface-extraction.md) by not using uncertainty propagation or INR queries, but rather direct interpolation on scattered samples [S2].

## How it works
**Inputs:** A set of scattered sample points $X = \{x_i\}$ in $\mathbb{R}^3$ with associated scalar values $f(x_i)$, and a real isovalue $v_{iso}$ within the range of $f$ [S2].
**Outputs:** A point cloud representing the isosurface $f(x) = v_{iso}$ [S2].

**Data Structures:**
1.  **K-D Tree:** Partitions the 3D domain of scattered sample positions into cells [S2]. Each cell is described by an index [S2].
2.  **Binary Indexing:** A binary index is assigned to each cell in the k-d tree to enable direct access without tree traversal [S2]. Bitwise operations on these indices determine potential neighbors [S2].
3.  **EdgeKd Array:** An array of 4 nodes (pointers to k-d tree nodes), indexed 0..3, used during contour edge traversal [S3, unofficial]. Accessed as `nodes[i*2]` and `nodes[i*2+1]` for pairs [S3, unofficial].
4.  **AALine:** A struct containing a `PositionCode` (integer vector representing grid coordinates) and a `dir` (int) [S3, unofficial].
5.  **PositionCode:** A vector-like type with integer components accessible via `[dir]`, representing grid coordinates [S3, unofficial].

**Algorithm Steps:**

1.  **Partitioning and Indexing:** Partition the 3D domain into cells using a k-d tree [S2]. Assign a binary index to each cell [S2].
2.  **Neighbor Candidate Selection:** For each sample $x_i$, determine potential neighbor candidates by performing bitwise operations on the binary indices of the cell representing $x_i$ and its neighbors [S2].
3.  **Neighbor Filtering:** Select appropriate neighbors from the small set of candidates using an angle criterion $\alpha$ [S2]. The angle criterion $\alpha$ is a parameter; tested values include $15^\circ, 35^\circ, 55^\circ, 80^\circ$ [S2].
    *   *Pitfall:* Using nearest neighbors instead of natural neighbors (estimated via k-d tree/angle criterion) fails in cases of varying density distributions [S2].
4.  **Isosurface Crossing Detection:** For each sample $x_i$ and each selected neighbor $x_j$, examine if they are separated by the isosurface (i.e., $(f(x_i) - v_{iso}) \cdot (f(x_j) - v_{iso}) < 0$) [S2].
5.  **Interpolation:** Linearly interpolate between $x_i$ and $x_j$ to compute the exact position $p_k$ of the isopoint on the connecting edge:
    $$ p_k = x_i + \frac{v_{iso} - f(x_i)}{f(x_j) - f(x_i)} (x_j - x_i) $$
    [S2].
6.  **Rendering:** Render the resulting set of isopoints using point-based rendering techniques, specifically spherical splatting [S2].
    *   *Limitation:* The implementation uses spherical splats instead of elliptical ones and cannot deal with sharp edges and corners yet [S2].

**Alternative Hierarchical Traversal (from [S3, unofficial]):**
Some implementations traverse a discrete k-d tree hierarchy along contour edges, refining nodes until contouring leaves are found, then generating quads [S3, unofficial]. This involves:
1.  Initialize an `EdgeKd` array of 4 nodes. Call `detectQuad` to traverse down the tree for each pair until nodes are contouring leaves or hit boundaries [S3, unofficial].
2.  During traversal, only one among the min and max values is tested for each level of the tree to determine if the isovalue falls within the node's range [S1].
3.  Compute `quadDir2 = 3 - quadDir1 - line.dir`. Check minimal edge validity via `checkMinialEdge` [S3, unofficial].
4.  Traverse each node while not a contouring leaf and `planeDir != line.dir`, updating via `nextQuadIndex`. If a node becomes null, return immediately [S3, unofficial].
5.  If all 4 nodes are contouring leaves, call `generateQuad` [S3, unofficial]. Otherwise, for each node that is not a contouring leaf and `planeDir == line.dir`, split into two recursive `contourEdge` calls with `children[0]` and `children[1]` [S3, unofficial].
6.  `checkMinialEdge` computes `minEnd` and `maxEnd` by intersecting min/max codes of the 4 nodes along `line.dir`. If `minEnd[dir] >= maxEnd[dir]`, the edge is degenerate and the quad is skipped [S3, unofficial].
7.  *Pitfall:* During traversal, if a node pointer becomes null (e.g., boundary of tree), the function returns immediately to prevent segfaults [S3, unofficial].

## Subtopics

### [Hierarchical Iso-Surface Extraction](18683-hierarchical-iso-surface-extraction.md)
Uses uncertainty propagation to prune non-active regions before subdivision in an INR context. Choose when working with implicit neural representations and adaptive refinement is required.

## Operating characteristics
- **Time Complexity:** Approximately one order of magnitude faster than Delaunay tetrahedrization, which has quadratic asymptotic time complexity [S2].
- **Memory:** The k-d tree requires storing explicit cell positions, making it larger in size than an octree, which stores this information implicitly [S1].
- **Performance:** On a synthetic sphere dataset with 8 million scattered sample points, the algorithm generated isopoints with deviations from the analytic sphere (radius 70) ranging from 0.0182 to 0.0425 depending on angle $\alpha$ [S2]. Marching cubes on a 200x200x200 grid had a deviation of 0.0018 [S2].
    - $\alpha=15^\circ$: 437,473 isopoints, deviation 0.0425 [S2].
    - $\alpha=35^\circ$: 227,588 isopoints, deviation 0.0355 [S2].
    - $\alpha=55^\circ$: 77,512 isopoints, deviation 0.0320 [S2].
    - $\alpha=80^\circ$: 64,165 isopoints, deviation 0.0182 [S2].
- **Scalability:** Applied to an engine dataset resampled to 16 million scattered points, it generated an isosurface containing 405,327 isopoints [S2]. Applied to a resampled regular dataset of size 256x256x178 (Boston Teapot), it extracted 243,238 isopoints [S2].
- **Strengths:** Fast extraction from scattered data; no need for grid resampling or global mesh generation; robust against varying density distributions [S2].
- **Limitations:** Output is a point cloud, requiring point-based rendering (splatting); spherical splats cannot handle sharp edges and corners; quality (deviation) is lower than high-resolution Marching Cubes [S2].

## Background
The method was proposed by P. Rosenthal and L. Linsen [S2]. It addresses the lack of isosurface extraction methods that directly extract surfaces from scattered volume data without 3D mesh generation or reconstruction over a structured grid [S2]. The k-d tree data structure, originally described by Bentley [Ben75], is used for its well-balanced trade-off between flexibility and efficiency, and robustness against varying density distributions [S2].

## Sources
[S1] Parallel Isosurface Extraction for 3D Data Analysis Workflows in Distributed Environments, https://doi.org/10.1002/cpe.1710, fetched 2026-10-26
[S2] Direct Isosurface Extraction from Scattered Volume Data, https://doi.org/10.2312/vissym/eurovis06/099-106, fetched 2026-10-26
[S3] Danielmelody/KdtreeISO, https://github.com/Danielmelody/KdtreeISO, fetched 2026-10-27 (unofficial)
