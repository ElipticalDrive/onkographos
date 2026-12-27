# Greedy Cubical Marching Squares

Also called: Cms, Greedy Cubical Marching Squares (Cms) Surface Extraction, GreedyCms, Segment Generation

## Overview
Greedy Cubical Marching Squares (Greedy CMS) is a surface extraction algorithm that generates a mesh approximation of a volume represented by a 3D array of sample points (octants) by extracting edges from voxel boundaries and then greedily connecting these edges into segments and triangles [S1, unofficial]. It differs from standard Marching Cubes by processing the volume grid to build a connectivity graph of edges and segments before generating triangles, allowing it to merge coplanar faces into larger polygons or optimized triangle strips, which reduces vertex count and draw calls [S1, unofficial].

## How it works
The algorithm executes in three main phases within `GetMeshData()`: 1. `GetEdges(out vertices)`: Extracts edge lists for the volume grid. 2. `GetSegments(edges)`: Connects extracted edges into segments. 3. `GetTriangles(vertices, segments)` or `GetReducedMesh`: Generates the final triangle indices [S1, unofficial].

### Data Structures
The edge data structure is a 3D jagged array `List<Edge>[][][] edges` with dimensions `[3][length][width]`. The first dimension (0, 1, 2) corresponds to edge orientation: 0 for X-axis edges, 1 for Y-axis edges, 2 for Z-axis edges. `length` is `volume.Octants.Length` and `width` is `volume.Octants[1].Length` [S1, unofficial].

The `Edge` struct contains three fields:
*   `int range`: The depth/index along the edge.
*   `int vertexIndex`: Index into the global vertices list, or -1 if shared/merged.
*   `int type`: 1, 2, or 3 indicating edge orientation or merge status.

### Phase 1: Edge Extraction
Edge extraction iterates through adjacent octant columns to identify intersections with the isosurface.

**X-axis edges (`GetEdgeColumnX`)**: Iterates through two adjacent octant columns `x1` and `x2`. It uses a merge-sort-like loop comparing `range` values from both columns.
*   If `s1 < s2`, an edge is added for `x1` at `vertices.Count` with type 1.
*   If `s1 > s2`, an edge is added for `x2` at `vertices.Count` with type 2.
*   If `s1 == s2`, a merged edge is added with `vertexIndex` -1 and type 3 [S1, unofficial].

**Y-axis edges (`GetEdgeColumnY`)**: Follows the same logic as X-axis but operates on columns `y1` and `y2`. Vertices are added at `(y1[n1].x, y1[n1].y + volume.Delta.y, y1[n1].z)` for type 1 and `(y2[n2].x, y2[n2].y - volume.Delta.y, y2[n2].z)` for type 2 [S1, unofficial].

**Z-axis edges (`GetEdgeColumnZ`)**: Iterates through a single column `z`. It checks for gaps in the `range` sequence.
*   If `n==0` or `z[n-1].range != start-1`, it adds a start edge at `start-1` with type 2.
*   If `n+1==z.Count` or `z[n+1].range != start+1`, it adds an end edge at `start` with type 1.
*   Otherwise, it adds a merged edge with type 3 [S1, unofficial].

### Phase 2: Segment Generation
`GetSegments` iterates over the grid cells defined by `length-1` and `width-1`. For each cell `(x, y)`, it calls `GetSegmentColumnX`, `GetSegmentColumnY`, and `GetSegmentColumnZ`, passing the relevant edge lists from the `edges` array to connect them into segments [S1, unofficial].

Initialize `length` and `width` from the dimensions of the `edges` array (subtracting 1 from the length of the first row and first column). Create a `List<Segment>` with capacity `length * width * 3` [S1, unofficial].

Iterate `x` from 0 to `length` and `y` from 0 to `width`. For each cell:
1.  Call `GetSegmentColumnX` with `edges[1][x][y]`, `edges[2][x][y]`, and `edges[2][x][y + 1]` [S1, unofficial].
2.  Call `GetSegmentColumnY` with `edges[0][x][y]`, `edges[2][x][y]`, and `edges[2][x + 1][y]` [S1, unofficial].
3.  Call `GetSegmentColumnZ` with `edges[0][x][y]`, `edges[0][x][y + 1]`, `edges[1][x][y]`, and `edges[1][x + 1][y]` [S1, unofficial].

**`GetSegmentColumnX`**:
Initialize `last = int.MinValue`, `n1 = 0`, `n2 = 0`. Iterate `z` from 0 to `y.Count`. Set `start = y[z].z`.
*   If `last != start - 1`, decrement `start`, set `sides[0] = y[z]`, `sides[1] = GetEdge(z2, start, ref n1)`, `sides[2] = Edge.zero`, `sides[3] = GetEdge(z1, start, ref n2)`, call `AddSegments`, then increment `start` [S1, unofficial].
*   Always execute: set `sides[0] = GetNextEdge(y, z + 1, start + 1)`, `sides[1] = GetEdge(z2, start, ref n1)`, `sides[2] = y[z]`, `sides[3] = GetEdge(z1, start, ref n2)`, call `AddSegments`, and set `last = start` [S1, unofficial].

**`GetSegmentColumnY`**:
Initialize `last = int.MinValue`, `n1 = 0`, `n2 = 0`. Iterate `z` from 0 to `x.Count`. Set `start = x[z].z`.
*   If `last != start - 1`, decrement `start`, set `sides[0] = GetEdge(z2, start, ref n1)`, `sides[1] = x[z]`, `sides[2] = GetEdge(z1, start, ref n2)`, `sides[3] = Edge.zero`, call `AddSegments`, then increment `start` [S1, unofficial].
*   Always execute: set `sides[0] = GetEdge(z2, start, ref n1)`, `sides[1] = GetNextEdge(x, z + 1, start + 1)`, `sides[2] = GetEdge(z1, start, ref n2)`, `sides[3] = x[z]`, call `AddSegments`, and set `last = start` [S1, unofficial].

**`GetSegmentColumnZ`**:
Initialize `start = int.MinValue`, `n1=0, n2=0, n3=0, n4=0`. Loop while `start != int.MaxValue`. Set `s1 = n1 < x1.Count ? x1[n1] : Edge.zero`, `s2 = n2 < x2.Count ? x2[n2] : Edge.zero`.
*   If `s1.z < s2.z`, increment `n1`, `start = s1.z`, `s2 = Edge.zero`.
*   Else if `s1.z > s2.z`, increment `n2`, `start = s2.z`, `s1 = Edge.zero`.
*   Else increment both `n1, n2`, `start = s1.z` [S1, unofficial].

If `start != int.MaxValue`, set `sides[0] = s2`, `sides[1] = GetEdge(y2, start, ref n3)`, `sides[2] = s1`, `sides[3] = GetEdge(y1, start, ref n4)`, and call `AddSegments` [S1, unofficial].

**`GetEdge`**:
Iterate `n` from `i` to `edges.Count`. If `edges[n].z == z`, set `i = n` and return `edges[n]`. If `edges[n].z > z`, set `i = n` and return `Edge.zero`. If loop ends, return `Edge.zero` [S1, unofficial].

**`GetNextEdge`**:
If `i < edges.Count` and `edges[i].z == z`, return `edges[i]`. Otherwise return `Edge.zero` [S1, unofficial].

**`AddSegments`**:
If `sides` is not null, calculate `conf = sides[0].conf + (sides[2].conf * 4)`. If `conf != 0` and `conf != 15`, create `DirEdge[] edges` of size 4 and `count = 0`. Iterate `n` from 0 to 3: if `sides[n].index != -1`, set `edges[count] = new DirEdge(n, sides[n])` and increment `count` [S1, unofficial].

If `conf == 6`, swap `edges[0]` and `edges[2]` [S1, unofficial].

Iterate `n` from 0 to 3 with step 2. If `edges[n]` is not null, if `sides[0].conf == 0` or `sides[0].conf == 2`, add `new Segment(edges[n + 1], edges[n])` to `segments`. Else add `new Segment(edges[n], edges[n + 1])` [S1, unofficial].

### Phase 3: Triangle Generation
In `GetTriangles`, initialize `indices` list (capacity 12) and `triangles` list (capacity `vertices.Count * 9`). For each `seg` in `segments`:
*   If `!seg.IsUsed(0)`, call `GetSurface(new Side(seg, seg.start, 0), indices, vertices, triangles)` [S1, unofficial].
*   If `!seg.IsUsed(1)`, call `GetSurface(new Side(seg, seg.end, 1), indices, vertices, triangles)` [S1, unofficial].

In `GetSurface`, set `start = side.Next.edge`, `count = 0`. Clear `indices` and add `side.Next.edge.index`. While `side.TryGetNextFace()` and `start != side.Next.edge`, add `side.Next.edge.index` to `indices` and increment `count` [S1, unofficial].

Call `GetPolys(vertices, triangles, indices)` [S1, unofficial].

In `GetPolys`:
*   If `indices.Count > 4`, set `pos = vertices.Count`. Iterate `n` from 0 to `indices.Count - 2`: add `pos`, `indices[n]`, `indices[n+1]` to `triangles`. Then add `pos`, `indices[indices.Count-1]`, `indices[0]` to `triangles`. Add `GetAvgVertex(vertices, indices)` to `vertices` [S1, unofficial].
*   If `indices.Count <= 4`, iterate `n` from 1 to `indices.Count - 2`: add `indices[0]`, `indices[n]`, `indices[n+1]` to `triangles` [S1, unofficial].

In `GetAvgVertex`, initialize `vec = Vector3.zero`. Iterate `a` from 0 to `indices.Count - 1`: `vec += vertices[indices[a]]`. Return `vec / indices.Count` [S1, unofficial].

### Parameters and Pitfalls
The `reduce` boolean parameter in the `Surface` constructor determines whether to call `GetReducedMesh` (which likely merges vertices) or `GetTriangles` (standard extraction) [S1, unofficial].

Boundary conditions for edge arrays are initialized with empty lists to prevent index out of bounds errors during the merge loops. Specifically, `edges[0][x][width - 1]`, `edges[1][x][width - 1]`, `edges[2][x][width - 1]` are initialized to empty lists for all x, and `edges[0][length - 1][y]`, `edges[1][length - 1][y]`, `edges[2][length - 1][y]` are initialized for all y [S1, unofficial].

In `GetSurface`, if `side.Next == DirEdge.zero` or `start != side.Next.edge` or `count < 2`, throw an exception `[Cube Error] Could not form an enclosed surface. (count)` [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Greedy Cubical Marching Squares is an implementation found in the GitHub repository `ZachHembree/GreedyCubicalMarchingSquares` [S1, unofficial]. It is used in Unity-based projects for volume rendering and mesh extraction from height maps or imported meshes [S1, unofficial].

## Sources
[S1] ZachHembree/GreedyCubicalMarchingSquares, https://github.com/ZachHembree/GreedyCubicalMarchingSquares, fetched 2026-10-31 (unofficial)
