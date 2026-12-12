# Incoherent Projection
## Overview
Incoherent projection is a cell-by-cell rasterization method for rendering general convex hexahedra that avoids case analysis by determining the 2D projection topology of each cell individually in screen space [S1][S2, unofficial]. It differs from coherent projection, which assumes a uniform topology for all cells in a rectilinear grid, by handling the high number of nondegenerate and degenerate projection topologies inherent in irregular hexahedral grids [S1][S2, unofficial]. It builds on [Polygon-based scan conversion](21074-polygon-based-scan-conversion.md) by applying a sweep-line algorithm to decompose each hexahedron's projection into a planar arrangement of polygons, correctly handling intersection vertices where edge projections cross [S1][S2, unofficial].

## How it works
**Inputs:** A set of convex hexahedra vertices, transformed to screen space $(x, y, z)$ [S2, unofficial].
**Outputs:** A set of 2D polygons in screen space $(x, y)$ representing the projection arrangement [S2, unofficial].

**Data Structures:**
The algorithm maintains three primary data structures during the sweep-line process for a single hexahedron:
1. **Event Queue:** A priority queue storing vertex events, prioritized by the $y$-coordinate [S1][S2, unofficial]. The minimum element is the unprocessed vertex with the minimum $y$-value [S1][S2, unofficial].
2. **Active Edge List:** An $x$-sorted list of edges, where an edge is active if it connects a processed vertex to an unprocessed vertex [S1][S2, unofficial].
3. **Current Boundary:** An edge list representing the boundary of the processed portion of the hexahedron's projection, surrounding the processed vertices and edges [S1][S2, unofficial].

**Algorithm Steps:**
1. **Projection:** Transform all 3D vertices of the hexahedron into screen space $(x, y, z)$ [S2, unofficial].
2. **Initialization:** Populate the Event Queue with the original hexahedron vertices sorted by $y$-value [S1][S2, unofficial]. Initialize the Active Edge List and Current Boundary as empty [S1][S2, unofficial].
3. **Sweep-Line Loop:** While the Event Queue is not empty:
    * Retrieve the vertex with the minimum $y$-value from the Event Queue as `nextVertex` [S1][S2, unofficial].
    * Let `currentY` be the $y$-coordinate of `nextVertex` [S1][S2, unofficial].
    * Calculate the $x$-coordinate for each edge in the Active Edge List at `currentY` via linear interpolation [S1][S2, unofficial].
    * **Check Sort Order:** Verify if the Active Edge List remains sorted by these calculated $x$-values [S1][S2, unofficial].
        * **Case A: List is Sorted.**
            1. Identify edges in the Active Edge List that end at `nextVertex`, calling this set `remEdges` [S1][S2, unofficial].
            2. Remove `remEdges` from the Active Edge List [S1][S2, unofficial].
            3. Determine the $z$-distance of `nextVertex` from the face into which it projects [S1][S2, unofficial].
            4. **Update Current Boundary:** Insert the first removed edge and its reversal into the Current Boundary edge list to form a planar "needle" polygon [S2, unofficial]. If a second edge is removed, insert it and its reversal similarly; this completes a counterclockwise polygon, which is spliced out of the Current Boundary and added to the output [S2, unofficial]. (The last vertex may trigger a third removal, creating a second polygon to be spliced out) [S2, unofficial].
            5. Identify edges that begin at `nextVertex` [S1][S2, unofficial].
            6. Insert these new edges into the Active Edge List such that the list remains $x$-ordered for a slightly increased `currentY` [S1][S2, unofficial].
            7. Remove `nextVertex` from the Event Queue [S1][S2, unofficial].
        * **Case B: List is Not Sorted.**
            1. Find the intersection point $(x, y)$ where two previously adjacent active edges intersect [S1][S2, unofficial].
            2. Create a new "intersection vertex" (`newVertex`) at this $(x, y)$ location; these vertices do not correspond to original hexahedron vertices but are produced by the intersection of edge projections [S1][S2, unofficial].
            3. Chop off the two intersecting edges so they end at `newVertex` [S1][S2, unofficial].
            4. The cut-off parts of the intersecting edges become new edges that begin at `newVertex` [S1][S2, unofficial].
            5. Insert these new edges into the Active Edge List in the correct $x$-order [S1][S2, unofficial].
            6. Insert `newVertex` into the Event Queue; it will be the minimum element [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq

class Vertex:
    def __init__(self, x, y, z, vid):
        self.x, self.y, self.z, self.id = x, y, z, vid
    def __lt__(self, other): return self.y < other.y

class Edge:
    def __init__(self, start, end):
        self.start, self.end = start, end

def interpolate_x(edge, y):
    if edge.start.y == edge.end.y:
        return edge.start.x
    t = (y - edge.start.y) / (edge.end.y - edge.start.y)
    return edge.start.x + t * (edge.end.x - edge.start.x)

def find_intersection(edge1, edge2):
    x1, y1 = edge1.start.x, edge1.start.y
    x2, y2 = edge1.end.x, edge1.end.y
    x3, y3 = edge2.start.x, edge2.start.y
    x4, y4 = edge2.end.x, edge2.end.y
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if denom == 0: return (x1, y1)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

def insert_x_sorted(active_edges, edge, current_y):
    active_edges.append(edge)
    active_edges.sort(key=lambda e: interpolate_x(e, current_y))

def incoherent_projection(screen_vertices, screen_edges):
    event_queue = []
    for v in screen_vertices:
        heapq.heappush(event_queue, v)
    
    active_edges = []
    current_boundary = []
    output_polygons = []
    
    while event_queue:
        next_vertex = heapq.heappop(event_queue)
        current_y = next_vertex.y
        
        edge_x = [(edge, interpolate_x(edge, current_y)) for edge in active_edges]
        is_sorted = all(edge_x[i][1] <= edge_x[i+1][1] for i in range(len(edge_x) - 1))
        
        if is_sorted:
            rem_edges = [edge for edge in active_edges if edge.end == next_vertex]
            active_edges = [edge for edge in active_edges if edge.end != next_vertex]
            
            # Determine z-distance of next_vertex from face it projects into [S2, unofficial]
            
            if len(rem_edges) >= 1:
                e1 = rem_edges[0]
                current_boundary.append(e1)
                current_boundary.append(Edge(e1.end, e1.start))
            if len(rem_edges) >= 2:
                e2 = rem_edges[1]
                current_boundary.append(e2)
                current_boundary.append(Edge(e2.end, e2.start))
                output_polygons.append(list(current_boundary[-4:]))
                current_boundary = current_boundary[:-4]
            
            new_edges = [edge for edge in screen_edges if edge.start == next_vertex]
            for edge in new_edges:
                insert_x_sorted(active_edges, edge, current_y)
        else:
            idx = -1
            for i in range(len(edge_x) - 1):
                if edge_x[i][1] > edge_x[i+1][1]:
                    idx = i
                    break
            edge1, edge2 = active_edges[idx], active_edges[idx+1]
            
            ix, iy = find_intersection(edge1, edge2)
            new_vertex = Vertex(ix, iy, 0, len(screen_vertices))
            
            edge1.end = new_vertex
            edge2.end = new_vertex
            
            new_edge1 = Edge(new_vertex, edge1.end)
            new_edge2 = Edge(new_vertex, edge2.end)
            
            insert_x_sorted(active_edges, new_edge1, current_y)
            insert_x_sorted(active_edges, new_edge2, current_y)
            
            heapq.heappush(event_queue, new_vertex)
            
    return output_polygons
```

**Parameters and Assumptions:**
* **Assumption 1:** No two adjacent edges have zero length [S1][S2, unofficial].
* **Assumption 2:** No two adjacent faces have zero area [S1][S2, unofficial].
* These assumptions allow tetrahedra and pentahedra to be represented as degenerate hexahedra [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
* **Projection Degeneracies:** Occur when two projection vertices have the same $x$-value or $y$-value [S2, unofficial]. These are handled by assuming a slight rotation of the screen space that does not change any nondegenerate topology [S1][S2, unofficial].
* **3D Degeneracies:** Occur when two points coincide in 3-space [S1][S2, unofficial]. The solution perturbs the hexahedron to give the edge some length while maintaining convexity [S1][S2, unofficial].
    * If the edge connects two faces with positive area, their planes intersect in a well-defined line that determines the direction to "pull apart" the coinciding vertices [S1][S2, unofficial].
    * If the edge is adjacent to one face of zero area, the perturbation direction is determined by the intersecting face planes or diagonally opposite edges [S1][S2, unofficial].

## Operating characteristics
* **Time Complexity:** Rendering time is proportional to the number of polygons remaining after culling, which depends on the number of cells and the complexity of their individual projections [S1]. The sweep-line algorithm for each cell is efficient but requires per-cell analysis [S1][S2, unofficial].
* **Memory Complexity:** Depends on the number of active edges and vertices in the event queue for a single cell, which is bounded by the cell's topology (constant for hexahedra, but increased by intersection vertices) [S1][S2, unofficial].
* **Performance:** It is described as the most careful and most expensive of the projection methods presented [S2, unofficial].
* **Strengths:** Handles general convex hexahedra without case analysis; handles non-orthogonal perspective projections as easily as orthogonal ones; correctly handles overlapping cells in multi-grid datasets by rendering semi-transparent regions [S1][S2, unofficial].
* **Limitations:** High computational cost per cell; complex implementation due to degeneracy handling [S1][S2, unofficial].
* **When to use:** When rendering irregular hexahedral grids where coherent projection is not applicable due to varying topologies [S1][S2, unofficial].

## Background
Incoherent projection was introduced in the context of rapid exploration of curvilinear grids using direct volume rendering [S1][S2, unofficial]. It builds upon the "coherent projection" technique for rectilinear grids [S2, unofficial]. The method was developed to address the limitations of case-analysis techniques for irregular hexahedra, where the number of nondegenerate projection topologies is significantly higher than for rectilinear cells [S1][S2, unofficial].

## Sources
[S1] Rapid Exploration of Curvilinear Grids Using Direct Volume Rendering, https://ntrs.nasa.gov/api/citations/19930015755/downloads/19930015755.pdf, fetched 2026-10-24
[S2] NASA Technical Reports Server (NTRS) 19930015755: Rapid exploration of curvilinear grids using direct volume rendering, https://archive.org/details/NASA_NTRS_Archive_19930015755, fetched 2026-10-26 (unofficial)
