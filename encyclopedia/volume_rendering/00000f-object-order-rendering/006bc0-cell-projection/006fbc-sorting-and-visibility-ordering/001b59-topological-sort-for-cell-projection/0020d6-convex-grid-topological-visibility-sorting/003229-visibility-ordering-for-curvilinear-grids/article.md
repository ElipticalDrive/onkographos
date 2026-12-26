# Visibility Ordering for Curvilinear Grids

Also called: BFS/DFS Adjacency Graph Sort for Curvilinear Grids, Breadth-first traversal layout, Curvilinear Grid Visibility Ordering, Topological (Breadth-First) Layout

## Overview
This method generates a visibility ordering for cells in a curvilinear grid (hexahedra) to support semi-transparent rendering [S1, unofficial]. It determines a back-to-front draw order for connected, possibly nonconvex volumes by combining an undirected breadth-first search with directed depth-first searches on the cell adjacency graph [S1, unofficial]. The algorithm relies on the "immediately occludes" relation, where the $z$-component of a shared face's normal in screen space determines occlusion direction [S1, unofficial]. For curvilinear grids, edges and vertices are determined by arithmetic on cell indices, eliminating the need for explicit edge representation or auxiliary data structures [S1, unofficial]. This avoids the sixfold cell count increase and fivefold ordering cost increase associated with decomposing the grid into tetrahedra [S1, unofficial].

## How it works
**Inputs:** A curvilinear grid of hexahedral cells where geometry is implicit and edges/vertices are determined by arithmetic on cell indices [S1, unofficial]. The viewpoint is defined in screen space [S1, unofficial].
**Outputs:** A `visNumber` for each cell representing its back-to-front rendering order [S1, unofficial].

**Data Structures:**
1. **Cell State:** Each cell maintains a `marked` boolean (initially false) and a `visNumber` (initially undefined) [S1, unofficial].
2. **FIFO Queue:** Stores cells for the BFS phase [S1, unofficial].
3. **Adjacency:** Neighbors are computed via index arithmetic [S1, unofficial]. Two cells are adjacent if they share a face [S1, unofficial].

**Definitions:**
* **Immediately Occludes:** Cell $A$ immediately occludes Cell $B$ if they share a face and $A$ occludes $B$ in screen space, determined by the $z$-component of the shared face normal in screen space [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Mark all cells as unmarked [S1, unofficial]. Set `nextNum = 0` [S1, unofficial]. Identify the cell containing the vertex farthest from the viewpoint (minimum $z$ in screen space) [S1, unofficial]. Enqueue this cell into the `FIFOqueue` [S1, unofficial].
2. **Main Loop:** While `FIFOqueue` is not empty, dequeue `nextCell` from the front [S1, unofficial]. If `nextCell` is not marked, call `depthFirstSearch(nextCell, nextNum)`, which returns a new number `newNum` [S1, unofficial]. Update `nextNum = newNum` [S1, unofficial].
3. **Depth-First Search (`depthFirstSearch(cell, nextNum)`):** Mark `cell` as marked [S1, unofficial]. For each `neighbor` adjacent to `cell`: If `neighbor` is not marked, check if `neighbor` immediately occludes `cell` [S1, unofficial]. If yes, enqueue `neighbor` into `FIFOqueue` [S1, unofficial]. If no, recursively call `depthFirstSearch(neighbor, nextNum)`, yielding `newNum`, and update `nextNum = newNum` [S1, unofficial]. If `neighbor` is marked but has no `visNumber`, report an error for a cycle in visibility order (this case has never happened in practice) [S1, unofficial]. If `neighbor` is marked and has a `visNumber`, do not visit [S1, unofficial]. Assign `visNumber[cell] = nextNum` [S1, unofficial]. Return `nextNum + 1` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def visibility_ordering(cells, cells_by_index, viewpoint):
    for cell in cells:
        cell.marked = False
        cell.visNumber = None
    start_cell = min(cells, key=lambda c: min(v.z for v in c.vertices))
    fifo_queue = [start_cell]
    next_num = 0
    while fifo_queue:
        next_cell = fifo_queue.pop(0)
        if not next_cell.marked:
            next_num = depth_first_search(next_cell, next_num, fifo_queue, cells_by_index)
    return cells

def depth_first_search(cell, next_num, fifo_queue, cells_by_index):
    cell.marked = True
    neighbors = get_adjacent_cells(cell, cells_by_index)
    for neighbor in neighbors:
        if not neighbor.marked:
            if neighbor_immediately_occludes(neighbor, cell):
                fifo_queue.append(neighbor)
            else:
                next_num = depth_first_search(neighbor, next_num, fifo_queue, cells_by_index)
        elif neighbor.visNumber is None:
            raise ValueError("Cycle in visibility order")
        else:
            pass
    cell.visNumber = next_num
    return next_num + 1

def get_adjacent_cells(cell, cells_by_index):
    # [G] Standard hexahedral grid neighbor lookup via index arithmetic
    i, j, k = cell.index
    candidates = [(i+1, j, k), (i-1, j, k), (i, j+1, k), (i, j-1, k), (i, j, k+1), (i, j, k-1)]
    return [cells_by_index[idx] for idx in candidates if idx in cells_by_index]

def neighbor_immediately_occludes(front_cell, back_cell):
    # [G] Compute shared face vertices from cell indices, calculate face normal,
    # and check its z-component in screen space to determine occlusion direction.
    shared_verts = compute_shared_face_vertices(front_cell, back_cell)
    v1 = vector(shared_verts[1] - shared_verts[0])
    v2 = vector(shared_verts[2] - shared_verts[0])
    normal = cross_product(v1, v2)
    return normal.z > 0

def compute_shared_face_vertices(cell_a, cell_b):
    # [G] Returns the four vertices of the face shared by two adjacent hexahedra
    return [cell_a.get_face_vertex(i) for i in range(4)]

def vector(subtraction_result):
    return subtraction_result

def cross_product(a, b):
    return vector((a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x))
```

**Parameters and Edge Cases:**
* **Hexahedra vs. Tetrahedra:** Using hexahedra allows adjacency/topology to be done by arithmetic on indices without auxiliary structures [S1, unofficial]. Decomposing into tetrahedra multiplies cell count by 6, increasing ordering cost by a factor of 5 [S1, unofficial].
* **Cycles:** The algorithm detects cycles but reports they have never occurred in practice [S1, unofficial].
* **Non-convexity:** The algorithm works for connected, possibly nonconvex volumes without a definite theoretical guarantee, offering a simpler alternative to heuristics [S1, unofficial].

## Subtopics

### [Pivoting Enumeration](10008-pivoting-enumeration.md)
An optimization for enumerating ordered vertices of an analytic face by traversing cell boundaries, starting from a known point. It reduces iterations by sorting boundary planes by distance to a starting point. It is used within the context of analytic marching for implicit surface networks.

## Operating characteristics
* **Time Complexity:** Linear time $O(n)$, where $n$ is the number of cells, due to the topological sort nature of the DFS/BFS combination [S1, unofficial].
* **Memory Complexity:** Linear space for the queue and marked states [S1, unofficial].
* **Performance:** Comparable ordering speeds for hexahedra and tetrahedra (approx. 60,000 cells/second on SGI 4D/VGX), but hexahedra are preferred due to lower cell count and no need for decomposition [S1, unofficial].
* **Strengths:** Handles non-convex volumes; no auxiliary data structures needed for adjacency in curvilinear grids; linear time [S1, unofficial].
* **Limitations:** Occlusion direction is derived from shared face orientation without explicit edge representation; no definite theoretical guarantee for non-convex volumes [S1, unofficial].
* **Coherence Optimization:** A variant described in [S2] uses a priority queue with three keys (oldest vertex, boolean preference for final unprocessed vertex, most recently queued vertex) to minimize front span and improve cache coherence, though the core algorithm in [S1, unofficial] uses a simple FIFO [S2].

## Background
The method is based on linear-time topological sorting [MHC90, Wil92b] applied to volume rendering [S1, unofficial]. It was developed to handle curvilinear grids efficiently, leveraging the arithmetic nature of hexahedral indexing [S1, unofficial]. Williams reported similar practical experience with tetrahedra, noting that hexahedra offer significant advantages in adjacency computation [S1, unofficial]. The approach avoids the complexity of decomposing volumes into simpler primitives for ordering purposes [S1, unofficial].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19930015755: Rapid exploration of curvilinear grids using direct volume rendering, https://archive.org/details/NASA_NTRS_Archive_19930015755, fetched 2026-10-26 (unofficial)
[S2] Streaming Simplification of Tetrahedral Meshes, https://doi.org/10.1109/tvcg.2007.21, fetched 2026-11-04
