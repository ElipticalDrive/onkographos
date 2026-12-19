# Visibility Ordering for Curvilinear Grids

Also called: BFS/DFS Adjacency Graph Sort for Curvilinear Grids, Breadth-first traversal layout, Curvilinear Grid Visibility Ordering, Topological (Breadth-First) Layout

## Overview
This method generates a visibility ordering for cells in a curvilinear grid (specifically hexahedra) to support semi-transparent rendering [S1, unofficial]. It solves the problem of determining a back-to-front draw order for non-convex or complex volumes by combining an undirected breadth-first search (BFS) with directed depth-first searches (DFS) on the cell adjacency graph [S1, unofficial]. Unlike [Convex Grid Topological Visibility Sorting](2370-convex-grid-topological-visibility-sorting.md), which relies on strict convexity, this approach handles connected, possibly nonconvex volumes by using screen-space orientation to define occlusion relationships [S1, unofficial]. It is advantageous over tetrahedral decomposition because it avoids the 6x cell count increase and auxiliary data structures required for tetrahedra [S1, unofficial].

## How it works
**Inputs:** A curvilinear grid defined by hexahedral cells, where geometry is implicit and edges/vertices are determined by arithmetic on cell indices rather than explicit storage [S1, unofficial]. The viewpoint is defined in screen space [S1, unofficial].
**Outputs:** A `visNumber` for each cell, representing its position in the back-to-front rendering order [S1, unofficial].

**Data Structures:**
1. **Cell State:** Each cell maintains a `marked` boolean (initially false) and a `visNumber` (initially undefined) [S1, unofficial].
2. **FIFO Queue:** Stores cells for the BFS phase [S1, unofficial].
3. **Adjacency:** Neighbors are computed via index arithmetic [S1, unofficial]. For a hexahedral grid, two cells are adjacent if they share a face [S1, unofficial].

**Definitions:**
* **Immediately Occludes:** Cell $A$ immediately occludes Cell $B$ if they share a face and $A$ occludes $B$ in screen space, determined by the $z$-component of the shared face normal in screen space [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Mark all cells as unmarked [S1, unofficial]. Identify the cell containing the vertex farthest from the viewpoint (minimum $z$ in screen space) [S1, unofficial]. Enqueue this cell into the `FIFOqueue` [S1, unofficial]. Set `nextNum = 0` [S1, unofficial].
2. **Main Loop:** While `FIFOqueue` is not empty, dequeue `nextCell` from the front [S1, unofficial]. If `nextCell` is not marked, call `depthFirstSearch(nextCell, nextNum)`, which returns a new number `newNum` [S1, unofficial]. Update `nextNum = newNum` [S1, unofficial].
3. **Depth-First Search (`depthFirstSearch(cell, nextNum)`):** Mark `cell` as marked [S1, unofficial]. For each `neighbor` adjacent to `cell`: If `neighbor` is not marked, check if `neighbor` immediately occludes `cell` [S1, unofficial]. If yes, enqueue `neighbor` into `FIFOqueue` [S1, unofficial]. If no, recursively call `depthFirstSearch(neighbor, nextNum)`, yielding `newNum`, and update `nextNum = newNum` [S1, unofficial]. If `neighbor` is marked but has no `visNumber`, report an error for a cycle in visibility order (this case has never happened in practice) [S1, unofficial]. If `neighbor` is marked and has a `visNumber`, do not visit [S1, unofficial]. Assign `visNumber[cell] = nextNum` [S1, unofficial]. Return `nextNum + 1` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def visibility_ordering(cells, viewpoint):
    # Initialize state
    for cell in cells:
        cell.marked = False
        cell.visNumber = None

    # Find starting cell: vertex farthest from viewpoint (min z in screen space)
    start_cell = None
    min_z = float('inf')
    for cell in cells:
        for vertex in cell.vertices:
            z = vertex.z # [G] Vertices are assumed projected to screen space
            if z < min_z:
                min_z = z
                start_cell = cell

    fifo_queue = [start_cell]
    next_num = 0

    while fifo_queue:
        next_cell = fifo_queue[0] # front(FIFOqueue)

        if not next_cell.marked:
            new_num = depth_first_search(next_cell, next_num, fifo_queue)
            next_num = new_num

        fifo_queue.pop(0) # dequeue(nextCell)

    return cells

def depth_first_search(cell, next_num, fifo_queue):
    cell.marked = True

    # Adjacency computed via arithmetic on cell indices for curvilinear grids
    neighbors = get_adjacent_cells(cell)

    for neighbor in neighbors:
        if not neighbor.marked:
            if neighbor_immediately_occludes(neighbor, cell):
                fifo_queue.append(neighbor) # enqueue(neighbor, FIFOqueue)
            else:
                new_num = depth_first_search(neighbor, next_num, fifo_queue)
                next_num = new_num
        elif neighbor.visNumber is None:
            raise ValueError("Cycle in visibility order") # has never happened in practice
        else:
            pass # neighbor has visNumber; do not visit

    cell.visNumber = next_num
    return next_num + 1

def get_adjacent_cells(cell):
    # [G] Computes the 6 adjacent hexahedral cells using index arithmetic on (i, j, k)
    return compute_hex_neighbors(cell.index)

def neighbor_immediately_occludes(front_cell, back_cell):
    # [G] Determines occlusion by checking the z-component of the shared face normal in screen space
    shared_face = compute_shared_face(front_cell, back_cell)
    normal = compute_face_normal_in_screen_space(shared_face)
    return normal.z > 0
```

**Parameters and Edge Cases:**
* **Hexahedra vs. Tetrahedra:** Using hexahedra allows adjacency/topology to be done by arithmetic on indices without auxiliary structures [S1, unofficial]. Decomposing into tetrahedra multiplies cell count by 6, increasing ordering cost by a factor of 5 [S1, unofficial].
* **Cycles:** The algorithm detects cycles but reports they have never occurred in practice [S1, unofficial].
* **Non-convexity:** The algorithm works for connected, possibly nonconvex volumes [S1, unofficial].

## Subtopics

### [Pivoting Enumeration](10008-pivoting-enumeration.md)
An optimization for enumerating ordered vertices of an analytic face by traversing cell boundaries, starting from a known point. It reduces iterations by sorting boundary planes by distance to a starting point. It is used within the context of analytic marching for implicit surface networks.

## Operating characteristics
* **Time Complexity:** Linear time $O(n)$, where $n$ is the number of cells, due to the topological sort nature of the DFS/BFS combination [S1, unofficial].
* **Memory Complexity:** Linear space for the queue and marked states [S1, unofficial].
* **Performance:** Comparable ordering speeds for hexahedra and tetrahedra (approx. 60,000 cells/second on SGI 4D/VGX), but hexahedra are preferred due to lower cell count and no need for decomposition [S1, unofficial].
* **Strengths:** Handles non-convex volumes; no auxiliary data structures needed for adjacency in curvilinear grids; linear time [S1, unofficial].
* **Limitations:** Requires screen-space normal calculation; heuristic for non-convex volumes (no definite theory) [S1, unofficial].
* **Coherence Optimization:** A variant described in [S2] uses a priority queue with three keys (oldest vertex, boolean preference for final unprocessed vertex, most recently queued vertex) to minimize front span and improve cache coherence, though the core algorithm in [S1, unofficial] uses a simple FIFO [S2].

## Background
The method is based on linear-time topological sorting [MHC90, Wil92b] applied to volume rendering [S1, unofficial]. It was developed to handle curvilinear grids efficiently, leveraging the arithmetic nature of hexahedral indexing [S1, unofficial]. Williams reported similar practical experience with tetrahedra, noting that hexahedra offer significant advantages in adjacency computation [S1, unofficial]. The approach avoids the complexity of decomposing volumes into simpler primitives for ordering purposes [S1, unofficial].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19930015755: Rapid exploration of curvilinear grids using direct volume rendering, https://archive.org/details/NASA_NTRS_Archive_19930015755, fetched 2026-10-26 (unofficial)
[S2] Streaming Simplification of Tetrahedral Meshes, https://doi.org/10.1109/tvcg.2007.21, fetched 2026-11-04
