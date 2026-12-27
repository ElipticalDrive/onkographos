# Recursive Edge Enumeration (Quadtree)
Also called: faceProc/edgeProc enumeration
## Overview
Recursive Edge Enumeration is a hierarchical traversal algorithm that identifies minimal edges shared by leaf nodes in a quadtree to extract isosurface segments [S1, unofficial]. It uses mutually recursive functions (`faceProc` and `edgeProc`) to propagate adjacency constraints down the tree, ensuring that only the finest shared edges are processed [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A quadtree where each node $q$ is classified as interior or leaf [S1, unofficial].
*   **Output:** A list of isosurface segments, each associated with a minimal edge shared by two leaf nodes [S1, unofficial].

**Data Structures:**
Not given in the sources. Standard quadtree implementations store a leaf/interior flag and references to four children [G].

**Algorithm Steps:**
The method relies on two mutually recursive functions: `faceProc` and `edgeProc` [S1, unofficial].
1.  **Initialization:** Call `faceProc[root]` on the root node of the quadtree [S1, unofficial].
2.  **`faceProc[q]` (Face Processing):** For an interior node $q$, recursively call `faceProc` on all four children, and call `edgeProc` on all four pairs of edge-adjacent children [S1, unofficial].
3.  **`edgeProc[q1, q2]` (Edge Processing):** For a pair of edge-adjacent interior nodes $q_1$ and $q_2$, recursively call `edgeProc` on the two pairs of edge-adjacent children spanning the common edge between $q_1$ and $q_2$ [S1, unofficial].
4.  **Termination:** `edgeProc[q1, q2]` terminates when both $q_1$ and $q_2$ are leaves, at which point it generates the segment associated with the minimal edge they share [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def faceProc(q, segments):
    if q.is_leaf:
        return
    for child in q.children:
        faceProc(child, segments)
    # Four edge-adjacent pairs in a quadtree (indices 0..3)
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for i, j in pairs:
        edgeProc(q.children[i], q.children[j], segments)

def edgeProc(q1, q2, segments):
    if q1.is_leaf and q2.is_leaf:
        segments.append(generate_segment(q1, q2))
        return
    # Identify the two pairs of edge-adjacent children spanning the common edge
    # between q1 and q2. Assuming standard layout [NW, NE, SE, SW] and q1 left of q2:
    # Pair 1: q1.children[1] (NE) and q2.children[0] (NW)
    # Pair 2: q1.children[2] (SE) and q2.children[3] (SW)
    pairs = [(q1.children[1], q2.children[0]), (q1.children[2], q2.children[3])]
    for c1, c2 in pairs:
        edgeProc(c1, c2, segments)

def generate_segment(q1, q2):
    # Compute the isosurface segment on the minimal edge shared by leaf nodes q1 and q2.
    # Exact computation depends on the scalar field and interpolation scheme [G].
    return (q1, q2)
```

**Parameters and Edge Cases:**
*   **Parameters:** None explicitly defined in the source [S1, unofficial].
*   **Edge Cases:** The algorithm correctly handles mixed trees where some children are leaves and others are interior nodes by continuing recursion until both nodes in an `edgeProc` call are leaves [S1, unofficial].
*   **Boundary Conditions:** The algorithm assumes a valid quadtree structure [S1, unofficial].

## Subtopics

### Recursive Edge Enumeration (Octree)
This variant extends the quadtree method to 3D octrees [S1, unofficial]. It requires three mutually recursive functions: `cellProc[q]`, `faceProc[q1, q2]`, and `edgeProc[q1, q2, q3, q4]` [S1, unofficial]. `cellProc` spawns 8 `cellProc`, 12 `faceProc`, and 6 `edgeProc` calls [S1, unofficial]. `faceProc` spawns 4 `faceProc` and 4 `edgeProc` calls [S1, unofficial]. `edgeProc` spawns 2 `edgeProc` calls [S1, unofficial]. Termination occurs when all four nodes in `edgeProc[q1, q2, q3, q4]` are leaves, representing the minimal edges of the octree [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear in the size of the quadtree [S1, unofficial].
*   There is exactly one call to `faceProc` for each square (node) in the quadtree and one call to `edgeProc` for each edge in the quadtree [S1, unofficial].

## Background
The method was proposed as a recursive approach for enumerating sets of cubes that contain a common minimal edge in quadtrees, with a similar method noted for octrees [S1, unofficial].

## Sources
[S1] Dual Contouring of Hermite Data - Rice University, https://www.cs.rice.edu/~jwarren/papers/dualcontour.pdf, fetched 2026-10-27 (unofficial)
