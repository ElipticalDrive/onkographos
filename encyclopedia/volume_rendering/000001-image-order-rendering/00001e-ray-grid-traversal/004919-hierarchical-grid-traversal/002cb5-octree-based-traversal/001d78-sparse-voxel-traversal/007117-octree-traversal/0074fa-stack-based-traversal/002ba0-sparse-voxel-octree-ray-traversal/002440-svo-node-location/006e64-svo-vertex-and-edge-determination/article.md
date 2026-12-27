# SVO Vertex and Edge Determination

Also called: SVO Node Bounding Box Vertex/Edge Computation

## Overview
This method computes the 8 vertices and 12 edges of each Sparse Voxel Octree (SVO) node's bounding box and identifies the neighboring node indices for each geometric primitive to facilitate mesh generation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The SVO node array containing Morton codes, the node origin, and the node width [S1, unofficial].
*   **Output:** Deduplicated arrays of vertices (`nodeVertexArray`) and edges (`nodeEdgeArray`), where each entry stores the geometric coordinate(s) and the index of the neighboring node sharing that vertex or edge [S1, unofficial].

**Data Structures:**
*   **Lookup Tables:**
    *   `d_vertSharedLUT`: Size 64 entries. Maps `(vertex_index, neighbor_direction)` to a neighbor index, where `vertex_index` $\in [0, 7]$ and `neighbor_direction` $\in [0, 7]$ [S1, unofficial].
    *   `d_edgeSharedLUT`: Size 48 entries. Maps `(edge_index, neighbor_direction)` to a neighbor index, where `edge_index` $\in [0, 11]$ and `neighbor_direction` $\in [0, 3]$ [S1, unofficial].
*   **Vertex Data Layout:** `thrust::pair<Eigen::Vector3f, uint32_t>`, where the first element is the 3D position and the second is the neighbor node index [S1, unofficial].
*   **Edge Data Layout:** `thrust::pair<thrust_edge, uint32_t>`, where `thrust_edge` is `thrust::pair<Eigen::Vector3f, Eigen::Vector3f>` representing start and end points, and the second element is the neighbor node index [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Create two CUDA streams for parallel execution of vertex and edge determination [S1, unofficial].
2.  **Vertex Determination Kernel (`determineNodeVertex`):**
    *   Launch the kernel on stream 0 with `numTreeNodes` threads, where each thread `tid_x` handles one node [S1, unofficial].
    *   Retrieve the node's `origin` and `width` [S1, unofficial].
    *   Loop `i` from 0 to 7 to compute the 8 corners of the bounding box [S1, unofficial].
    *   Decode the Morton code `i` to obtain local coordinates `x, y, z` using `morton3D_32_decode(i, x, y, z)` [S1, unofficial].
    *   Compute the corner position: $P = \text{width} \cdot (x, y, z)$ [S1, unofficial].
    *   Identify the neighbor node index by iterating `j` from 0 to 7, looking up the candidate neighbor index in `d_vertSharedLUT[i * 8 + j]`, and selecting the neighbor with the minimum Morton code among the candidates [S1, unofficial].
    *   Store the pair $(P, \text{neighbor\_idx})$ in `d_nodeVertArray[tid_x * 8 + i]` [S1, unofficial].
3.  **Edge Determination Kernel (`determineNodeEdge`):**
    *   Launch the kernel on stream 1 with `numTreeNodes` threads [S1, unofficial].
    *   Define the 12 edges of the node's bounding box as pairs of 3D points (`thrust_edge`) [S1, unofficial].
    *   Loop `i` from 0 to 11 to process each edge [S1, unofficial].
    *   Identify the neighbor node index by iterating `j` from 0 to 3, looking up the candidate neighbor index in `d_edgeSharedLUT[i * 4 + j]`, and selecting the neighbor with the minimum Morton code among the candidates [S1, unofficial].
    *   Store the pair $(\text{edge\_points}, \text{neighbor\_idx})$ in `d_nodeEdgeArray[tid_x * 12 + i]` [S1, unofficial].
4.  **Deduplication:**
    *   Sort `d_nodeVertArray` by position [G].
    *   Apply `thrust::unique` with a comparator `uniqueVert` that checks if the 3D positions are equal [S1, unofficial].
    *   Resize `d_nodeVertArray` to `numVerts` and copy to host memory `nodeVertexArray` [S1, unofficial].
    *   Sort `d_nodeEdgeArray` by edge endpoints [G].
    *   Apply `thrust::unique` with a comparator `uniqueEdge` that checks if edge endpoints are identical in either order [S1, unofficial].
    *   Resize `d_nodeEdgeArray` to `numEdges` and copy to host memory `nodeEdgeArray` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def morton3D_32_decode(m, x, y, z):
    """Decodes a 3-bit Morton code (0-7) to local coordinates (0 or 1) [G]."""
    x = (m >> 2) & 1
    y = (m >> 1) & 1
    z = m & 1
    return x, y, z

def determine_node_vertex(node_width, node_morton_codes, d_vertSharedLUT):
    """Computes the 8 vertices for a single node and finds neighbor indices [S1, unofficial]."""
    vertices = []
    for i in range(8):
        x, y, z = morton3D_32_decode(i, 0, 0, 0)
        corner = (node_width * x, node_width * y, node_width * z)
        
        min_morton = float('inf')
        best_neighbor_idx = -1
        
        for j in range(8):
            candidate_idx = d_vertSharedLUT[i * 8 + j]
            candidate_morton = node_morton_codes[candidate_idx]
            if candidate_morton < min_morton:
                min_morton = candidate_morton
                best_neighbor_idx = candidate_idx
                
        vertices.append((corner, best_neighbor_idx))
    return vertices

def determine_node_edge(node_origin, node_width, node_morton_codes, d_edgeSharedLUT):
    """Computes the 12 edges for a single node and finds neighbor indices [S1, unofficial]."""
    # Standard 12 edges of a unit cube defined as pairs of local coordinates [G]
    edges_local = [
        ((0,0,0), (1,0,0)), ((0,0,0), (0,1,0)), ((0,0,0), (0,0,1)),
        ((1,1,1), (0,1,1)), ((1,1,1), (1,0,1)), ((1,1,1), (1,1,0)),
        ((1,0,0), (1,1,0)), ((1,0,0), (1,0,1)),
        ((0,1,0), (0,1,1)), ((0,1,0), (0,0,1)),
        ((0,0,1), (0,1,1)), ((1,1,0), (1,0,1))
    ]
    
    edges = []
    for i in range(12):
        start_local, end_local = edges_local[i]
        start_pos = (node_origin[0] + node_width * start_local[0], 
                     node_origin[1] + node_width * start_local[1], 
                     node_origin[2] + node_width * start_local[2])
        end_pos = (node_origin[0] + node_width * end_local[0], 
                   node_origin[1] + node_width * end_local[1], 
                   node_origin[2] + node_width * end_local[2])
        
        min_morton = float('inf')
        best_neighbor_idx = -1
        
        for j in range(4):
            candidate_idx = d_edgeSharedLUT[i * 4 + j]
            candidate_morton = node_morton_codes[candidate_idx]
            if candidate_morton < min_morton:
                min_morton = candidate_morton
                best_neighbor_idx = candidate_idx
                
        edges.append(((start_pos, end_pos), best_neighbor_idx))
    return edges

def unique_vert(a, b):
    """Checks if vertex positions are equal [S1, unofficial]."""
    return a[0] == b[0]

def unique_edge(a, b):
    """Checks if edge endpoints are identical in either order [S1, unofficial]."""
    (s1, e1) = a[0]
    (s2, e2) = b[0]
    return (s1 == s2 and e1 == e2) or (s1 == e2 and e1 == s2)
```

**Parameters:**
*   `d_vertSharedLUT`: 64 entries [S1, unofficial].
*   `d_edgeSharedLUT`: 48 entries [S1, unofficial].
*   `numTreeNodes`: Total number of nodes in the SVO [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** Nodes at the boundary of the SVO may have neighbors outside the defined tree. The neighbor lookup logic must handle invalid indices or assign a default sentinel value [G].
*   **Precision:** Floating-point arithmetic for corner positions may introduce slight discrepancies. Using the same origin and width for all nodes sharing a vertex is critical for deduplication [G].
*   **Deduplication Order:** The `thrust::unique` operation requires the input array to be sorted. The sorting key must be the geometric coordinate for vertices or the edge endpoints for edges [G].

## Operating characteristics
Not given in the sources.

## Background
This method is part of the GPU-SVO implementation by Alan-Leo-Wong [S1, unofficial].

## Sources
[S1] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
