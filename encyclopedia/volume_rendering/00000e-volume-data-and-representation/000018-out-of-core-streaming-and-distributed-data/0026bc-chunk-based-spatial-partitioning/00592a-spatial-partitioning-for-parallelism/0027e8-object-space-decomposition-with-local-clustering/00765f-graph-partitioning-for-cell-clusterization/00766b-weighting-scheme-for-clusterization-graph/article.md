# Weighting Scheme for Clusterization Graph

Also called: Vertex and Edge Weighting for Graph Partitioning

## Overview
This method defines the vertex and edge weights for the clusterization graph used in graph-partitioning-based volume rendering [S1, unofficial]. It solves the problem of balancing computational load and minimizing inter-cluster communication by assigning specific metrics to graph nodes and edges [S1, unofficial]. It sets apart from alternatives like the Cutnet Metric by prioritizing geometric stability; specifically, it produces spherical clusters with stable rendering loads across different visualizations, avoiding the huge variations in cell numbers found in Cell Volume (CV) or Cell Area (CA) schemes [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** The clusterization graph $G=(V, E)$, where $V$ represents cells (or clusters) and $E$ represents adjacency between them [G].
*   **Output:** Weighted graph $G'$ with vertex weights $w_v$ and edge weights $w_e$ [G].

**Data Structures**
The graph is represented as an adjacency structure [G]. Each vertex $v \in V$ stores a scalar weight $w_v$ [G]. Each edge $e \in E$ connecting vertices $u$ and $v$ stores a scalar weight $w_e$ [G].

**Formulas and Definitions**
Let $CV$ denote Cell Volume, $CA$ denote Cell Area, and $FA$ denote Face Area [S1, unofficial].
The weighting scheme is defined as:
$$ w_v = 1 \quad \forall v \in V $$
$$ w_e = FA \quad \forall e \in E $$

**Parameters**
*   **Vertex Weight Scheme:** Unit cost (Value: 1) [S1, unofficial].
*   **Edge Weight Scheme:** Face Area (Value: Geometric area of the shared face) [S1, unofficial].

**Steps**
1.  Initialize the clusterization graph $G$ with all cells as vertices and shared faces as edges [G].
2.  For every vertex $v$ in $V$, set the vertex weight $w_v$ to 1 [S1, unofficial]. This ensures equal cell size and uniform communication cost [S1, unofficial].
3.  For every edge $e$ in $E$, calculate the Face Area ($FA$) of the geometric interface between the two adjacent cells [G].
4.  Set the edge weight $w_e$ to the calculated $FA$ [S1, unofficial]. This represents the cluster's interaction with other clusters and the screen [S1, unofficial].
5.  Pass the weighted graph $G'$ to the partitioning tool (e.g., METIS) [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_weighting_scheme(graph):
    # Step 2: Set all vertex weights to 1 (Unit cost scheme)
    for vertex in graph.vertices:
        vertex.weight = 1.0
        
    # Step 3 & 4: Set edge weights to Face Area (FA)
    for edge in graph.edges:
        face_area = calculate_face_area(edge.cell_a, edge.cell_b)
        edge.weight = face_area
        
    return graph

def calculate_face_area(cell_a, cell_b):
    # [G] Computes the area of the shared face between two adjacent 
    # axis-aligned volume cells. Assumes cells store min/max bounds.
    min_a, max_a = cell_a.bounds
    min_b, max_b = cell_b.bounds
    
    # Compute intersection extents
    inter_min = [max(min_a[i], min_b[i]) for i in range(3)]
    inter_max = [min(max_a[i], max_b[i]) for i in range(3)]
    
    # Face dimensions are the two largest intersection extents
    # [G] Guard against negative values from floating-point precision errors
    dims = sorted([max(0.0, inter_max[i] - inter_min[i]) for i in range(3)])
    return dims[1] * dims[2]
```

**Edge Cases and Pitfalls**
*   **Precision:** Face area calculations must be precise to avoid load imbalance. Degenerate faces (zero area) should be handled, though in regular grids this is rare [G].
*   **Boundary Conditions:** Edges on the domain boundary or cluster boundaries interact with the screen [S1, unofficial]. The FA metric inherently accounts for this interaction probability [S1, unofficial].

## Subtopics

### [Work Load Calculation and Assignment](23489-work-load-calculation-and-assignment.md)
This method calculates the rendering workload for spatial clusters in image-space parallel volume rendering to enable effective load balancing.

## Operating characteristics
*   **Strengths:** Produces spherical clusters that do not change rendering loads significantly at different visualizations [S1, unofficial]. Avoids huge variations in the number of cells per cluster, which occurs in CV and CA schemes [S1, unofficial].
*   **Limitations:** Relies on geometric face area, which may not directly correlate with computational cost if cell sizes vary significantly (though unit vertex weights assume uniform cell cost) [G].
*   **When to use:** When stable rendering performance across varying camera angles and visualizations is required, and when minimizing communication cost variance is prioritized over strict computational load balancing based on cell volume [S1, unofficial].

## Background
This weighting scheme originates from research on hypergraph-partitioning based remapping models for image-space parallel volume rendering [S1, unofficial]. It was selected in experimental studies (Chapter 7 of the source) to outperform other schemes like CV (Cell Volume) and CA (Cell Area) in terms of load stability and cluster shape [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
