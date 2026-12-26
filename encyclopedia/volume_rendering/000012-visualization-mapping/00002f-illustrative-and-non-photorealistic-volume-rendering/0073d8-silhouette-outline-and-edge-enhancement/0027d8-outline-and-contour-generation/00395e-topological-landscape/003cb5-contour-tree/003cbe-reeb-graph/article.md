# Reeb Graph

Also called: Contour Graph, Contour Graph / Contour Tree / Hyper Reeb Graph, Hyper Reeb Graph, Topological Analysis via Contour Graphs

## Overview
The Reeb graph is a topological data structure that generalizes the contour tree to handle scalar fields defined on domains that are not simply connected (i.e., domains containing loops or lacking a boundary) [S1, unofficial]. It serves as a roadmap for volume exploration, allowing for automatic transfer function design or guided user interaction by identifying critical points where the topology of iso-contours changes [S2, unofficial][S3, book]. Unlike the [Contour Tree](9312-contour-tree.md), which assumes a simply connected domain, the Reeb graph explicitly accounts for the genus of the input domain [S1, unofficial].

## How it works
The Reeb graph is constructed by analyzing the topology of iso-level sets of a scalar function $f: M \to \mathbb{R}$ defined over a domain $M$ [G]. The domain $M$ must be represented as a simplicial mesh [S1, unofficial].

### Inputs and Outputs
*   **Input**: A scalar field $f$ defined on a simplicial mesh (typically a 2-skeleton for 3D volumes, or triangulation for $n$-dimensional data) [S1, unofficial].
*   **Output**: A graph where nodes represent critical points where topological changes occur, providing a roadmap for volume exploration [S2, unofficial][S3, book].

### Data Structures
The Reeb graph is a directed graph (or a graph with cycles if the domain has genus, though traversal is sorted by value) [G].
*   **Nodes**: Represent critical points (minima, maxima, saddles) and regular intervals between them. Each node is associated with a specific iso-value [G].
*   **Edges**: Connect nodes representing the merging, splitting, or creation/destruction of connected components and loops [G].

### Algorithm Steps
Reeb graph algorithms are generally categorized into two groups: sweep-based methods and split-and-compute methods [S1, unofficial].

1.  **Mesh Representation**: Represent the input volume as a simplicial mesh (e.g., a 2-skeleton for 3D data) [S1, unofficial].
2.  **Critical Point Identification**: Identify critical points where the topology of the iso-contours changes [S2, unofficial]. These include:
    *   Minima: Birth of a new component.
    *   Maxima: Death of a component.
    *   Saddles: Merges or splits of components, or creation/destruction of loops [S2, unofficial][S3, book].
3.  **Topological Sorting**: Sort the critical points by their scalar value (density) [S2, unofficial][S3, book].
4.  **Graph Construction**:
    *   *Sweep-based*: Maintain the level sets explicitly as the algorithm sweeps through the sorted critical points [S1, unofficial].
    *   *Split-and-compute*: Reduce the problem to a contour tree computation [S1, unofficial].
        *   *Loop-Surgery (Tierny et al.)*: Perform symbolic cuts during the merge tree step to break loops, compute the contour tree, and then stitch the cuts back together to restore the topological correctness of the Reeb graph [S1, unofficial].
        *   *Optimized Split-and-Compute (Doraiswamy and Natarajan)*: Use the join tree to identify potential loops. Segment the domain into multiple loop-free contour trees to enable parallel computation of different regions [S1, unofficial].
    *   *Streaming (Pascucci et al.)*: An online algorithm that updates the output continuously as data points are added [S1, unofficial].
    *   *Random Collapse (Harvey et al.)*: Randomly collapse triangles for arbitrary 2-skeletons to improve running time to $O(m \log m)$ [S1, unofficial].

### Formulas
Not given in the sources.

### Parameters
*   **Input Representation**: The method requires the input to be represented on a simplicial mesh [S1, unofficial].
*   **Dimension**: Applicable to models of any dimension, provided the simplicial mesh representation is available [S1, unofficial].

### Edge Cases and Pitfalls
*   **Genus Sensitivity**: The computation is sensitive to the topological genus of the input domain (e.g., sphere vs. torus) [S1, unofficial]. The number of loops in the data can extend algorithm complexity [S1, unofficial].
*   **Noise**: Noisy data can generate a large number of critical points [S2, unofficial][S3, book].
*   **Stability**: The output remains fixed provided the simplicial subdivision does not change [S1, unofficial]. Small variations in neighbor definitions may slightly alter critical vertex locations but typically do not change the overall graph structure [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_reeb_graph(mesh, scalar_field, method="split_and_compute"):
    """
    Compute the Reeb graph for a scalar field on a simplicial mesh.
    
    Args:
        mesh: Simplicial mesh (vertices, edges, triangles/tetrahedra).
        scalar_field: Scalar values at each vertex.
        method: Algorithm choice ('sweep', 'split_and_compute', 'streaming', 'random_collapse').
        
    Returns:
        reeb_graph: Graph structure representing the Reeb graph.
    """
    # Step 1: Represent input as a simplicial mesh (e.g., 2-skeleton for 3D) [S1, unofficial]
    
    # Step 2: Identify critical points (minima, maxima, saddles) where iso-contour topology changes [S2, unofficial]
    critical_points = []
    for vertex in mesh.vertices:
        neighbors = mesh.neighbors(vertex)
        current_val = scalar_field[vertex]
        if all(scalar_field[n] > current_val for n in neighbors):
            critical_points.append({'type': 'min', 'vertex': vertex, 'value': current_val})
        elif all(scalar_field[n] < current_val for n in neighbors):
            critical_points.append({'type': 'max', 'vertex': vertex, 'value': current_val})
        else:
            critical_points.append({'type': 'saddle', 'vertex': vertex, 'value': current_val})
            
    # Step 3: Sort critical points by scalar value (density) [S2, unofficial][S3, book]
    sorted_critical_points = sorted(critical_points, key=lambda cp: cp['value'])
    
    reeb_graph = {"nodes": [], "edges": []}
    
    if method == "sweep":
        # Step 4a: Sweep-based approach maintains level sets explicitly [S1, unofficial]
        level_sets = {} # Maps iso-values to connected components
        for cp in sorted_critical_points:
            # Update level sets based on critical point type (min/max/saddle)
            # Not given in sources.
            reeb_graph["nodes"].append(cp)
            # Connect components in level sets to form edges
            # Not given in sources.
            
    elif method == "split_and_compute":
        # Step 4b: Split-and-compute reduces problem to contour tree computation [S1, unofficial]
        # Check if mesh has non-trivial loops (genus > 0)
        # Not given in sources.
        has_loops = False 
        
        if has_loops:
            # Option A: Loop-surgery (Tierny et al.) performs symbolic cuts during merge tree step, then stitches them back [S1, unofficial]
            # Not given in sources.
            pass
            # Option B: Optimized split-and-compute (Doraiswamy and Natarajan) uses join tree to identify loops and segments domain for parallel computation [S1, unofficial]
            # Not given in sources.
            pass
        else:
            # No loops, equivalent to contour tree
            # Compute contour tree on domain
            # Not given in sources.
            reeb_graph = {"nodes": [], "edges": []}
            
    elif method == "streaming":
        # Step 4c: Streaming approach (Pascucci et al.) updates output continuously as data points are added [S1, unofficial]
        for vertex in mesh.vertices:
            # Incrementally update graph structure
            # Not given in sources.
            pass
            
    elif method == "random_collapse":
        # Step 4d: Randomly collapse triangles for arbitrary 2-skeletons to improve running time to O(m log m) [S1, unofficial]
        # Not given in sources.
        pass
        
    return reeb_graph
```

## Subtopics

### [Joint Contour Net](9316-joint-contour-net.md)
The Joint Contour Net (JCN) is a discrete graph-based representation of the Reeb space for multivariate scalar data, approximating the topology of $n$ variables defined over an $m$-dimensional domain. It solves the problem of visualizing and analyzing the topological relationships between multiple scalar fields by partitioning the domain into connected regions called joint contour slabs. Unlike the [Reeb Graph](9315-reeb-graph.md), which handles single-variable topology, the JCN extends this to multivariate inputs; it differs from the [Multi-Dimensional Reeb Graph](9382-multi-dimensional-reeb-graph.md) by using a quantization-based slab construction rather than critical node extraction.

### [Multi-Dimensional Reeb Graph](9382-multi-dimensional-reeb-graph.md)
The Multi-Dimensional Reeb Graph (MDRG) is a hierarchical structure that recursively stores the joint contours of multiple scalar functions to represent the topology of multivariate data. It solves the problem of capturing complex topological relationships in domains with multiple independent functions (e.g., pressure, temperature, wind speed) or temporal snapshots. It sets itself apart from the [Joint Contour Net](9316-joint-contour-net.md) by explicitly organizing the Reeb space into a tiered hierarchy of restricted Reeb graphs, serving as an intermediate structure for extracting the Jacobi structure and the Reeb skeleton.

### [Handle Size Measurement via Nonseparating Cuts](9825-handle-size-measurement-via-nonseparating-cuts.md)
This method measures the geometric size of topological handles in a scalar field by computing two specific nonseparating loops: the Reeb loop and the cross loop. It solves the problem of quantifying handle prominence to guide topology simplification, ensuring that geometric changes to the volume are minimized.

## Operating characteristics
*   **Time Complexity**:
    *   Streaming algorithm (Pascucci et al.): $O(n^2)$, where $n$ is the number of triangles [S1, unofficial]. This is optimal for 2D inputs but performs less favorably for higher-dimensional inputs [S1, unofficial].
    *   Harvey et al. method: $O(m \log m)$, where $m$ is the number of triangles, achieved by randomly collapsing triangles [S1, unofficial].
*   **Memory Complexity**:
    *   Sweep-based methods require maintaining level sets explicitly [S1, unofficial].
    *   Streaming methods limit peak memory usage by processing data incrementally [S1, unofficial].
*   **Strengths**:
    *   Handles non-simply connected domains (genus > 0) [S1, unofficial].
    *   Provides a roadmap for volume exploration and automatic transfer function design [S2, unofficial][S3, book].
    *   Applicable to any dimension given a simplicial mesh representation [S1, unofficial].
*   **Limitations**:
    *   Sensitive to the topological genus of the input domain [S1, unofficial].
    *   Noisy data can generate excessive critical points [S2, unofficial][S3, book].
    *   Higher-dimensional inputs suffer from increased complexity in sweep-based methods [S1, unofficial].
*   **When to use**: Use when the domain has non-trivial topology (loops) [S1, unofficial] or when a comprehensive topological roadmap is needed for exploration [S2, unofficial][S3, book].
*   **When not to use**: Use the [Contour Tree](9312-contour-tree.md) if the domain is simply connected, as it is computationally simpler [S1, unofficial]. Avoid if the data is extremely noisy and critical point filtering is not feasible [G].

## Background
The Reeb graph was first introduced for visualization purposes by Shinagawa and Kunii [S1, unofficial], who used it to represent objects obtained from computerized-tomography (CT) sources [S1, unofficial]. It is a generalization of the contour tree, which was originally developed for simply connected domains [S1, unofficial]. The sensitivity of Reeb graph computations to the topological genus of the input domain was first demonstrated by McLaughlin [S1, unofficial]. Subsequent work by Pascucci et al. introduced a streaming algorithm, while Tierny et al. addressed genus sensitivity via loop-surgery [S1, unofficial]. Doraiswamy and Natarajan later proposed optimized split-and-compute methods and parallel computation techniques [S1, unofficial]. The Reeb graph has been used to assist in the design of transfer functions in volume visualization by assigning opacity based on how many objects were obscured by nested surfaces and their proximity to the edge of a scalar field [S1, unofficial].

## Sources
[S1] Chapter Topological Visualisation Techniques for Volume Multifield Data, https://archive.org/details/oapen-20.500.12657-49310, fetched 2026-10-27 (unofficial)
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
