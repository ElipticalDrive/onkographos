# Sequential Graph-cut Segmentation

Also called: Multi-material Graph-cut via Iterative Binary Segmentation

## Overview
Sequential Graph-cut Segmentation is a multi-material classification method that decomposes an $n$-material segmentation problem into $n-1$ binary Graph-cut iterations [S1]. It solves the NP-hardness of direct multi-way graph partitioning by classifying materials one by one, starting from the lowest CT value [S1]. This approach ensures that boundaries are consistent with isovalue thresholds and prevents the misclassification of lower-density materials at interfaces with higher-density materials [S1]. It builds on [Graph Construction for Multi-material Segmentation](8290-graph-construction-for-multi-material-segmentation.md) by defining the specific iterative strategy and terminal node assignments [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Volumetric data $V$ with CT values [S1].
*   $n$: Total number of materials to classify (including background) [S1].
*   $M$: An ordered set of all $n$ materials $\{0, 1, \dots, n-1\}$, sorted by increasing CT value, where $m_0 < m_1 < \dots < m_{n-1}$ [S1]. $m_0$ is the background CT value [S1].
*   $X$: The set of doubt voxels (unclassified voxels), initially containing voxels not classified by a preceding restricted region growing step [S1].

**Outputs:**
*   A classification map assigning each voxel in $X$ to one of the materials $m_1, \dots, m_{n-1}$ [S1].

### Data Structures
*   **Graph $G=(V_{graph}, E)$**:
    *   $V_{graph}$: Nodes representing the voxels of the target volumetric model [S1].
    *   $E$: Edges induced by voxel connectivity defined by a 6-, 18-, or 26-neighborhood system [S1].
    *   **Terminal Nodes**:
        *   $s$: Represents the current target material $m_i$ [S1].
        *   $t$: Represents the collection of all other unclassified materials $\bar{M}$ [S1].
    *   **Edge Weights**:
        *   $w_{cut}$: Weight for edges crossing the cut [S1].
        *   $w_{join}$: Weight for edges not crossing the cut [S1].
        *   $\tau = w_{cut} / w_{join}$: Cut-ratio parameter specifying the relative importance of cut vs. join weights [S1].

### Numbered Steps

1.  **Initialization**:
    *   Set $M = \{0, 1, \dots, n-1\}$ sorted by CT value [S1].
    *   Identify initial doubt voxels $X$ via a restricted region growing step [S1].
    *   Set $\bar{M} = \{1, 2, \dots, n-1\}$ [S1].

2.  **Iteration Loop**:
    While $\bar{M}$ is not empty:
    1.  **Select Material**: Choose the next material $m_i$ from $M$ starting with the lowest CT value (index $i=1$ first) [S1].
    2.  **Define Terminals**:
        *   Set source terminal $s$ to represent material $m_i$ [S1].
        *   Set sink terminal $t$ to represent $\bar{M}$ [S1].
    3.  **Construct Graph**:
        *   Create nodes for all voxels of the target volumetric model [S1].
        *   Add edges based on neighborhood connectivity (6, 18, or 26) [S1].
        *   Assign edge weights based on hard constraints (user-defined object/background) and soft constraints (boundary and region information) to satisfy prescribed conditions [S1].
    4.  **Minimize Energy**:
        *   Compute the minimum cut to minimize the energy function $E$ [S1]:
            $$ E = \sum_{p \in S, q \in T} w(p, q) = N_{cut} \cdot w_{cut} + N_{join} \cdot w_{join} $$
            where $S$ is the set of nodes connected to $s$, $T$ is the set of nodes connected to $t$, $N_{cut}$ is the number of edges between $S$ and $T$, and $N_{join}$ is the number of edges within $S$ or $T$ [S1].
        *   This is equivalent to minimizing:
            $$ E = w_{join} (\tau \cdot N_{cut} + N_{join}) $$
            where $\tau = w_{cut} / w_{join}$ [S1].
    5.  **Classify**:
        *   All doubt voxels in subgraph $S$ (connected to $s$) are classified as material $m_i$ [S1]. Let this set be $M_i$ [S1].
    6.  **Update**:
        *   Subtract classified voxels from the doubt set: $X \leftarrow X \setminus (S \cap X)$ [S1].
        *   Remove $m_i$ from the unclassified set: $\bar{M} \leftarrow \bar{M} \setminus \{m_i\}$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sequential_graph_cut_segmentation(volume, initial_doubt_voxels, materials, tau=0.5):
    """
    volume: 3D array of CT values
    initial_doubt_voxels: set of voxel indices to be classified
    materials: list of material IDs sorted by increasing CT value, 
               excluding background (index 0). 
    tau: cut-ratio parameter 0 < tau < 1 [S1]
    """
    doubt_voxels = set(initial_doubt_voxels)
    classification_map = {}
    unclassified_others = set(materials[1:])  # M_bar = {1, ..., n-1}
    
    for material_i in materials[1:]:
        # Construct graph on doubt voxels [S1]
        graph_nodes = list(doubt_voxels)
        graph_edges = []
        for p in doubt_voxels:
            for q in get_neighbors(p, volume.shape):
                if q in doubt_voxels and q > p:
                    # Weights derived from hard/soft constraints [S1]
                    w = compute_constraint_weight(p, q, volume)
                    graph_edges.append((p, q, w))
        
        # Assign terminal weights based on constraints [S1]
        source = 's'
        sink = 't'
        
        # Compute minimum cut to minimize E = w_join * (tau * N_cut + N_join) [S1]
        partition_S, partition_T = compute_min_cut(graph_nodes, graph_edges, source, sink, tau)
        
        # Classify voxels in S as material_i [S1]
        classified_voxels = partition_S
        for voxel in classified_voxels:
            classification_map[voxel] = material_i
            
        # Update doubt voxels: X <- X \ (S ∩ X) [S1]
        doubt_voxels = doubt_voxels - classified_voxels
        
        # Remove material_i from unclassified set: M <- M_bar [S1]
        unclassified_others.discard(material_i)
                
    return classification_map

def get_neighbors(voxel, shape):
    x, y, z = voxel
    neighbors = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                nx, ny, nz = x+dx, y+dy, z+dz
                if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]:
                    neighbors.append((nx, ny, nz))
    return neighbors

def compute_constraint_weight(p, q, volume):
    # Weights derived from hard/soft constraints (object/background, boundary, region) [S1]
    # Standard edge weight for join edges is proportional to CT difference [S1]
    return abs(volume[p] - volume[q])

def compute_min_cut(nodes, edges, source, sink, tau):
    # Standard max-flow min-cut algorithm (e.g., Edmonds-Karp) to minimize E [G]
    # Returns partition sets S (connected to source) and T (connected to sink)
    # Implementation follows standard graph theory [G]
    pass
```

### Parameters and Edge Cases
*   **Cut-ratio $\tau$**: The ratio $w_{cut}/w_{join}$ specifies the relative importance of cut vs. join weights. A reasonable cut requires $0 < \tau < 1$ [S1].
*   **Neighborhood**: 6-, 18-, or 26-neighborhood systems are used to define graph edges [S1].
*   **Ordering**: Materials must be processed in increasing order of CT value. Classifying lower CT materials first prevents misclassification at boundaries with higher CT materials (e.g., rubber before steel) [S1].
*   **Doubt Voxels**: A restricted region growing step is applied first to classify the majority of voxels, leaving only boundary voxels as doubt voxels [S1]. Applying Graph-cut to the full volume is computationally expensive and may produce boundaries with incorrect topology [S1].

## Subtopics

### Voxel Classification via Graph-cut
A global segmentation method used within the sequential process to classify remaining unclassified (doubt) voxels at boundaries [S1]. It minimizes a cost function over binary variables defined by the graph structure [S1]. The cost function is based on CT value similarity and incorporates hard constraints (user-defined object/background) and soft constraints (boundary and region information) [S1]. Graph nodes are voxels of the target model, and edges are induced by 6-, 18-, or 26-neighborhood connectivity [S1].

## Operating characteristics
*   **Complexity**: The method avoids the NP-hard problem of multi-way graph cutting by repeating binary Graph-cut $n-1$ times [S1]. Each iteration is a standard binary min-cut, which is polynomial in time complexity relative to the number of doubt voxels [S1].
*   **Performance**: Constructing and cutting a full graph for large volumetric models is resource-intensive [S1]. Using a restricted region growing step to pre-classify the majority of voxels significantly reduces the number of doubt voxels and thus the graph size [S1].
*   **Strengths**: Ensures boundaries are consistent with isovalue thresholds and correctly handles material ordering (low to high CT) to prevent misclassification at interfaces [S1].
*   **Limitations**: The resulting boundaries are a global minimum of the defined cost function and may not always match the real parts' topological characteristics [S1].
*   **When to use**: Multi-material CT segmentation where material density ordering is known and boundaries need to respect isovalue thresholds [S1].
*   **When not to use**: Avoid when strict topological accuracy is required, as the global minimum cut may not match the real parts' topology [S1].

## Background
A multi-material segmentation method using binary Graph-cut iterations [S1]. It addresses the limitations of direct Graph-cut application on large volumetric models, such as high computational cost and potential topological inaccuracies [S1]. The approach builds on foundational Graph-cut algorithms by Boykov and Funka-Lea [S1], Boykov and Jolly [S1], and Kolmogorov and Zabih [S1], adapting them for multi-material segmentation through iterative binary classification.

## Sources
[S1] Extraction of isosurfaces from multi-material CT volumetric data of mechanical parts, https://doi.org/10.1145/1364901.1364931, fetched 2026-11-01
