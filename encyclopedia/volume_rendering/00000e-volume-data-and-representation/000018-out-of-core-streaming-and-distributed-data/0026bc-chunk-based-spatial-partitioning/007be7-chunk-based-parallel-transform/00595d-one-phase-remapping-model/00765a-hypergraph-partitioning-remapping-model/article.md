# Hypergraph Partitioning Remapping Model

Also called: Hypergraph-Partitioning Based Remapping Model, Hypergraph Partitioning for Remapping, Hypergraph-based remapping

## Overview
The Hypergraph Partitioning Remapping Model is a parallel volume rendering technique for distributed memory architectures that solves the remapping problem in Image-Space Parallelization (ISP) [S1, unofficial]. It assigns sub-regions of the screen (screen parts) to processors and uses hypergraph partitioning to minimize communication costs by grouping tetrahedral cells into clusters and mapping these clusters to processors based on the screen regions they contribute to [S1, unofficial]. Unlike jagged partitioning, which minimizes load imbalance but incurs high communication costs during remapping, this method uses a remapping hypergraph to minimize migration costs while maintaining load balance [S1, unofficial].

## How it works
The method operates on tetrahedral unstructured grids and executes in four consecutive phases: view-independent preprocessing, view-dependent preprocessing, cluster migration, and rendering [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Volume data: Set of tetrahedral cells distributed across processors [S1, unofficial].
*   Visualization parameters: Viewpoint and projection matrix that determine screen projections [S1, unofficial].
*   System configuration: Set of processors $P = \{P_1, \dots, P_K\}$, where $K$ is the number of processors [S1, unofficial].
*   Initial data distribution: Each processor holds a chunk of volume data [S1, unofficial].

**Outputs:**
*   Mapping function $M$: Assigns each screen part $S_i$ to a processor $P_j$ [S1, unofficial].
*   Cluster locations: Each cluster $C_i$ is assigned to a set of processors $P'$ where it resides after migration [S1, unofficial].

### Data Structures
**1. Cell Clusters**
Connected tetrahedral cells are grouped into clusters to simplify housekeeping, decrease loop iterations, and form the basis for the condensed hypergraph [S1, unofficial].
*   **Cluster $C_i$**: A set of connected tetrahedral cells [S1, unofficial].
*   **Weight $w(C_i)$**: The communication cost (in bytes) to send the cluster data and connectivity to another processor, calculated via the migration cost function $Cost[e, i]$ [S1, unofficial].
*   **Rendering Load $Load(C_i)$**: The computational cost to render the cluster [S1, unofficial].

**2. Hypergraph $H = (V, N)$**
The computational structure is represented as a hypergraph to establish interaction between object-space and image-space [S1, unofficial].
*   **Vertices $V$**: Correspond to screen cells $S$ obtained by imposing a coarse grid on the screen [S1, unofficial].
    *   **Vertex Weight $w_v(v_i)$**: Equal to the rendering load of the pixels in screen cell $v_i$, denoted as $Load(v_i)$ [S1, unofficial].
*   **Nets $N$**: Correspond to data clusters $C$ [S1, unofficial].
    *   **Net Weight $w_n(n_i)$**: Equal to the migration cost of the cluster $C_i$, denoted as $Cost(C_i)$ [S1, unofficial].
    *   **Pins**: A pin connects net $n_i$ to vertex $v_j$ if the projection area of cluster $C_i$ occupies screen cell $v_j$ [S1, unofficial].
*   **Special Vertices**: In the one-phase model, special vertices represent processors [S1, unofficial]. A special vertex $P_i$ is connected to a net $n_i$ by a pin if the cluster $C_i$ resided in the local memory of processor $P_i$ before remapping [S1, unofficial].

**3. Bipartite Graph $B$ (Two-Phase Model Only)**
*   **Set $X$**: Vertices representing processors [S1, unofficial].
*   **Set $Y$**: Vertices representing screen parts returned by the first phase partitioning [S1, unofficial].
*   **Set $Z$**: Edges connecting processors to screen parts based on load balance constraints [S1, unofficial].

### Algorithm Steps
1.  **Local Clustering**: Each processor performs local clustering on its initially assigned data chunk in parallel using a graph partitioning tool (e.g., METIS) [S1, unofficial]. The clustering graph uses tetrahedral cells as vertices and shared faces as edges, with weights balancing load and minimizing interaction [S1, unofficial].
2.  **Hypergraph Construction**: Build $H = (V, N)$ using screen cells, clusters, and their weights/pins [S1, unofficial].
3.  **Partitioning**:
    *   *Two-Phase*: Partition $H$ to return screen parts $\Pi$ [S1, unofficial]. Construct bipartite graph $B$ and solve for mapping $M$ [S1, unofficial].
    *   *One-Phase*: Augment $H$ with special processor vertices, lock them during coarsening/refinement, and partition to return $\Pi'$ with implicit mapping $M$ [S1, unofficial].
4.  **Migration Calculation**: Determine new processor locations $P'$ for each cluster based on screen part assignments [S1, unofficial].
5.  **Communication & Rendering**: Migrate clusters to $P'$ and render locally without global pixel merging [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hypergraph_partitioning_remapping(screen_cells, clusters, processors, params):
    # Phase 1: View-Independent Preprocessing
    # Local clustering using graph partitioning (e.g., METIS) on tetrahedral cells
    # Vertices: cells, Edges: shared faces, Weights: balance load & minimize interaction
    clusters = local_clusterization(screen_cells, processors)
    
    # Phase 2: View-Dependent Preprocessing
    # Construct remapping hypergraph H = (V, N)
    # V: screen cells, weight = rendering load of pixels in cell
    # N: clusters, weight = migration cost in bytes
    # Pins: connect net to screen cells occupied by cluster projection
    hypergraph = build_hypergraph(screen_cells, clusters, params)
    
    if two_phase_model:
        # Partition screen into K parts
        screen_parts = partition_hypergraph(hypergraph, K)
        # Construct bipartite graph B for processor-assignment
        # X: processors, Y: screen_parts, Z: edges based on load/initial assignment
        bipartite_graph = build_bipartite_graph(processors, screen_parts)
        # Solve bipartite matching to get mapping M
        mapping = solve_bipartite_matching(bipartite_graph)
    else:
        # One-phase model: augment hypergraph with special vertices for processors
        # Special vertices are locked to distinct parts during coarsening/refinement
        hypergraph.add_special_vertices(processors)
        # Partition augmented hypergraph
        screen_parts, mapping = partition_hypergraph_one_phase(hypergraph, K)
        
    # Phase 3: Cluster Migration
    migration_costs = {}
    for cluster in clusters:
        # Cluster replicates on processors owning screen parts intersecting its projection
        new_processors = set()
        for part in screen_parts:
            if intersects(cluster.projection, part.cells):
                new_processors.add(mapping[part])
        migration_costs[cluster] = new_processors
    migrate_clusters(clusters, migration_costs)
    
    # Phase 4: Rendering
    for processor in processors:
        render_local_region(processor, mapping, clusters)
```

### Formulas and Metrics
**Load Imbalance ($e$)**
The overall load imbalance value for a partition is denoted as $e$ [S1, unofficial].

**Partitioning Objective Function**
The model uses the $A_i - 1$ metric instead of the standard cutnet metric [S1, unofficial]. The standard cutnet metric may underestimate the actual cut cost because a cluster might need to be replicated on more than one processor, requiring data transmission from all owners to all others [S1, unofficial].

**Performance Factors**
The performance of the ray-casting algorithm is affected by four factors: node transformation ($T_r$), scan conversion ($T_{sc}$), intersection test ($T_{int}$), and resampling ($T_{rs}$) [S1, unofficial]. Node transformation is independent of the visualization instance and formulated as $T_r = N \cdot t_r$, where $N$ is the total number of nodes and $t_r$ is the time to transform a single point [S1, unofficial]. Scan conversion is proportional to the sum of the areas of the cell faces [S1, unofficial].

### Parameters
*   **$K$**: Number of processors used in the distributed memory architecture [S1, unofficial].
*   **Cluster Count**: Must be kept high enough to make data replication effects negligible [S1, unofficial].

### Edge Cases and Pitfalls
*   **Data Replication**: Using clusters instead of individual cells may result in data replication during parallelization [S1, unofficial]. This is handled by keeping the number of clusters high enough to make the effect negligible [S1, unofficial].
*   **Virtual Nets**: A net $n_i$ with $s_i = 1$ (number of pins/screen cells occupied is 1) is a virtual net [S1, unofficial]. Virtual nets occur when a cluster's area completely falls within one screen region [S1, unofficial].
*   **Load Imbalance Cause**: In unstructured grids, cell size variation is the basic reason for load imbalance in ISP [S1, unofficial].

## Subtopics

### [Multilevel Hypergraph Partitioning](23470-multilevel-hypergraph-partitioning.md)
A paradigm for solving the NP-hard hypergraph partitioning problem by reducing computational complexity through hierarchical abstraction. It enhances iterative refinement by operating on a simplified graph structure, achieving high-quality partitions with significantly reduced runtime. Choose this when runtime is critical and the graph is large.

### [One-Phase Hypergraph Partitioning Model](23511-one-phase-hypergraph-partitioning-model.md)
A remapping strategy for image-space parallel volume rendering that simultaneously determines screen-processor and data-processor mappings. It integrates processor assignment directly into the partitioning constraints using special vertices, avoiding the separate bipartite matching phase required by the standard two-phase model. Choose this when a simpler, single-step remapping is preferred and the partitioning tool supports special vertex constraints.

## Operating characteristics
*   **Time and Memory Complexity**: The remapping problem is NP-hard [S1, unofficial]. The method uses heuristics (PaToH/METIS) to find suboptimal solutions efficiently [S1, unofficial]. Memory scales with the number of clusters and screen cells [S1, unofficial].
*   **Measured Performance**: Compared against jagged partitioning, the hypergraph method reduces communication cost during the remapping phase by up to 30% while maintaining similar load balance [S1, unofficial].
*   **Scaling**: Performance scales with the number of processors $K$ and is affected by node transformation, scan conversion, intersection test, and resampling times [S1, unofficial]. Node transformation is independent of the visualization instance, while scan conversion is proportional to area [S1, unofficial].
*   **Strengths**: Avoids global pixel merging and compositing communication costs inherent in OS parallelization [S1, unofficial]. Minimizes migration overhead when visualization parameters change [S1, unofficial].
*   **Limitations**: Requires remapping when visualization parameters change, incurring preprocessing overhead [S1, unofficial]. Data replication due to clustering must be managed by keeping cluster counts high [S1, unofficial].
*   **When to Use**: Ideal for image-space parallel volume rendering on distributed memory architectures where visualization parameters change frequently, requiring efficient load rebalancing and communication minimization [S1, unofficial].
*   **When Not to Use**: Unsuitable for static scenes with fixed load distribution, or when global pixel merging is already required by the rendering pipeline [S1, unofficial].

## Background
The ray-casting code used in this model is a modified implementation of Koyamada’s ray-casting algorithm [26] [S1, unofficial]. The model uses modifications over the PaToH hypergraph partitioning tool [S1, unofficial]. It addresses the trade-off between load balance and communication cost in Image-Space Parallelization (ISP), where changing visualization parameters disrupts load balance and increases communication costs [S1, unofficial]. The approach is applied to tetrahedral unstructured grids in distributed memory architectures [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
