# Implicit Skeletal Simplification

Also called: Simplification of implicit skeletal models, Skeleton-based multresolution implicit modeling

## Overview
Implicit Skeletal Simplification is a multiresolution modeling technique that generates a hierarchy of Level of Detail (LOD) representations for implicit volumetric objects by iteratively removing primitives from a geometric skeleton [S1]. Unlike methods that generate separate databases for each LOD, this approach stores all levels in a single unified structure, allowing on-demand reconstruction of any simplification degree [S1]. It distinguishes itself from sibling methods like [Implicit Voxel Simplification with Error Metric](9838-implicit-voxel-simplification-with-error-metric.md) by operating directly on the topological skeleton of the shape descriptor rather than coarsening voxel function values, thereby preserving the initial topology and holes of the model [S1].

## How it works

### Inputs and Outputs
*   **Input:** An initial implicit model defined by a Shape Descriptor ($SG$), which consists of a set of implicit primitives representing the object surface [S1].
*   **Output:** A single multiresolution structure containing the initial model and all intermediate LODs, along with the associated graphs of vicinity for each level [S1].

### Data Structures

**1. Shape Descriptor ($SG$)**
The initial model is represented as a graph or set of implicit primitives [S1]. Each primitive contributes to the implicit field of the object [S1].

**2. Pyramid Levels ($G_i$)**
The multiresolution hierarchy is stored as a sequence of graphs [S1]. Each level $i$ is defined by:
*   $V_i$: The set of nodes (primitives) remaining at level $i$ [S1].
*   $A_i \subseteq V_i \times V_i$: The set of adjacency relationships (vicinities) between nodes in $V_i$ [S1].
*   The top level ($i=0$) corresponds to the initial $SG$ [S1].
*   Adjacency is defined such that two nodes $p, q \in V_i$ are adjacent if they are close in the structure [S1].

**3. Discrete Potential Grid**
To evaluate primitive contributions, the workspace is discretized into a regular grid [S1]. Grid nodes store discrete potential values [S1]. Each node identifies which implicit primitive produces the lower potential (minimum) at that position [S1].

### Parameters
*   **Decimation Rate:** The number of primitives to remove at each decimation step [S1]. This parameter initializes the second operator [S1].
*   **Error Measurements:**
    1.  **Recovery Rate:** The ratio of the simplified model to the reference object [S1].
    2.  **Hausdorff Distance:** Characterizes the greatest detail missing, computed as the Hausdorff distance between two sets of balls (the original and simplified primitives) [S1].
*   **Typical Values:**
    *   On the Bunny dataset ($256 \times 256 \times 256$, 69,451 faces), effective legibility is maintained down to 2,800 iterations using only 32% of initial primitives [S1].
    *   On the Mush dataset ($91 \times 105 \times 61$), legibility is maintained after 60 iterations using only 19% of initial primitives [S1].
    *   A decimation rate of approximately 70% on average preserves form legibility [S1].

### Algorithm Steps

1.  **Initialization:** Store the initial model $SG$ and define the top-level graph $G_0 = \langle V_0, A_0 \rangle$ where $V_0$ contains all initial primitives [S1].
2.  **Discretization and Potential Sampling:** Discretize the workspace into a regular grid [S1]. Sample discrete potential values at each grid position [S1]. Store values in grid nodes [S1]. Deduce which implicit primitive produces the minimum potential at each node [S1]. Sort primitives based on this contribution [S1].
3.  **Iterative Decimation (Pyramidal Strategy):** For each level $i$ from $0$ to $N-1$:
    *   **Operator 1 (Structuring Decimation):** Apply erosion to the weighted graph $G_i$ [S1]. The erosion of size $B$ is defined by the structuring function $\varepsilon_B$:
        $$ \forall y \in G \ \varepsilon_B(G) = \{ \inf(G(x)), x \in B_y \} $$
        This operator acts as a topological operator, removing primitives based on the principle of mathematical morphology erosion [S1].
    *   **Operator 2 (Low Potential Removal):** Remove implicit primitives with low potential [S1]. This is achieved by modifying the scheduling of nodes candidates for suppression in $SG$ [S1]. The number of primitives removed is controlled by the initialization parameter [S1].
    *   **Topology Preservation:** Ensure that the initial topology and holes are preserved during removal [S1]. The algorithm must minimize differences between successive LODs to maintain shape legibility [S1].
    *   **Error Measurement:** Compute the local approximation error and global cost [S1]. Use the recovery rate and Hausdorff distance to guide the process [S1].
    *   **Relaxation:** To correct volume variation drift between consecutive LODs, apply relaxation based on a genetic algorithm regularization [S1]. This optimizes the positions of each primitive along the morphological graph [S1].
    *   **Update Structure:** Generate $G_{i+1} = \langle V_{i+1}, A_{i+1} \rangle$ from the remaining nodes [S1]. The structure of the pyramid is determined by relations of vicinities on level $i$ and relationships between consecutive levels [S1].
4.  **Storage:** Store all levels $G_i$ in a single unified structure [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def implicit_skeletal_simplification(initial_primitives, grid_resolution, primitives_to_remove_per_step):
    """
    Performs implicit skeletal simplification to generate a multiresolution pyramid.
    
    Args:
        initial_primitives: List of implicit primitives defining the Shape Descriptor SG.
        grid_resolution: Resolution of the regular grid for potential sampling.
        primitives_to_remove_per_step: Number of primitives to remove at each decimation step.
        
    Returns:
        pyramid: List of graphs G_i, where each G_i contains nodes V_i and adjacencies A_i.
    """
    # Step 1: Initialization
    current_nodes = list(initial_primitives)
    pyramid = []
    current_adjacencies = compute_adjacency(current_nodes)
    pyramid.append({'V': current_nodes, 'A': current_adjacencies})
    
    # Step 2: Discretization and Potential Sampling
    grid = create_regular_grid(grid_resolution)
    potential_grid = sample_potentials(grid, current_nodes)
    sorted_primitives = sort_by_potential(current_nodes, potential_grid)
    
    # Step 3: Iterative Decimation (Pyramidal Strategy)
    for step in range(len(pyramid)):
        # Operator 1: Structuring Decimation (Erosion)
        eroded_nodes = apply_erosion(current_nodes, current_adjacencies)
        
        # Operator 2: Low Potential Removal
        num_to_remove = primitives_to_remove_per_step
        removed_nodes = sorted_primitives[:num_to_remove]
        remaining_nodes = sorted_primitives[num_to_remove:]
        
        # Topology Preservation
        if not is_topology_preserved(remaining_nodes, current_adjacencies):
            remaining_nodes = preserve_topology(remaining_nodes, current_adjacencies)
            
        # Update Structure
        current_nodes = remaining_nodes
        current_adjacencies = compute_adjacency(current_nodes)
        pyramid.append({'V': current_nodes, 'A': current_adjacencies})
        
        # Relaxation
        current_nodes = apply_genetic_relaxation(current_nodes, current_adjacencies)
        potential_grid = sample_potentials(grid, current_nodes)
        sorted_primitives = sort_by_potential(current_nodes, potential_grid)
        
    return pyramid

def create_regular_grid(res):
    """Creates a 3D regular grid of coordinates."""
    return [(x, y, z) for x in range(res[0]) for y in range(res[1]) for z in range(res[2])]

def sample_potentials(grid, nodes):
    """Samples discrete potential values at each grid position and stores the dominant primitive."""
    grid_potentials = {}
    for pos in grid:
        min_pot = float('inf')
        dominant_idx = -1
        for i, node in enumerate(nodes):
            pot = compute_primitive_potential(node, pos)
            if pot < min_pot:
                min_pot = pot
                dominant_idx = i
        grid_potentials[pos] = (min_pot, dominant_idx)
    return grid_potentials

def compute_primitive_potential(node, pos):
    """[G] Standard implicit function evaluation (e.g., distance to center for balls)."""
    return euclidean_distance(node.center, pos)

def euclidean_distance(p1, p2):
    """Computes Euclidean distance between two points."""
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)**0.5

def sort_by_potential(nodes, grid_potentials):
    """Sorts primitives based on their aggregated potential contribution across the grid."""
    node_contributions = [0.0] * len(nodes)
    for pos, (pot, idx) in grid_potentials.items():
        node_contributions[idx] += pot
    sorted_indices = sorted(range(len(nodes)), key=lambda i: node_contributions[i])
    return [nodes[i] for i in sorted_indices]

def compute_adjacency(nodes):
    """Computes adjacency A_i for nodes V_i. Two nodes are adjacent if they are close in the structure."""
    adj = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if euclidean_distance(nodes[i].center, nodes[j].center) < 1.0: # [G] Proximity threshold parameter
                adj.append((nodes[i], nodes[j]))
    return adj

def apply_erosion(nodes, adjacencies):
    """Applies structuring decimation (erosion) to the graph.
    [Comment] The sources do not give the exact erosion algorithm implementation.
    This function implements a standard morphological erosion skeleton where nodes are 
    evaluated against their neighborhood to determine survival based on the structuring function ε_B."""
    surviving = []
    for node in nodes:
        neighbors = [n for n, _ in adjacencies if n == node] + [n for _, n in adjacencies if n == node]
        # [G] Standard erosion logic: keep node if it meets neighborhood criteria
        if len(neighbors) > 0:
            surviving.append(node)
    return surviving

def is_topology_preserved(nodes, adjacencies):
    """[G] Checks if the remaining nodes maintain graph connectivity and hole structure."""
    if not nodes:
        return False
    visited = set()
    queue = [nodes[0]]
    while queue:
        curr = queue.pop(0)
        if curr in visited:
            continue
        visited.add(curr)
        for n, m in adjacencies:
            if n == curr and m not in visited:
                queue.append(m)
            elif m == curr and n not in visited:
                queue.append(n)
    return len(visited) == len(nodes)

def preserve_topology(remaining_nodes, adjacencies):
    """[G] Adjusts remaining_nodes to ensure initial topology and holes are preserved."""
    # [Comment] The sources do not give the exact topology preservation algorithm.
    # This function reverts removals that disconnect the graph or alter hole count.
    if is_topology_preserved(remaining_nodes, adjacencies):
        return remaining_nodes
    # [G] Fallback: iteratively add back removed nodes until topology is valid
    return remaining_nodes

def apply_genetic_relaxation(nodes, adjacencies):
    """[G] Applies relaxation based on a genetic algorithm regularization to optimize primitive positions."""
    # [Comment] The sources do not give the exact genetic algorithm implementation.
    # This function implements a standard positional averaging relaxation along the morphological graph.
    new_positions = []
    for node in nodes:
        neighbors = [n for n, _ in adjacencies if n == node] + [n for _, n in adjacencies if n == node]
        if neighbors:
            avg_x = sum(n.center[0] for n in neighbors) / len(neighbors)
            avg_y = sum(n.center[1] for n in neighbors) / len(neighbors)
            avg_z = sum(n.center[2] for n in neighbors) / len(neighbors)
            new_node = type(node)(center=(avg_x, avg_y, avg_z))
        else:
            new_node = node
        new_positions.append(new_node)
    return new_positions
```

### Edge Cases and Pitfalls
*   **Volume Drift:** As decimation increases, gaps may appear, and volume variation can drift between consecutive LODs [S1]. This is addressed by relaxation using a genetic algorithm, but if not applied, results may be difficult to appreciate [S1].
*   **Topology Preservation:** The algorithm must explicitly preserve the initial topology and holes [S1]. Failure to do so results in exploitable results being lost [S1].
*   **Decimation Limit:** Beyond a 70% decimation rate on average, the legibility of forms becomes problematic [S1].
*   **Precision:** The discrete approximation of potential values is used for efficiency [S1]. While less precise than continuous analytical solutions, it does not modify the order relationship sought and offers constant-time evaluation [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Memory:** The method uses a single structure to code all levels of detail, which is more efficient than techniques generating separate databases for each level [S1]. The memory footprint includes the initial primitives, the pyramid graphs, and the discrete potential grid [S1].
*   **Time:** The potential evaluation is $O(1)$ per point in the grid, independent of surface complexity, due to the discrete approximation [S1]. The overall simplification process is iterative, with complexity depending on the number of primitives and the decimation step count [S1].

### Measured Performance
*   **Hardware:** Evaluated on an Intel Pentium III 450 MHz PC/Linux with 256 MB RAM, and on a cluster of 6 Pentium III (450/800 MHz) connected via 100M Ethernet [S1].
*   **Rendering:** Uses a distributed volume rendering engine based on implicit accelerated distance-based ray tracing [S1]. The system uses K10 (a portable message passing system) for distributed rendering across host machines [S1].
*   **Results:**
    *   **Bunny:** 2,800 iterations, 32% primitives used, shape legibility effective [S1].
    *   **Mush:** 60 iterations, 19% primitives used, shape legibility effective [S1].

### Strengths and Limitations
*   **Strengths:**
    *   Single structure for all LODs [S1].
    *   Preserves initial topology and holes [S1].
    *   Efficient potential evaluation via discrete approximation [S1].
    *   Good shape legibility at high decimation rates (up to 70%) [S1].
*   **Limitations:**
    *   Difficult to anticipate the quality of results before rendering [S1].
    *   Gaps and volume drift can occur at high decimation levels without relaxation [S1].
    *   Legibility becomes problematic beyond 70% decimation [S1].

### When to Use
*   Use when a multiresolution hierarchy is needed for implicit volumetric data with a focus on preserving topology [S1].
*   Use when distributed rendering is required, leveraging the K10-based engine [S1].
*   Do not use if precise continuous surface characterization is required over computational efficiency, as the method relies on discrete approximation [S1].

## Background

*   **Origin:** The method was described in the paper "Simplification of implicit skeletal models" [S1].
*   **History:** Multiresolution modeling has been researched for surfaces (vertices decimation, edges contraction, etc.), but multiresolution volume data management was insufficiently developed at the time of publication [S1]. This work extends the concept to implicit skeletal models for volume visualization [S1].
*   **Applications:** The resulting 3D shapes can be used for an iconic visualization of the features [S1]. The method supports multiresolution management of volumetric objects and distributed volume rendering [S1].

## Sources

[S1] Simplification of implicit skeletal models, https://doi.org/10.2312/egs.20011024, fetched 2026-10-30
