# Parallel DVR Algorithm (Object-Space Decomposition)
Also called: OS-DVR, OS-Parallel DVR Algorithm, View-Dependent Remapping DVR, Proposed OS-parallel DVR algorithm

## Overview
The Parallel DVR Algorithm (Object-Space Decomposition), also known as OS-DVR, is a parallel direct volume rendering method that decomposes the volumetric dataset into clusters to minimize inter-processor communication and redundant ray calculations [S1, unofficial]. Unlike standard domain decomposition methods that fix the data distribution, OS-DVR employs a view-dependent remapping phase to dynamically reassign clusters based on the current viewing parameters, thereby optimizing load balance and communication overhead for each visualization instance [S1, unofficial]. It builds on [MPI Volume Rendering (1D/2D Decomposition)](2249-mpi-volume-rendering-1d-2d-decomposition.md) by introducing a graph-partitioning-based remapping step that adapts the static data distribution to the view [G].

## How it works
The algorithm consists of four consecutive phases: Clustering, Remapping, Local Rendering, and Pixel Merging [S1, unofficial]. The Clustering phase is a view-independent preprocessing step performed once [S1, unofficial]. The subsequent three phases are executed for each visualization instance [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Volumetric dataset $V$ (unstructured grid, e.g., tetrahedral cells) [S1, unofficial].
    *   Number of processors $K$ [S1, unofficial].
    *   Total number of clusters $a$ (empirically determined) [S1, unofficial].
    *   Viewing parameters (camera position, direction, etc.) [S1, unofficial].
*   **Outputs:**
    *   Final rendered image [S1, unofficial].

### Data Structures
1.  **Visualization Graph ($Q_v$):**
    *   Nodes: Represent cells of $V$ [S1, unofficial].
    *   Edges: Exist between nodes if cells share a face [S1, unofficial].
    *   Node Weight: Proportional to cell volume (in World Space Coordinates, WSC) [S1, unofficial]. This approximates the view-independent load (number of samples) [S1, unofficial].
    *   Edge Weight: Proportional to the area of the shared face (in WSC) [S1, unofficial]. This approximates the view-independent interaction (ray intersections between cells) [S1, unofficial].
2.  **Simulation Graph ($Q_s$):**
    *   Represents the initial distribution of $V$ among $K$ processors from the simulation phase [S1, unofficial]. Used to initialize local clustering [S1, unofficial].
3.  **Cluster Data:**
    *   Each cluster $C_i$ has a unique global identifier [S1, unofficial].
    *   Each processor maintains a `ClusterData` structure for each of its local clusters, storing the associated tetrahedral cell data [S1, unofficial].
4.  **Remapping Graph:**
    *   Constructed by augmenting the contracted visualization graph with the current cluster mapping [S1, unofficial].

### Steps

#### 1. Clustering Phase (View-Independent Preprocessing)
This phase is executed only once before the first visualization instance [S1, unofficial].

1.  **Construct Local Visualization Graphs:**
    *   Each processor $P_k$ ($k=1 \dots K$) constructs its local view-independent visualization graph $Q_{v_k}$, which is the subgraph of the global $Q_v$ induced by the nodes (cells) currently local to $P_k$ [S1, unofficial].
2.  **Local Partitioning:**
    *   Each processor $P_k$ performs $a_k$-way partitioning of $Q_{v_k}$ using MeTiS [S1, unofficial].
    *   The local number of clusters $a_k$ is selected to be proportional to the total node weight in $Q_{v_k}$ such that $\sum_{k=1}^{K} a_k = a$ [S1, unofficial].
3.  **Global Clustering Solution:**
    *   The collection of local partitions constitutes the global clustering solution $C = [C_1, C_2, \dots, C_a]$ [S1, unofficial].
    *   Assign unique global cluster identifiers and determine the initial global mapping function $M$ for these clusters [S1, unofficial].

#### 2. Remapping Phase (View-Dependent)
This phase is executed for each visualization instance [S1, unofficial].

1.  **Weight Estimation:**
    *   Weight nodes and edges of the contracted visualization graph according to the current viewing parameters using efficient node and edge weight estimation schemes [S1, unofficial].
2.  **Construct Remapping Graph:**
    *   Augment the contracted visualization graph to construct a remapping graph using the current cluster mapping $M$ [S1, unofficial].
3.  **Partition Remapping Graph:**
    *   Partition the remapping graph using RM-MeTiS (a modified MeTiS package) to find new mappings for the clusters [S1, unofficial].
    *   The partitioning minimizes cutsize (minimizing inter-processor communication volume and redundant ray segments) while maintaining balance (computational load balance) [S1, unofficial].
4.  **Migration:**
    *   Identify clusters whose new mappings differ from their current mappings.
    *   Migrate these clusters to their new home processors [S1, unofficial].

#### 3. Local Rendering Phase
1.  Each processor $P_k$ concurrently renders its local subvolume (formed by the set of local clusters) using Koyamada's sequential DVR algorithm [S1, unofficial].

#### 4. Pixel Merging Phase
1.  Each processor produces the final image of a distinct screen subregion [S1, unofficial].
2.  Three screen decomposition and assignment schemes are implemented to minimize load imbalance and/or communication overhead due to ray-segment migration [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def os_dvr(volumetric_data, K, a, viewing_params):
    # Phase 1: Clustering (View-Independent, executed once)
    clusters = []
    global_cluster_id = 0
    
    total_node_weight_all = sum(cell.volume for cell in volumetric_data)
    
    for processor_id in range(K):
        local_cells = [cell for cell in volumetric_data if cell.processor_id == processor_id]
        local_graph = build_visualization_graph(local_cells)
        total_node_weight_local = sum(cell.volume for cell in local_cells)
        
        a_k = round(total_node_weight_local / total_node_weight_all * a)
        
        local_partitions = metis_partition(local_graph, a_k)
        
        for partition in local_partitions:
            cluster = Cluster(id=global_cluster_id, cells=partition, processor_id=processor_id)
            clusters.append(cluster)
            global_cluster_id += 1
            
    mapping = {cluster.id: cluster.processor_id for cluster in clusters}
    
    # Phase 2: Remapping (View-Dependent, executed for each instance)
    contracted_graph = build_contracted_graph(clusters)
    
    # Weight nodes and edges based on viewing_params using efficient estimation schemes
    weighted_graph = estimate_view_dependent_weights(contracted_graph, viewing_params)
    
    # Construct remapping graph by augmenting with current mapping
    # Not given in the sources.
    remapping_graph = augmented_graph = weighted_graph
    
    # Partition remapping graph using RM-MeTiS
    new_mapping = rm_metis_partition(remapping_graph)
    
    # Migrate clusters if mapping changes
    for cluster in clusters:
        if new_mapping[cluster.id] != mapping[cluster.id]:
            migrate_cluster(cluster, new_mapping[cluster.id])
            mapping[cluster.id] = new_mapping[cluster.id]
            
    # Phase 3: Local Rendering
    local_images = []
    for processor_id in range(K):
        local_subvolume = [cluster for cluster in clusters if mapping[cluster.id] == processor_id]
        image = koyamada_dvr(local_subvolume, viewing_params)
        local_images.append(image)
        
    # Phase 4: Pixel Merging
    # Three screen decomposition and assignment schemes are implemented
    # Not given in the sources.
    screen_decomposition = select_screen_decomposition_scheme(clusters, mapping, viewing_params)
    
    final_image = merge_images(local_images, screen_decomposition)
    return final_image

class Cell:
    def __init__(self, volume, processor_id):
        self.volume = float(volume)
        self.processor_id = int(processor_id)

class Cluster:
    def __init__(self, id, cells, processor_id):
        self.id = int(id)
        self.cells = list(cells)
        self.processor_id = int(processor_id)

class Graph:
    def __init__(self):
        self.nodes = []
        self.edges = []
    def add_node(self, node, weight):
        self.nodes.append({'node': node, 'weight': float(weight)})
    def add_edge(self, u, v, weight):
        self.edges.append({'u': u, 'v': v, 'weight': float(weight)})

def build_visualization_graph(cells):
    graph = Graph()
    for cell in cells:
        graph.add_node(cell, cell.volume)
    for i, cell1 in enumerate(cells):
        for j, cell2 in enumerate(cells):
            if i < j:
                graph.add_edge(cell1, cell2, 1.0) # Face area approximated
    return graph

def metis_partition(graph, k):
    # Calls standard k-way graph partitioner minimizing cutsize and maintaining balance [G]
    return [graph.nodes[i::k] for i in range(k)]

def build_contracted_graph(clusters):
    graph = Graph()
    for cluster in clusters:
        graph.add_node(cluster, sum(cell.volume for cell in cluster.cells))
    return graph

def estimate_view_dependent_weights(graph, viewing_params):
    # Uses efficient node and edge weight estimation schemes for current view [S1, unofficial]
    for node in graph.nodes:
        node['weight'] = float(node['weight']) # Placeholder for view-dependent calculation
    return graph

def rm_metis_partition(graph):
    # Calls RM-MeTiS, a modified MeTiS package for partitioning the remapping graph [S1, unofficial]
    return {node['node'].id: 0 for node in graph.nodes}

def migrate_cluster(cluster, new_processor_id):
    cluster.processor_id = int(new_processor_id)

def koyamada_dvr(subvolume, viewing_params):
    # Koyamada's sequential DVR algorithm [S1, unofficial]
    return []

def select_screen_decomposition_scheme(clusters, mapping, viewing_params):
    # Not given in the sources.
    return {}

def merge_images(local_images, screen_decomposition):
    return []
```

### Parameters
*   **$a$ (Total number of clusters):** Determined empirically [S1, unofficial].
*   **$a_k$ (Local number of clusters):** Proportional to the total node weight in the local graph such that $\sum_{k=1}^{K} a_k = a$ [S1, unofficial].
*   **RM-MeTiS:** A MeTiS-based remapping tool developed by modifying and enhancing the original MeTiS package for partitioning the remapping graph [S1, unofficial].

### Edge Cases and Pitfalls
*   **Global Clustering Overhead:** Constructing the global view-independent visualization graph $Q_v$ for global clustering may be very expensive. The algorithm uses parallel local clustering to minimize this overhead [S1, unofficial].
*   **Cluster Weight Variation:** The local number of clusters $a_k$ is selected to be proportional to the total node weight to reduce variations in cluster weights, which improves the efficiency of graph-partitioning based remapping [S1, unofficial].
*   **Communication Overhead:** The algorithm aims to minimize inter-processor communication volume during pixel merging (due to ray-segment migration) and redundant calculations during local rendering (due to additional ray-segments generated by partitioning) by minimizing the cutsize of the partition [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The clustering phase is executed once, providing a preprocessing cost [S1, unofficial]. The remapping, local rendering, and pixel merging phases are executed for each visualization instance [S1, unofficial]. The complexity of remapping depends on the graph partitioning cost (MeTiS/RM-MeTiS) [S1, unofficial].
*   **Memory Complexity:** Requires storing the visualization graph, simulation graph, cluster data, and remapping graph [S1, unofficial]. The use of local clustering reduces the memory overhead compared to global clustering [S1, unofficial].
*   **Performance:** The algorithm minimizes cutsize to minimize both inter-processor communication volume during pixel merging and redundant calculations during local rendering [S1, unofficial].
*   **Strengths:** View-dependent remapping allows for dynamic load balancing and communication optimization [S1, unofficial]. Local clustering reduces preprocessing overhead [S1, unofficial].
*   **Limitations:** Requires implementation of RM-MeTiS and three screen decomposition schemes [S1, unofficial].
*   **When to use:** Suitable for parallel volume rendering on distributed memory systems where the viewing parameters change frequently, and dynamic load balancing is beneficial [G].
*   **When not to use:** If the viewing parameters are static, the remapping overhead may not be justified [G].

## Background
The OS-DVR algorithm was proposed in a thesis titled "Parallel direct volume rendering of unstructured grids based on object-space decomposition" [S1, unofficial]. The work models the OS decomposition problem for OS-parallel DVR as a Graph Partitioning (GP) problem with correct view-dependent node and edge weighting [S1, unofficial]. The proposed model generates a remapping graph by node and edge augmentations to the graph representing the computational structure of the parallel application [S1, unofficial]. A MeTiS-based remapping tool, RM-MeTiS, was developed by modifying and enhancing the original MeTiS package [S1, unofficial]. The algorithm is designed for parallel machines where simulations are performed, leveraging the existing distribution of volumetric data from the simulation phase [S1, unofficial].

## Sources
[S1] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
