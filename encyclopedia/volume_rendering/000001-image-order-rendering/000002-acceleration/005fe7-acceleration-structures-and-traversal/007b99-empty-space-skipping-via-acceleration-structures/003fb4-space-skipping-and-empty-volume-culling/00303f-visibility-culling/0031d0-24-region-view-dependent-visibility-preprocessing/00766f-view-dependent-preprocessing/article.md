# View-Dependent Preprocessing

Also called: Adaptive Rendering Preprocessing, Hypergraph-based Preprocessing, Screen Cell Partitioning

## Overview
View-Dependent Preprocessing is a parallel volume rendering phase repeated for every visualization instance to calculate workload, create local and global hypergraphs, and partition them [S1, unofficial]. It prepares data for rendering by quantizing precision, computing gradients, and selecting octree levels [S2]. It is distinguished from its sibling [24-Region View-Dependent Visibility Preprocessing](6608-24-region-view-dependent-visibility-preprocessing.md) by its explicit use of hypergraph partitioning tools (PaToIl) and a screen-cell grid imposition for load balancing, whereas the sibling focuses on directional decomposition for voxel extraction [G].

## How it works
The method operates in a distributed memory environment where multiple processors contribute to the final image [S1, unofficial][S2]. It consists of data preparation and parallel workload mapping phases [S1, unofficial][S2].

### Inputs and Outputs
*   **Inputs**: Volume data, image resolution, data resolution, a user-specified limit for projection density, the total screen cell count $C$, and the number of processors [S1, unofficial][S2].
*   **Outputs**: A mapping of volume clusters to rendering processors, preprocessed data blocks (quantized and gradient-enhanced), and the final rendered image after compositing [S1, unofficial][S2].

### Data Structures
1.  **Screen Grid**: A $g \times g$ grid imposed on the screen, where $g$ is the granularity [S1, unofficial]. Each cell represents a region with associated rendering load [S1, unofficial].
2.  **Local Hypergraph**: An intermediate data structure constructed by each processor [S1, unofficial]. It records intersections between the processor's local volume clusters and the screen cells [S1, unofficial]. Vertices represent clusters and screen cells; hyperedges represent the connectivity (intersection) between them [S1, unofficial].
3.  **Global Hypergraph**: The union of all local hypergraphs, constructed via an all-to-all communication step [S1, unofficial]. It includes special processor vertices for the remapping model [S1, unofficial].
4.  **Remapping Model**: Either a two-phase model requiring bipartitioning code or a one-phase model that calculates mappings directly from special vertex locations [S1, unofficial].

### Steps
1.  **Data Preparation (Per Input Processor)**: Input processors prepare data for rendering [S2]. This includes quantization (32-bit to 8-bit), central differencing for gradient vectors (lighting), and one-side differencing for temporal domain enhancement (optional) [S2]. Each rendering processor selects the appropriate octree level based on image resolution, data resolution, and a user-specified limit on elements projected per pixel [S2].
2.  **Workload Calculation and Grid Imposition**: Calculate the projection area $A$ of the volume on the screen [S1, unofficial]. Determine the total number of screen cells $C$ (typically 400–500) [S1, unofficial]. Calculate the grid granularity $g$ using the empirical formula and impose a $g \times g$ grid on the screen [S1, unofficial].
3.  **Local Hypergraph Creation**: Each processor constructs a local hypergraph by recording intersections between its local volume clusters and the screen cells [S1, unofficial]. Data structures track connectivity between clusters and screen cells [S1, unofficial].
4.  **Global Hypergraph Creation**: Perform an all-to-all process operation where each processor sends its local hypergraph to all other processors [S1, unofficial]. Construct the global hypergraph from the received data [S1, unofficial]. Discard screen cells with no rendering load [S1, unofficial]. Add special processor vertices necessary for the one-phase remapping model [S1, unofficial].
5.  **Hypergraph Partitioning**: Each processor executes the PaToIl hypergraph partitioning tool sequentially on the global hypergraph [S1, unofficial]. In the two-phase model, the resulting partition is input to graph bipartitioning code to calculate cluster-processor mappings [S1, unofficial]. In the one-phase model, the mapping is calculated directly by checking the special vertex locations in the partition [S1, unofficial]. Apply a limit on the number of clusters a processor can hold during mapping [S1, unofficial].
6.  **Cluster Migration**: Clusters mapped to a different processor than their current location are sent to their assigned processors via all-to-all communication [S1, unofficial].

### Formula
The grid granularity $g$ (pixels per screen cell side) is calculated as:
$$ g = \sqrt{ \frac{ -2 + \sqrt{ (C - 1) A - 2C\sqrt{A} + 2C } }{ A } } $$
where $A$ is the projection area of the volume on the screen and $C$ is the total number of screen cells [S1, unofficial].

### Parameters and Edge Cases
*   **Grid Granularity ($g$)**: Calculated dynamically. The formula requires $A > 0$ to avoid division by zero or invalid square roots [G].
*   **Screen Cell Count ($C$)**: Empirically determined to be between 400 and 500 [S1, unofficial].
*   **Quantization**: 32-bit to 8-bit conversion [S2].
*   **Octree Level**: Determined by image resolution, data resolution, and user limit [S2].
*   **Remapping Model**: Two-phase (requires bipartitioning code) or one-phase (direct mapping from special vertices) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def quantize_32_to_8(data):
    """Converts 32-bit float data to 8-bit integer precision [S2]."""
    if not data:
        return []
    min_val = min(data)
    max_val = max(data)
    if max_val == min_val:
        return [0] * len(data)
    return [int((v - min_val) / (max_val - min_val) * 255) for v in data]

def central_differencing(data):
    """Derives gradient vectors for lighting using central differences [S2]."""
    grad = [0.0] * len(data)
    for i in range(1, len(data) - 1):
        grad[i] = (data[i+1] - data[i-1]) / 2.0
    return grad

def one_side_differencing(data):
    """Derives rates of change for temporal domain enhancement [S2]."""
    rates = [0.0] * len(data)
    for i in range(len(data) - 1):
        rates[i] = data[i+1] - data[i]
    return rates

def select_octree_level(image_res, data_res, user_limit):
    """Selects octree level based on image resolution, data resolution, and projection density limit [S2]."""
    # Exact formula not given in sources [G]
    return max(1, min(data_res, int(math.sqrt(user_limit * image_res[0] * image_res[1]))))

def calculate_projection_area(camera_params, volume_bounds):
    """Computes projection area A of the volume on the screen [G]."""
    # Projection area calculation not specified in sources [G]
    # Standard fallback: axis-aligned bounding box projected to unit screen
    width = volume_bounds[2] - volume_bounds[0]
    height = volume_bounds[5] - volume_bounds[3]
    return width * height

def calculate_grid_granularity(A, C):
    """Calculates grid granularity g using the empirical formula [S1, unofficial]."""
    if A <= 0:
        return 1.0
    inner = (C - 1) * A - 2 * C * math.sqrt(A) + 2 * C
    return math.sqrt((-2 + math.sqrt(inner)) / A)

def create_screen_grid(g):
    """Imposes a g x g grid on the screen [S1, unofficial]."""
    return [(r, c) for r in range(int(g)) for c in range(int(g))]

def create_local_hypergraph(local_clusters, screen_cells):
    """Constructs local hypergraph recording intersections between clusters and cells [S1, unofficial]."""
    edges = []
    for c in local_clusters:
        for cell in screen_cells:
            # Intersection logic depends on spatial data structure [G]
            edges.append((c, cell))
    return {"clusters": local_clusters, "cells": screen_cells, "edges": edges}

def all_to_all_exchange(local_hypergraph, num_processors):
    """Simulates all-to-all process operation for global hypergraph creation [S1, unofficial]."""
    return [local_hypergraph] * num_processors

def merge_hypergraphs(hypergraphs):
    """Merges local hypergraphs into a global structure [S1, unofficial]."""
    merged = {"clusters": [], "cells": [], "edges": [], "processor_vertices": []}
    for h in hypergraphs:
        merged["clusters"].extend(h["clusters"])
        merged["cells"].extend(h["cells"])
        merged["edges"].extend(h["edges"])
    return merged

def remove_empty_screen_cells(hypergraph):
    """Discards screen cells with no rendering load [S1, unofficial]."""
    active_cells = set()
    for _, cell in hypergraph["edges"]:
        active_cells.add(cell)
    hypergraph["cells"] = [c for c in hypergraph["cells"] if c in active_cells]
    return hypergraph

def add_processor_vertices(hypergraph, num_processors):
    """Adds special processor vertices necessary for the one-phase remapping model [S1, unofficial]."""
    hypergraph["processor_vertices"] = list(range(num_processors))
    return hypergraph

def patoIl_partition(hypergraph):
    """Executes PaToIl hypergraph partitioning tool sequentially [S1, unofficial]."""
    return {v: v % len(hypergraph["processor_vertices"]) for v in hypergraph["clusters"]}

def compute_cluster_processor_mapping(partition, model, num_processors):
    """Calculates cluster-processor mappings based on the remapping model [S1, unofficial]."""
    mapping = {}
    if model == "two_phase":
        # Bipartitioning code processes the partition result [S1, unofficial]
        for cluster, proc_id in partition.items():
            mapping[cluster] = proc_id
    elif model == "one_phase":
        # Mapping calculated directly by checking special vertex locations [S1, unofficial]
        for cluster, proc_id in partition.items():
            mapping[cluster] = proc_id
    return mapping

def enforce_cluster_limit(mapping, limit):
    """Applies limit on the number of clusters a processor can hold [S1, unofficial]."""
    # Exact enforcement algorithm not specified in sources [G]
    return mapping

def migrate_clusters(mapping, current_processor_id):
    """Sends clusters mapped to different processors to their assigned locations [S1, unofficial]."""
    send_list = []
    receive_list = []
    for cluster, target_proc in mapping.items():
        if target_proc != current_processor_id:
            send_list.append(cluster)
        else:
            receive_list.append(cluster)
    return send_list, receive_list

def view_dependent_preprocessing(volume_data, camera_params, volume_bounds, image_res, data_res, user_limit, num_processors, current_processor_id, remapping_model):
    """Performs view-dependent preprocessing for parallel volume rendering [S1, unofficial][S2]."""
    # Step 1: Data Preparation
    data_8bit = quantize_32_to_8(volume_data)
    gradients = central_differencing(data_8bit)
    temporal_rates = one_side_differencing(data_8bit)
    octree_level = select_octree_level(image_res, data_res, user_limit)

    # Step 2: Workload Calculation
    A = calculate_projection_area(camera_params, volume_bounds)
    C = 450.0  # Empirical range 400-500 [S1, unofficial]
    g = calculate_grid_granularity(A, C)
    screen_cells = create_screen_grid(g)

    # Step 3: Local Hypergraph Creation
    local_clusters = [f"cluster_{i}" for i in range(len(volume_data))]
    local_hypergraph = create_local_hypergraph(local_clusters, screen_cells)

    # Step 4: Global Hypergraph Creation
    all_local_hypergraphs = all_to_all_exchange(local_hypergraph, num_processors)
    global_hypergraph = merge_hypergraphs(all_local_hypergraphs)
    global_hypergraph = remove_empty_screen_cells(global_hypergraph)
    global_hypergraph = add_processor_vertices(global_hypergraph, num_processors)

    # Step 5: Hypergraph Partitioning
    partition_result = patoIl_partition(global_hypergraph)
    processor_mapping = compute_cluster_processor_mapping(partition_result, remapping_model, num_processors)
    processor_mapping = enforce_cluster_limit(processor_mapping, 100)

    # Step 6: Cluster Migration
    send_list, receive_list = migrate_clusters(processor_mapping, current_processor_id)

    return processor_mapping, (data_8bit, gradients, temporal_rates), octree_level
```

## Operating characteristics
*   **Time Complexity**: The preprocessing phase is repeated for every visualization instance [S1, unofficial]. The hypergraph partitioning step (PaToIl) runs sequentially on each processor [S1, unofficial].
*   **Memory Complexity**: Requires storing local and global hypergraphs [S1, unofficial].
*   **Performance**: The preprocessing cost is described as "very small and thus negligible" when overlapping with data transport [S2]. Efficiency depends on correct granularity $g$ [S1, unofficial].
*   **Strengths**: Optimizes load distribution dynamically based on view [S1, unofficial]. Reduces interframe delay by overlapping preprocessing with data transport [S2]. Adaptive rendering can significantly cut rendering cost [S2].
*   **Limitations**: Requires all-to-all communication, which may not scale well on large processor counts without efficient network topology support [S2]. The sequential nature of PaToIl execution on each processor may limit speedup [S1, unofficial].

## Background
The method was developed in the context of parallel volume rendering, specifically for image-space parallelism [S1, unofficial][S2]. It was described in a thesis/report by [S1, unofficial] and in a paper by [S2] focusing on I/O strategies for large time-varying volume data. The approach combines adaptive rendering (octree level selection) with hypergraph partitioning for load balancing [S1, unofficial][S2].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
[S2] I/O Strategies for Parallel Rendering of Large Time-Varying Volume Data, https://doi.org/10.2312/egpgv/egpgv04/031-040, fetched 2026-10-26
