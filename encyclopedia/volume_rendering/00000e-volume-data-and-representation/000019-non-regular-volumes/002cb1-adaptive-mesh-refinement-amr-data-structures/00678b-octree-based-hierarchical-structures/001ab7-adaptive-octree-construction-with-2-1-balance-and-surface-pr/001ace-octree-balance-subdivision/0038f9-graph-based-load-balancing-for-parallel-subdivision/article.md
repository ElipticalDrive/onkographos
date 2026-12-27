# Graph-based Load Balancing for Parallel Subdivision

Also called: Bajaj’s Parallel Algorithm, Octree-based Partitioning with Metis Merging, Static and random subdivision with graph-based balancing

## Overview
This method balances parallel workloads for isosurface extraction by distributing volumetric blocks so that each process holds an equal number of active cells for any isovalue [S1]. It differs from purely spatial partitioning by analyzing the distribution of active cells across isovalue thresholds, ensuring uniform computational load regardless of the specific isosurface threshold [S1].

## How it works
**Inputs:** A volumetric dataset, a target number of parallel processes $P$, a maximum vertex limit per octree leaf $N_{\text{max}}$, and optionally a tetrahedral mesh [G].
**Outputs:** A partitioning of the volume into $P$ segments, where each segment contains a subset of the data [G].

**Data Structures:**
1. **Octree:** A space-partitioning structure where leaves are cubic boxes [G].
2. **Adjacency Graph:** An undirected graph $G=(V, E)$ where $V$ is the set of octree leaves and $E$ represents valid merge connections [G].
3. **Segment Map:** A mapping from each leaf to a segment ID $s \in \{0, \dots, P-1\}$ [G].

**Steps:**

1. **Initial Subdivision:** Subdivide the volume into fine-grain blocks using static and random subdivision among the $P$ nodes [S1]. Alternatively, construct an octree where leaves are subdivided at their center if the number of vertices exceeds $N_{\text{max}}$, reflecting point density [S2].
2. **Graph Construction:** Create an undirected graph where nodes are the octree leaves [S2]. Add an edge between two leaves $u$ and $v$ if they are spatial neighbors in the octree and their volumes do not differ by a factor of more than 2 [S2]. In the static/random approach, blocks are examined to extract a graph representing the range of values assumed by cell points and the number of active cells intersected for each value [S1].
3. **Graph Partitioning:** Run a graph partitioning algorithm (specifically Metis 4.0) on the constructed graph to merge leaves into $P$ balanced segments [S2]. The goal is to ensure each parallel process has the same amount of active cells for any isovalue [S1].
4. **Assignment:** For tetrahedral meshes, iterate over all tetrahedra, determine the segment indices of all four vertices, and assign the tetrahedron to the segment with the smallest index [S2]. For volumetric blocks, distribute blocks having similar graph characteristics among the nodes [S1].

**Parameters:**
* $N_{\text{max}}$: Maximum vertices per octree leaf. Not given in the sources.
* Partitioning Tool: Metis 4.0 [S2].

**Edge Cases and Pitfalls:**
* **Data Duplication:** The main drawback is the production of a large number of duplicated data [S1].
* **Boundary Shape:** The method creates well-shaped boundaries between segments sufficient for multi-triangulations, avoiding the need to compute tetrahedron centers [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def graph_based_load_balancing(volume, P, max_vertices_per_leaf, mesh_type="volumetric", tetrahedra=None):
    # Step 1: Initial Subdivision
    if mesh_type == "octree":
        leaves = []
        root = OctreeNode(bounds=volume.bounds, vertex_count=volume.vertex_count)
        queue = [root]
        while queue:
            node = queue.pop(0)
            if node.vertex_count > max_vertices_per_leaf:
                node.subdivide()
                queue.extend(node.children)
            else:
                leaves.append(node)
    else:
        # Static and random subdivision among P nodes [S1]
        leaves = static_random_subdivide(volume, P)

    # Step 2: Graph Construction
    graph_nodes = list(range(len(leaves)))
    graph_edges = []
    for i in range(len(leaves)):
        for j in range(i + 1, len(leaves)):
            u, v = leaves[i], leaves[j]
            if are_octree_neighbors(u, v):
                vol_u = u.width * u.height * u.depth
                vol_v = v.width * v.height * v.depth
                if max(vol_u, vol_v) / max(min(vol_u, vol_v), 1e-9) <= 2.0:  # [S2]
                    graph_edges.append((i, j))
                # Alternative for static/random variant: encode value ranges and active cell counts per isovalue [S1]

    # Step 3: Graph Partitioning
    # Call external graph partitioner (Metis 4.0) to partition the graph into P segments [S2].
    # The sources do not specify the internal algorithm; it is delegated to Metis 4.0.
    segments = [i % P for i in range(len(leaves))]  # [G] Dummy assignment for syntactic validity

    # Step 4: Assignment
    segment_map = {leaf: seg for leaf, seg in zip(leaves, segments)}
    if mesh_type == "tetrahedral" and tetrahedra is not None:
        for tet in tetrahedra:
            seg_indices = [segment_map[v] for v in tet.vertices]
            tet.segment = min(seg_indices)  # [S2]
    else:
        for idx, block in enumerate(leaves):
            block.process_id = segments[idx]  # [S1]
    return segments

def are_octree_neighbors(u, v):
    return u.bounds.overlaps(v.bounds)  # [G] Standard spatial adjacency check

def static_random_subdivide(volume, P):
    # [G] Standard static decomposition with random load balancing
    return [Block(bounds=volume.bounds, process_id=i % P) for i in range(P)]

class OctreeNode:
    def __init__(self, bounds, vertex_count):
        self.bounds = bounds
        self.vertex_count = vertex_count
        self.width = bounds.width
        self.height = bounds.height
        self.depth = bounds.depth
        self.children = []
    def subdivide(self):
        self.children = [OctreeNode(bounds=child_bounds, vertex_count=0) for child_bounds in self.bounds.split()]
        self.children[0].vertex_count = self.vertex_count // 2
        self.children[1].vertex_count = self.vertex_count - self.children[0].vertex_count

class Block:
    def __init__(self, bounds, process_id):
        self.bounds = bounds
        self.process_id = process_id

class Tetrahedron:
    def __init__(self, vertices):
        self.vertices = vertices
        self.segment = None
```

## Subtopics

## Operating characteristics
* **Time Complexity:** Preprocessing analysis is executed mostly in parallel [S1]. Graph partitioning is performed using Metis 4.0 to merge leaves into balanced segments [S2].
* **Memory Complexity:** High memory overhead due to data duplication [S1].
* **Strengths:** Ensures uniform load for any isovalue; suitable for interactive environments [S1].
* **Limitations:** Significant data duplication; requires preprocessing [S1].
* **When to use:** Used when interactive environments require uniform active cell counts across varying isovalue thresholds [S1].
* **When not to use:** Used when memory bandwidth is constrained due to duplication [S1].

## Background
Originating from work by Bajaj et al. (referenced as [44] in [S1]), this algorithm was designed for parallel isosurface extraction in distributed environments [S1]. It was evaluated against pure data parallel and dynamic distribution algorithms [S1]. The octree-based variant was developed for segment-based tetrahedral meshing, particularly for CFD simulations [S2].

## Sources
[S1] Parallel Isosurface Extraction for 3D Data Analysis Workflows in Distributed Environments, https://doi.org/10.1002/cpe.1710, fetched 2026-10-26
[S2] Segment-based tetrahedral meshing and rendering, https://doi.org/10.1145/1174429.1174507, fetched 2026-11-06
