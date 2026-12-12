# Hierarchical Partition Optimization

Also called: Bottom-up Lagrangian optimization, Dynamic programming for hierarchical partitions, Octree Block Partitioning, Offline optimization setup, Preprocessing Algorithm

## Overview
Hierarchical Partition Optimization (HPO) is a bottom-up dynamic programming algorithm that constructs an optimal adaptive-resolution octree partition for volume data by minimizing a global Lagrangian cost function balancing extraction or rendering time against memory usage [S2, unofficial]. It solves the problem of finding the best trade-off between computational speed and storage footprint for isosurface extraction or rendering, turning a complex global optimization problem into a collection of manageable local fitting tasks [S1, S2, unofficial]. Unlike [Min/Max Tree Construction](1623-min-max-tree-construction.md) which focuses on static data compression, HPO explicitly optimizes for a specific performance metric and is designed as an offline preprocessing step that can be reused for different memory constraints [S2, unofficial].

## How it works
**Inputs:**
- A 3D scalar volume dataset [S2, unofficial].
- A set of $m$ possible processing methods for extracting cells or rendering blocks, indexed $a \in \{1, \dots, m\}$ [S2, unofficial].
- A minimal block size (e.g., $2 \times 2 \times 2$) defining the finest leaf resolution [S2, unofficial].
- A sequence of Lagrange multipliers $\lambda$ and a resolution parameter $\delta$ [S2, unofficial].

**Outputs:**
- An optimal hierarchical partition tree $P^*$ where each leaf node is assigned a specific method $a^*$ [S2, unofficial].
- The required memory $M(P^*, A^*)$ and expected extraction time $E[T(P^*, A^*, t)]$ for the optimal partition and method assignment $(P^*, A^*)$ found via the Lagrangian multiplier [S2, unofficial].

**Data Structures:**
- **Maximal Partition Tree ($P_{max}$):** A full octree where every node $\nu$ represents a block $B_\nu$ [S2, unofficial].
- **Local Cost Function:** For each node $\nu$ and method $a$, store $J_\lambda(P_\nu, A_\nu)$ [S2, unofficial].
- **Auxiliary Data:** For each node $\nu$, store the minimal local Lagrangian costs for all child nodes to enable bottom-up computation [S2, unofficial].

**Formulas:**
The global Lagrangian cost function is defined as [S2, unofficial]:
$$ J_\lambda(P, A) := E[T(P, A, t)] + \lambda \cdot M(P, A) $$
where $E[T]$ is the expected extraction or rendering time, $M$ is the memory requirement, and $\lambda$ is the Lagrange multiplier controlling the trade-off [S2, unofficial].

The local Lagrangian cost function at node $\nu$ is [S2, unofficial]:
$$ J_\lambda(P_\nu, A_\nu) := E[T(P_\nu, A_\nu, t)] + \lambda \cdot M(P_\nu, A_\nu) $$

At a leaf node $\nu$ (trivial partition $P_{\nu 0}$ consisting of only block $B_\nu$), the cost for method $a$ is [S2, unofficial]:
$$ J_\lambda(P_{\nu 0}, (a)) = E[T(B_\nu, a, t)] + \lambda \cdot M(B_\nu, a) $$
The best method $a^*$ for a leaf is [S2, unofficial]:
$$ a^* = \arg \min_{a=1,\dots,m} J_\lambda(P_{\nu 0}, (a)) $$

At an inner node $\nu$, the optimization considers two cases: not partitioning further (trivial partition) or partitioning into children [S2, unofficial]:
$$ \min_{P_\nu, A_\nu} J_\lambda(P_\nu, A_\nu) = \min \left( \min_{a=1,\dots,m} J_\lambda(P_{\nu 0}, (a)), \quad \Delta E[T](\nu) + \lambda \Delta M + \sum_{\mu \in \text{children}(\nu)} \min_{P_\mu, A_\mu} J_\lambda(P_\mu, A_\mu) \right) $$
where $\Delta M$ is the additional storage space needed to indicate that node $\nu$ is partitioned, and $\Delta E[T](\nu)$ is the expected time to check node $\nu$ during extraction [S2, unofficial].

**Algorithm Steps:**
1. Read volume data [S2, unofficial].
2. Build the maximal partition tree $P_{max}$ using the minimal block size for leaf nodes [S2, unofficial].
3. Estimate costs: For all nodes $\nu$ in $P_{max}$ and all methods $a \in \{1, \dots, m\}$, estimate the required space $M(B_\nu, a)$ and the expected extraction time $E[T(B_\nu, a, t)]$ [S2, unofficial].
4. Select parameters: Choose a sequence of Lagrange multipliers $(\lambda_i)$ with $0 < \lambda_1 < \lambda_2 < \dots < \lambda_l$ and a resolution parameter $\delta > 0$ [S2, unofficial].
5. Run optimization: For each $\lambda_i$, run the bottom-up Lagrangian optimization to obtain the optimal partition $P^*_{\lambda_i}$, assignment vector $A^*_{\lambda_i}$, and required space $M(P^*_{\lambda_i}, A^*_{\lambda_i})$ [S2, unofficial].
6. Refine sequence: Insert more $\lambda$-values and repeat Step 5 to ensure that the memory ratio between consecutive solutions satisfies $M(P^*_{\lambda_i}, A^*_{\lambda_i}) / M(P^*_{\lambda_{i+1}}, A^*_{\lambda_{i+1}}) \le 1 + \delta$ for all $i$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, block_id, depth, min_depth):
        self.id = block_id
        self.depth = depth
        self.min_depth = min_depth
        self.children = []
        self.is_leaf = depth == min_depth

def build_full_octree(volume_shape, min_depth):
    """Recursively builds a complete octree down to min_depth."""
    def _build(depth, node_id):
        node = Node(node_id, depth, min_depth)
        if not node.is_leaf:
            for i in range(8):
                node.children.append(_build(depth + 1, f"{node_id}_{i}"))
        return node
    return _build(0, "root")

def get_partition_overhead_space(node):
    """Returns additional storage space to indicate node is partitioned [G]."""
    return 0.0  # Implementation-dependent constant

def get_partition_overhead_time(node):
    """Returns expected time to check node during extraction [G]."""
    return 0.0  # Implementation-dependent constant

def generate_lambda_sequence(costs, delta):
    """Yields initial lambda values based on cost ratios."""
    min_ratio = float('inf')
    max_ratio = 0.0
    for node_id, methods in costs.items():
        for m1, m2 in [(0, 1)]:
            if m1 in methods and m2 in methods:
                s1, t1 = methods[m1]
                s2, t2 = methods[m2]
                if s2 > 0:
                    ratio = t1/s1 / (t2/s2)
                    min_ratio = min(min_ratio, ratio)
                    max_ratio = max(max_ratio, ratio)
    # Yield a coarse sequence; refinement loop handles delta
    for i in range(10):
        yield min_ratio * (max_ratio / min_ratio) ** (i / 9.0)

class PartitionNode:
    def __init__(self, children):
        self.children = children

class LeafNode:
    def __init__(self, method):
        self.method = method

def extract_partition(node, local_costs, node_id):
    info = local_costs[node_id]
    if info['partitioned']:
        children_partitions = [extract_partition(child, local_costs, child.id) for child in node.children]
        return PartitionNode(children=children_partitions)
    else:
        return LeafNode(method=info['method'])

def hierarchical_partition_optimization(volume_shape, methods, min_block_size, delta):
    P_max = build_full_octree(volume_shape, min_block_size)
    
    costs = {}
    for node in P_max.children + [P_max]: # Simplified traversal for root+children
        costs[node.id] = {}
        for method_idx, method in enumerate(methods):
            space = method.estimate_space(node.id)
            time = method.estimate_time(node.id, t=1)
            costs[node.id][method_idx] = (space, time)
            
    lambdas = list(generate_lambda_sequence(costs, delta))
    optimal_partitions = []
    
    for lambda_val in lambdas:
        local_costs = {}
        
        # Bottom-up: leaves first
        for node in P_max.children: # Assuming root is inner, leaves are depth=min_depth
            min_cost = float('inf')
            best_method = -1
            for method_idx in range(len(methods)):
                space, time = costs[node.id][method_idx]
                cost = time + lambda_val * space
                if cost < min_cost:
                    min_cost = cost
                    best_method = method_idx
            local_costs[node.id] = {'cost': min_cost, 'method': best_method, 'partitioned': False}
            
        # Bottom-up: inner nodes
        for node in reversed(P_max.children): # Simplified reverse traversal
            min_cost_no_partition = float('inf')
            best_method_no_partition = -1
            for method_idx in range(len(methods)):
                space, time = costs[node.id][method_idx]
                cost = time + lambda_val * space
                if cost < min_cost_no_partition:
                    min_cost_no_partition = cost
                    best_method_no_partition = method_idx
            
            sum_children_cost = sum(local_costs[child.id]['cost'] for child in node.children)
            overhead_space = get_partition_overhead_space(node)
            overhead_time = get_partition_overhead_time(node)
            cost_with_partition = overhead_time + lambda_val * overhead_space + sum_children_cost
            
            if cost_with_partition < min_cost_no_partition:
                local_costs[node.id] = {'cost': cost_with_partition, 'method': None, 'partitioned': True}
            else:
                local_costs[node.id] = {'cost': min_cost_no_partition, 'method': best_method_no_partition, 'partitioned': False}
                
        optimal_partition = extract_partition(P_max, local_costs, P_max.id)
        # Extract memory from root cost if lambda=1, or store explicitly
        root_info = local_costs[P_max.id]
        optimal_partitions.append((lambda_val, optimal_partition, root_info['cost']))
        
    # Refinement step: insert more lambdas if memory ratio condition fails
    # (Implementation detail: iterate through optimal_partitions, check ratio, 
    # insert intermediate lambdas and re-run DP until condition holds [S2, unofficial])
    return optimal_partitions
```

**Edge Cases and Pitfalls:**
- **Precision:** The estimation of $E[T]$ and $M$ must be accurate; errors propagate through the dynamic programming [S2, unofficial].
- **Boundary Conditions:** The minimal block size must be small enough to capture fine details but large enough to keep the tree manageable [S2, unofficial].
- **Degenerate Input:** If the volume is uniform, the algorithm will likely select a single block with the fastest method [S2, unofficial].

## Subtopics

### [Restricted Adjacency Merging](3556-restricted-adjacency-merging.md)
Restricted Adjacency Merging is a load-balancing strategy for parallel isosurface extraction that allows a processing block to merge with its brother or a nephew (a brother's child) if they share a common geometric boundary. Unlike strict hierarchical merging which waits for all siblings to complete, this method enables asynchronous completion by relaxing the merge target to include nephews, thereby reducing idle time caused by uneven computational loads across sub-blocks. It differs from its parent, Hierarchical Partition Optimization, by introducing specific ancestry-based eligibility criteria for merging non-sibling nodes.

### Rotated Partition Sequence Generation
Rotated Partition Sequence Generation is a technique for constructing a sequence of partitions by iteratively rotating the segmenting octree [S3]. It starts with a partition $\Pi_0$ of the original mesh $M_0$ [S3]. For odd $i$, the mesh $M_i$ is rotated by 45 degrees around the axis $a$ (chosen to rotate around the two shortest axes of the bounding box) centered at the centroid of all vertices [S3]. For even $i$, the non-rotated mesh $M_i$ is used [S3]. DAG cuts between $\Pi_i$ and $\Pi_{i+1}$ are computed by analyzing how tetrahedra of floor segments spread over ceiling segments [S3]. Segments of $\Pi_{i+1}$ are simplified, leaving their borders unchanged, to create an approximated mesh $M_{i+1}$ [S3].

### Dynamic programming for volume distribution
Dynamic programming for volume distribution is an approach used to create flex-blocks within a kd-tree like partition of the scene, giving the user control over the tradeoff between distribution quality and algorithm run time [S4, unofficial]. It is used in distributed volume visualization where the total size of each group of data blocks is closely matched to a target memory size [S4, unofficial].

### Entropy-guided INR Spatial Partitioning
Entropy-guided INR Spatial Partitioning is a method applying divide-and-conquer spatial partitioning with entropy-guided INR sizing to compress datasets faster than centralized INR methods [S5, unofficial]. It has been shown to compress datasets up to 23.44 GB more than 10× faster than centralized INR methods, with PSNR that matches or exceeds theirs [S5, unofficial].

### Subdividing SVO Nodes
Subdividing SVO Nodes is a refinement strategy for Sparse Voxel Octrees (SVO) where a leaf node is eligible for subdivision if there is an input pixel with a small enough 3D footprint such that the Nyquist sampling theorem holds [S6, unofficial]. The footprint $A(p)$ from back-projecting the pixel to the depth $d$ of the node defines the sampling rate, and the node edge length defines the signal rate [S6, unofficial]. If eligible, all 8 children are allocated and filled with 3D-interpolated data of their parents to create a smooth initialization [S6, unofficial]. Refinement stops if there are no new leaf nodes according to the Nyquist sampling theorem [S6, unofficial].

## Operating characteristics
- **Time Complexity:** The preprocessing step runs in $O(N)$ where $N$ is the number of nodes in the maximal partition tree, as it performs a bottom-up pass for each $\lambda$ value [S2, unofficial]. The number of $\lambda$ values depends on the desired resolution $\delta$ [S2, unofficial].
- **Memory Complexity:** The memory required is proportional to the size of the maximal partition tree and the stored costs for all methods [S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Strengths:** It provides an optimal trade-off between time and memory for a given $\lambda$. It is an offline preprocessing step, so the cost is amortized over multiple renderings with different memory constraints [S2, unofficial]. It makes lossless convergence tractable for 3D data by decomposing the volume into manageable subproblems [S1, unofficial].
- **Limitations:** It requires accurate estimation of time and space for all methods and blocks, which can be difficult [S2, unofficial]. It is designed for isosurface extraction and rendering, not general compression [S2, unofficial].
- **When to use:** When you need to optimize for a specific memory constraint while minimizing extraction or rendering time, and can afford an offline preprocessing step [S2, unofficial].

## Background
Hierarchical Partition Optimization was introduced in the context of optimal hybrid memory-constrained isosurface extraction [S2, unofficial]. It is based on the principle of optimality for hierarchical partitions, allowing local optimal solutions to be combined into a global optimal solution [S2, unofficial]. The method is used in volume visualization to balance the trade-off between memory usage and extraction speed [S2, unofficial]. It has been extended to lossless volumetric implicit neural representations (INR) where it is used to adaptively subdivide complex volumes into smaller local blocks, making the learning problem tractable [S1, unofficial].

## Sources
[S1] Lossless-INR: Lossless Volumetric Implicit Neural Representations, https://arxiv.org/abs/2607.18150v1, fetched 2026-10-26 (unofficial)
[S2] Optimal hybrid memory constrained isosurface extraction, http://nbn-resolving.de/urn:nbn:de:bsz:352-130091, fetched 2026-10-30 (unofficial)
[S3] Segment-based tetrahedral meshing and rendering, https://doi.org/10.1145/1174429.1174507, fetched 2026-11-06
[S4] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S5] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S6] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
