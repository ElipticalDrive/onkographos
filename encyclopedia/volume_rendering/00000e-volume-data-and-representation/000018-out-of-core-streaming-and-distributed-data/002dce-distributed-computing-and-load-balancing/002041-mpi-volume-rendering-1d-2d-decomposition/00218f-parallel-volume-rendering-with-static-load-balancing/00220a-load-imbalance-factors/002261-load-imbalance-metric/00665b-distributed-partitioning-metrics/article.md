# Distributed Partitioning Metrics


## Overview
Distributed Partitioning Metrics quantify the efficiency of a spatial decomposition in parallel volume rendering by evaluating communication overhead and workload balance [S1, unofficial]. Unlike [Load Imbalance Metric](2763-load-imbalance-metric.md), which focuses solely on computational weight distribution, this method aggregates communication volume, message count, and boundary regularity to provide a holistic view of distributed rendering performance [S1, unofficial].

## How it works
The method evaluates a partitioning scheme defined over $p$ processors [S1, unofficial]. It requires the set of rays cast for the volume, the voxel data structure, and the partition assignment for each voxel [S1, unofficial].

**Inputs:**
- $R$: Set of rays, where each ray is a list of voxel indices.
- $V$: Volume grid with dimensions $X \times Y \times Z$.
- $P$: List of $p$ partitions, where each partition is a list of voxel indices.
- $W$: Dictionary or array mapping voxel indices to scalar weights.
- $\text{owner}(v)$: Function returning the partition ID owning voxel $v$.
- $\text{dims}(i)$: Function returning the bounding box dimensions $[xs_0, xs_1, xs_2]$ for partition $i$.

**Outputs:**
- Communication Volume ($C_{\text{vol}}$)
- Message Count ($C_{\text{msg}}$)
- Load Imbalance ($L_{\text{imb}}$)
- Boundary Regularizer ($B_{\text{reg}}$)

**Steps:**

1. **Communication Volume**: For each ray $r \in R$, identify the set of unique partition owners for all voxels sampled by $r$: $O_r = \{ \text{owner}(v) \mid v \in r \}$ [S1, unofficial]. Calculate the communication cost for this ray: $c_r = \max(0, |O_r| - 1)$ [S1, unofficial]. Sum across all rays: $C_{\text{vol}} = \sum_{r \in R} c_r$ [S1, unofficial].

2. **Message Count**: For each ray $r \in R$, construct a complete graph where nodes are the unique owners $O_r$ [S1, unofficial]. For each owner $o \in O_r$, determine its partner set $P_o$ (other owners in $O_r$) [S1, unofficial]. Sum the size of each owner's partner set across all partitions, then subtract $p$ (number of partitions): $C_{\text{msg}} = M_{\text{raw}} - p$ [S1, unofficial].

3. **Load Imbalance**: Compute total weight $W_{\text{total}} = \sum_{v \in V} W(v)$ [S1, unofficial]. Compute average weight per partition: $W_{\text{avg}} = W_{\text{total}} / p$ [S1, unofficial]. For each partition $i \in \{0, \dots, p-1\}$, compute its weight sum $W_i = \sum_{v \in P_i} W(v)$ [S1, unofficial]. Return $L_{\text{imb}} = \max_{i} \left( \frac{W_i}{W_{\text{avg}}} - 1 \right)$ [S1, unofficial].

4. **Boundary Regularizer**: For each partition $i$, determine its bounding box dimensions $x_s^{(i)} = [xs_0, xs_1, xs_2]$ [S1, unofficial]. Calculate the boundary voxel count for the partition: $B_i = 2 \cdot (xs_0 \cdot xs_1 + (xs_0 - 1) \cdot xs_2 + (xs_1 - 1) \cdot (xs_2 - 1))$ [S1, unofficial]. Sum boundary voxels across all partitions: $B_{\text{total}} = \sum_{i} B_i$ [S1, unofficial]. Subtract global boundary voxels $B_{\text{global}}$ calculated identically for the full volume dimensions $[X, Y, Z]$ [S1, unofficial]. Return $B_{\text{reg}} = B_{\text{total}} - B_{\text{global}}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_distributed_partitioning_metrics(rays, partitions, voxel_weights, p, volume_dims):
    """
    rays: list of lists of voxel indices
    partitions: list of lists of voxel indices
    voxel_weights: dict mapping voxel index to float weight
    p: int, number of partitions
    volume_dims: tuple (X, Y, Z)
    """
    # Map voxels to partition IDs
    voxel_to_pid = {}
    for pid, voxels in enumerate(partitions):
        for v in voxels:
            voxel_to_pid[v] = pid

    # 1. Communication Volume
    comm_vol = 0
    for ray in rays:
        owners = set(voxel_to_pid[v] for v in ray)
        comm_vol += max(0, len(owners) - 1)

    # 2. Message Count
    msg_raw = 0
    for ray in rays:
        owners = set(voxel_to_pid[v] for v in ray)
        for _ in owners:
            msg_raw += (len(owners) - 1)
    msg_count = msg_raw - p

    # 3. Load Imbalance
    part_weights = [0.0] * p
    for pid, voxels in enumerate(partitions):
        part_weights[pid] = sum(voxel_weights.get(v, 0.0) for v in voxels)
    avg_weight = sum(part_weights) / p
    load_imbalance = max(w / avg_weight - 1.0 for w in part_weights)

    # 4. Boundary Regularizer
    def boundary_metric(xs):
        return 2 * (xs[0] * xs[1] + (xs[0] - 1) * xs[2] + (xs[1] - 1) * (xs[2] - 1))

    global_boundary = boundary_metric(volume_dims)
    total_partition_boundary = 0.0
    for voxels in partitions:
        # [G] Compute bounding box dimensions from partition voxel coordinates
        xs = [0, 0, 0]
        for v in voxels:
            for d in range(3):
                xs[d] = max(xs[d], v[d])
        for d in range(3):
            xs[d] += 1
        total_partition_boundary += boundary_metric(xs)
    boundary_reg = total_partition_boundary - global_boundary

    return comm_vol, msg_count, load_imbalance, boundary_reg
```

## Subtopics

### [MPI Parallel Volume Rendering with Tree-Based Aggregation](21346-mpi-parallel-volume-rendering-with-tree-based-aggregation.md)
This method implements distributed volume rendering by partitioning a 3D scalar field across multiple MPI processes and aggregating the resulting sub-images using a binary tree reduction. It solves the bottleneck of sending all rendered sub-images to a single root process for final assembly, which becomes a communication and memory constraint at scale. Unlike naive all-to-one compositing, this approach distributes the compositing workload across the process hierarchy, reducing peak memory usage on the root and balancing network traffic during the aggregation phase.

## Operating characteristics
- **Time Complexity**: $O(R \cdot V_{\text{avg}} + V)$, where $R$ is the number of rays, $V_{\text{avg}}$ is the average number of voxels per ray, and $V$ is the total number of voxels [G].
- **Memory Complexity**: $O(V + R)$ for voxel-partition mapping and ray processing buffers [G].
- **Strengths**: Provides a multi-dimensional view of partition quality, combining communication, load, and geometric regularity [S1, unofficial].
- **Limitations**: The message count formula's subtraction of global $p$ is non-standard and may require verification against specific implementation details [S1, unofficial]. The boundary regularizer formula is heuristic and may not correlate linearly with actual communication latency [S1, unofficial].

## Background
The metrics are derived from the TPT (Tree-based Parallel Volume Rendering) library implementation, specifically focusing on MPI-based distributed rendering load balancing [S1, unofficial]. The approach is used to evaluate and optimize spatial decompositions for large-scale volume rendering tasks [S1, unofficial].

## Sources
[S1] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
