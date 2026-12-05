# Computation Reordering

Also called: Out-of-order execution, Rescheduling

## Overview
Computation reordering is a performance optimization technique that reschedules independent operations to exploit data coherence, prioritizing computations on data currently in memory while delaying those requiring data from slower storage [S1, unofficial]. Unlike [Pharr et al.'s](11933-rendering-optimization-strategies.md) ray tracing system which uses a regular grid and focuses on photorealism, this method uses an octree and focuses on interactivity [S1, unofficial].

## How it works
**Inputs:** A set of independent rendering operations (e.g., rasterization of octree nodes); a memory hierarchy with fast on-chip memory and slower disk storage [S1, unofficial].
**Outputs:** A final rendered image identical to the result of in-order execution [S1, unofficial].

**Data Structures:**
1. **Node List:** Contains references to visible octree nodes [S1, unofficial].
2. **Memory Status Flag:** A boolean or state indicator for each node indicating if its data is currently resident in fast memory or on disk [G].
3. **Z-Buffer:** Standard depth buffer used to resolve visibility at the pixel level [S1, unofficial].

**Steps:**
1. **Identify Independence:** Verify that the final result does not depend on the execution order of the operations [S1, unofficial].
2. **Classify Data Location:** For each operation, determine if the required data is in memory or on disk [G].
3. **Reschedule Execution:** Prioritize operations where data is in memory, execute them immediately, and queue operations requiring disk data for later execution [S1, unofficial].
4. **Render:** Perform the rendering operations in the rescheduled order [S1, unofficial].
5. **Resolve Visibility:** Use the Z-buffer algorithm to sort primitives at the pixel level, ensuring the final image is unaffected by the out-of-order execution [S1, unofficial].
6. **Fetch and Execute:** Once disk data is fetched into memory, execute the queued operations [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_with_computation_reordering(nodes, width, height):
    # [G] Initialize depth buffer with maximum depth
    z_buffer = [float('inf')] * (width * height)
    memory_queue = []
    disk_queue = []
    for node in nodes:
        if node.data_in_memory:
            memory_queue.append(node)
        else:
            disk_queue.append(node)
            # [G] Initiates background I/O fetch for the node's data
            node.fetch_status = 'fetching'
    for node in memory_queue:
        # [G] Standard rasterization: projects node geometry,
        # computes depth, and updates z_buffer if closer than existing value
        rasterize_node(node, z_buffer)
    for node in disk_queue:
        # [G] Blocks until fetch completes
        while node.fetch_status == 'fetching':
            pass
        rasterize_node(node, z_buffer)
    return z_buffer

def rasterize_node(node, z_buffer):
    # [G] Standard rasterization step updating z_buffer
    pass
```

**Parameters:**
* **Threshold for "Memory":** Not given in the sources.
* **Fetch Latency:** Not given in the sources.

**Edge Cases and Pitfalls:**
* **Dependency Violation:** If the final result depends on execution order, rescheduling produces incorrect results [S1, unofficial].
* **I/O Bottleneck:** If disk fetches are slower than computation, the GPU/CPU may starve [G].

## Subtopics

### Out-of-Order Sample Issuance
Out-of-Order Sample Issuance is a cache-aware sample issuance mechanism that prioritizes issuing samples whose features are already on-chip (hits) while fetching missed features in parallel, hiding EMA delay [S2]. It receives the Computed Candidate Ray Packet (CCRP) with sample position information (CCCRP_SP) and instructs the conflict-free interpolation unit (CFIU) to prefetch necessary features for cache misses while interpolating features for cache hits [S2]. This yields an 8.45% sample point throughput improvement [S2]. It is chosen when minimizing latency from cache misses in neural rendering or feature-based volume rendering is critical [S2].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Depends on the size of the working set held in memory [G].
**Measured Performance:**
* In the context of [Pharr et al.](11933-rendering-optimization-strategies.md), computation reordering achieved "large rendering speedups" for datasets larger than memory [S1, unofficial].
* In the context of Out-of-Order Sample Issuance, it yields an 8.45% sample point throughput improvement [S2].
* The system attains steady-state cache hit rates of 96.27% (micro grid bitmap), 98.65% (feature vectors), and 96.38% (MLP weights) [S2].
**Strengths:** Exploits coherence; improves performance for out-of-core datasets; final image is unaffected by order due to Z-buffering [S1, unofficial].
**Limitations:** Requires independent operations; relies on effective memory management [S1, unofficial].
**When to use:** When rendering large datasets that exceed main memory and operations are independent [S1, unofficial].
**When not to use:** When operations have strict execution dependencies [S1, unofficial].

## Background
Computation reordering was developed by Pharr et al. for a ray tracing system handling datasets larger than memory [S1, unofficial]. Their system used a regular grid and focused on photorealism [S1, unofficial]. The technique described in [S1, unofficial] adapts this idea for interactivity using an octree. The concept is also applied in modern neural rendering hardware, such as the OoO sample issuer in edge coprocessors for neural rendering [S2].

## Sources
[S1] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
[S2] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
