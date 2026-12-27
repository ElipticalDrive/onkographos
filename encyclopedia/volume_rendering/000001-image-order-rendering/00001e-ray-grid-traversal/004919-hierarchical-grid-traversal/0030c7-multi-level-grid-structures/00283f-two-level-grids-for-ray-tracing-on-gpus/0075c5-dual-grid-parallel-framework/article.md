# Dual-grid Parallel Framework

Also called: raytheia dual-grid, source-contribution grid

## Overview
The dual-grid parallel framework is a distributed-memory method for evaluating direction-dependent integrals by decoupling ray emission locations from the spatial domain used for accumulation [S1, unofficial]. It improves computational efficiency and methodological generality by allowing the source grid to retain native simulation discretizations (e.g., unstructured or meshless) while using a recursively refined contribution grid for ray walking [S1, unofficial]. Unlike monolithic grid approaches, it enables independent decomposition of source and contribution domains to optimize load balance during parallel execution [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: A source grid defining ray emission centers (structured, unstructured, or particles); a direction vector for integration; a contribution grid built from the source grid; domain decomposition parameters [S1, unofficial].
- **Outputs**: The total direction-dependent integral value [S1, unofficial].

**Data Structures**
- **Source Grid**: Stores emission locations [S1, unofficial]. Layout depends on the underlying simulation (e.g., Lagrangian particles or unstructured mesh nodes) [S1, unofficial].
- **Contribution Grid**: A uniform or refined mesh used for ray traversal [S1, unofficial]. Built via recursive refinement of the source grid based on problem-specific criteria [S1, unofficial].
- **Chunks**: The computational domain is partitioned into distinct spatial chunks, each assigned to an MPI rank [S1, unofficial]. Each rank stores only data for its local subdomain [S1, unofficial].

**Algorithm Steps**
1. **Grid Construction**: Build the contribution grid from the source grid using recursive refinement [S1, unofficial].
2. **Domain Decomposition**: Partition the contribution grid into $N_{\text{ranks}}$ chunks, one per MPI rank [S1, unofficial].
3. **Parallel Loop (Chunk-to-Chunk)**: For each contribution chunk $c$ from $0$ to $N_{\text{ranks}}-1$:
    a. **Broadcast**: Send the data (spatial boundaries and integration variables) of chunk $c$ to all MPI ranks [S1, unofficial].
    b. **Local Ray Walking**: For each source element $i$ local to the current rank:
        i. Emit a ray from the source element's center along the given direction [S1, unofficial].
        ii. Walk the ray through the contribution grid to find intersected cells [S1, unofficial].
        iii. For each intersected cell $j$, compute the local contribution $C_{i,j}$ as the product of the cell quantity $Q_j$ and the path length $L_{i,j}$ within that cell:
        $$ C_{i,j} = Q_j \times L_{i,j} $$
        iv. Accumulate the local contribution for this chunk:
        $$ I_{\text{local}, c} = \sum_{j \in \text{intersected}} C_{i,j} $$
    c. **Accumulation**: Add $I_{\text{local}, c}$ to the rank's total integral accumulator [S1, unofficial].
    d. **Buffer Reuse**: The same communication buffer is reused to receive the next chunk's data, updating the local data after accumulation [S1, unofficial].
4. **Final Result**: The total integral is the sum of contributions from all traversed chunks [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global state per MPI rank
N_ranks = ...  # Total number of MPI ranks
local_source_elements = [...]  # List of (x, y, z) tuples for sources on this rank
direction = (dx, dy, dz)  # Unit vector for integration
total_integral = 0.0  # Accumulator

# Contribution grid is pre-partitioned into N_ranks chunks known to all ranks.
# Each chunk c contains:
#   bounds: (min_x, max_x, min_y, max_y, min_z, max_z)
#   cell_size: (dx, dy, dz)
#   quantities: dict mapping (ix, iy, iz) -> float value

def receive_chunk_data(chunk_index):
    # (i) Sequential broadcast: receive chunk data into a local buffer.
    # Standard MPI_Bcast or equivalent collective operation is used here.
    pass  # Sources do not specify the exact MPI call; data is available in local buffer after call

for c in range(N_ranks):
    chunk = receive_chunk_data(c)
    local_chunk_contribution = 0.0
    
    for src in local_source_elements:
        ox, oy, oz = src
        dx, dy, dz = direction
        
        # Ray-walk through contribution grid to find intersected cells and path lengths
        intersected = ray_walk((ox, oy, oz), (dx, dy, dz), chunk)
        
        for cell_idx, path_len in intersected:
            q = chunk.quantities.get(cell_idx, 0.0)
            local_chunk_contribution += q * path_len
            
    total_integral += local_chunk_contribution

def ray_walk(origin, direction, chunk):
    """Standard 3D slab traversal [G]. Handles out-of-bounds origins, negative directions, and zero components."""
    min_b, max_b = chunk.bounds
    sz = chunk.cell_size
    qty = chunk.quantities

    # Initial cell indices (clamped to chunk)
    ix = max(0, min(int((origin[0] - min_b[0]) / sz[0]), int((max_b[0] - min_b[0]) / sz[0]) - 1))
    iy = max(0, min(int((origin[1] - min_b[1]) / sz[1]), int((max_b[1] - min_b[1]) / sz[1]) - 1))
    iz = max(0, min(int((origin[2] - min_b[2]) / sz[2]), int((max_b[2] - min_b[2]) / sz[2]) - 1))

    # Step directions
    step_x = 1 if direction[0] >= 0 else -1
    step_y = 1 if direction[1] >= 0 else -1
    step_z = 1 if direction[2] >= 0 else -1

    # Distance to next grid plane
    t_max_x = ((min_b[0] + (ix + (1 if direction[0] > 0 else 0)) * sz[0]) - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    t_max_y = ((min_b[1] + (iy + (1 if direction[1] > 0 else 0)) * sz[1]) - origin[1]) / direction[1] if direction[1] != 0 else float('inf')
    t_max_z = ((min_b[2] + (iz + (1 if direction[2] > 0 else 0)) * sz[2]) - origin[2]) / direction[2] if direction[2] != 0 else float('inf')

    # Distance between planes
    t_delta_x = sz[0] / direction[0] if direction[0] != 0 else float('inf')
    t_delta_y = sz[1] / direction[1] if direction[1] != 0 else float('inf')
    t_delta_z = sz[2] / direction[2] if direction[2] != 0 else float('inf')

    # Ray exit distance from chunk bounds
    t_exit = float('inf')
    if direction[0] != 0:
        t_exit = min(t_exit, (max_b[0] - origin[0]) / direction[0] if direction[0] > 0 else (min_b[0] - origin[0]) / direction[0])
    if direction[1] != 0:
        t_exit = min(t_exit, (max_b[1] - origin[1]) / direction[1] if direction[1] > 0 else (min_b[1] - origin[1]) / direction[1])
    if direction[2] != 0:
        t_exit = min(t_exit, (max_b[2] - origin[2]) / direction[2] if direction[2] > 0 else (min_b[2] - origin[2]) / direction[2])

    cells = []
    t = 0.0
    while t <= t_exit:
        step_t = min(t_max_x, t_max_y, t_max_z) - t
        if step_t < 0: step_t = 0
        cells.append(((ix, iy, iz), step_t))

        t = min(t_max_x, t_max_y, t_max_z)
        if t_max_x <= t_max_y and t_max_x <= t_max_z:
            ix += step_x
            t_max_x += t_delta_x
        elif t_max_y <= t_max_x and t_max_y <= t_max_z:
            iy += step_y
            t_max_y += t_delta_y
        else:
            iz += step_z
            t_max_z += t_delta_z

    return cells
```

**Parameters and Edge Cases**
- **Refinement Criteria**: Problem-specific criteria determine the contribution grid's resolution [S1, unofficial].
- **Memory**: The chunk-to-chunk strategy ensures only one chunk is stored in memory at a time, reducing memory requirements [S1, unofficial].
- **Load Balance**: Independent decomposition of source and contribution grids allows for better load balancing [S1, unofficial].
- **Precision**: Ray traversal uses standard slab stepping; floating-point precision limits may cause missed cells at grazing angles, requiring epsilon clamping [G].

## Subtopics

### [Direction-Dependent Integration](23351-direction-dependent-integration.md)
A parallel algorithm for computing direction-dependent integrals by decoupling source locations from the integration domain using a dual-grid structure. It solves the problem of efficiently evaluating radiative transfer or similar integrals in large-scale astronomical simulations where the source distribution and the medium properties differ in resolution or topology. Unlike monolithic ray-tracing methods, it partitions the contribution grid into chunks and processes them sequentially across MPI ranks, allowing each rank to accumulate partial contributions from all chunks. Choose when source and medium topologies differ significantly and coarse-grained MPI communication is preferred. See [Direction-Dependent Integration](23351-direction-dependent-integration.md).

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Reduced by the chunk-to-chunk strategy, which stores only one contribution chunk at a time [S1, unofficial].
- **Scalability**: Excellent scalability is achieved through efficient evaluation of direction-dependent integrals with regular, coarse-grained communication [S1, unofficial].
- **Strengths**: Improves computational efficiency and methodological generality, reduces memory requirements, and improves parallel performance by decoupling source and contribution domain decompositions [S1, unofficial].
- **Limitations**: Not given in the sources.

## Background
The framework is implemented in RAYTHEIA, a high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations [S1, unofficial]. It was developed to handle complex source distributions (e.g., Lagrangian particles) and improve upon traditional grid-based methods by decoupling emission and accumulation domains [S1, unofficial].

## Sources
[S1] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
