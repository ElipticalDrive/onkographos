# Cache-Less Memory (CLM)

Also called: CLM (Cache-Less Memory)

## Overview
Cache-Less Memory (CLM) is a system design that enables the training and rendering of large or highly detailed 3D Gaussian Splatting scenes on a single consumer-grade GPU by offloading Gaussian parameters and optimizer computation to the CPU [S1]. It solves the problem of GPU memory exhaustion in large-scene training by leveraging sparsity and spatial locality to minimize the overhead of GPU-CPU communication [S1]. Unlike sibling methods that rely on cache-based lazy management or multi-GPU sharding, CLM specifically exploits the fact that frustum culling requires only a small subset of Gaussian attributes, allowing the rest of the data to reside on the CPU while maintaining high throughput through microbatch pipelining and precise caching [S1].

## How it works
**Inputs and Outputs:** The method takes a batch of training images/views and initial Gaussian parameters as input, and outputs updated Gaussian parameters, optimizer states, and rendered images with computed loss [S1].

**Data Structures:** Gaussian attributes are split into two sets based on culling necessity [S1]. Selection-critical attributes (position, rotation, scale) are stored in GPU memory for all $N$ Gaussians and are never swapped out [S1]. Non-critical attributes (color, opacity) are stored in CPU memory and loaded only when required [S1]. Selection-critical attributes constitute less than 20% (10 out of 59 floats) of a Gaussian's memory footprint [S1].

**Numbered Steps:**
1. **Attribute-Wise Offload and Culling:** Frustum culling is performed on the GPU using only the selection-critical attributes stored in GPU memory [S1]. A Gaussian is considered in-frustum if the intersection between the view frustum and the Gaussian's ellipsoid (derived from scale and rotation) is within 3 standard deviations ($3\sigma$) of the Gaussian's distribution [S1]. This check does not depend on color or opacity [S1].
2. **Microbatch Pipelining:** The training batch is divided into microbatches, where each microbatch consists of a single image [S1]. The forward pass for microbatch $i+1$ starts as soon as the backward pass for microbatch $i$ completes [S1]. This overlaps communication for one microbatch with computation for another, hiding communication overhead [S1]. Double-buffering is used to ensure safe overlap, with memory overhead independent of scene and batch size [S1].
3. **Precise Gaussian Caching:** To reduce data transfer, CLM exploits spatial locality between consecutive microbatches [S1]. Let $S_i$ be the set of in-frustum Gaussians for microbatch $i$ [S1]. When loading Gaussians for microbatch $i+1$, CLM copies the intersecting Gaussians ($S_i \cap S_{i+1}$) from microbatch $i$'s GPU tensors instead of loading them from CPU memory [S1]. Only Gaussians in $S_{i+1} \setminus S_i$ are loaded from CPU memory [S1].
4. **Gradient Caching:** After microbatch $i$ finishes, gradients are handled as follows: gradients for Gaussians in $S_i \setminus S_{i+1}$ are transferred to the CPU [S1]. Gradients for Gaussians in $S_i \cap S_{i+1}$ are copied into microbatch $i+1$'s gradient buffer to be accumulated, avoiding redundant transfers [S1].
5. **Overlapped CPU Adam:** The Adam optimizer updates for Gaussians that were last updated by a microbatch are performed on the CPU, overlapping with the forward/backward GPU computation of subsequent microbatches [S1].
6. **Pipeline Order Optimization:** Microbatches are scheduled to maximize spatial locality (overlap) between consecutive microbatches [S1]. This is formulated as a Traveling Salesman Problem (TSP) where nodes are microbatches and the distance between microbatches $i$ and $j$ is the symmetric difference $|S_i \oplus S_j|$ [S1]. A stochastic local search with a greedy heuristic is used to find the schedule [S1].

**Formulas:**
- $S_i$: Set of in-frustum Gaussian indices for microbatch $i$ [S1].
- Culling condition: Intersection within $3\sigma$ of the Gaussian's distribution [S1].
- Scheduling distance: $d(i,j) = |S_i \oplus S_j|$ [S1].

**Parameters:**
- $\sigma_{\text{threshold}} = 3$ standard deviations for frustum culling [S1].
- Microbatch size = 1 image [S1].

**Edge Cases and Pitfalls:**
- Precision in symmetric difference calculations for large $N$ can cause scheduling suboptimality if set operations lose fidelity [G].
- Poor spatial locality between consecutive microbatches increases CPU-GPU transfer volume, potentially stalling the pipeline [G].
- Degenerate frustum intersections (e.g., grazing planes) require robust epsilon handling in the culling kernel to avoid flickering or missed Gaussians [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# CLM Training Loop
# Data structures (exact layouts per [S1]):
#   gpu_selection_attrs: (N, 10) float array on GPU [position(3), rotation(4), scale(3)]
#   cpu_non_critical_attrs: (N, 49) float array on CPU [color(27), opacity(1), spherical_harmonics(21)]
#   cpu_optimizer_state: dict mapping index to Adam moment arrays on CPU
#   gpu_gradients: (N, 59) float array on GPU
#   gpu_non_critical_attrs: (N, 49) float array on GPU
#   batch: list of training views
#   sigma_threshold: 3.0

def run_clm_training(batch, N, gpu_selection_attrs, cpu_non_critical_attrs, cpu_optimizer_state):
    # Initialize GPU buffers
    gpu_non_critical_attrs = [[0.0] * 49 for _ in range(N)]
    gpu_gradients = [[0.0] * 59 for _ in range(N)]

    scheduled_batch = optimize_schedule(batch)
    prev_S = None
    prev_gpu_gradients = None

    for i, microbatch in enumerate(scheduled_batch):
        # 1. Frustum culling on GPU using only selection-critical attributes
        S_i = frustum_cull_gpu(gpu_selection_attrs, microbatch.camera, sigma_threshold)

        # 2. Precise Gaussian Caching & 3. Gradient Caching
        if prev_S is not None:
            leaving = prev_S - S_i
            entering = S_i - prev_S
            intersecting = prev_S & S_i

            # Transfer gradients for leaving Gaussians to CPU
            if prev_gpu_gradients is not None:
                for idx in leaving:
                    cpu_optimizer_state[idx].gradients = prev_gpu_gradients[idx]
                    prev_gpu_gradients[idx] = [0.0] * 59

            # Copy gradients for intersecting Gaussians to current buffer for accumulation
            if prev_gpu_gradients is not None:
                for idx in intersecting:
                    gpu_gradients[idx] = prev_gpu_gradients[idx]

            # Load non-critical attributes for entering Gaussians from CPU
            for idx in entering:
                gpu_non_critical_attrs[idx] = cpu_non_critical_attrs[idx]
        else:
            # First microbatch: load all required non-critical attributes
            for idx in S_i:
                gpu_non_critical_attrs[idx] = cpu_non_critical_attrs[idx]

        # 4. Forward and Backward Pass
        # Compute loss and gradients for Gaussians in S_i (standard 3DGS rasterization and autograd) [G]
        loss, current_gradients = compute_forward_backward(microbatch, gpu_selection_attrs, gpu_non_critical_attrs)

        # 5. Overlapped CPU Adam
        # Update optimizer state on CPU for Gaussians in S_i
        update_optimizer_cpu(S_i, current_gradients, cpu_optimizer_state)

        # 6. Prepare for next iteration
        prev_S = S_i
        prev_gpu_gradients = current_gradients

def frustum_cull_gpu(selection_attrs, camera, sigma_threshold):
    """Returns set of indices for Gaussians within sigma_threshold standard deviations of the Gaussian's distribution."""
    # Standard GPU kernel: compute ellipsoid from scale/rotation, intersect with frustum planes,
    # return indices where intersection is within 3 standard deviations of the Gaussian's distribution [S1]
    return set()

def compute_forward_backward(microbatch, selection_attrs, non_critical_attrs):
    """Computes rasterization loss and gradients for active Gaussians."""
    # Standard 3DGS forward rasterization and backward pass [G]
    return 0.0, None

def update_optimizer_cpu(indices, gradients, optimizer_state):
    """Performs Adam optimizer update on CPU for specified indices."""
    # Standard Adam step: update first and second moment estimates, apply parameter update [G]
    pass

def optimize_schedule(batch):
    """Solves TSP with distance = |S_i XOR S_j| using stochastic local search with greedy heuristic [S1]."""
    # Compute pairwise symmetric differences of working sets, run stochastic local search
    # to find Hamiltonian path maximizing overlap [S1]
    return batch
```

## Subtopics

### CPU–GPU tiering
A data placement strategy for scenes exceeding GPU capacity, keeping geometric data for culling on the GPU and attributes/optimizer arrays on the CPU [S2, unofficial]. CLM implements this by using microbatching, prefetching, and caching to coordinate CPU–GPU transfers [S2, unofficial]. Other methods in this family, such as GS-Scale, coordinate transfers through parameter forwarding and deferred updates, while TideGS uses SSD storage to load the working set onto the GPU, overlapping prefetch, computation, and writeback [S2, unofficial].

## Operating characteristics
CLM allows training on a single consumer-grade GPU, significantly reducing hardware requirements compared to multi-GPU setups [S1]. The memory overhead of double-buffering for pipelining is independent of scene and batch size [S1]. By offloading non-critical attributes and optimizer computation to the CPU, CLM reduces GPU memory pressure, enabling the handling of scenes with millions of Gaussians that would otherwise exceed VRAM limits [S1]. The use of microbatch pipelining overlaps communication with computation, effectively hiding CPU-GPU transfer latency [S1]. However, the method relies on the assumption that selection-critical attributes fit in GPU memory, which is true as they constitute less than 20% of the Gaussian footprint [S1].

## Background
CLM was introduced in the paper "CLM: Removing the GPU Memory Barrier for 3D Gaussian Splatting" [S1]. It addresses the scalability issues of 3D Gaussian Splatting training, which traditionally requires significant GPU memory for large scenes [S1]. The design is built on CUDA but is agnostic to the rendering backend and can be ported to Vulkan [S1]. It extends effective GPU memory capacity by offloading Gaussian parameters and optimizer computation to the CPU, leveraging sparsity and spatial locality to reduce communication overhead [S1].

## Sources
[S1] CLM: Removing the GPU Memory Barrier for 3D Gaussian Splatting, https://doi.org/10.1145/3779212.3790140, fetched 2026-10-31
[S2] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
