# Online Image Rendering Placement

Also called: Image patch placement, Online placement of image rendering

## Overview
Online Image Rendering Placement is a per-iteration optimization step in distributed 3D Gaussian Splatting training that assigns image patches to GPUs to minimize inter-node communication and balance computational load [S1, unofficial]. Unlike offline graph partitioning which clusters both points and images for the entire dataset, this method dynamically determines rendering assignments for a small batch of images at each training iteration, adapting to the random selection of training views [S1, unofficial]. It distinguishes itself from sibling methods by operating on image patches rather than whole images, enabling finer-grained load balancing and reduced communication overhead in large-scale distributed setups [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: 
  - $N$: Number of GPUs in the cluster [S1, unofficial].
  - $B$: Number of image patches in the training batch (typically 16–64) [S1, unofficial].
  - $H \times W$: Resolution of each source image before patching [S1, unofficial].
  - $p$: Patch granularity factor (typically 2–8), dividing each image into $p^2$ patches of size $H_p \times W_p$ [S1, unofficial].
  - $\{G_i\}_{i=1}^{N_{pts}}$: 3D Gaussians partitioned across GPUs as per [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G].
- **Outputs**: 
  - $W$: A placement vector where $W_j$ denotes the GPU index assigned to render image patch $j$, for $j \in \{1, \dots, B\}$ [S1, unofficial].

**Data Structures**
- **Patch-GPU Access Pattern Matrix ($A$)**: A matrix of size $B \times N$ [S1, unofficial]. Entry $A_{j,k}$ stores the number of 3D Gaussian points required from GPU $k$ to render image patch $j$ [S1, unofficial].

**Numbered Steps**
1. **Frustum Culling**: At each training iteration, every GPU receives the entire batch of $B$ image patches [S1, unofficial]. Each GPU performs frustum culling against its locally stored subset of 3D Gaussians to determine which points are visible for each patch [S1, unofficial].
2. **Exchange Access Patterns**: All GPUs exchange their culling results to construct the global matrix $A$, where $A_{j,k}$ is the count of points needed from GPU $k$ for patch $j$ [S1, unofficial].
3. **Initial Placement via Linear Sum Assignment (LSA)**: Solve a Linear Sum Assignment problem to obtain an initial placement $W_{init}$ that minimizes total communication volume [S1, unofficial].
4. **Local Search Refinement**: Iteratively refine $W_{init}$ using a greedy steepest-ascent local search [S1, unofficial]. In each step, swap the GPU assignments of two image patches if it improves the relaxed objective function [S1, unofficial]. Continue until convergence or a time budget is exhausted [S1, unofficial].
5. **Hierarchical Assignment (Optional)**: If operating across multiple machines, first assign patches across machines, then assign a machine's patches among its local GPUs [S1, unofficial]. For intra-node assignment, set communication weight $\alpha$ to zero to prioritize load balancing over intra-node bandwidth [S1, unofficial].

**Formulas**
The optimization aims to minimize communication and balance loads [S1, unofficial]. The metrics for GPU $k$ are defined as:

$$
\text{send}_k = \sum_{j=1}^{B} [W_j \neq k] \cdot A_{j,k}
$$

$$
\text{recv}_k = \sum_{j=1}^{B} [W_j = k] \cdot \left( \sum_{i=1}^{N} A_{j,i} - A_{j,k} \right)
$$

$$
\text{comp}_k = \sum_{j=1}^{B} [W_j = k] \cdot \sum_{i=1}^{N} A_{j,i}
$$

Where $[P]$ is the indicator function returning 1 if predicate $P$ is true, and 0 otherwise [S1, unofficial].

The relaxed objective function used in local search to avoid plateaus caused by non-smooth max terms is:

$$
\text{Objective} = \beta \cdot \|\text{send}\|_p + \gamma \cdot \|\text{recv}\|_p + \delta \cdot \|\text{comp}\|_p
$$

Where $\|\text{send}\|_p = \left( \sum_{k=1}^{N} \text{send}_k^p \right)^{1/p}$, and similarly for $\|\text{recv}\|_p$ and $\|\text{comp}\|_p$ [S1, unofficial].

The full Integer Linear Programming (ILP) formulation includes constraints to ensure balanced assignment:

$$
\text{minimize } \alpha \cdot \sum_{j=1}^{B} \sum_{k=1}^{N} A_{j,k} \cdot [W_j \neq k] + \beta \cdot \max_k (\text{send}_k) + \gamma \cdot \max_k (\text{recv}_k) + \delta \cdot \max_k (\text{comp}_k)
$$

Subject to:
$$
\sum_{j=1}^{B} [W_j = k] = \frac{B}{N}, \quad \forall k \in \{1, \dots, N\}
$$

Configurable coefficients $\alpha, \beta, \gamma, \delta$ trade off total communication, send imbalance, receive imbalance, and compute imbalance, respectively [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time

def online_image_rendering_placement(Gaussians, batch_patches, N_gpus, p_norm, alpha, beta, gamma, delta, time_budget):
    """
    Gaussians: List of N_gpus lists, where each list contains the 3D Gaussians stored on that GPU.
    batch_patches: List of B image patches (each patch is H_p x W_p).
    N_gpus: Total number of GPUs.
    p_norm: Exponent for the relaxed p-norm objective (typically 2).
    alpha, beta, gamma, delta: Objective coefficients.
    time_budget: Max seconds for local search.
    """
    B = len(batch_patches)
    # Initialize access pattern matrix A of size B x N_gpus
    A = [[0] * N_gpus for _ in range(B)]
    
    # Step 1 & 2: Frustum culling and exchange
    # Each GPU performs culling on its local Gaussians for all patches
    # Then results are aggregated into A
    for gpu_id in range(N_gpus):
        local_gaussians = Gaussians[gpu_id]
        for patch_idx in range(B):
            patch = batch_patches[patch_idx]
            # Perform frustum culling to count visible points from local_gaussians for the patch [S1, unofficial]
            visible_count = 0  # Placeholder for actual culling logic [G]
            A[patch_idx][gpu_id] = visible_count
            
    # Step 3: Initial Placement via LSA
    # Minimize total communication: sum of A[j, k] for all j assigned to k != j's GPU
    # Solve Linear Sum Assignment using the Hungarian method [G]
    W_init = [0] * B  # Placeholder for LSA result [G]
    
    # Step 4: Local Search Refinement
    start_time = time.time()
    W = list(W_init)
    
    while time.time() - start_time < time_budget:
        improved = False
        # Greedy steepest-ascent: try swapping assignments of two patches
        for i in range(B):
            for j in range(i + 1, B):
                # Calculate current objective
                obj_current = compute_objective(W, A, N_gpus, p_norm, beta, gamma, delta)
                
                # Try swap
                W[i], W[j] = W[j], W[i]
                obj_new = compute_objective(W, A, N_gpus, p_norm, beta, gamma, delta)
                
                if obj_new < obj_current:
                    improved = True
                    # Keep swap
                else:
                    # Revert swap
                    W[i], W[j] = W[j], W[i]
                    
        if not improved:
            break
            
    return W

def compute_objective(W, A, N_gpus, p_norm, beta, gamma, delta):
    send = [0] * N_gpus
    recv = [0] * N_gpus
    comp = [0] * N_gpus
    
    for k in range(N_gpus):
        for j in range(len(W)):
            gpu_assigned = W[j]
            points_needed_from_k = A[j][k]
            total_points_for_patch_j = sum(A[j])
            
            if gpu_assigned != k:
                send[k] += points_needed_from_k
            else:
                recv[k] += (total_points_for_patch_j - points_needed_from_k)
                comp[k] += total_points_for_patch_j
                
    # Relaxed objective using p-norm
    send_norm = (sum(s**p_norm for s in send))**(1/p_norm)
    recv_norm = (sum(r**p_norm for r in recv))**(1/p_norm)
    comp_norm = (sum(c**p_norm for c in comp))**(1/p_norm)
    
    return beta * send_norm + gamma * recv_norm + delta * comp_norm
```

**Edge Cases and Pitfalls**
- **ILP Solver Speed**: Standard ILP solvers like Gurobi are too slow and unpredictable for online optimization per iteration; thus, the LSA + local search heuristic is required [S1, unofficial].
- **Precision**: The use of p-norms in the relaxed objective avoids plateaus caused by non-smooth max terms in the original ILP formulation [S1, unofficial].
- **Boundary Conditions**: The constraint that each GPU must be assigned exactly $B/N$ images simplifies system development using MPI but may not always be optimal for load balancing if compute intensity varies wildly [S1, unofficial].

## Subtopics

### BlitzGS
A method focused on accelerating rendering through optimized data structures and kernel fusion rather than dynamic placement [15088-blitzgs.md]. Choose it when kernel efficiency is the primary bottleneck and static data layouts suffice [G].

### GS-Cache Inference Framework
Focuses on caching strategies for inference speedup rather than training-time placement [15588-gs-cache-inference-framework.md]. Choose it for deployment scenarios where repeated view synthesis dominates latency [G].

### Distributed 3D Gaussian Splatting
A broader category of distributed rendering that often uses static partitioning or different strategies [16979-distributed-3d-gaussian-splatting.md]. Choose it when training scales to thousands of GPUs and coarse-grained sharding is acceptable [G].

### Distributed Batched Rendering Loop
Focuses on the execution loop structure for distributed rendering [18495-distributed-batched-rendering-loop.md]. Choose it when overlapping communication and computation requires explicit loop scheduling [G].

### Grendel
A distributed system for large-scale Gaussian Splatting that potentially uses different placement or partitioning strategies [19770-grendel.md]. Choose it for massive-scale reconstruction pipelines requiring robust fault tolerance [G].

## Operating characteristics
- **Time Complexity**: The Linear Sum Assignment (LSA) step has a time complexity of $O(B^3)$ using the Hungarian method, where $B$ is the batch size [S1, unofficial]. The local search step's complexity depends on the number of swaps and the time budget, but is designed to be fast for online use [S1, unofficial].
- **Memory Complexity**: Requires storing the access pattern matrix $A$ of size $B \times N$, which is small compared to the Gaussian data [S1, unofficial].
- **Measured Performance**: Using finer-granularity patches ($p=2-8$) reduces communication and improves load balance compared to whole-image assignment, especially for small batch sizes (16–64) typical in PBDR training [S1, unofficial].
- **Strengths**: Adapts to random batch selection; reduces communication volume; balances load across GPUs [S1, unofficial].
- **Limitations**: Requires communication of culling results at every iteration; heuristic may not find global optimum; hierarchical assignment adds complexity [S1, unofficial].
- **When to Use**: Large-scale distributed training of 3D Gaussian Splatting where communication overhead and load imbalance are bottlenecks [S1, unofficial].
- **When Not to Use**: Small-scale setups with few GPUs where communication is negligible; inference-only scenarios where static placement suffices [G].

## Background
The method was introduced in the paper "Scaling Point-based Differentiable Rendering for Large-scale Reconstruction" (Gaian) [S1, unofficial]. It addresses the challenge of scaling 3D Gaussian Splatting training to large datasets and many GPUs, where naive data parallelism leads to high communication costs and load imbalance [S1, unofficial]. The approach builds on the shared principles of distributed training and sharding [15108-distributed-training-and-sharding.md], specifically leveraging the rendering implementation details from [21069-rendering-implementation-and-acceleration.md] [G].

## Sources
[S1] Scaling Point-based Differentiable Rendering for Large-scale Reconstruction, https://doi.org/10.48550/arxiv.2512.20017, fetched 2026-10-26 (unofficial)
