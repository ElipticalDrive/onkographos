# Bundle Parallelisation

Also called: GPU Integration Optimization, Ray Compaction and Sorting Optimization

## Overview
Bundle Parallelisation is a parallelization scheme for Coherent Grid Traversal (CGT) where bundles of rays are distributed to processing elements for concurrent execution [S2, unofficial]. It solves the problem of utilizing multi-core CPUs and GPUs to accelerate the ray marching process by treating independent ray bundles as parallel tasks [S2, unofficial]. It sets itself apart from its siblings by being trivially implementable on CPUs via simple threading directives, while on GPUs it employs a specialized three-kernel pipeline (rectification, sorting, integration) to manage memory coalescing and instruction divergence [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of ray bundles defined by their entry points, directions, and traversal bounds within the volume grid [G].
*   **Output:** The final composited color and opacity for each pixel [G].

**Data Structures:**
*   **Ray Bundles:** Groups of rays sharing similar spatial coherence [G].
*   **Shadow Map/Depth Map:** Used for visibility prefiltering [S3].
*   **Partial Sum Trees:** Stored in global memory for integration [S3].

**Steps:**
1.  **Rectification (GPU only):** Perform a straightforward data-parallel operation on the depth and shadow maps using one thread per output pixel [S3].
2.  **Sorting and Prefiltering:** Combine visibility prefiltering and sorting into a single kernel [S3]. Coalesce groups of 4 rays to improve memory access patterns [S3]. Allocate one block of 32 threads per slice [S3]. Use a modified GPU radix sort that coalesces rays with similar depths as it walks over the input shadow map [S3].
3.  **Integration:** Assign one thread per slice because partial sum trees are too large to fit into shared memory on current hardware [S3]. Store the partial sum trees in global memory [S3]. Execute the inner loop using the `while-if-if` strategy from Aila and Laine [2009] for `UPDATE-TREE` and `QUERY-TREE` operations [S3]. This strategy reduces instruction divergence, ensuring that at least half the threads in a warp perform useful work [S3].

**Pseudocode (CPU/OpenMP):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Distribute bundles to processing elements
# Requires minimal code (1 line of OpenMP directive)
for bundle in bundles:
    for ray in bundle.rays:
        march_ray(ray)
```

**Pseudocode (GPU CUDA):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def kernel_rectification(depth_map, shadow_map):
    # One thread per output pixel
    x, y = get_thread_index()
    depth_map[x, y] = compute_depth(x, y)
    shadow_map[x, y] = compute_shadow(x, y)

def kernel_sorting_and_prefiltering(rays, shadow_map):
    # Allocate one block of 32 threads per slice
    # Coalesce groups of 4 rays
    # Modified GPU radix sort coalescing rays with similar depths
    sorted_rays = radix_sort(rays, key=lambda r: r.depth)
    return prefilter_visibility(sorted_rays, shadow_map)

def kernel_integration(rays, partial_sum_trees):
    # One thread per slice
    # Trees stored in global memory
    slice_id = get_thread_index()
    tree = partial_sum_trees[slice_id]
    # while-if-if strategy to reduce divergence
    while not all_rays_finished(rays):
        if thread_has_work(rays):
            update_tree(tree, rays)
            query_tree(tree, rays)

def get_thread_index():
    # Standard CUDA thread indexing
    return (blockIdx.x * blockDim.x) + threadIdx.y

def compute_depth(x, y):
    # Standard depth buffer read
    pass # Not given in the sources.

def compute_shadow(x, y):
    # Standard shadow map read
    pass # Not given in the sources.

def radix_sort(rays, key):
    # Standard parallel radix sort implementation
    pass # Not given in the sources.

def prefilter_visibility(sorted_rays, shadow_map):
    # Discard rays occluded by geometry
    pass # Not given in the sources.

def march_ray(ray):
    # Standard CGT traversal and compositing
    pass # Not given in the sources.

def all_rays_finished(rays):
    return all(ray.finished for ray in rays)

def thread_has_work(rays):
    return any(not ray.finished for ray in rays)

def update_tree(tree, rays):
    # Accumulate partial sums for active rays
    pass # Not given in the sources.

def query_tree(tree, rays):
    # Retrieve accumulated values for compositing
    pass # Not given in the sources.
```

**Parameters:**
*   **Block Size:** 32 threads per slice (GPU) [S3].
*   **Ray Grouping:** Groups of 4 rays for coalescing (GPU) [S3].

**Edge Cases and Pitfalls:**
*   **Redundant Fetches:** Some blocks may be fetched multiple times from neighbouring bundles [S1, unofficial][S2, unofficial].
*   **Memory Constraints:** Partial sum trees cannot fit in shared memory, necessitating global memory storage [S3].

## Subtopics

### [Wavefront Buffering and Polling](21369-wavefront-buffering-and-polling.md)
A communication strategy for distributed memory systems that manages ray segment transfers to enable merging and early termination. It differs by focusing on inter-processor synchronization and deadlock avoidance rather than intra-node parallelization. It is chosen when rendering across multiple networked nodes requires asynchronous communication to prevent pipeline stalls.

## Operating characteristics
*   **Complexity:** The method is described as "trivial" to implement on CPUs [S2, unofficial]. On GPUs, it involves three distinct kernels, adding overhead but enabling high parallelism [S3].
*   **Performance:** The GPU implementation is tuned to use the smallest number of samples for visually equal quality [S3]. In comparative tests, the method achieved significant speedups (e.g., 4.8 seconds vs. 9.9 seconds for brute force around the epipole in the SIBENIK scene) [S3].
*   **Strengths:** High parallelism on both CPUs and GPUs; effective use of GPU memory coalescing and warp-level parallelism [S3].
*   **Limitations:** Potential for redundant block fetches from neighbouring bundles [S1, unofficial][S2, unofficial]; requires careful management of global memory for partial sum trees [S3].

## Background
Bundle Parallelisation is a technique developed within the context of Coherent Grid Traversal algorithms for volume rendering [S2, unofficial]. The approach has been implemented on both x86 CPUs using OpenMP [S1, unofficial][S2, unofficial] and GPUs using CUDA [S3].

## Sources
[S1] PPT - A Coherent Grid Traversal Algorithm for Volume Rendering PowerPoint Presentation - ID:991792, https://slideserve.com/kineta/a-coherent-grid-traversal-algorithm-for-volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-24 (unofficial)
[S2] A Coherent Grid Traversal Algorithm for Volume Rendering, https://www.slideserve.com/iliana-house/a-coherent-grid-traversal-algorithm-for-volume-rendering, fetched 2026-10-26 (unofficial)
[S3] A hierarchical volumetric shadow algorithm for single scattering, https://doi.org/10.1145/1866158.1866200, fetched 2026-11-03
