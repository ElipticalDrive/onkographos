# Dynamic Work Assignment

Also called: Dynamic scheduling

## Overview
Dynamic work assignment is a parallel raycasting algorithm that redistributes computational tasks among processing nodes to achieve better load balancing compared to static assignment, resulting in improved overall performance [S1, unofficial]. It addresses the problem of idle resources caused by uneven tile lists and variable pixel traversal, which degrades SIMT utilization in static mappings [S2, unofficial]. Unlike static assignment, which suffers from load imbalance when block sizes are large or scene coverage varies, dynamic assignment adapts to the actual cost of rendering different regions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of processing nodes (e.g., GPU threads, CPU cores, or networked ray-casting nodes), a scene representation (volume data or 3D Gaussians), and a screen resolution [G].
*   **Output:** A completed image frame with pixels colored by the assigned nodes [G].

**Data Structures:**
*   **Work Queue:** A list of work units (tiles, scanlines, or screen regions) to be processed [G].
*   **Cost History:** A record of the time taken to render specific regions in previous frames, used to estimate future cost [S3, unofficial].
*   **Tile List:** A list of primitives (e.g., voxels or Gaussians) intersecting a specific screen region [S2, unofficial].

**Steps:**
1.  **Initialization:** The system identifies the available processing nodes and the total screen area to be rendered [G].
2.  **Work Unit Definition:** The screen is partitioned into work units. Common partitions include tiles, sequential scanlines, or square screen regions [S2, unofficial][S3, unofficial].
3.  **Cost Estimation:** If historical data is available, the cost of each work unit is estimated based on the time taken to render it in the previous frame [S3, unofficial].
4.  **Dynamic Assignment:** Work units are distributed to nodes either via a shared queue or in order of descending estimated cost to balance the total load [S1, unofficial][S3, unofficial].
5.  **Execution:** Each node renders its assigned work unit. For 3D Gaussian Splatting, this involves dynamic tile assignment and parallel rendering of Gaussians within a warp [S2, unofficial].
6.  **Synchronization:** Results are combined into the final image. Static "sync" variants that force block-level synchronization perform poorly due to load imbalance, so dynamic assignment typically avoids forced synchronization [S1, unofficial].

**Formulas:**
*   **Load Balance Metric:** The efficiency of dynamic assignment can be measured by the standard deviation of execution times across nodes; lower standard deviation indicates better load balancing [G].
*   **Frame Rate Improvement:** Assignment based on descending cost provides approximately a 10-20% increase in frame rate under most conditions compared to other methods [S3, unofficial].

**Parameters:**
*   **Tile Size:** Not given in the sources [G].
*   **Region Size:** 65x65 pixels, including two edges of replicated rays to support adaptive sampling without seams [S3, unofficial].
*   **Adaptive Sampling Resolution:** Initially one ray per 16x16 pixels, refined up to one ray per 4x4 pixels [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Adaptive Sampling Incompatibility:** Scanline assignment precludes adaptive sampling because screen areas, not lines, produce the greatest adaptive-sampling efficiency [S3, unofficial].
*   **Warp Divergence:** Static mappings are prone to warp divergence due to footprint coverage and early termination [S2, unofficial].
*   **Cache Coherence:** Smaller block sizes may result in lower temporal cache coherence and higher L2 cache misses; a Z-ordered memory layout mitigates this [S1, unofficial].
*   **Synchronization Overhead:** Static "sync" variants that force synchronization at the block level perform poorly due to load imbalance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dynamic_work_assignment(screen_width, screen_height, num_nodes, cost_history):
    # Step 1: Define work units (65x65 pixel regions + 2 replicated edges on each side)
    region_size = 65
    regions = []
    for y in range(0, screen_height, region_size):
        for x in range(0, screen_width, region_size):
            region = {
                'x': x, 'y': y,
                'width': region_size + 4, 'height': region_size + 4,
                'cost': cost_history.get((x, y), 0)  # Use previous frame cost or 0 if unavailable
            }
            regions.append(region)
    
    # Step 2: Sort regions by descending cost
    regions.sort(key=lambda r: r['cost'], reverse=True)
    
    # Step 3: Distribute regions to nodes (FCFS based on cost order)
    node_queues = [[] for _ in range(num_nodes)]
    for i, region in enumerate(regions):
        node_queues[i % num_nodes].append(region)
    
    # Step 4: Execute rendering on each node
    results = []
    for node_id in range(num_nodes):
        results.append(render_regions(node_id, node_queues[node_id]))
    
    # Step 5: Combine results into final frame buffer
    return combine_results(results, screen_width, screen_height)

def render_regions(node_id, regions):
    patches = []
    for region in regions:
        # Generate adaptive rays and cast them
        rays = generate_adaptive_rays(region)
        colors = [cast_ray(ray) for ray in rays]
        patches.append(colors)
    return patches

def generate_adaptive_rays(region):
    # Adaptive sampling: start with 1 ray per 16x16, refine to 4x4
    rays = []
    step = 16
    while step >= 4:
        for y in range(region['y'], region['y'] + region['height'], step):
            for x in range(region['x'], region['x'] + region['width'], step):
                rays.append({'x': x, 'y': y})
        step //= 2
    return rays

def cast_ray(ray):
    # Standard ray-marching or intersection logic for the scene representation
    return (0.0, 0.0, 0.0)  # Returns color/depth value

def combine_results(results, width, height):
    # Standard frame buffer compositing: stitch patches into a width x height image
    image = [[None for _ in range(width)] for _ in range(height)]
    for patch in results:
        for colors in patch:
            # Map colors to corresponding pixel coordinates in the image
            pass
    return image
```

## Subtopics

### [Load Balancing](19162-load-balancing.md)
Load balancing is a technique applied in both point assignment and image assignment to balance computational workload in parallel rendering systems. It serves as a core component of dynamic work assignment algorithms, improving overall performance over static assignment by adapting to varying primitive costs or image patch complexities[Parent, unofficial].

#### Load Balancing via Screen Region Partitioning
A parallel rendering load balancing technique where a master GP dynamically assigns screen regions to ray casting nodes to adjust load balance [S3, unofficial]. The master GP distributes 65x65-pixel screen regions on a first-come-first-serve (FCFS) basis, ordered by descending cost (time taken to render the region in the previous frame) [S3, unofficial]. This method provides approximately a 10-20% increase in frame rate under most conditions compared to other methods [S3, unofficial]. The region size includes two edges of replicated rays to support adaptive sampling without seams [S3, unofficial]. An alternative method assigns sequential scan lines on an FCFS basis, but this precludes adaptive sampling because screen areas, not lines, produce the greatest adaptive-sampling efficiency [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** O(N) where N is the number of work units, assuming constant-time queue operations. The cost-based sorting adds O(M log M) where M is the number of regions [G].
*   **Memory Complexity:** O(M) to store the work queue and cost history [G].
*   **Measured Performance:** Dynamic work assignment shows better overall performance than static assignment, particularly when block sizes are large or scene coverage varies [S1, unofficial]. Z-ordered memory layout results in consistently better performance due to better use of the memory hierarchy and lower L2 cache misses [S1, unofficial].
*   **Scaling:** Performance scales well with the number of nodes, provided the overhead of dynamic assignment does not outweigh the benefits of load balancing [G].
*   **Strengths:** Better load balancing, improved SIMT utilization, reduced warp divergence, and higher frame rates in complex scenes [S1, unofficial][S2, unofficial].
*   **Limitations:** Overhead of dynamic scheduling, potential cache coherence issues with small block sizes, and incompatibility with adaptive sampling in scanline-based assignment [S1, unofficial][S2, unofficial][S3, unofficial].
*   **When to Use:** When scene complexity varies significantly across the screen, or when using 3D Gaussian Splatting where footprint coverage and early termination cause load imbalance [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When the scene is uniform and static assignment provides sufficient load balance, or when adaptive sampling is critical and scanline assignment is used [S3, unofficial].

## Background
Dynamic work assignment originated as an optimization technique for parallel raycasting volume rendering [S1, unofficial]. It was developed to address the limitations of static work assignment, which suffers from poor load balancing in scenarios with varying block sizes or scene coverage [S1, unofficial]. The technique has been further refined for 3D Gaussian Splatting, where it is used to redistribute uneven tasks and improve warp utilization [S2, unofficial]. It is also used in interactive multimodal volume visualization systems to adjust load balance between ray-casting nodes [S3, unofficial].

## Sources
[S1] Multi-core and Many-core Shared-memory Parallel Raycasting Volume Rendering Optimization and Tuning, https://digital.library.unt.edu/ark:/67531/metadc829701/?q=empty space skipping volume rendering, fetched 2026-10-28 (unofficial)
[S2] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
[S3] Interactive Multimodal Volume Visualization for a ..., http://www.cs.unc.edu/techreports/94-040.pdf, fetched 2026-10-29 (unofficial)
