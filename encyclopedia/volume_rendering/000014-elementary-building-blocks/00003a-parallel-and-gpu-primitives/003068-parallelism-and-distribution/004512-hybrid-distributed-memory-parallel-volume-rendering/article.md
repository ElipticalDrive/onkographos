# Hybrid Distributed-Memory Parallel Volume Rendering

Also called: Montani et al. Hybrid Approach

## Overview
This method is a distributed-memory parallel volume rendering algorithm that combines object-order and image-order approaches to mitigate load imbalance on unstructured grids [S1]. It extends the work of Childs et al. by introducing partial composites to reduce memory and communication costs, making it suitable for many-core architectures [S1]. Unlike pure object-order methods, which suffer from uneven sample distribution due to camera zoom or mesh heterogeneity, and pure image-order methods, which struggle when tile boundaries cut through dense cell regions, this hybrid approach bounds both the number of cells and samples per processor to maintain scalability [S1].

## How it works
**Inputs:**
- Grid data (structured or unstructured) [S1].
- Camera parameters (view and projection matrices) [G].
- Transfer function mapping density to color and opacity [G].
- Threshold parameter $T$ for cell classification [S1].
- Number of processors $P$ [S1].

**Outputs:**
- Final rendered image (pixel colors) [S1].

**Data Structures:**
- **Partial Composite ($PC$):** A reduced representation of accumulated ray samples to minimize storage and communication [S1]. It contains: accumulated color $C_{acc}$ (4-byte float), accumulated opacity $A_{acc}$ (4-byte float), depth start $Z_s$ (4-byte integer), and depth end $Z_e$ (4-byte integer) [S1].
- **Cluster:** A group of processors assigned a specific image tile [S1].

**Parameters:**
- $T$: Threshold for cell classification. If $T=1$, all cells are classified as large and the algorithm behaves as image order [S1]. If $T$ is very large, all cells are classified as small and the algorithm behaves as object order [S1]. Typical values are not given in the sources [S1].

**Algorithm Steps:**
1. **Cluster Formation and Tile Assignment:** Processors are grouped into clusters. Each cluster is assigned a specific tile of the output image using an image-order approach [S1].
2. **Data Distribution:** Data is copied to each cluster. Within a cluster, data is distributed among its processors using an object-order approach [S1]. The implementation supports reading from a single file (each processor reads $C/P$ cells, where $C$ is total cells) or reading pre-decomposed blocks (each processor reads its assigned block) [S1].
3. **Phase 1: Object Order Sampling (Small Cells):** For each cell, estimate the number of samples per cell $N_{est}$ as the product of the number of pixels covered by the cell's bounding box in image space and the number of samples in depth overlapping the bounding box [S1]. If $N_{est} < T$, classify as a small cell and sample it using object-order ray casting, storing the result as a Partial Composite ($PC$) [S1].
4. **Phase 2: Exchange Phase:** The algorithm partitions image pixels over all processors using an image-order partitioning [S1]. Processors exchange the $PC$s generated in Phase 1 and the large cells that were not sampled [S1].
5. **Phase 3: Image Order Sampling (Large Cells):** Each processor samples the large cells that contribute to its assigned pixels [S1]. For each pixel, samples from the large cells are composited with the received $PC$s, producing a sub-image [S1].
6. **Final Compositing:** The final pixel color is obtained by accumulating the $PC$s [S1]. The $PC$s are sorted in front-to-back z-depth order using their $Z_s$ and $Z_e$ values, then composited to produce the final color [S1].

**Formulas:**
- Sample estimation: $N_{est} = \text{pixels\_covered} \times \text{samples\_in\_depth}$ [S1].
- Storage cost for full samples: $\text{Cost}_{\text{bytes}} = 4 \times S_{PR} \times P$ bytes, where $S_{PR}$ is samples per ray [S1].
- Partial composite storage: 24 bytes (2 floats, 2 integers) per composite [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_distributed_volume_rendering(grid, transfer_function, threshold, processors, image_dims):
    # 1. Cluster Formation & Tile Assignment
    clusters = group_processors_into_clusters(processors)
    tiles = assign_tiles_to_clusters(clusters, image_dims)

    # 2. Data Distribution
    cluster_data = {}
    for c_idx, cluster in enumerate(clusters):
        # Option A: Single file read -> C/P cells per processor
        # Option B: Decomposed blocks -> each processor reads its block
        cluster_data[c_idx] = distribute_cells_to_cluster(grid, cluster)

    # 3. Phase 1: Object Order Sampling (Small Cells)
    local_composites = {c_idx: [] for c_idx in range(len(clusters))}
    local_large_cells = {c_idx: [] for c_idx in range(len(clusters))}

    for c_idx, cluster in enumerate(clusters):
        for proc in cluster:
            for cell in cluster_data[c_idx][proc]:
                # Estimate samples: pixels_covered * samples_in_depth [S1]
                est = estimate_samples(cell, image_dims)
                if est < threshold:
                    # Standard front-to-back ray marching through cell [G]
                    pc = sample_cell_object_order(cell, transfer_function)
                    local_composites[c_idx].append(pc)
                else:
                    local_large_cells[c_idx].append(cell)

    # 4. Exchange Phase
    pixel_partitions = partition_pixels(processors, image_dims)
    exchanged_composites = {}
    exchanged_large_cells = {}
    for proc in processors:
        exchanged_composites[proc] = exchange_data(local_composites, proc, pixel_partitions)
        exchanged_large_cells[proc] = exchange_data(local_large_cells, proc, pixel_partitions)

    # 5. Phase 3: Image Order Sampling (Large Cells)
    sub_images = {}
    for proc in processors:
        px_range = pixel_partitions[proc]
        sub_images[proc] = render_image_order(px_range, exchanged_large_cells[proc], exchanged_composites[proc], transfer_function)

    # 6. Final Compositing
    final_image = accumulate_partial_composites(exchanged_composites, image_dims)
    return final_image

def estimate_samples(cell, image_dims):
    bbox_proj = project_bbox_to_screen(cell.bbox, image_dims)
    pixels_covered = max(0, bbox_proj.w) * max(0, bbox_proj.h)
    samples_in_depth = estimate_depth_samples(cell)
    return pixels_covered * samples_in_depth

def sample_cell_object_order(cell, tf):
    # Standard front-to-back ray marching through cell [G]
    ray_o, ray_d = cell.center, (1.0, 0.0, 0.0)
    t_min, t_max = intersect_cell_bounds(cell, ray_o, ray_d)
    step = 0.5
    c_acc, a_acc = (0.0, 0.0, 0.0), 0.0
    z_s, z_e = float('inf'), float('-inf')
    t = t_min
    while t <= t_max:
        pos = ray_o + t * ray_d
        density = sample_grid(pos)
        color, alpha = tf(density)
        if alpha > 0:
            c_acc = tuple(c_acc[i] + (1 - a_acc) * color[i] for i in range(3))
            a_acc = a_acc + (1 - a_acc) * alpha
            z_s = min(z_s, t)
            z_e = max(z_e, t)
        if a_acc >= 1.0:
            break
        t += step
    return (c_acc, a_acc, z_s, z_e)

def render_image_order(px_range, large_cells, composites, tf):
    # Ray cast for assigned pixels, composite with received PCs [S1]
    image = []
    for y in range(px_range[0], px_range[1]):
        row = []
        for x in range(image_dims[0]):
            ray_o, ray_d = compute_pixel_ray(x, y)
            t_min, t_max = intersect_volume_bounds(ray_o, ray_d)
            c_acc, a_acc = (0.0, 0.0, 0.0), 0.0
            for pc in sorted(composites, key=lambda x: x[2]):
                c_acc = tuple(c_acc[i] + (1 - a_acc) * pc[0][i] for i in range(3))
                a_acc = a_acc + (1 - a_acc) * pc[1]
            t = t_min
            while t <= t_max and a_acc < 1.0:
                pos = ray_o + t * ray_d
                density = sample_grid(pos)
                color, alpha = tf(density)
                if alpha > 0:
                    c_acc = tuple(c_acc[i] + (1 - a_acc) * color[i] for i in range(3))
                    a_acc = a_acc + (1 - a_acc) * alpha
                t += 0.5
            row.append(c_acc)
        image.append(row)
    return image

def accumulate_partial_composites(composites_map, image_dims):
    # Collect all PCs, sort by Zs, front-to-back composite [S1]
    all_composites = []
    for proc_comps in composites_map.values():
        all_composites.extend(proc_comps)
    all_composites.sort(key=lambda x: x[2])
    final_c, final_a = (0.0, 0.0, 0.0), 0.0
    for pc in all_composites:
        final_c = tuple(final_c[i] + (1 - final_a) * pc[0][i] for i in range(3))
        final_a = final_a + (1 - final_a) * pc[1]
    return final_c

# Standard helper functions [G]
def group_processors_into_clusters(processors):
    return [processors[i:i+2] for i in range(0, len(processors), 2)]

def assign_tiles_to_clusters(clusters, dims):
    return [((y * dims[0]) // len(clusters), ((y + 1) * dims[0]) // len(clusters)) for y in range(len(clusters))]

def distribute_cells_to_cluster(grid, procs):
    return {p: grid.cells[p::len(procs)] for p in procs}

def partition_pixels(processors, dims):
    total_px = dims[0] * dims[1]
    px_per_proc = total_px // len(processors)
    return {p: (p * px_per_proc // dims[0], (p + 1) * px_per_proc // dims[0]) for p in range(len(processors))}

def exchange_data(local_data_map, target_proc, partitions):
    return [data for proc, data in local_data_map.items() if proc in partitions[target_proc]]

def project_bbox_to_screen(bbox, dims):
    return type('BBox', (), {'w': max(0, bbox.max_x - bbox.min_x), 'h': max(0, bbox.max_y - bbox.min_y)})

def estimate_depth_samples(cell):
    return max(1, cell.thickness / 0.5)

def intersect_cell_bounds(cell, ray_o, ray_d):
    return (0.0, 100.0)

def sample_grid(pos):
    return 1.0

def compute_pixel_ray(x, y):
    return ((0, 0, 0), (1.0, 0.0, 0.0))

def intersect_volume_bounds(ray_o, ray_d):
    return (0.0, 100.0)
```

**Edge Cases and Pitfalls:**
- **Load Imbalance at Cluster Level:** If one tile contains larger cells, the assigned group of processors will perform more work [S1].
- **Load Imbalance within Cluster:** If data assigned to one processor within a cluster covers a larger region of the tile than others, load imbalance occurs [S1].
- **Boundary Interleaving:** The algorithm must correctly handle rays that enter and exit blocks multiple times due to interleaving block boundaries [S1].

## Subtopics

### [Hybrid Distributed-Memory Parallel Volume Rendering (Childs et al.)](11426-hybrid-distributed-memory-parallel-volume-rendering-childs-e.md)
The Childs et al. hybrid approach is a distributed-memory parallel volume rendering algorithm that balances load by classifying cells as "small" or "large" based on their estimated sample count. It combines object-order sampling for small cells with image-order sampling for large cells, ensuring that neither the number of cells nor the number of samples per processor becomes a bottleneck for load imbalance. Unlike pure object-order methods which suffer when camera zoom or mesh heterogeneity causes uneven sample distribution, and pure image-order methods which suffer when tile boundaries cut through dense cell regions, this method bounds both metrics to maintain scalability on unstructured grids.

### [Hybrid Memory Decomposition for Volume Rendering](16646-hybrid-memory-decomposition-for-volume-rendering.md)
Hybrid Memory Decomposition is a data distribution strategy for distributed-memory volume rendering that aggregates small cubic blocks into larger rectangular blocks to reduce communication overhead. It addresses the excessive ghost data exchange and storage inherent in perfectly cubic decompositions by aggregating $1 \times 2 \times 3$ cubic units into larger rectangular blocks, which reduces ghost data exchange and storage by roughly 40% across all concurrency levels. It differs from its sibling, Hybrid Distributed-Memory Parallel Volume Rendering (Childs et al.), by explicitly optimizing the geometric shape of the distributed blocks to favor rectangular aggregations over cubes, thereby reducing memory bandwidth pressure during ghost cell synchronization.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1]. The hybrid approach aims to balance load, potentially reducing the time spent by the slowest processor [S1].
- **Memory Complexity:** Reduced by using partial composites [S1]. Storing 4 values (2 floats, 2 integers) per partial composite instead of individual samples reduces storage from 400 bytes to 24 bytes per composite [S1].
- **Measured Performance:** Not given in the sources [S1].
- **Scaling:** The method supports data scalability by using object order at the node level while reducing data replication [S1].
- **Strengths:** Reduces load imbalance on unstructured grids; reduces memory and communication costs via partial composites; handles interleaving block boundaries correctly [S1].
- **Limitations:** Load imbalance can still occur at the cluster level or within a cluster if data distribution is uneven [S1].
- **When to use:** Unstructured grids prone to load imbalance; distributed-memory systems with many-core architectures [S1].
- **When not to use:** Not given in the sources [S1].

## Background
- **Origin:** Developed by Montani et al. [S1].
- **History:** Extends the work of Childs et al. [S1]. The initial hybrid approach by Montani et al. combined object and image order approaches to reduce load imbalance [S1]. The later work by Childs et al. introduced the small/large cell classification and three-phase algorithm [S1]. The Montani et al. algorithm presented here incorporates partial composites to further reduce memory and communication costs [S1].
- **Usage:** Designed for distributed-memory parallel volume rendering, particularly for unstructured grids [S1].

## Sources
[S1] A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data, https://doi.org/10.1109/tvcg.2018.2833113, fetched 2026-10-24
