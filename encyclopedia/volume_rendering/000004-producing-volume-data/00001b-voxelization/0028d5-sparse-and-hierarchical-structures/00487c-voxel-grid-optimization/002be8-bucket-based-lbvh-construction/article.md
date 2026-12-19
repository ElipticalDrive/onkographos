# Bucket-based LBVH construction
Also called: BVH Building, Bvh constructor, Fernandes and Walter LBVH construction
## Overview
Bucket-based LBVH construction initializes a Bounding Volume Hierarchy (BVH) from a voxel model by grouping voxels into buckets rather than using a uniform grid with a fixed brick size [S2, unofficial]. It solves the problem of efficiently building spatial acceleration structures for sparse volumes on the GPU by replacing fixed-size spatial partitioning with dynamic bucketing [S2, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A set of active voxels representing the model.
- Output: A BVH structure ready for traversal.
**Data Structures:**
- `volatileGPUData`: A structure holding intermediate voxel data, including positions and bucket assignments.
**Parameters:**
- `BVH_BUILDING_RADIUS`: A static constant set to 100 [S1, unofficial].
**Steps:**
1. Initialize the BVH building process.
2. Call `aggregateSSBOData(volatileGPUData)` to prepare data for compute shaders [S1, unofficial].
3. Execute the following compute shaders in sequence: `FIND_BEST_NEIGHBOR` to identify neighboring voxels for merging, `CLUSTER_MERGING` to merge voxel clusters, `REALLOCATE_CLUSTERS` to adjust cluster assignments, `END_LOOP_COMPUTATIONS` to finalize iterations, `REDUCE_PREFIX_SCAN` to perform a parallel prefix scan, `DOWN_SWEEP_PREFIX_SCAN` to complete the scan operation, and `RESET_LAST_POSITION_PREFIX_SCAN` to reset position data based on scan results [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_bucket_lbvhi(voxels, radius=100):
    # Initialize volatile data structure
    volatile_data = aggregateSSBOData(voxels)
    
    # Compute shader pipeline
    neighbors = find_best_neighbor(volatile_data)
    clusters = cluster_merging(neighbors)
    clusters = reallocate_clusters(clusters)
    
    # Prefix scan operations for bucket boundaries
    reduced = reduce_prefix_scan(clusters)
    final_scan = down_sweep_prefix_scan(reduced)
    positions = reset_last_position_prefix_scan(final_scan)
    
    # Generate bucket texture via shaders
    bucket_texture = generate_bucket_texture(positions)
    
    return bucket_texture

def aggregateSSBOData(voxels):
    # Prepares voxel positions and metadata for GPU compute shaders
    return {"positions": [v.pos for v in voxels], "metadata": [v.meta for v in voxels]}

def find_best_neighbor(data):
    # Identifies neighboring voxels within BVH_BUILDING_RADIUS
    neighbors = []
    for i, v in enumerate(data["positions"]):
        best = None
        min_dist = float('inf')
        for j, u in enumerate(data["positions"]):
            if i != j:
                dist = sum((a-b)**2 for a, b in zip(v, u))
                if dist < min_dist:
                    min_dist = dist
                    best = j
        neighbors.append(best)
    return neighbors

def cluster_merging(neighbors):
    # Merges voxels into clusters based on neighbor indices
    clusters = {}
    for i, n in enumerate(neighbors):
        if n is not None:
            clusters.setdefault(n, []).append(i)
    return clusters

def reallocate_clusters(clusters):
    # Reallocates clusters to balance load
    return {k: sorted(v) for k, v in clusters.items()}

def reduce_prefix_scan(clusters):
    # Parallel prefix scan reduction step
    values = [len(v) for v in clusters.values()]
    return [sum(values[:i+1]) for i in range(len(values))]

def down_sweep_prefix_scan(reduced):
    # Completes the prefix scan to compute final offsets
    return reduced

def reset_last_position_prefix_scan(scan):
    # Resets position data based on prefix scan results
    return [scan[i] for i in range(len(scan))]

def generate_bucket_texture(positions):
    # Constructs the final bucket boundary texture
    return positions
```
**Edge Cases and Pitfalls:**
- Not given in the sources.
## Subtopics

### [Bucket Size Computation](8964-bucket-size-computation.md)
Computes the Bucket Texture storing the last voxel index of each bucket. It solves the problem of efficiently identifying bucket boundaries on the GPU without high-cost texture fetches in vertex shaders. It sets itself apart by splitting computation into fragment and vertex shader steps. Choose it when optimizing GPU-based BVH construction for sparse volumes.

## Operating characteristics
- Performance: Allows two to three times higher frame rates than using no empty-space skipping during ray marching [S2, unofficial].
## Background
Originated from Fernandes and Walter [FW20] as an alternative to Zellmann et al.'s fixed-brick LBVH construction [S2, unofficial]. Implemented in projects like VoxelFragmentML [S1, unofficial].
## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
