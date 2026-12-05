# Gridding Clusters


## Overview
Gridding Clusters is a method for constructing a Hierarchy of Uniform Grids (HUG) by partitioning sets of objects into uniform voxel grids based on cluster size [S1]. It solves the problem of efficiently organizing complex scenes for ray tracing by avoiding the memory explosion associated with projection-based subdivision parameters [S1]. It differs from its parent, the $N^{1/3}$ Rule, by applying the rule specifically to clusters formed by bottom-up filtering and clustering, and by defining the top-down construction of the hierarchy where the structure's form is determined by the pre-computed clusters rather than adaptive subdivision [S1].

## How it works
The method consists of two phases: determining grid resolution for individual clusters and constructing the hierarchical structure [S1].

### Cluster Grid Resolution
For a cluster containing $n$ objects, a uniform grid is constructed [S1].

1. **Standard Case**: The grid has $\sqrt[3]{n}$ subdivisions along each axis ($x, y, z$) [S1]. This results in exactly $n$ voxels (buckets) [S1]. Note: This does not guarantee $O(1)$ objects per bucket [S1].
   $$ n_x = n_y = n_z = \sqrt[3]{n} $$
   $$ \text{Total Voxels} = n_x \times n_y \times n_z = n $$

2. **Large Object Case**: If the cluster contains the largest object in the scene, the number of voxels is doubled to $2n$ to achieve substantial performance improvement [S1].
   $$ \text{Total Voxels} = 2n $$

3. **Pitfall Avoidance**: Do not use subdivision parameters based on the Lebesgue measure of overlapping projections [S1]. Specifically, avoid:
   $$ n_x = \frac{\lambda(\cup_{i=1..n} P_x(o_i))}{\text{avg length}} $$
   where $P_x$ is the projection of object $o_i$ on the $x$-axis and $\lambda$ is the Lebesgue measure (length) [S1]. For some sets of objects, this yields $n_x = n_y = n_z = O(n)$, resulting in $O(n^3)$ buckets and unusable memory costs [S1].

### HUG Construction
The hierarchy is built top-down across filter levels, but the structure is defined by bottom-up filtering and clustering [S1].

1. **World Cluster**: Create a single cluster named "World". Its bounding box contains all objects from the highest filter level and covers the bounding boxes of all lower-level clusters [S1].
2. **Top-Down Construction**: Iterate through filter levels from highest to lowest [S1].
3. **Recursive Insertion**: For each cluster at the current level, create its uniform grid and recursively insert this gridding into the hierarchy [S1].

#### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_HUG(clusters_by_level, world_cluster):
    # 1. Create the highest level cluster gridding and store its objects
    for cluster in clusters_by_level[0]:
        n = len(cluster.objects)
        subdivisions = int(round(n ** (1/3)))
        if cluster.contains_largest_object:
            subdivisions = int(round((2 * n) ** (1/3)))
        cluster.grid = create_uniform_grid(subdivisions, cluster.objects)
        world_cluster.children.append(cluster.grid)

    # 2. Iterate through remaining filter levels in decreasing order
    for level_idx in range(1, len(clusters_by_level)):
        for cluster in clusters_by_level[level_idx]:
            n = len(cluster.objects)
            subdivisions = int(round(n ** (1/3)))
            if cluster.contains_largest_object:
                subdivisions = int(round((2 * n) ** (1/3)))
            cluster.grid = create_uniform_grid(subdivisions, cluster.objects)
            insert_into_hierarchy(cluster.grid, world_cluster)

def create_uniform_grid(subdivisions, objects):
    """Allocate a uniform grid and store objects in buckets."""
    size = subdivisions ** 3
    grid = [None] * size
    for obj in objects:
        ix, iy, iz = map_to_bucket(obj.center, subdivisions)
        bucket_idx = ix * subdivisions**2 + iy * subdivisions + iz
        if grid[bucket_idx] is None:
            grid[bucket_idx] = []
        grid[bucket_idx].append(obj)
    return grid

def map_to_bucket(center, subdivisions):
    """Standard coordinate-to-bucket mapping [G]."""
    return (int(center[0] * subdivisions), int(center[1] * subdivisions), int(center[2] * subdivisions))

def insert_into_hierarchy(grid, parent):
    """Link grid to parent in the hierarchy [G]."""
    parent.children.append(grid)
```

## Subtopics

### Hierarchy of Uniform Grids (HUG) Construction
This is the overarching structure created by the Gridding Clusters method [S1]. It is a top-down hierarchy of uniform grids where the form is defined by bottom-up filtering and clustering, distinguishing it from top-down adaptive subdivision of recursive grids and octrees [S1]. The root is the "World" cluster [S1].

## Operating characteristics
- **Memory Complexity**: The standard rule uses $O(n)$ voxels for a cluster of $n$ objects [S1]. The alternative projection-based method can lead to $O(n^3)$ buckets, which is unusable [S1].
- **Performance**: Using $2n$ voxels for clusters with the largest object provides substantial improvement [S1].
- **Limitations**: The $\sqrt[3]{n}$ criterion does not guarantee $O(1)$ objects per bucket [S1]. Determining optimal $n_x, n_y, n_z$ remains an open problem [S1].

## Background
The method was introduced in the context of ray-tracing complex scenes to address the inefficiencies of existing spatial acceleration structures [S1]. It relies on a bottom-up filtering and clustering approach to define the hierarchy's form, contrasting with traditional top-down adaptive subdivision techniques [S1].

## Sources
[S1] Filtering, Clustering and Hierarchy Construction: a New Solution for Ray-Tracing Complex Scenes, https://doi.org/10.1111/1467-8659.1430371, fetched 2026-10-26
