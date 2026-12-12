# SpatialHash3D

Also called: Uniform 3D Hash Grid

## Overview
SpatialHash3D is a spatial index structure using a uniform 3D hash grid to enable efficient nearest-neighbor and radius-based queries for static datasets, providing $O(1)$ cell lookup [S1, unofficial]. It partitions space into uniform cells to avoid scanning all samples for every voxel in large static datasets [S1, unofficial]. Unlike KD-trees or octrees, it offers a straightforward implementation with predictable performance for static data [S1, unofficial].

## How it works
**Inputs:**
- `points`: An array of 3D points, where each point has coordinates $(x, y, z)$ and an associated value [S1, unofficial].
- `cellSize`: The size of each cell in the hash grid, determining the granularity of the spatial partition [S1, unofficial].

**Outputs:**
- A hash table mapping cell indices to lists of points contained within those cells [S1, unofficial].
- Query results: A list of points within a specified radius or the $k$-nearest neighbors for a query point [S1, unofficial].

**Data Structures:**
- **Hash Table**: A dictionary or array where keys are integer cell indices and values are lists of points [S1, unofficial].
- **Cell Index**: An integer derived from the 3D coordinates of a point using a hash function [S1, unofficial].

**Steps:**
1. Build the grid by inserting sample points into cells based on their 3D coordinates [S1, unofficial].
2. To query, calculate the cell containing the query point and check neighboring cells within the search radius [S1, unofficial].
3. Return all points found within the radius, optionally capped to the $k$-nearest [S1, unofficial].

**Formulas:**
- Cell index calculation is not explicitly given in the sources [S1, unofficial].
- Distance calculation is standard Euclidean: $d_i = \sqrt{(x_q - x_i)^2 + (y_q - y_i)^2 + (z_q - z_i)^2}$ [G].

**Parameters:**
- `cellSize`: The size of each cell in the hash grid, determining the granularity of the spatial partition [S1, unofficial].

**Edge Cases and Pitfalls:**
- Empty-neighbor cases must be handled gracefully [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import heapq

class SpatialHash3D:
    def __init__(self, cell_size):
        self.cell_size = cell_size
        self.hash_table = {}  # Maps cell index to list of points

    def _get_cell_index(self, x, y, z):
        # Standard spatial hash: floor division for grid coords, then multiplicative hash [G]
        gx = math.floor(x / self.cell_size)
        gy = math.floor(y / self.cell_size)
        gz = math.floor(z / self.cell_size)
        h = (gx * 73856093) ^ (gy * 19349663) ^ (gz * 83492791)
        return h

    def build(self, points):
        self.hash_table = {}
        for point in points:
            x, y, z = point.coords
            cell_index = self._get_cell_index(x, y, z)
            if cell_index not in self.hash_table:
                self.hash_table[cell_index] = []
            self.hash_table[cell_index].append(point)

    def query_radius(self, x, y, z, radius):
        results = []
        gx, gy, gz = math.floor(x / self.cell_size), math.floor(y / self.cell_size), math.floor(z / self.cell_size)
        # Calculate bounding box of cells to check [G]
        cells_per_dim = math.ceil(radius / self.cell_size)
        for dx in range(-cells_per_dim, cells_per_dim + 1):
            for dy in range(-cells_per_dim, cells_per_dim + 1):
                for dz in range(-cells_per_dim, cells_per_dim + 1):
                    cx, cy, cz = gx + dx, gy + dy, gz + dz
                    cell_index = self._get_cell_index(cx, cy, cz)
                    if cell_index in self.hash_table:
                        for point in self.hash_table[cell_index]:
                            dist = math.sqrt((x - point.coords[0])**2 + (y - point.coords[1])**2 + (z - point.coords[2])**2)
                            if dist <= radius:
                                results.append(point)
        return results

    def query_k_nearest(self, x, y, z, k):
        # Use a max-heap to keep track of k nearest neighbors [G]
        heap = []
        for cell_index, points in self.hash_table.items():
            for point in points:
                dist = math.sqrt((x - point.coords[0])**2 + (y - point.coords[1])**2 + (z - point.coords[2])**2)
                if len(heap) < k:
                    heapq.heappush(heap, (-dist, point))
                elif dist < -heap[0][0]:
                    heapq.heapreplace(heap, (-dist, point))
        return [point for _, point in sorted(heap, key=lambda item: item[0])]
```

## Subtopics

### [Reprojected Spatial Hash Map Indices](5180-reprojected-spatial-hash-map-indices.md)
A temporal optimization that reuses indices from the previous frame to reduce latency and memory bandwidth costs. It is chosen when rendering dynamic scenes with high temporal coherence.

### [Perfect Spatial Hashing](8448-perfect-spatial-hashing.md)
Uses an injective map with a precomputed offset table to ensure zero hash collisions and maximize cache coherence. It is chosen when cache performance is critical and the dataset is static.

### [Hash Map-based Sparse Data Structure](18556-hash-map-based-sparse-data-structure.md)
A compact cell list sorted by Morton codes for SPH neighbor search, supporting variable cell sizes and adaptive resolutions. It is chosen for adaptive particle simulations where dense grids are memory-prohibitive.

## Operating characteristics
- **Time Complexity**: Building the grid is $O(n)$, where $n$ is the number of points [S1, unofficial]. Querying is $O(1)$ on average for cell lookup [S1, unofficial].
- **Memory Complexity**: $O(n)$ to store the points and the hash table [S1, unofficial].
- **Performance**: Predictable performance for static datasets [S1, unofficial].
- **Strengths**: Simple implementation, fast lookups for static data, and easy radius queries [S1, unofficial].
- **Limitations**: Designed for static datasets, requiring rebuilding if data changes frequently [S1, unofficial].
- **When to Use**: Static datasets where nearest-neighbor or radius queries are frequent [S1, unofficial].
- **When Not to Use**: Dynamic datasets where points are frequently added or removed [S1, unofficial].

## Background
SpatialHash3D is part of a 3D IDW interpolation pipeline for volume rendering, specifically designed for drill-hole sample data [S1, unofficial]. It is recommended for its simplicity and predictable performance compared to more complex structures like KD-trees or octrees [S1, unofficial].

## Sources
[S1] feat: 3D IDW interpolation volume and voxel visualisation, https://github.com/darkmine-oss/baselode/pull/50, fetched 2026-10-27 (unofficial)
