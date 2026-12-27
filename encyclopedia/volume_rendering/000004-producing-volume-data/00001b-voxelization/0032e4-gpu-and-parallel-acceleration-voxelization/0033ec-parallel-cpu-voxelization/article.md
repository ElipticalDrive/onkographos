# Parallel CPU Voxelization

Also called: Parallel Voxelization, ThreadPoolExecutor Voxelization

## Overview
Parallel CPU Voxelization is a multi-threaded method for converting polygonal meshes or point clouds into voxel grids, executed on the CPU rather than the GPU [S1, unofficial]. It serves as a fallback when CUDA devices are unavailable or incompatible, or when forced via command-line flags for small models where GPU overhead is unjustified [S1, unofficial]. It distinguishes itself from GPU-based siblings by utilizing Python's `ThreadPoolExecutor` to distribute workload across available CPU cores, avoiding the need for CUDA compilation or GPU memory management [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A mesh (e.g., `.ply`) or point cloud, and a target resolution $S$ (e.g., $256 \times 256 \times 256$) [S1, unofficial].
*   **Output:** A voxel grid stored in formats such as `.vox` (binary Morton-ordered) or `.obj` (solid mesh) [S1, unofficial].

**Data Structures**
The method partitions the voxelization task into worker items [S2, unofficial]. Each worker item is a dictionary containing voxel bounds `(x_start, x_end, y_start, y_end, z_start, z_end)` that define the sub-volume (chunk) assigned to the worker, along with grid indices `(i, j, k)` [S2, unofficial].

**Steps**
1.  **Initialization:** Determine if CPU execution is required. If a CUDA device is not detected (`cuda_ok` is false) or the `-cpu` flag is set, invoke the CPU voxelizer logic [S1, unofficial].
2.  **Task Generation:** Generate a list of worker items. Each item defines a bounding box $(x_{start}, x_{end}, y_{start}, y_{end}, z_{start}, z_{end})$ for a uniform grid partition [S2, unofficial].
3.  **Parallel Execution:** Use `ThreadPoolExecutor` to process these worker items concurrently [S2, unofficial].
4.  **Local Processing:** For each worker, identify points or mesh intersections within its specific range. For point clouds, this involves filtering points by dimension: `points_in_x_range`, `points_in_y_range`, and `points_in_z_range`, then intersecting the filtered sets [S2, unofficial]. For meshes, this step involves plane intersection tests against triangles within the chunk's bounds, computing distances such as $d_{xy\_e0} = (-1.0 \cdot \mathbf{n}_{xy\_e0} \cdot \mathbf{v}_{0,xy}) + \max(0.0, \text{unit}_x \cdot n_{xy\_e0,x}) + \max(0.0, \text{unit}_y \cdot n_{xy\_e0,y})$ [S1, unofficial].
5.  **Aggregation:** Combine results from all workers into the final voxel grid by assigning each chunk's local data to its corresponding slice in the global array [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor

def parallel_cpu_voxelize(points, resolution, chunk_size=64, force_cpu=False, has_cuda=True):
    # 1. Check execution path
    if not has_cuda or force_cpu:
        # 2. Generate worker items (uniform grid split)
        worker_items = []
        step = max(1, resolution // chunk_size)
        for i in range(0, resolution, step):
            for j in range(0, resolution, step):
                for k in range(0, resolution, step):
                    worker_items.append({
                        'i': i, 'j': j, 'k': k,
                        'x_start': i, 'x_end': min(i + step, resolution),
                        'y_start': j, 'y_end': min(j + step, resolution),
                        'z_start': k, 'z_end': min(k + step, resolution)
                    })

        max_workers = os.cpu_count()
        results = []

        # 3. Parallel execution
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_chunk, item, points) for item in worker_items]
            for f in futures:
                results.append(f.result())

        # 5. Aggregation
        final_grid = np.zeros((resolution, resolution, resolution), dtype=np.float32)
        for res in results:
            bounds = res['bounds']
            final_grid[bounds] = res['data']
        return final_grid
    else:
        raise RuntimeError("CPU voxelization not selected; GPU path taken.")

def process_chunk(item, points):
    # 4. Local processing
    x_start, x_end = item['x_start'], item['x_end']
    y_start, y_end = item['y_start'], item['y_end']
    z_start, z_end = item['z_start'], item['z_end']

    # Filter points by range (standard vectorized operation)
    mask_x = (points[:, 0] >= x_start) & (points[:, 0] < x_end)
    mask_y = (points[:, 1] >= y_start) & (points[:, 1] < y_end)
    mask_z = (points[:, 2] >= z_start) & (points[:, 2] < z_end)
    active_points = points[mask_x & mask_y & mask_z]

    # [G] Local voxelization logic (e.g., density accumulation or solid fill)
    local_grid = np.zeros((x_end - x_start, y_end - y_start, z_end - z_start), dtype=np.float32)
    for p in active_points:
        local_grid[p[0] - x_start, p[1] - y_start, p[2] - z_start] = 1.0

    return {'data': local_grid, 'bounds': (slice(x_start, x_end), slice(y_start, y_end), slice(z_start, z_end))}
```

**Parameters**
*   `max_workers`: Set to `os.cpu_count()` to utilize all available CPU cores [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Small Models:** For very small models, the overhead of thread creation and synchronization may make this method slower than single-threaded CPU or GPU execution [S1, unofficial].
*   **Precision:** Floating-point comparisons in range checks must handle boundary conditions carefully to avoid gaps or overlaps between chunks [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** No GPU required; portable; easy to implement in Python [S2, unofficial].
*   **Limitations:** Thread overhead for small models [S1, unofficial].
*   **When to Use:** When CUDA is unavailable, or for small models where GPU overhead is not worth it [S1, unofficial].

## Background
The method is part of the `cuda_voxelizer` project by Forceflow, which primarily targets GPU acceleration but includes a CPU fallback [S1, unofficial]. The parallelization strategy using `ThreadPoolExecutor` is documented in the `Point-Cloud-Voxelizer` repository by MasonAndrewHarrison [S2, unofficial].

## Sources
[S1] GitHub - Forceflow/cuda_voxelizer: CUDA Voxelizer to convert polygon ..., https://github.com/Forceflow/cuda_voxelizer, fetched 2026-10-27 (unofficial)
[S2] MasonAndrewHarrison/Point-Cloud-Voxelizer, https://github.com/MasonAndrewHarrison/Point-Cloud-Voxelizer, fetched 2026-10-27 (unofficial)
