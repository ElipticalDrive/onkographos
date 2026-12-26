# Marching Cubes Job Scheduling
## Overview
Marching Cubes Job Scheduling partitions a 3D volume into spatial chunks and schedules the isosurface extraction workload for each chunk as an independent computational job [S1, unofficial]. It enables concurrent mesh generation for individual chunks within a voxel terrain system [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input**: A 3D volume of voxel data (`VoxelDataVolume<byte>`), an optional volume of voxel colors (`VoxelDataVolume<Color32>`), and an isovalue threshold (`Isolevel`) [S1, unofficial].
*   **Output**: A mesh defined by a list of vertices (`NativeArray<MeshingVertexData>`) and a list of triangle indices (`NativeArray<ushort>`) [S1, unofficial].

### Data Structures
The implementation uses specific data structures to manage parallel writes and job state [S1, unofficial].

**1. `MarchingCubesJob` Struct**
The job struct contains the following fields [S1, unofficial]:
*   `VoxelData`: `VoxelDataVolume<byte>` [S1, unofficial].
*   `VoxelColors`: `VoxelDataVolume<Color32>` [S1, unofficial].
*   `Isolevel`: `float` [S1, unofficial].
*   `VertexCountCounter`: `NativeCounter` [S1, unofficial].
*   `OutputVertices`: `NativeArray<MeshingVertexData>` [S1, unofficial].
*   `OutputTriangles`: `NativeArray<ushort>` [S1, unofficial].

**2. `NativeCounter`**
A thread-safe atomic counter used to allocate unique vertex indices in the global output buffer [S1, unofficial].

### Algorithm Steps
1.  **Chunk Data Retrieval**: For a given `chunkCoordinate`, retrieve the corresponding `VoxelDataVolume<byte>` and `VoxelDataVolume<Color32>` from the world storage [S1, unofficial]. If either retrieval fails, return `null` [S1, unofficial].
2.  **Buffer Allocation**: Calculate `voxelCount` as the product of chunk dimensions (`ChunkSize.x * ChunkSize.y * ChunkSize.z`) [S1, unofficial]. Calculate `maxLength` as `15 * voxelCount` [S1, unofficial]. Allocate `outputVertices` as `NativeArray<MeshingVertexData>` of size `maxLength` and `outputTriangles` as `NativeArray<ushort>` of size `maxLength`, both using `Allocator.TempJob` [S1, unofficial].
3.  **Job Initialization**: Initialize the `MarchingCubesJob` struct with `VoxelData`, `VoxelColors`, `Isolevel`, `VertexCountCounter`, `OutputVertices`, and `OutputTriangles` [S1, unofficial].
4.  **Job Scheduling**: Schedule the job using `marchingCubesJob.Schedule()` [S1, unofficial].
5.  **Return Handle**: Wrap the job handle and job data in `JobHandleWithData<IMesherJob>` and return it [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class AtomicCounter:
    def __init__(self):
        self.value = 0
    def increment(self):
        self.value += 1
        return self.value

class MarchingCubesJob:
    def __init__(self, voxel_data, voxel_colors, isolevel, vertex_count_counter, output_vertices, output_triangles):
        self.voxel_data = voxel_data
        self.voxel_colors = voxel_colors
        self.isolevel = isolevel
        self.vertex_count_counter = vertex_count_counter
        self.output_vertices = output_vertices
        self.output_triangles = output_triangles

    def schedule(self):
        self.execute()
        return {'completed': True}

    def execute(self):
        counter = self.vertex_count_counter
        vertices = self.output_vertices
        triangles = self.output_triangles
        isolevel = self.isolevel
        voxel_data = self.voxel_data

        # The actual Marching Cubes triangle generation algorithm is not provided in the sources.
        # Standard implementation iterates over all voxels in the chunk,
        # determines cube indices, and writes vertices/triangles to the output arrays.
        for z in range(len(voxel_data) - 1):
            for y in range(len(voxel_data[0]) - 1):
                for x in range(len(voxel_data[0][0]) - 1):
                    cube_index = 0
                    for k in range(8):
                        if voxel_data[z][y][x] > isolevel:
                            cube_index |= (1 << k)
                    # idx = counter.increment()
                    # vertices[idx] = compute_vertex(...)
                    # triangles.append(...)

def create_mesh(chunk_coordinate, world_settings):
    voxel_data = world_settings.get_voxel_data(chunk_coordinate)
    if voxel_data is None:
        return None
    voxel_colors = world_settings.get_voxel_colors(chunk_coordinate)
    if voxel_colors is None:
        voxel_colors = world_settings.get_default_colors()

    chunk_size = world_settings.chunk_size
    voxel_count = chunk_size.x * chunk_size.y * chunk_size.z
    max_length = 15 * voxel_count

    output_vertices = [None] * max_length
    output_triangles = [0] * max_length
    vertex_count_counter = AtomicCounter()

    job = MarchingCubesJob(voxel_data, voxel_colors, 0.5, vertex_count_counter, output_vertices, output_triangles)
    job_handle = job.schedule()
    return {'job_handle': job_handle, 'job': job, 'output_vertices': output_vertices, 'output_triangles': output_triangles}
```

### Parameters
*   **Isolevel**: The density threshold for surface extraction. Default value is 0.5f [S1, unofficial].
*   **maxLength Factor**: The multiplier for `voxelCount` to determine buffer size. A value of 15 is used [S1, unofficial].

### Edge Cases and Pitfalls
Not given in the sources.

## Subtopics

### [Load-Balanced Isosurfacing on Multi-GPU Clusters](17848-load-balanced-isosurfacing-on-multi-gpu-clusters.md)
This method efficiently distributes isosurfacing workloads across multiple GPUs in a cluster by using preprocessing to estimate the computational cost of volume blocks, maximizing load uniformity over a user-defined range of isovalues. It sets itself apart from naive round-robin assignment by using a linear cost heuristic derived from triangle counts and hardware profiling to ensure balanced work distribution. Choose this when processing large voxel terrains across distributed GPU clusters. It builds on [Marching Cubes Job Scheduling](4446-marching-cubes-job-scheduling.md) by providing the specific cost estimation and assignment algorithms required for multi-GPU clusters.

### Multi-Process Ground Truth Generation
This method orchestrates parallel processing of 3D models to generate ground truth data using multiple worker processes and a synchronization queue. It sets itself apart by distributing object names among workers based on an even distribution strategy and collecting results with a timeout mechanism. Choose this when generating parallel ground truth data for 3D models or point clouds. See Multi-Process Ground Truth Generation.

### Tandem Algorithm with Dumping
This method enhances the tandem algorithm by reducing the number of generated triangles through a dumping mechanism, specifically handling disconnected components to allow interactive exploration. It sets itself apart from the classical brute-force approach by drastically reducing triangle counts and filtering disconnected components based on geometric criteria like volume. Choose this when analyzing large seismic cubes for hydrocarbon exploration where interactive exploration of chaotic areas is required. See Tandem Algorithm with Dumping.

### Surface Rendering for Vectorial Volumes
This method adapts surface rendering for vectorial volumes by treating each classified material distribution as an independent volume to approximate surfaces with triangle meshes. It sets itself apart from direct vectorial iso-value extraction by converting material probabilities into independent scalar-like volumes in the [0, 1] range. Choose this when visualizing classified material information in spatially aligned volumes. See Surface Rendering for Vectorial Volumes.

### GPU-based Parallel MC Optimization
This method designs schemes to exploit parallel features of GPU hardware by optimizing geometry (vertex position, vertex distribution, triangle shape, and triangle normal) and topology (connectivity) aspects of a mesh. It sets itself apart from CPU-based approaches by demonstrating improved resultant mesh quality and accelerated isosurface extraction processes. Choose this when high-performance mesh optimization is required on GPU architectures. See GPU-based Parallel MC Optimization.

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in the Eldemarkki/Marching-Cubes-Terrain project using Unity's Job System for parallel mesh generation [S1, unofficial].

## Sources
[S1] Eldemarkki/Marching-Cubes-Terrain, https://github.com/Eldemarkki/Marching-Cubes-Terrain, fetched 2026-10-26 (unofficial)
[S2] czq142857/NDC, https://github.com/czq142857/NDC, fetched 2026-10-26 (unofficial)
[S3] Isosurface extraction and interpretation on very large datasets in geophysics, https://inria.hal.science/inria-00277070v1, fetched 2026-10-26
[S4] A Multi-Volume Visualization Framework for Spatial Aligned Volumes after 3D/3D Image Registration, https://doi.org/10.1109/ICISE.2009.77, fetched 2026-10-26
[S5] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
