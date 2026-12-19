# Mesh Build Scheduling and Application

Also called: Job Scheduling, MeshBuildScheduler

## Overview
A scheduler that manages the lifecycle of mesh building jobs, handling job submission, completion, and the application of generated mesh data to Unity Mesh objects, including pool management for mesh instances [S1, unofficial]. It explicitly handles the synchronization between asynchronous Unity Job System execution and the synchronous Unity Mesh API, mapping generated geometry to persistent mesh objects via a chunk pool [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `VloxySettings` (configuration), `ChunkManager` (access to voxel data), `ChunkPool` (mesh object management), and a list of chunk positions to build (`jobs`) [S1, unofficial].
*   **Outputs:** Updated Unity `Mesh` objects associated with the chunk positions, ready for rendering [S1, unofficial].

**Data Structures:**
*   `VertexParams`: A structure containing 6 descriptors defining vertex layout [S1, unofficial].
*   `_Results`: A hash map mapping chunk positions to mesh indices or IDs [S1, unofficial].
*   `_Jobs`: A `NativeList` storing the positions of chunks to be processed [S1, unofficial].
*   `_MeshDataArray`: A writable array of mesh data allocated for the job batch [S1, unofficial].
*   `_Handle`: A job handle tracking the asynchronous execution state [S1, unofficial].
*   `IsReady`: A boolean flag indicating scheduler readiness [S1, unofficial].

**Parameters:**
*   `DrawDistance`: Determines the capacity of the `_Results` hash map [S1, unofficial]. The size is calculated as `settings.Chunk.DrawDistance.CubedSize()` [S1, unofficial].

**Steps:**
1.  **Initialization:** Initialize `MeshBuildScheduler` with `VloxySettings`, `ChunkManager`, and `ChunkPool` [S1, unofficial]. Allocate `VertexParams` with 6 descriptors [S1, unofficial]. Allocate `_Results` hash map with size `settings.Chunk.DrawDistance.CubedSize()` [S1, unofficial].
2.  **Job Submission (`Start(jobs)`):** Set `IsReady = false` [S1, unofficial]. Get `ChunkAccessor` from `ChunkManager` for the provided list of jobs [S1, unofficial]. Add job positions to `_Jobs` NativeList [S1, unofficial]. Allocate writable mesh data: `_MeshDataArray = UnityEngine.Mesh.AllocateWritableMeshData(_Jobs.Length)` [S1, unofficial]. Construct `MeshBuildJob` with `Accessor`, `ChunkSize`, `Jobs`, `VertexParams`, `MeshDataArray`, and a parallel writer for `Results` (`_Results.AsParallelWriter()`) [S1, unofficial]. Schedule the job: `_Handle = job.Schedule(_Jobs.Length, 1)` [S1, unofficial].
3.  **Completion and Application (`Complete()`):** Wait for job completion: `_Handle.Complete()` [S1, unofficial]. Create an array of Unity Mesh objects: `meshes = new UnityEngine.Mesh[_Jobs.Length]` [S1, unofficial]. Iterate through job indices: get chunk position from `_Jobs[index]` [S1, unofficial]. If `_ChunkManager.ReMeshedChunk(position)` is true, get mesh from pool: `meshes[_Results[position]] = _ChunkPool.Get(position).Mesh` [S1, unofficial]. Else, claim mesh from pool: `meshes[_Results[position]] = _ChunkPool.Claim(position).Mesh` [S1, unofficial]. Apply mesh data to Unity meshes: `UnityEngine.Mesh.ApplyAndDisposeWritableMeshData(_MeshDataArray, meshes, MeshUpdateFlags.DontRecalculateBounds)` [S1, unofficial]. Recalculate bounds for all meshes: `meshes[index].RecalculateBounds()` [S1, unofficial]. Clear `_Results` and `_Jobs` [S1, unofficial]. Set `IsReady = true` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class MeshBuildScheduler:
    def __init__(self, settings, chunk_manager, chunk_pool):
        self._settings = settings
        self._chunk_manager = chunk_manager
        self._chunk_pool = chunk_pool
        self._vertex_params = [0] * 6  # 6 descriptors
        self._results = {}  # Hash map
        self._jobs = []  # NativeList equivalent
        self._mesh_data_array = None
        self._handle = None
        self._is_ready = False

    def start(self, jobs):
        self._is_ready = False
        self._chunk_accessor = self._chunk_manager.get_accessor(jobs)
        self._jobs = list(jobs)
        self._mesh_data_array = allocate_writable_mesh_data(len(self._jobs))
        job = MeshBuildJob(
            accessor=self._chunk_accessor,
            chunk_size=self._chunk_size,
            jobs=self._jobs,
            vertex_params=self._vertex_params,
            mesh_data_array=self._mesh_data_array,
            results=self._results  # Parallel writer equivalent
        )
        self._handle = job.schedule(len(self._jobs), 1)

    def complete(self):
        self._handle.wait()
        meshes = [None] * len(self._jobs)
        for index in range(len(self._jobs)):
            position = self._jobs[index]
            result_index = self._results[position]
            if self._chunk_manager.remeshed_chunk(position):
                meshes[result_index] = self._chunk_pool.get(position).mesh
            else:
                meshes[result_index] = self._chunk_pool.claim(position).mesh
        apply_and_dispose_writable_mesh_data(
            self._mesh_data_array, meshes, dont_recalculate_bounds=True
        )
        for mesh in meshes:
            mesh.recalculate_bounds()
        self._results.clear()
        self._jobs.clear()
        self._is_ready = True
```

**Edge Cases and Pitfalls:**
*   **Mesh Pooling:** The scheduler distinguishes between remeshed chunks and new chunks [S1, unofficial]. It uses `_ChunkPool.Get(position)` for remeshed chunks to reuse existing mesh objects, and `_ChunkPool.Claim(position)` for new chunks to ensure efficient memory management [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the mesh building job itself and the synchronization cost of `JobHandle.Complete()` [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of jobs and the draw distance cubed for the `_Results` hash map [S1, unofficial].
*   **Strengths:** Efficient memory management through chunk pooling [S1, unofficial].
*   **Limitations:** Requires Unity's Job System and MeshData API [S1, unofficial].
*   **When to use:** Building voxel meshes in Unity with efficient mesh object lifecycle management [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
This method is part of the VloxyEngine project, an unofficial voxel engine implementation for Unity [S1, unofficial].

## Sources
[S1] BLaZeKiLL/VloxyEngine, https://github.com/BLaZeKiLL/VloxyEngine, fetched 2026-10-26 (unofficial)
