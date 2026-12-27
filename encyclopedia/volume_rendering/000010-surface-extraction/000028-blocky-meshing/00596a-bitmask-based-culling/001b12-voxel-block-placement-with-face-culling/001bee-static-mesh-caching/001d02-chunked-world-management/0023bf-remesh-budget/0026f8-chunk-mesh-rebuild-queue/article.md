# Chunk Mesh Rebuild Queue

Also called: ProcessRebuildQueue, QueueRebuild

## Overview
A queue-based system to batch and process chunk mesh rebuilds asynchronously or on tick [S1, unofficial]. It defers mesh regeneration from immediate block modifications, processing them in a dedicated loop [G].

## How it works
**Inputs:**
- `RebuildQueue`: List of `ChunkIndex` values pending regeneration [S1, unofficial].
- `RebuildSet`: Set of `ChunkIndex` values currently queued to prevent duplicates [S1, unofficial].
- `ActiveChunks`: Set of `ChunkIndex` values currently loaded [S1, unofficial].
- `ChunkCache`: Map from `ChunkIndex` to raw voxel block data [S1, unofficial].
- `WorldMesh`: Mesh manager object [S1, unofficial].
- `PlayerPosition`: 2D coordinates $(x, y)$ of the player [S1, unofficial].

**Outputs:**
- Updated meshes for processed chunks [S1, unofficial].
- Collision state updates for chunks near the player [S1, unofficial].

**Data Structures:**
- `ChunkIndex`: 2D integer coordinate $(x, y)$ or equivalent identifier [S1, unofficial].
- `RebuildQueue`: LIFO stack [S1, unofficial].
- `RebuildSet`: Hash set for $O(1)$ lookup [G].

**Steps:**
1. **Enqueue Modification:** When a chunk is modified, check if its `ChunkIndex` exists in `RebuildSet` [S1, unofficial]. If not, add `ChunkIndex` to both `RebuildSet` and `RebuildQueue` [S1, unofficial].
2. **Process Loop:** Check if `RebuildQueue` is empty or `WorldMesh` is null [S1, unofficial]. If so, terminate [S1, unofficial].
3. **Pop Task:** Retrieve the last element from `RebuildQueue`: `ChunkIndex = RebuildQueue.Last()` [S1, unofficial]. Remove it from the queue: `RebuildQueue.Pop()` [S1, unofficial]. Remove `ChunkIndex` from `RebuildSet` [S1, unofficial].
4. **Validate Activity:** Check if `ChunkIndex` is present in `ActiveChunks` [S1, unofficial]. If not, return [S1, unofficial].
5. **Retrieve Data:** Fetch chunk data from `ChunkCache` using `ChunkIndex` [S1, unofficial]. If data is missing, return [S1, unofficial].
6. **Prepare Mesh:** Generate geometry from the raw block data: `Mesh = AWorldMeshActor::PrepareChunkMesh(*Data)` [S1, unofficial].
7. **Update Mesh:** Replace the old mesh with the new one: `WorldMesh->UpdateChunk(ChunkIndex, Mesh)` [S1, unofficial].
8. **Collision Check:** Determine if the chunk is near the player (within 1 chunk in X and Y axes) [S1, unofficial]. If true, enable collision for the chunk [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ProcessRebuildQueue(RebuildQueue, RebuildSet, ActiveChunks, ChunkCache, WorldMesh, PlayerPosition):
    if not RebuildQueue or WorldMesh is None:
        return

    ChunkIndex = RebuildQueue[-1]
    RebuildQueue.pop()
    RebuildSet.discard(ChunkIndex)

    if ChunkIndex not in ActiveChunks:
        return

    Data = ChunkCache.get(ChunkIndex)
    if Data is None:
        return

    Mesh = PrepareChunkMesh(Data)
    WorldMesh.UpdateChunk(ChunkIndex, Mesh)

    if abs(ChunkIndex[0] - PlayerPosition[0]) <= 1 and abs(ChunkIndex[1] - PlayerPosition[1]) <= 1:
        EnableChunkCollision(ChunkIndex)

def PrepareChunkMesh(Data):
    # [G] Standard face-culling geometry generation from voxel block data
    return MeshGeometry(Data)

def EnableChunkCollision(ChunkIndex):
    # [G] Sets collision flags for the chunk in the physics engine
    pass
```

**Edge Cases:**
- **Duplicate Modifications:** The `RebuildSet` prevents adding the same chunk to the queue multiple times if multiple blocks change in the same frame [S1, unofficial].
- **Unloaded Chunks:** Chunks modified while outside the active view are skipped if they are not in `ActiveChunks` during processing [S1, unofficial].
- **Null Mesh:** If `WorldMesh` is not initialized, the queue processing halts immediately to prevent crashes [S1, unofficial].

## Subtopics

### [Asynchronous Chunk Loading](4216-asynchronous-chunk-loading.md)
Asynchronous Chunk Loading offloads the computationally expensive process of generating chunk meshes from the main execution thread to a background thread pool, preventing frame stutter and maintaining frame rate in large voxel worlds. It solves the problem of blocking the game loop during mesh generation by using futures and task queues to synchronize data transfer between the generation thread and the rendering or game thread. Unlike synchronous loading, which halts execution until the mesh is ready, this method allows the player to continue interacting with the world while chunks are being generated in the background.

### [Multithreaded Job Queue (Generation & Remeshing)](6848-multithreaded-job-queue-generation-remeshing.md)
Distributes terrain generation and meshing tasks across multiple CPU threads using a LIFO job queue with priority handling. It solves the bottleneck of synchronous chunk processing by decoupling job submission from execution, allowing the main thread to continue while workers process geometry. Unlike [Asynchronous Chunk Loading](4216-asynchronous-chunk-loading.md) which focuses on data transfer, this method focuses on CPU-intensive computation (generation and meshing). It builds on [Chunk Mesh Rebuild Queue](3911-chunk-mesh-rebuild-queue.md) by providing the actual parallel execution engine.

## Operating characteristics
Time and memory complexity are not given in the sources [S1, unofficial]. Measured performance, scaling, strengths, limitations, and usage conditions are not given in the sources [S1, unofficial].

## Background
Origin and historical development are not given in the sources [S1, unofficial]. Common usage patterns are not given in the sources [S1, unofficial].

## Sources
[S1] HawkDev15/VoxelWorld, https://github.com/HawkDev15/VoxelWorld, fetched 2026-10-28 (unofficial)
