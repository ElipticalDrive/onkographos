# Mesh Plugin Architecture

Also called: IMeshingJob

## Overview
The Mesh Plugin Architecture provides an interface for pluggable meshing algorithms, allowing for extensibility within the geometry generation pipeline [S1, unofficial]. It decouples meshing logic from chunk management, enabling algorithm selection based on voxel data types [S1, unofficial]. This approach sets it apart from monolithic implementations by supporting multiple concurrent strategies within a unified chunk management framework [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Voxel data (solid or smooth) and chunk coordinates.
*   **Output:** Mesh resources (vertices, indices, attributes) stored in a `MeshStatus` state map.

**Data Structures:**
The system maintains a hash map to track meshing operations:
*   **Key:** `(ChunkPosition, ZoomLevel)`
*   **Value:** `MeshStatus`

`MeshStatus` is an enum with the following variants:
1.  `Meshing`: The mesh is currently being generated [S2, unofficial].
2.  `Meshed(Arc<MeshInfo>)`: The mesh is complete. `MeshInfo` contains an optional opaque mesh and a vector of translucent meshes [S2, unofficial].
3.  `Empty`: No mesh data exists for this chunk [S2, unofficial].

**Steps:**
1.  **Voxel Registration:** Voxel data is registered via the `ChunkManager` [S1, unofficial].
2.  **Smart Selection:** The `ChunkManager` analyzes the voxel type and selects the appropriate `IMeshingJob` implementation [S1, unofficial]. Blocky voxels route to `GreedyMeshingJob` for face culling [S1, unofficial]. Smooth terrain routes to `MarchingCubesJob` for simplified marching cubes [S1, unofficial].
3.  **Job Execution:** The selected job executes, typically using burst compilation for performance with zero garbage collection overhead [S1, unofficial].
4.  **State Update:** Upon completion, the `MeshStatus` for the chunk transitions to `Meshed`, storing the resulting `MeshInfo` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import Dict, Tuple, List, Optional, Any

class MeshInfo:
    def __init__(self, opaque_mesh: Optional[Any] = None, translucent_meshes: List[Any] = None):
        self.opaque_mesh = opaque_mesh
        self.translucent_meshes = translucent_meshes or []

class ChunkData:
    def __init__(self, position: Tuple[int, int, int], voxel_type: str):
        self.position = position
        self.voxel_type = voxel_type

class IMeshingJob:
    """Interface for pluggable meshing algorithms."""
    def execute(self, chunk_data: ChunkData) -> MeshInfo:
        raise NotImplementedError

class GreedyMeshingJob(IMeshingJob):
    """Face culling for blocky voxels."""
    def execute(self, chunk_data: ChunkData) -> MeshInfo:
        return MeshInfo(opaque_mesh="GreedyMesh")

class MarchingCubesJob(IMeshingJob):
    """Simplified MC prototype for smooth terrain."""
    def execute(self, chunk_data: ChunkData) -> MeshInfo:
        return MeshInfo(opaque_mesh="MCMesh")

class ChunkManager:
    def __init__(self):
        # Hash map of (ChunkPosition, ZoomLevel) to (MeshStatus, MeshInfo)
        self.mesh_cache: Dict[Tuple[int, int, int, int], tuple] = {}
        self.mesher_map = {
            "blocky": GreedyMeshingJob(),
            "smooth": MarchingCubesJob()
        }

    def set_voxel(self, position: Tuple[int, int, int], voxel_type: str):
        pass

    def process_chunk(self, position: Tuple[int, int, int], voxel_type: str):
        job = self.mesher_map.get(voxel_type)
        if job is None:
            raise ValueError("Unknown voxel type")
        
        chunk_data = ChunkData(position, voxel_type)
        mesh_info = job.execute(chunk_data)
        
        self.mesh_cache[(position, 0)] = ("Meshed", mesh_info)
```

**Parameters:**
*   **Precision:** Half precision density is used to save 50% memory (68KB vs 128KB per 32³ chunk) [S1, unofficial].

**Edge Cases:**
*   **Lookup Tables:** Full lookup tables for Marching Cubes are noted for future implementation, implying current versions use simplified or hardcoded logic [S1, unofficial].

## Operating characteristics
*   **Performance:** Jobs are burst-compiled and designed for zero garbage collection (GC) overhead, suitable for real-time performance [S1, unofficial].
*   **Memory:** Half-precision density storage reduces memory footprint by 50% compared to full precision [S1, unofficial].
*   **Scalability:** The architecture supports automatic job scheduling and spatial hashing, allowing for efficient handling of large worlds [S1, unofficial].
*   **Limitations:** The current Marching Cubes implementation is a prototype; full lookup tables are not yet implemented [S1, unofficial].

## Background
The architecture was introduced as part of foundational voxel engine development supporting generic, terrain, and smooth voxel types [S1, unofficial].

## Sources
[S1] Add foundational voxel engine: generic, terrain, and smooth voxel support, https://github.com/Five-Squared-Interactive/StraightFour/pull/40, fetched 2026-10-26 (unofficial)
[S2] jameshiew/infinigen, https://github.com/jameshiew/infinigen, fetched 2026-10-27 (unofficial)
