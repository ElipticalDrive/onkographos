# Mesh Plugin Architecture
Also called: IMeshingJob
## Overview
The Mesh Plugin Architecture provides an interface for pluggable meshing algorithms, allowing for extensibility in the meshing pipeline [S1, unofficial]. It decouples mesh generation logic from the chunk management system, enabling algorithm selection based on voxel type or scene requirements [S1, unofficial]. It builds on the parent family's principles of iterating through voxels and determining exposed faces [Parent](6268-mesh-assembly-and-data-structure.md).
## How it works
### Inputs and Outputs
*   **Input**: Voxel data (solid or smooth/density) and chunk metadata [S1, unofficial].
*   **Output**: Mesh generation state tracked in a hash map keyed by `(ChunkPosition, ZoomLevel)` mapping to `MeshStatus` [S2, unofficial].
### Data Structures
*   **MeshStatus**: An enum representing chunk mesh generation state with variants `Meshing`, `Meshed(Arc<MeshInfo>)`, and `Empty` [S2, unofficial].
*   **MeshInfo**: Contains an optional opaque mesh and a vector of translucent meshes [S2, unofficial].
*   **Meshes Resource**: A hash map storing `(ChunkPosition, ZoomLevel)` keys mapped to `MeshStatus` values [S2, unofficial].
### Steps
1.  Define a struct implementing the `IMeshingJob` interface [S1, unofficial].
2.  The `ChunkManager` employs spatial hashing and automatic job scheduling to manage chunk lifecycle [S1, unofficial].
3.  Smart mesher selection routes blocky voxels to `GreedyMeshingJob` and smooth terrain to `MarchingCubesJob` [S1, unofficial].
4.  Jobs execute burst-compiled with zero garbage collection pressure [S1, unofficial].
5.  The `Meshes` resource maintains the `(ChunkPosition, ZoomLevel)` to `MeshStatus` mapping to track generation state [S2, unofficial].
### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from enum import Enum
from typing import Dict, Tuple, Any, Optional, List

class MeshStatus(Enum):
    MESHING = 0
    MESHED = 1
    EMPTY = 2

class MeshInfo:
    def __init__(self, opaque_mesh: Optional[Any] = None, translucent_meshes: Optional[List[Any]] = None):
        self.opaque_mesh = opaque_mesh
        self.translucent_meshes = translucent_meshes if translucent_meshes is not None else []

class IMeshingJob:
    def execute(self, chunk_data: Dict[str, Any]) -> MeshInfo:
        raise NotImplementedError

class GreedyMeshingJob(IMeshingJob):
    def execute(self, chunk_data: Dict[str, Any]) -> MeshInfo:
        # Meshing math implementation not provided in sources.
        return MeshInfo(opaque_mesh="greedy_mesh_data")

class MarchingCubesJob(IMeshingJob):
    def execute(self, chunk_data: Dict[str, Any]) -> MeshInfo:
        # Meshing math implementation not provided in sources.
        return MeshInfo(opaque_mesh="marching_cubes_mesh_data")

class ChunkManager:
    def __init__(self):
        self.meshes: Dict[Tuple[int, int, int, int], MeshStatus] = {}
        self.voxel_grid: Dict[Tuple[int, int, int], Any] = {}

    def set_voxel(self, position: Tuple[int, int, int], voxel_data: Any) -> None:
        self.voxel_grid[position] = voxel_data
        self._schedule_meshing(position)

    def _schedule_meshing(self, position: Tuple[int, int, int]) -> None:
        key = (position[0], position[1], position[2], 0)
        self.meshes[key] = MeshStatus.MESHING
        voxel_data = self.voxel_grid.get(position)
        if voxel_data and getattr(voxel_data, 'is_smooth', lambda: False)():
            job = MarchingCubesJob()
        else:
            job = GreedyMeshingJob()
        mesh_info = job.execute({"position": position, "data": voxel_data})
        self.meshes[key] = MeshStatus.MESHED
```
### Parameters
*   **Half Precision Density**: Using half-precision floats for density saves 50% memory (68KB vs 128KB per 32³ chunk) [S1, unofficial].
### Edge Cases and Pitfalls
*   **Lookup Tables**: Full Marching Cubes lookup tables are noted as a future implementation, implying the current prototype uses simplified logic [S1, unofficial].
*   **Job Scheduling**: Sequential job processing is mentioned, which may impact performance for large worlds [S1, unofficial].
## Operating characteristics
*   **Performance**: Jobs are burst-compiled and designed for zero garbage collection pressure, optimizing runtime performance in managed environments [S1, unofficial].
*   **Memory**: Half-precision density reduces memory usage by 50% for density fields [S1, unofficial].
*   **Extensibility**: The interface allows easy addition of new meshing algorithms without modifying the core chunk management system [S1, unofficial].
*   **Limitations**: The current Marching Cubes implementation is a prototype with unimplemented full lookup tables [S1, unofficial].
## Background
The architecture is part of a voxel engine providing generic, terrain, and smooth voxel support [S1, unofficial]. It is also referenced in a project using a similar plugin-based approach for world generation and block definitions [S2, unofficial].
## Sources
[S1] Add foundational voxel engine: generic, terrain, and smooth voxel support, https://github.com/Five-Squared-Interactive/StraightFour/pull/40, fetched 2026-10-26 (unofficial)
[S2] jameshiew/infinigen, https://github.com/jameshiew/infinigen, fetched 2026-10-27 (unofficial)
