# Voxelizer Initialization
## Overview
Creates a `Voxelizer` instance, either empty or with dimensions derived from a mesh's axis-aligned bounding box (AABB) [S1, unofficial].

## How it works
**Inputs:** Optional source mesh, `max_depth`, `chunk_world_size`, `memory_budget` [S1, unofficial].
**Outputs:** Initialized `Voxelizer` instance [S1, unofficial].

**Data Structures:**
*   `Voxelizer`: Top-level instance [S1, unofficial].
*   `VoxModel`: Core structure containing `dimensions` (voxel counts per axis), `max_depth`, `chunk_world_size`, and `memory_budget` [S1, unofficial].

**Steps:**
1.  **Calculate World Bounds (if mesh provided):** For each axis ($x, y, z$), compute the bound size by taking the ceiling of the mesh dimension and adding one, cast to a 32-bit signed integer [S1, unofficial]:
    $$ \text{world\_bounds}_{axis} = \lceil \text{mesh.size}_{axis} \rceil + 1 $$
2.  **Create VoxModel:** Instantiate `VoxModel` using the calculated dimensions (or zero dimensions if no mesh is provided), along with `max_depth`, `chunk_world_size`, and `memory_budget` [S1, unofficial].
3.  **Initialize Voxelizer:** Construct the `Voxelizer` instance with the `VoxModel` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class VoxModel:
    def __init__(self, dimensions: tuple, max_depth: int, chunk_world_size: float, memory_budget: float):
        self.dimensions = dimensions
        self.max_depth = max_depth
        self.chunk_world_size = chunk_world_size
        self.memory_budget = memory_budget

class Voxelizer:
    def __init__(self, vox_model: VoxModel):
        self.vox_model = vox_model
        # Intern initialization not specified in sources [G]
        self.interner = []

def initialize_voxelizer(mesh=None, max_depth: int = 8, chunk_world_size: float = 1.0, memory_budget: float = 1e9):
    if mesh is not None:
        world_bounds_x = int(math.ceil(mesh.size.x)) + 1
        world_bounds_y = int(math.ceil(mesh.size.y)) + 1
        world_bounds_z = int(math.ceil(mesh.size.z)) + 1
        dimensions = (world_bounds_x, world_bounds_y, world_bounds_z)
    else:
        dimensions = (0, 0, 0)

    vox_model = VoxModel(
        dimensions=dimensions,
        max_depth=max_depth,
        chunk_world_size=chunk_world_size,
        memory_budget=memory_budget
    )

    voxelizer = Voxelizer(vox_model=vox_model)
    return voxelizer
```

**Parameters:**
*   `max_depth`: The maximum depth of the voxel tree [S1, unofficial].
*   `chunk_world_size`: The size of each chunk in world units [S1, unofficial].
*   `memory_budget`: The memory budget for the voxel model [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Empty Input:** If no mesh is provided, the instance is created with zero dimensions [S1, unofficial].

## Subtopics

### T-SDF Integration and Carving Voxelization
A specialized initialization and refinement pipeline used in cage building for 3D Gaussian Splatting deformation [S2, unofficial]. It differs from standard AABB-based initialization by employing a fixed-resolution grid (128) and integrating T-SDF carving [S2, unofficial]. The pipeline creates a voxel grid with resolution 128 [S2, unofficial]. It employs the T-SDF integration and carving procedure from Open3D using default parameters [S2, unofficial]. It performs alternating decimation where Stage 1 collapses 10 edges and Stage 2 runs for 10 gradient-descent steps [S2, unofficial]. Alternating begins at 1000 vertices [S2, unofficial]. Surface sampling uses $|S| = 256$ points on the object surface [S2, unofficial]. Decimation parameters are set to $\mu = 100$ and $\rho = 10^{-4}$ [S2, unofficial]. The MVC refinement stage uses the Adam optimizer with a learning rate of 0.005 [S2, unofficial].

## Operating characteristics

## Background
The T-SDF variant is used in GSDeformer for cage-based deformation of 3D Gaussian Splatting [S2, unofficial].

## Sources
[S1] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
[S2] GSDeformer: Direct Cage-based Deformation for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2405.15491, fetched 2026-10-30 (unofficial)
