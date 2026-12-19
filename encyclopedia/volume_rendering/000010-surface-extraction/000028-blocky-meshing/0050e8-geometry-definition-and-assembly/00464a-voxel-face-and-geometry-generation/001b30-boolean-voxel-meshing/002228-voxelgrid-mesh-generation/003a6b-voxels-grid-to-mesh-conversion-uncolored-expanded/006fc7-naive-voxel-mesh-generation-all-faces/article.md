# Naive Voxel Mesh Generation (All Faces)

Also called: AddBlock, GenerateGridMesh, Voxel Grid Mesh Generation (Explicit Quad Construction), VoxelGridMeshGenerator

## Overview
This method generates a mesh representation of a voxel grid by iterating through every voxel and explicitly constructing geometry for all six faces, regardless of whether the face is exposed to empty space or occluded by a neighbor [S1, unofficial]. It serves as the baseline implementation for converting a voxel grid into an expanded mesh, contrasting with optimized approaches that cull internal faces [S1, unofficial].

## How it works
**Inputs:**
- A voxel grid data structure (e.g., `space`) with dimensions `XLength`, `YLength`, `ZLength` [S1, unofficial].
- A scalar `voxelSize` defining the physical dimensions of a single voxel unit [S1, unofficial].

**Outputs:**
- A collection of `Quad` objects, each containing 4 vertex positions and a surface normal [S1, unofficial].

**Data Structures:**
- `Quad`: A struct containing `positions` (4 vertex coordinates) and `normal` (a 3D vector) [S1, unofficial].
- `VoxelSide`: An enum with values `BOTTOM`, `EAST`, `WEST`, `TOP`, `NORTH`, `SOUTH`.

**Steps:**
1. Initialize an empty list `mesh` to store `Quad` objects [S1, unofficial].
2. Iterate through the voxel grid using three nested loops for $x$, $y$, and $z$ dimensions: `for x in range(space.XLength): for y in range(space.YLength): for z in range(space.ZLength):` [S1, unofficial].
3. For each voxel at $(x, y, z)$, call `AddBlock` for all six `VoxelSide` enums: `BOTTOM`, `EAST`, `WEST`, `TOP`, `NORTH`, `SOUTH` [S1, unofficial].
4. In `AddBlock`, construct a `Quad` object based on the side [S1, unofficial].
5. The positions are defined in world space by multiplying grid coordinates by `voxelSize` [S1, unofficial].
6. Add the constructed `Quad` to `mesh` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

class Quad:
    def __init__(self, positions, normal):
        self.positions = positions
        self.normal = normal

class VoxelSide:
    BOTTOM, EAST, WEST, TOP, NORTH, SOUTH = range(6)

def generate_grid_mesh(space, voxel_size):
    mesh = []
    for x in range(space.XLength):
        for y in range(space.YLength):
            for z in range(space.ZLength):
                add_block(mesh, x, y, z, voxel_size, VoxelSide.BOTTOM)
                add_block(mesh, x, y, z, voxel_size, VoxelSide.EAST)
                add_block(mesh, x, y, z, voxel_size, VoxelSide.WEST)
                add_block(mesh, x, y, z, voxel_size, VoxelSide.TOP)
                add_block(mesh, x, y, z, voxel_size, VoxelSide.NORTH)
                add_block(mesh, x, y, z, voxel_size, VoxelSide.SOUTH)
    return mesh

def add_block(mesh, x, y, z, voxel_size, side):
    sx, sy, sz = x * voxel_size, y * voxel_size, z * voxel_size
    if side == VoxelSide.BOTTOM:
        verts = [Vector3(sx, sy, sz), Vector3(sx, sy, sz + voxel_size),
                 Vector3(sx + voxel_size, sy, sz + voxel_size), Vector3(sx + voxel_size, sy, sz)]
        normal = Vector3(0, -1, 0)
    elif side == VoxelSide.EAST:
        verts = [Vector3(sx + voxel_size, sy, sz + voxel_size), Vector3(sx + voxel_size, sy + voxel_size, sz + voxel_size),
                 Vector3(sx + voxel_size, sy + voxel_size, sz), Vector3(sx + voxel_size, sy, sz)]
        normal = Vector3(1, 0, 0)
    elif side == VoxelSide.WEST:
        verts = [Vector3(sx, sy, sz), Vector3(sx, sy + voxel_size, sz),
                 Vector3(sx, sy + voxel_size, sz + voxel_size), Vector3(sx, sy, sz + voxel_size)]
        normal = Vector3(-1, 0, 0)
    elif side == VoxelSide.TOP:
        verts = [Vector3(sx, sy + voxel_size, sz), Vector3(sx, sy + voxel_size, sz + voxel_size),
                 Vector3(sx + voxel_size, sy + voxel_size, sz + voxel_size), Vector3(sx + voxel_size, sy + voxel_size, sz)]
        normal = Vector3(0, 1, 0)
    elif side == VoxelSide.NORTH:
        verts = [Vector3(sx, sy, sz + voxel_size), Vector3(sx, sy + voxel_size, sz + voxel_size),
                 Vector3(sx + voxel_size, sy + voxel_size, sz + voxel_size), Vector3(sx + voxel_size, sy, sz + voxel_size)]
        normal = Vector3(0, 0, 1)
    elif side == VoxelSide.SOUTH:
        verts = [Vector3(sx, sy, sz), Vector3(sx, sy + voxel_size, sz),
                 Vector3(sx + voxel_size, sy + voxel_size, sz), Vector3(sx + voxel_size, sy, sz)]
        normal = Vector3(0, 0, -1)
    else:
        return
    mesh.append(Quad(positions=verts, normal=normal))
```

**Parameters:**
- `voxelSize`: The physical size of a voxel. Not given in the sources.

**Edge Cases:**
- **Occluded Faces:** This method generates geometry for faces that are internal to the voxel structure, resulting in significantly higher vertex and face counts compared to methods that cull internal faces [S1, unofficial].

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Measured performance, scaling, strengths, limitations, and usage recommendations: Not given in the sources.

## Background
This method is derived from the `GenerateGridMesh` implementation in the Wrecker project, which provides a straightforward approach to voxel mesh generation by explicitly constructing quads for all faces of each voxel [S1, unofficial]. It contrasts with the `GenerateMesh` method in the same project, which uses `FindExposedSides` to optimize geometry by only generating faces where the neighbor is empty or non-solid [S1, unofficial].

## Sources
[S1] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)
