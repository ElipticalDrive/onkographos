# Voxel Build Process
Also called: BuildNodeVoxels

## Overview
The Voxel Build Process constructs a voxel representation of a specific `SceneNode` into a persistent "built voxels" container, managing state transitions for undo/redo operations by keeping old and new voxel states [S1, unofficial]. It distinguishes itself from static voxelization methods by atomically swapping voxel data while preserving spatial origin consistency across rebuilds [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: `SceneNode` to voxelize, `buildContext` containing build parameters, `generatedVoxels` collection, `voxelRoot`, `firstTime` flag, `verboseBuild` flag, `renderMode`, and `offsetWorld` [S1, unofficial].
- **Output**: Updated `generatedVoxels` containing the new voxel group, and a triggered display redraw [S1, unofficial].

**Data Structures**
The implementation relies on library-specific types referenced in the source notes: `BlockStorageDelegate` wrapping `ChunkedStorage3D` for storage, `VoxelGroup` holding voxel data and metadata, `Vec3` for coordinate vectors, and `RootBuilder` for generation [S1, unofficial].

**Steps**
1. **Initialization Check**: If `firstTime` is true, search `generatedVoxels` for an existing group labeled `BUILT_VOXELS_GROUP_NAME` and store it as `oldBuiltVoxels` [S1, unofficial].
2. **Detach Old State**: Detach `oldBuiltVoxels` from `generatedVoxels` if it exists [S1, unofficial].
3. **Prepare New Storage**: Create a new world/storage using `BlockStorageDelegate(ChunkedStorage3D())` [S1, unofficial].
4. **Create New Group**: Instantiate a new voxel group with label `BUILT_VOXELS_GROUP_NAME`, the new storage, `renderMode`, and visibility `true` [S1, unofficial].
5. **Origin & Data Copy**: If `oldBuiltVoxels` exists, copy its data to the new storage via `copyTo()` and set `newBuiltVoxels.origin` to `oldBuiltVoxels.origin` [S1, unofficial].
6. **Initial Origin**: If `oldBuiltVoxels` does not exist, set `newBuiltVoxels.origin` to the rounded global position of the `SceneNode` [S1, unofficial].
7. **Transform Setup**: Create a translation transform that shifts coordinates by $-newBuiltVoxels.origin$ [S1, unofficial].
8. **Coordinate Conversion**: Apply the transform to convert world coordinates to local space relative to the voxel group's origin [S1, unofficial].
9. **Builder Setup**: Instantiate a `RootBuilder`. If `verboseBuild` is true, attach a `VerboseLogger` listener [S1, unofficial].
10. **Voxel Generation**: Invoke the builder to generate voxels for the `SceneNode`, passing the node, `offsetWorld`, and `buildContext` [S1, unofficial].
11. **Root Attachment**: Add `newBuiltVoxels` to `voxelRoot` [S1, unofficial].
12. **Temporary Detach**: Detach `newBuiltVoxels` from the root and store it in `newVoxels` [S1, unofficial].
13. **Old State Cleanup**: Detach any remaining references to old voxels if they exist [S1, unofficial].
14. **State Swap**: Reattach `newVoxels` and add it to `generatedVoxels` [S1, unofficial].
15. **Finalization**: Trigger a redraw of the voxel display [S1, unofficial].
16. **Revert Operation**: Detach `newVoxels`. If `oldVoxels` exists, reattach it to `generatedVoxels`. Trigger a redraw [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z

class ChunkedStorage3D: pass

class BlockStorageDelegate:
    def __init__(self, storage): self.storage = storage
    def copy_to(self, target): target.storage = self.storage

class VoxelGroup:
    def __init__(self, label, storage, render_mode, visible):
        self.label, self.storage, self.render_mode, self.visible = label, storage, render_mode, visible
        self.origin = Vec3(0, 0, 0)

class RootBuilder:
    def add_listener(self, listener): pass
    def build(self, node, world, offset_world, context): pass

class VerboseLogger: pass

def transform_world_coordinates(translation): return "local_world"
def trigger_redraw(): pass

def build_node_voxels(scene_node, build_context, generated_voxels, voxel_root, first_time, verbose_build, render_mode, offset_world):
    old_built_voxels = None
    if first_time:
        for group in generated_voxels:
            if group.label == "BUILT_VOXELS_GROUP_NAME":
                old_built_voxels = group
                break

    if old_built_voxels is not None:
        generated_voxels.detach(old_built_voxels)

    new_storage = BlockStorageDelegate(ChunkedStorage3D())
    new_built_voxels = VoxelGroup(
        label="BUILT_VOXELS_GROUP_NAME",
        storage=new_storage,
        render_mode=render_mode,
        visible=True
    )

    if old_built_voxels is not None:
        old_built_voxels.storage.copy_to(new_built_voxels.storage)
        new_built_voxels.origin = old_built_voxels.origin
    else:
        new_built_voxels.origin = round(scene_node.global_position)

    translation = Vec3(-new_built_voxels.origin.x, -new_built_voxels.origin.y, -new_built_voxels.origin.z)
    local_world = transform_world_coordinates(translation)

    builder = RootBuilder()
    if verbose_build:
        builder.add_listener(VerboseLogger())

    builder.build(scene_node, local_world, offset_world, build_context)

    voxel_root.add(new_built_voxels)
    new_voxels = voxel_root.detach(new_built_voxels)

    if old_built_voxels is not None:
        generated_voxels.detach(old_built_voxels)

    generated_voxels.add(new_voxels)
    trigger_redraw()

def revert_build(generated_voxels, old_voxels, new_voxels):
    generated_voxels.detach(new_voxels)
    if old_voxels is not None:
        generated_voxels.add(old_voxels)
    trigger_redraw()
```

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Strengths**: Supports undo/redo functionality by maintaining state history; preserves spatial origin consistency across incremental rebuilds [S1, unofficial].
- **Limitations**: Implementation is tightly coupled to the `VoxelArchitecture` library's internal interfaces and storage delegates [S1, unofficial].

## Background
The Voxel Build Process is part of the `VoxelArchitecture` library by Hunternif, a library designed for Minecraft modding and procedural voxel generation [S1, unofficial]. It enables incremental and reversible voxel building for procedural generators, such as the `FlatDungeon` class which constructs rooms and corridors at fixed Y levels [S1, unofficial].

## Sources
[S1] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
