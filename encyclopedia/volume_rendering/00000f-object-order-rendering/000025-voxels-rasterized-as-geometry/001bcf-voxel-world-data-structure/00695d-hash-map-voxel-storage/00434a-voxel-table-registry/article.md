# Voxel Table Registry

Also called: Voxel Registry, VoxelTable

## Overview
The Voxel Table Registry is a centralized lookup structure providing $O(1)$ access to voxel definitions by unique identifier and internal name [G]. It manages voxel definitions, supporting loading from a database or falling back to hardcoded definitions [G]. It differs from sibling hash-grid storage methods by focusing on semantic definition management rather than spatial coordinate mapping [G].

## How it works
Inputs and outputs are not given in the sources.

**Data Structures**
The registry maintains two primary static data structures:
1. `_runtimeVoxels`: A static array of `VoxelDefinition` objects, indexed by `id - 1` [G].
2. `_nameIdMap`: A static dictionary mapping internal voxel names to their IDs [G].

**Layout Details**
- **ID 0**: Reserved for "air" or "null" voxels [G]. It is implicitly defined and does not require an entry in the database or runtime array [G].
- **Indexing**: If a voxel has ID $k$ ($k > 0$), it is stored at `_runtimeVoxels[k - 1]` [G].

**Initialization Steps**
1. Load the database resource from the path specified by `DATABASE_RESOURCE_PATH` (default: `"VoxelDatabase"`) [G].
2. Iterate through the loaded database entries.
3. For each entry with a non-null and non-empty `InternalName`:
   - Assign the next available integer ID starting from 1.
   - Create a `VoxelDefinition` object.
   - Store the object in `_runtimeVoxels` at index `ID - 1` [G].
   - Insert the mapping `InternalName -> ID` into `_nameIdMap` [G].
4. Skip entries with null or empty `InternalName` to prevent map corruption [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VoxelDefinition:
    id: int
    name: str
    properties: dict

class VoxelRegistry:
    _runtimeVoxels: list[VoxelDefinition] = []
    _nameIdMap: dict[str, int] = {}
    DATABASE_RESOURCE_PATH: str = "VoxelDatabase"

    @staticmethod
    def initialize():
        # Load database entries from the asset at DATABASE_RESOURCE_PATH [G]
        database_entries = []  # Not given in the sources.
        current_id = 1
        for entry in database_entries:
            name = entry.InternalName
            if name is None or name == "":
                continue
            definition = VoxelDefinition(id=current_id, name=name, properties=entry.properties)
            while len(VoxelRegistry._runtimeVoxels) < current_id:
                VoxelRegistry._runtimeVoxels.append(None)
            VoxelRegistry._runtimeVoxels[current_id - 1] = definition
            current_id += 1
        # Create name-to-ID map by iterating through _runtimeVoxels, using index i + 1 as the ID [G]
        for i, voxel in enumerate(VoxelRegistry._runtimeVoxels):
            if voxel is not None:
                VoxelRegistry._nameIdMap[voxel.name] = i + 1

    @staticmethod
    def get_definition_by_id(voxel_id: int) -> VoxelDefinition:
        if voxel_id == 0:
            return None  # Air/Null [G]
        if voxel_id <= 0 or voxel_id > len(VoxelRegistry._runtimeVoxels):
            raise IndexError(f"Invalid voxel ID: {voxel_id}")
        return VoxelRegistry._runtimeVoxels[voxel_id - 1]

    @staticmethod
    def get_id_by_name(name: str) -> int:
        if name in VoxelRegistry._nameIdMap:
            return VoxelRegistry._nameIdMap[name]
        raise KeyError(f"Voxel name not found: {name}")
```

**Parameters**
- `DATABASE_RESOURCE_PATH`: String path to the default database asset. Default: `"VoxelDatabase"` [G].

**Edge Cases and Pitfalls**
- **ID 0 Handling**: ID 0 is reserved for air. The registry must ensure no database entry is assigned ID 0 [G].
- **Empty Names**: Voxels with empty `InternalName` fields must be skipped during initialization to maintain map integrity [G].
- **Index Out of Bounds**: Accessing `_runtimeVoxels` requires careful boundary checking since the array is 0-indexed but IDs start at 1 [G].

## Subtopics

### Voxel Registry Caching
VoxelRegistry definitions are loaded once at initialization to prevent redundant disk access during chunk generation [S2, unofficial]. This caching strategy minimizes I/O overhead, ensuring that procedural chunk regeneration relies solely on the in-memory registry [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Lookup by ID or name is $O(1)$ due to array indexing and hash map usage [G]. Initialization is $O(N)$ where $N$ is the number of voxel types [G].
- **Memory Complexity**: $O(N)$ for storing voxel definitions and the name-to-ID map [G].
- **Strengths**: Fast lookup, centralized management of voxel semantics, reduced I/O latency during runtime generation [G].
- **Limitations**: Static nature means dynamic addition of voxel types at runtime requires reloading or complex extension logic [G].
- **When to use**: When voxel types are fixed or rarely change, and fast lookup is critical for procedural generation [G].
- **When not to use**: When voxel types are highly dynamic or user-generated in real-time without restart [G].

## Background
The registry supports procedural pipelines where chunks are regenerated from seeds rather than saved to disk [S2, unofficial]. The caching mechanism was introduced to optimize performance by avoiding repeated disk reads during chunk generation [S2, unofficial]. Specific project implementation details are not given in the sources.

## Sources
[S1] VektorKnight/vektor-voxels, https://github.com/VektorKnight/vektor-voxels, fetched 2026-10-27 (unofficial)
[S2] herbal1st/pyvorengi-sdk-demo, https://github.com/herbal1st/pyvorengi-sdk-demo, fetched 2026-10-27 (unofficial)
