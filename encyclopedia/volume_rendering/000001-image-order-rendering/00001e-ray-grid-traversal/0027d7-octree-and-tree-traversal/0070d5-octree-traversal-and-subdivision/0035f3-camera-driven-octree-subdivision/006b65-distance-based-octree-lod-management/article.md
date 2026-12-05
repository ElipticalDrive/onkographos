# Distance-Based Octree LOD Management

Also called: Chunk Splitting and Merging

## Overview
Distance-Based Octree LOD Management optimizes rendering load by dynamically subdividing or merging octree chunks based on the camera's distance to the chunk center [S1, unofficial]. It splits chunks into eight children when the camera is close and merges them back when the camera is far, serving as the core subdivision logic for [Camera-Driven Octree Subdivision](7636-camera-driven-octree-subdivision.md) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera position, chunk center position, chunk edge size, current LOD level, and a global semaphore state [S1, unofficial].
*   **Output:** Creation of 8 child chunks (splitting) or restoration of the parent chunk (merging) [S1, unofficial].

**Data Structures:**
*   **Chunk:** Contains `edgeSize` (float), `lodLevel` (int), `isSplitting` (bool), `isRestoringParent` (bool), `mesh` (reference), `childrenReady` (int, count of active children), `parent` (reference), `name` (string), `edgeDictionary` (dictionary), and `edgeDictionaryOrphans` (dictionary) [S1, unofficial].
*   **DCManager:** Contains `greenLight` (bool semaphore), `maxLodLevel` (int), and `diagonal` (float, derived from edge size) [S1, unofficial].
*   **Child Naming:** Suffixes `|DBR`, `|DBL`, `|DTR`, `|DTL`, `|UBR`, `|UBL`, `|UTR`, `|UTL` are appended to chunk names to identify orientation (Down/Up, Back/Front, Right/Left) [S1, unofficial].

**Formulas:**
*   **Diagonal:** The face diagonal length of the chunk, used as the primary distance threshold [S1, unofficial].
    $$ \text{diagonal} = \sqrt{2 \cdot \text{edgeSize}^2} $$
    [S1, unofficial]

**Parameters:**
*   **maxLodLevel:** The maximum depth of subdivision allowed [S1, unofficial].
*   **Split Threshold:** `distance < diagonal` [S1, unofficial].
*   **Merge Threshold:** `distance > diagonal * 3.0` [S1, unofficial].

**Steps:**
1.  **Calculate Distance:** Compute the Euclidean distance from the camera position to the chunk center [S1, unofficial].
2.  **Evaluate Split Condition:**
    *   If `distance < diagonal` AND `lodLevel < maxLodLevel` AND `childrenReady < 8` AND `!isSplitting` AND `!isRestoringParent` AND `mesh != null`:
        *   Check global semaphore `DCManager.greenLight`. If false, abort [S1, unofficial].
        *   Set `DCManager.greenLight = false` [S1, unofficial].
        *   Set `isSplitting = true` [S1, unofficial].
        *   Call `splitCube()` [S1, unofficial].
3.  **Evaluate Merge Condition:**
    *   If `lodLevel > 0` AND `distance > diagonal * 3.0` AND `mesh != null` AND `!parent.isRestoringParent`:
        *   If the chunk name ends with `|DBR` (indicating it is a specific child type requiring parent restoration):
            *   Set `parent.isRestoringParent = true` [S1, unofficial].
            *   Call `restoreParentCube()` [S1, unofficial].
4.  **Split Cube (`splitCube`):**
    *   Calculate `delta = edgeSize / 4` [S1, unofficial].
    *   Create 8 child chunks [S1, unofficial].
    *   Position each child at the parent's position offset by `±delta` in x, y, and z axes [S1, unofficial].
    *   Assign appropriate suffixes (`|DBR`, etc.) to child names [S1, unofficial].
    *   Increment `childrenReady` on the parent [S1, unofficial].
5.  **Restore Parent Cube (`restoreParentCube`):**
    *   Calculate `delta = edgeSize / 2` [S1, unofficial].
    *   Create the parent cube at `transform.position + delta` with size `edgeSize * 2` and `lodLevel - 1` [S1, unofficial].
    *   Clear `edgeDictionary` and `edgeDictionaryOrphans` on the parent [S1, unofficial].
    *   Reset `isRestoringParent` to false [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Chunk:
    def __init__(self, position, edgeSize, lodLevel, name, manager):
        self.position = position
        self.edgeSize = edgeSize
        self.lodLevel = lodLevel
        self.name = name
        self.manager = manager
        self.isSplitting = False
        self.isRestoringParent = False
        self.childrenReady = 0
        self.mesh = True
        self.parent = None
        self.children = []
        self.edgeDictionary = {}
        self.edgeDictionaryOrphans = {}

def update_lod(chunk, camera_pos, manager):
    dx = camera_pos[0] - chunk.position[0]
    dy = camera_pos[1] - chunk.position[1]
    dz = camera_pos[2] - chunk.position[2]
    distance = math.sqrt(dx*dx + dy*dy + dz*dz)

    diagonal = math.sqrt(2 * (chunk.edgeSize ** 2))

    if (distance < diagonal and
        chunk.lodLevel < manager.maxLodLevel and
        chunk.childrenReady < 8 and
        not chunk.isSplitting and
        not chunk.isRestoringParent and
        chunk.mesh is not None):

        if not manager.greenLight:
            return

        manager.greenLight = False
        chunk.isSplitting = True
        splitCube(chunk)

    elif (chunk.lodLevel > 0 and
          distance > diagonal * 3.0 and
          chunk.mesh is not None and
          chunk.parent is not None and
          not chunk.parent.isRestoringParent):

        if chunk.name.endswith("|DBR"):
            chunk.parent.isRestoringParent = True
            restoreParentCube(chunk.parent)

def splitCube(chunk):
    delta = chunk.edgeSize / 4.0
    offsets = [
        (-delta, -delta, -delta), (delta, -delta, -delta),
        (-delta, delta, -delta), (delta, delta, -delta),
        (-delta, -delta, delta), (delta, -delta, delta),
        (-delta, delta, delta), (delta, delta, delta)
    ]
    suffixes = ["|DBR", "|DBL", "|DTR", "|DTL", "|UBR", "|UBL", "|UTR", "|UTL"]

    for i, offset in enumerate(offsets):
        new_pos = tuple(chunk.position[j] + offset[j] for j in range(3))
        new_chunk = Chunk(
            position=new_pos,
            edgeSize=chunk.edgeSize / 2.0,
            lodLevel=chunk.lodLevel + 1,
            name=chunk.name + suffixes[i],
            manager=chunk.manager
        )
        new_chunk.parent = chunk
        chunk.children.append(new_chunk)

    chunk.childrenReady = 8
    chunk.isSplitting = False

def restoreParentCube(parent_chunk):
    delta = parent_chunk.edgeSize / 2.0
    new_pos = tuple(parent_chunk.position[j] + delta for j in range(3))
    new_size = parent_chunk.edgeSize * 2.0
    new_lod = parent_chunk.lodLevel - 1

    restored_chunk = Chunk(
        position=new_pos,
        edgeSize=new_size,
        lodLevel=new_lod,
        name=parent_chunk.name,
        manager=parent_chunk.manager
    )

    restored_chunk.edgeDictionary.clear()
    restored_chunk.edgeDictionaryOrphans.clear()

    parent_chunk.isRestoringParent = False
```

**Edge Cases and Pitfalls:**
*   **Race Conditions:** Splitting and merging are blocked by `isSplitting` and `isRestoringParent` flags to prevent concurrent modification [S1, unofficial].
*   **Serialization:** A global `DCManager.greenLight` semaphore serializes split operations across all chunks to prevent resource contention [S1, unofficial].
*   **Merge Trigger:** Merging is only triggered by chunks ending in `|DBR`, implying a specific traversal or ownership model for parent restoration [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Simple distance-based heuristic; effective for reducing draw calls in distant areas [G].
*   **Limitations:** The global semaphore can bottleneck performance in highly parallel scenes [S1, unofficial]. The merge condition is rigid (`diagonal * 3.0`) and may cause popping if not smoothed [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
This method is implemented in the `proceduralplanet` project by paolorussian, which uses it for dynamic terrain generation and rendering [S1, unofficial]. It is part of a camera-driven subdivision system where geometric chunks are explicitly managed rather than using texture-based LOD [S1, unofficial].

## Sources
[S1] paolorussian/proceduralplanet, https://github.com/paolorussian/proceduralplanet, fetched 2026-10-26 (unofficial)
