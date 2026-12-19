# Chunk Loading and Unloading via Hashmap and Area of Interest

Also called: AoI-based Chunk Management, Hashmap Chunk Culling

## Overview
This method manages the lifecycle of voxel chunks in an infinite world by maintaining a hash map of active chunks and culling those outside a defined Area of Interest (AoI) centered on the camera [S1, unofficial]. It distinguishes itself from fixed-array approaches by supporting sparse chunk distribution, where chunks may exist at non-adjacent coordinates, whereas dense arrays assume contiguous filling [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera position $(C_x, C_y, C_z)$, render distance $R$, and a hash map $H$ mapping chunk coordinates to chunk objects [S1, unofficial].
*   **Output:** Updated hash map $H$ with chunks loaded or unloaded, and a list of chunks to render [G].

**Data Structures:**
*   **Hash Map $H$:** A dictionary mapping a 3D coordinate tuple $(cx, cy, cz)$ to a `Chunk` object [S1, unofficial]. The `Chunk` class disables copy and move constructors and assignment operators to prevent accidental memory duplication [S1, unofficial].
*   **Area of Interest (AoI):** A cube defined by the camera position and render distance [S1, unofficial].

**Algorithm Steps:**
1.  **Define AoI:** Calculate the bounding box of the AoI using the camera position $(C_x, C_y, C_z)$ and render distance $R$:
    $$
    \begin{aligned}
    x_{min} &= C_x - R, & x_{max} &= C_x + R \\
    y_{min} &= C_y - R, & y_{max} &= C_y + R \\
    z_{min} &= C_z - R, & z_{max} &= C_z + R
    \end{aligned}
    $$
    [S1, unofficial]

2.  **Load/Render Active Chunks:** Iterate through all integer chunk coordinates $(cx, cy, cz)$ within the AoI bounds $[x_{min}, x_{max}] \times [y_{min}, y_{max}] \times [z_{min}, z_{max}]$ [S1, unofficial].
    *   If $(cx, cy, cz)$ exists in $H$: Fetch the chunk object and render it [S1, unofficial].
    *   If $(cx, cy, cz)$ does not exist in $H$: Create a new chunk object, insert it into $H$, and render it [S1, unofficial].

3.  **Unload Inactive Chunks:** Iterate through all keys in $H$ [S1, unofficial].
    *   If a chunk's coordinate $(cx, cy, cz)$ is outside the AoI bounds: Delete the chunk object from memory and remove the entry from $H$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_chunks(camera_pos, render_distance, chunk_hashmap):
    # 1. Define AoI bounds
    cx, cy, cz = camera_pos
    x_min, x_max = cx - render_distance, cx + render_distance
    y_min, y_max = cy - render_distance, cy + render_distance
    z_min, z_max = cz - render_distance, cz + render_distance

    # 2. Load/Render chunks inside AoI
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            for z in range(z_min, z_max + 1):
                key = (x, y, z)
                if key not in chunk_hashmap:
                    # Create chunk data for key [G]
                    chunk_hashmap[key] = None
                # Render chunk_hashmap[key] [G]

    # 3. Unload chunks outside AoI
    keys_to_remove = []
    for key, chunk in chunk_hashmap.items():
        kx, ky, kz = key
        if not (x_min <= kx <= x_max and y_min <= ky <= y_max and z_min <= kz <= z_max):
            keys_to_remove.append(key)
    
    for key in keys_to_remove:
        del chunk_hashmap[key]
```

**Parameters:**
*   **Render Distance ($R$):** The radius defining the AoI [S1, unofficial]. Typical values depend on performance constraints; e.g., $R=16$ or $R=32$ [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Management:** Accidental copying of chunk objects can lead to memory leaks or double-free errors [S1, unofficial]. Disabling copy and move semantics is recommended [S1, unofficial].
*   **Hashing:** Hashing 3D tuples requires explicit implementation in languages like C++ that lack built-in tuple hashers [S1, unofficial].

## Subtopics

### Underground Sub-chunk Culling
An optimization where the rendering and loading of sub-chunks (vertical subdivisions of a chunk) are reduced when the camera is underground [S2, unofficial]. This can result in up to 70x fewer sub-chunks being drawn and loaded compared to non-underground scenarios [S2, unofficial].

### Dense 2D Array for Area of Interest
A variant using a 2D array indexed by $[x, z]$ coordinates instead of a hash map [S3, unofficial]. This is suitable when the AoI is densely packed with valid chunks (e.g., all adjacent locations are filled) [S3, unofficial]. It offers faster read performance than pointer arrays because it avoids an extra memory jump to fetch chunk data, though it is less flexible for sparse worlds [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Loading is $O(AoI_{size})$ where $AoI_{size}$ is the number of chunks in the render distance cube [G]. Unloading is $O(N)$ where $N$ is the number of currently loaded chunks, as every entry must be checked against the AoI [S1, unofficial].
*   **Memory Complexity:** $O(N)$, proportional to the number of loaded chunks [G].
*   **Performance:** In tests on an Apple M4, a render distance of 16 with 71 million voxels resulted in a frame time of 5.1 ms [S2, unofficial].
*   **Strengths:** Simple to implement; handles sparse worlds well; effective culling reduces draw calls significantly (e.g., 70x reduction underground) [S2, unofficial].
*   **Limitations:** Hash map lookups and iteration can be slower than contiguous array access for dense worlds [S3, unofficial].

## Background
This method is used in engines like Minecraft, where the AoI is densely packed [S3, unofficial]. It was implemented in the "mutiny" voxel engine project to handle memory management and rendering culling [S1, unofficial].

## Sources
[S1] kotychok/mutiny, https://github.com/kotychok/mutiny, fetched 2026-10-27 (unofficial)
[S2] DanielWLiu07/voxel-engine, https://github.com/DanielWLiu07/voxel-engine, fetched 2026-10-26 (unofficial)
[S3] Unity3D: Efficiently loading chunks in an infinite voxel engine, https://gamedev.stackexchange.com/questions/101463/unity3d-efficiently-loading-chunks-in-an-infinite-voxel-engine, fetched 2026-10-26 (unofficial)
