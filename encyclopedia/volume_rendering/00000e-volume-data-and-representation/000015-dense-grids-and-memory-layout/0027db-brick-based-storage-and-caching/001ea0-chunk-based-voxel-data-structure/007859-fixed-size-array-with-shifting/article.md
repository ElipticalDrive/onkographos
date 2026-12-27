# Fixed-Size Array with Shifting
## Overview
This method manages chunk-based voxel data by storing chunks in a contiguous, fixed-size array and physically shifting the entire array contents when the player transitions between chunks [S1, unofficial]. It provides a straightforward memory layout for infinite voxel worlds by replacing dynamic collections with a contiguous block [S1, unofficial].

## How it works
**Inputs:** Player world position and a fixed-size array of chunk references [S1, unofficial].
**Outputs:** A shifted array state where the player's current chunk is repositioned within the buffer [S1, unofficial].

**Data Structures:**
*   `ChunkArray`: A fixed-size 1D array of chunk references. The size matches the number of active chunks required to cover the visible world radius. Not given in the sources.
*   `Chunk`: A container holding the voxel data (e.g., a flat array of bytes or integers) [S1, unofficial].

**Steps:**
1. Calculate the target chunk index $(cx, cy, cz)$ that contains the player's current world position $(px, py, pz)$ using integer division: $idx = \lfloor pos / size \rfloor$ [G].
2. Compare the target chunk index with the current center chunk index stored in the array [G].
3. If they differ, shift the contiguous block of chunk references in the fixed-size array so that the target chunk aligns with the center position [S1, unofficial].
4. Fill newly exposed array slots at the edges with loaded chunk data [G].

**Parameters:**
*   Array size must be large enough to hold all active chunks. Not given in the sources.
*   Chunk dimensions are engine-specific. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Lag:** The primary pitfall is performance lag. Shifting the entire array involves costly memberwise copy operations every time the player enters a new chunk [S1, unofficial].
*   **Boundary Conditions:** Care must be taken when shifting near the edges of the fixed array to avoid overwriting data that hasn't been moved yet; `memmove` semantics are required for overlapping regions [G].
*   **Initialization:** The array must be pre-allocated with null or empty chunks before the first shift [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shift_chunk_array(player_pos, chunk_size, chunk_array, center_idx):
    # Calculate target chunk index [G]
    target_idx = tuple(p // c for p, c in zip(player_pos, chunk_size))
    # Map 3D chunk coordinates to 1D array index for shifting [G]
    # Assuming row-major layout: idx = cx * (cy_size * cz_size) + cy * cz_size + cz
    # For simplicity, we shift along the primary axis delta [G]
    delta = target_idx[0] - center_idx[0]
    if delta == 0:
        return target_idx
    n = len(chunk_array)
    if delta > 0:
        for i in range(n - 1, delta - 1, -1):
            chunk_array[i] = chunk_array[i - delta]
    elif delta < 0:
        for i in range(n + delta):
            chunk_array[i] = chunk_array[i - delta]
    # Fill newly exposed slots at edges with loaded chunk data [G]
    for i in range(n):
        if chunk_array[i] is None:
            # External chunk loading routine [G]
            pass
    return target_idx
```

## Subtopics

### Modulo-Based Array Indexing
This variant avoids shifting the chunk array entirely by using modulo arithmetic to map negative or out-of-bounds coordinates to valid array indices [S1, unofficial]. It maps world coordinates directly to array indices using wrap-around logic [S1, unofficial].
**Definition:** Access data using modulo arithmetic to handle negative indices [S1, unofficial].
**Code:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_data(x, y, z, data, size):
    # Source implementation adapted to Python [S1, unofficial]
    ix = size[0] + (x % size[0]) - 1 if x < 0 else x % size[0]
    iy = size[1] + (y % size[1]) - 1 if y < 0 else y % size[1]
    iz = size[2] + (z % size[2]) - 1 if z < 0 else z % size[2]
    return data[ix, iy, iz]
```
**Pitfall:** Implementation can be buggy due to the complexity of handling negative modulo operations correctly across different languages and edge cases [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Lookup is $O(1)$ [G]. Shifting is $O(N)$ where $N$ is the number of chunks in the array, occurring only when the player crosses a chunk boundary [G].
*   **Memory Complexity:** $O(N)$ for the fixed array of chunks [G].
*   **Performance:** Engines using this approach were faster than dictionary-based approaches for chunk loading but produced lag every time the player entered a new chunk [S1, unofficial].
*   **Strengths:** Simple to implement; cache-friendly due to contiguous memory layout; no hash collisions or tree traversal overhead [G].
*   **Limitations:** Discontinuous performance spikes during shifts; requires pre-allocating a fixed amount of memory; difficult to manage dynamic chunk resizing [G].
*   **When to use:** When chunk boundaries are predictable and the overhead of shifting is acceptable compared to the complexity of dynamic structures [G].
*   **When not to use:** When smooth performance is critical and chunk boundary crossings are frequent, or when the number of active chunks is highly variable [G].

## Background
This method is discussed in the context of implementing infinite voxel engines in Unity3D [S1, unofficial]. It is presented as one of three common approaches for managing chunk data in infinite terrain [S1, unofficial]. The author notes that while dictionary-based approaches were slow (10x slower chunk loading), the fixed-size array with shifting was faster but introduced lag [S1, unofficial].

## Sources
[S1] Unity3D: Efficiently loading chunks in an infinite voxel engine, https://gamedev.stackexchange.com/questions/101463/unity3d-efficiently-loading-chunks-in-an-infinite-voxel-engine, fetched 2026-10-26 (unofficial)
