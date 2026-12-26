# Tile-Based Neural Material Classification and Sorting

Also called: ClassificationA, ClassificationB, Mixed Tile Repacking, Tile-based classification

## Overview
This method is a two-pass compute shader pipeline that classifies 8×4 pixel tiles based on the neural material (MLP) index used by their pixels, separating them into uniform tiles (single MLP) and mixed tiles (multiple MLPs), then sorts mixed tiles to ensure uniform MLP usage per tile for efficient hardware matrix multiplication [S1]. It solves the problem of thread divergence in cooperative vector matrix multiplication by ensuring all pixels in the same workgroup use the same base matrix [S1]. Unlike [Coarse Raster](2807-coarse-raster.md), which focuses on early visibility culling, this method operates on the output of the Visibility pass to reorganize pixel data for the Lighting pass [S1].

## How it works
The method consists of two compute shader passes: `ClassificationA` and `ClassificationB` [S1].

### Inputs and Outputs
**Inputs:**
- Visibility buffer containing material IDs for each pixel [S1].
- Screen resolution (`_ScreenSize`) [S1].
- Tile dimensions (`_TileSize`), fixed at 8×4 pixels [S1].

**Outputs:**
- `_UniformTileAppendBuffer`: Append buffer for uniform tiles [S1].
- `_ComplexTileAppendBuffer`: Append buffer for mixed tiles [S1].
- `_ActiveTileAppendBuffer`: Append buffer for all active tiles [S1].
- `_IndexedTilesBufferRW`: Read-write buffer storing sorted pixel coordinates [S1].
- `_MLPUsageBufferRW`: Read-write buffer tracking MLP usage counts and offsets [S1].

### Data Structures
1. **`_UniformTileAppendBuffer`**: Append buffer storing workgroup IDs of tiles where all valid pixels share the same MLP index [S1].
2. **`_ComplexTileAppendBuffer`**: Append buffer storing workgroup IDs of tiles containing pixels with multiple different MLP indices [S1].
3. **`_ActiveTileAppendBuffer`**: Append buffer storing workgroup IDs of all tiles with at least one valid pixel [S1].
4. **`_ComplexTileConsumeBuffer`**: Consume buffer derived from `_ComplexTileAppendBuffer`, used by Pass 2 to process mixed tiles [S1].
5. **`_MLPUsageBufferRW`**: Read-write buffer indexed by material ID (`matID`) [S1].
    - Index `matID`: Stores the atomic usage count (number of pixels assigned to this MLP in the current batch) [S1].
    - Index `UNIQUE_MLP_COUNT + matID`: Stores the group offset for the specific material ID [S1].
6. **`_IndexedTilesBufferRW`**: Read-write buffer storing linearized pixel coordinates [S1].
    - Index: `tileGroupOffset * WORK_GROUP_SIZE + targetSlot` [S1].
    - Value: Linearized screen coordinate `x + y * _ScreenSize.x` [S1].

### Parameters
- **Tile Size**: 8×4 pixels, matching the workgroup size `[numthreads(8, 4, 1)]` [S1].
- **Valid Pixel Threshold**: A tile is considered uniform only if it has more than 16 valid pixels (`validPixelsCount > 16`) [S1].
- **WORK_GROUP_SIZE**: The size of a work group (32 threads), used as a multiplier for the tile group offset in the indexed tiles buffer [S1].
- **UNIQUE_MLP_COUNT**: An offset index into `_MLPUsageBufferRW` used to retrieve the group offset for a specific material ID [S1]. Not given in the sources.

### Steps and Formulas
1. **Pass 1 (ClassificationA)**: For each thread in the workgroup, retrieve the material ID for the current pixel using `visibility_buffer_mat_id(pixelCoords)` [S1].
2. Check if the material ID is valid [S1].
3. If valid, use wave-level intrinsics to find the minimum and maximum material IDs within the workgroup:
    - `maxID = WaveActiveMax(matID)`
    - `minID = WaveActiveMin(matID)` [S1]
4. Count the number of valid pixels in the workgroup:
    - `validPixelsCount = WaveActiveSum(1)` [S1]
5. If the thread is the first lane in the wave (`WaveIsFirstLane()`):
    - Calculate the flattened workgroup ID: `wgID = groupID.x + groupID.y * _TileSize.x` [S1].
    - If `maxID == minID` and `validPixelsCount > 16`, append `wgID` to `_UniformTileAppendBuffer` [S1].
    - Otherwise, append `wgID` to `_ComplexTileAppendBuffer` [S1].
    - Always append `wgID` to `_ActiveTileAppendBuffer` [S1].
6. **Pass 2 (ClassificationB)**: Consume a workgroup ID from `_ComplexTileConsumeBuffer` [S1].
7. Convert the workgroup ID to coordinates:
    - `wgX = workGroupID % _TileSize.x`
    - `wgY = workGroupID / _TileSize.x` [S1]
8. Compute pixel coordinates for each thread in the 8×4 workgroup:
    - `pixelCoords = uint2(wgX * 8 + groupThreadID.x, wgY * 4 + groupThreadID.y)` [S1]
9. For each thread, retrieve the material ID: `matID = visibility_buffer_mat_id(pixelCoords)` [S1].
10. If the material ID is valid:
    - Atomically increment the usage count for that material ID in `_MLPUsageBufferRW` and book a slot:
        - `targetSlot = InterlockedAdd(_MLPUsageBufferRW[matID], 1)` [S1]
    - Retrieve the offset for the current MLP group from `_MLPUsageBufferRW`:
        - `mlpGroupOffset = _MLPUsageBufferRW[UNIQUE_MLP_COUNT + matID]` [S1]
    - Store the pixel's linearized coordinate into `_IndexedTilesBufferRW` at the calculated offset:
        - `_IndexedTilesBufferRW[mlpGroupOffset * WORK_GROUP_SIZE + targetSlot] = pixelCoords.x + pixelCoords.y * _ScreenSize.x` [S1]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
WORK_GROUP_SIZE = 32  # 8 * 4
INVALID_MLP_ID = 0xFFFFFFFF
UNIQUE_MLP_COUNT = 1000  # Not given in the sources.

# Shared state for wave intrinsics (simulated)
wave_vals = [0] * 32

# Helper functions
def visibility_buffer_mat_id(coords):
    return visibility_buffer[coords[0] + coords[1] * _ScreenSize.x]

def valid_mat_id(matID):
    return matID != INVALID_MLP_ID

def WaveActiveMax(val, thread_id):
    wave_vals[thread_id] = val
    max_val = wave_vals[0]
    for i in range(1, 32):
        if wave_vals[i] > max_val:
            max_val = wave_vals[i]
    return max_val

def WaveActiveMin(val, thread_id):
    wave_vals[thread_id] = val
    min_val = wave_vals[0]
    for i in range(1, 32):
        if wave_vals[i] < min_val:
            min_val = wave_vals[i]
    return min_val

def WaveActiveSum(val, thread_id):
    wave_vals[thread_id] = val
    total = 0
    for i in range(32):
        total += wave_vals[i]
    return total

def WaveIsFirstLane(thread_id):
    return thread_id == 0

def InterlockedAdd(buffer, index, val):
    old = buffer[index]
    buffer[index] += val
    return old

def Consume(buffer):
    return buffer.pop(0)

# Pass 1: ClassificationA
def ClassificationA(groupID, pixelCoords, thread_id):
    matID = visibility_buffer_mat_id(pixelCoords)
    if valid_mat_id(matID):
        maxID = WaveActiveMax(matID, thread_id)
        minID = WaveActiveMin(matID, thread_id)
        validPixelsCount = WaveActiveSum(1, thread_id)

        wgID = groupID[0] + groupID[1] * _TileSize.x

        if WaveIsFirstLane(thread_id):
            _ActiveTileAppendBuffer.append(wgID)
            if maxID == minID and validPixelsCount > 16:
                _UniformTileAppendBuffer.append(wgID)
            else:
                _ComplexTileAppendBuffer.append(wgID)

# Pass 2: ClassificationB
def ClassificationB(groupThreadID, thread_id):
    workGroupID = Consume(_ComplexTileConsumeBuffer)
    wgX = workGroupID % _TileSize.x
    wgY = workGroupID // _TileSize.x
    pixelCoords = (wgX * 8 + groupThreadID[0], wgY * 4 + groupThreadID[1])

    matID = visibility_buffer_mat_id(pixelCoords)
    if valid_mat_id(matID):
        targetSlot = InterlockedAdd(_MLPUsageBufferRW, matID, 1)
        mlpGroupOffset = _MLPUsageBufferRW[UNIQUE_MLP_COUNT + matID]
        linear_coord = pixelCoords[0] + pixelCoords[1] * _ScreenSize.x
        _IndexedTilesBufferRW[mlpGroupOffset * WORK_GROUP_SIZE + targetSlot] = linear_coord
```

### Edge Cases and Pitfalls
- **Global Atomics**: The method uses global atomics for sorting mixed tiles [S1]. This is inefficient if the screen is filled with mixed tiles; shared memory atomics would be more suitable in that case [S1].
- **Uniform Tile Threshold**: A tile is only classified as uniform if it has more than 16 valid pixels [S1]. Tiles with fewer valid pixels, even if they share a single MLP, are treated as complex tiles [S1].
- **MLP Sharing**: The current implementation does not share unique MLPs for different materials [S1]. Sharing MLPs could reduce the number of mixed tiles and improve performance at the expense of quality [S1].

## Operating characteristics
- **Time Complexity**: The method requires two passes over the tiles [S1]. Pass 1 processes all tiles, and Pass 2 processes only the mixed tiles identified in Pass 1 [S1].
- **Memory Complexity**: Requires additional buffers for classification (`_UniformTileAppendBuffer`, `_ComplexTileAppendBuffer`, `_ActiveTileAppendBuffer`) and sorting (`_MLPUsageBufferRW`, `_IndexedTilesBufferRW`) [S1].
- **Performance**: When using wider MLPs (D >= 32), using cooperative vectors permits up to a ×40 speedup compared to software FMA [S1]. The classification itself takes approximately 0.035 ms for L=1 layer and D=16, scaling with MLP dimensions [S1].
- **Strengths**: Avoids divergence in the Lighting pass by ensuring all pixels in a workgroup use the same MLP, which is required for efficient cooperative vector matrix multiplication [S1].
- **Limitations**: Scaling issue: The classification is not optimal for screens filled with mixed tiles due to global atomics [S1].

## Background
This method was introduced by L. Belcour & A. Benyoub in the paper "Hardware Accelerated Neural Block Texture Compression with Cooperative Vectors" (Eurographics 2025) [S1]. It is part of the HW NBTC pipeline, designed to handle neural material compression and rendering efficiently on hardware supporting cooperative vectors [S1].

## Sources
[S1] Hardware Accelerated Neural Block Texture Compression with Cooperative Vectors, https://doi.org/10.2312/hpg20251173, fetched 2026-11-06
