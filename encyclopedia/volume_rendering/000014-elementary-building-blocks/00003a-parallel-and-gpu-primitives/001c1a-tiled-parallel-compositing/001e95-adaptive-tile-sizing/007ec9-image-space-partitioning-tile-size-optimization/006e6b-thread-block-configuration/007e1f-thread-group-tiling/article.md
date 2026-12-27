# Thread Group Tiling

Also called: Thread Group Tiling X

## Overview
Thread Group Tiling is a utility function that maps thread groups (Compute Shader Thread Groups, or CTAs) into tiles of a specified width to optimize memory access patterns or load balancing [S1, unofficial]. It reorders the execution order of thread groups in a 2D dispatch grid by grouping spatially adjacent groups into contiguous blocks [S1, unofficial].

## How it works
The method takes the dispatch grid dimensions, thread block dimensions, local thread ID, and a target tile width as inputs, and outputs a swizzled 2D thread group ID and a swizzled 2D thread ID [S1, unofficial]. The core logic flattens the 2D group ID, calculates the tile membership, handles an imperfect final tile when grid dimensions are not multiples of the tile width, and applies a swizzle operation to reorder the linear ID [S1, unofficial].

**Inputs:**
- `dispatchGridDim`: `uvec2` representing the total number of thread groups in the X and Y dimensions (`gl_NumWorkGroups.xy`) [S1, unofficial].
- `ctaDim`: `uvec2` representing the number of threads per group in X and Y (`gl_WorkGroupSize.xy`) [G].
- `groupThreadID`: `uvec2` representing the local thread ID within the current group (`gl_LocalInvocationID.xy`) [G].
- `groupId`: `uvec2` representing the current thread group ID (`gl_WorkGroupID.xy`) [G].
- `maxTileWidth`: `uint`, the desired width of a tile in terms of number of thread groups [S1, unofficial].

**Outputs:**
- A struct `VGroupThreadID` containing:
  - `groupID`: `uvec2`, the swizzled thread group ID [S1, unofficial].
  - `threadID`: `uvec2`, the swizzled thread ID [S1, unofficial].

**Data Structures:**
- `VGroupThreadID`:
  - `groupID`: `uvec2` [S1, unofficial].
  - `threadID`: `uvec2` [S1, unofficial].

**Parameters:**
- `maxTileWidth`: Recommended values are 8, 16, or 32 [S1, unofficial].

**Algorithm Steps:**
1. **Flatten Group ID:** Calculate a linear index for the current thread group in row-major order [S1, unofficial].
   $$ vThreadGroupIDFlattened = dispatchGridDim.x \times groupId.y + groupId.x $$
2. **Calculate Tile Capacity:** Determine how many thread groups fit into a "perfect" tile (a tile that fully spans the Y dimension of the dispatch grid) [S1, unofficial].
   $$ Number\_of\_CTAs\_in\_a\_perfect\_tile = maxTileWidth \times dispatchGridDim.y $$
3. **Calculate Perfect Tiles Count:** Determine how many full-width tiles fit across the X dimension [S1, unofficial].
   $$ Number\_of\_perfect\_tiles = dispatchGridDim.x / maxTileWidth $$
4. **Calculate Total CTAs in Perfect Tiles:**
   $$ Total\_CTAs\_in\_all\_perfect\_tiles = Number\_of\_perfect\_tiles \times maxTileWidth \times dispatchGridDim.y $$
5. **Determine Tile ID:** Identify which tile the current thread group belongs to [S1, unofficial].
   $$ Tile\_ID\_of\_current\_CTA = vThreadGroupIDFlattened / Number\_of\_CTAs\_in\_a\_perfect\_tile $$
6. **Determine Local CTA ID:** Calculate the position of the current CTA within its tile [S1, unofficial].
   $$ Local\_CTA\_ID\_within\_current\_tile = vThreadGroupIDFlattened \% Number\_of\_CTAs\_in\_a\_perfect\_tile $$
7. **Handle Imperfect Last Tile:** If the current CTA is in the last, potentially incomplete tile (where the X dimension does not reach `maxTileWidth`), calculate the actual width of that last tile [S1, unofficial].
   - If `Total_CTAs_in_all_perfect_tiles <= vThreadGroupIDFlattened` and `dispatchGridDim.x % maxTileWidth != 0`:
     $$ X\_dimension\_of\_last\_tile = dispatchGridDim.x \% maxTileWidth $$
     $$ Local\_CTA\_ID\_y\_within\_current\_tile = Local\_CTA\_ID\_within\_current\_tile / X\_dimension\_of\_last\_tile $$
     $$ Local\_CTA\_ID\_x\_within\_current\_tile = Local\_CTA\_ID\_within\_current\_tile \% X\_dimension\_of\_last\_tile $$
   - Else:
     $$ Local\_CTA\_ID\_y\_within\_current\_tile = Local\_CTA\_ID\_within\_current\_tile / maxTileWidth $$
     $$ Local\_CTA\_ID\_x\_within\_current\_tile = Local\_CTA\_ID\_within\_current\_tile \% maxTileWidth $$
8. **Calculate Swizzled Flattened ID:** Reorder the linear ID to group thread groups spatially [S1, unofficial].
   $$ Swizzled\_vThreadGroupIDFlattened = Tile\_ID\_of\_current\_CTA \times maxTileWidth + Local\_CTA\_ID\_y\_within\_current\_tile \times dispatchGridDim.x + Local\_CTA\_ID\_x\_within\_current\_tile $$
9. **Unswizzle to 2D Group ID:** Convert the swizzled linear ID back to 2D coordinates [S1, unofficial].
   $$ SwizzledvThreadGroupID.y = Swizzled\_vThreadGroupIDFlattened / dispatchGridDim.x $$
   $$ SwizzledvThreadGroupID.x = Swizzled\_vThreadGroupIDFlattened \% dispatchGridDim.x $$
10. **Calculate Swizzled Thread ID:** Combine the swizzled group ID with the local thread ID to get the final swizzled thread ID [S1, unofficial].
    $$ SwizzledvThreadID.x = ctaDim.x \times SwizzledvThreadGroupID.x + groupThreadID.x $$
    $$ SwizzledvThreadID.y = ctaDim.y \times SwizzledvThreadGroupID.y + groupThreadID.y $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import Tuple

@dataclass
class VGroupThreadID:
    groupID: Tuple[int, int]
    threadID: Tuple[int, int]

def thread_group_tiling(dispatchGridDim: Tuple[int, int], ctaDim: Tuple[int, int], groupThreadID: Tuple[int, int], groupId: Tuple[int, int], maxTileWidth: int) -> VGroupThreadID:
    # 1. Flatten Group ID
    vThreadGroupIDFlattened = dispatchGridDim[0] * groupId[1] + groupId[0]

    # 2. Calculate number of CTAs in a perfect tile
    Number_of_CTAs_in_a_perfect_tile = maxTileWidth * dispatchGridDim[1]

    # 3. Calculate number of perfect tiles
    Number_of_perfect_tiles = dispatchGridDim[0] // maxTileWidth

    # 4. Calculate total CTAs in perfect tiles
    Total_CTAs_in_all_perfect_tiles = Number_of_perfect_tiles * maxTileWidth * dispatchGridDim[1]

    # 5. Calculate tile ID
    Tile_ID_of_current_CTA = vThreadGroupIDFlattened // Number_of_CTAs_in_a_perfect_tile

    # 6. Calculate local CTA ID within tile
    Local_CTA_ID_within_current_tile = vThreadGroupIDFlattened % Number_of_CTAs_in_a_perfect_tile

    # 7. Handle imperfect last tile
    if Total_CTAs_in_all_perfect_tiles <= vThreadGroupIDFlattened and dispatchGridDim[0] % maxTileWidth != 0:
        X_dimension_of_last_tile = dispatchGridDim[0] % maxTileWidth
        Local_CTA_ID_y_within_current_tile = Local_CTA_ID_within_current_tile // X_dimension_of_last_tile
        Local_CTA_ID_x_within_current_tile = Local_CTA_ID_within_current_tile % X_dimension_of_last_tile
    else:
        Local_CTA_ID_y_within_current_tile = Local_CTA_ID_within_current_tile // maxTileWidth
        Local_CTA_ID_x_within_current_tile = Local_CTA_ID_within_current_tile % maxTileWidth

    # 8. Calculate swizzled flattened ID
    Swizzled_vThreadGroupIDFlattened = Tile_ID_of_current_CTA * maxTileWidth + Local_CTA_ID_y_within_current_tile * dispatchGridDim[0] + Local_CTA_ID_x_within_current_tile

    # 9. Unswizzle to 2D group ID
    SwizzledvThreadGroupID_y = Swizzled_vThreadGroupIDFlattened // dispatchGridDim[0]
    SwizzledvThreadGroupID_x = Swizzled_vThreadGroupIDFlattened % dispatchGridDim[0]
    SwizzledvThreadGroupID = (SwizzledvThreadGroupID_x, SwizzledvThreadGroupID_y)

    # 10. Calculate swizzled thread ID
    SwizzledvThreadID_x = ctaDim[0] * SwizzledvThreadGroupID[0] + groupThreadID[0]
    SwizzledvThreadID_y = ctaDim[1] * SwizzledvThreadGroupID[1] + groupThreadID[1]
    SwizzledvThreadID = (SwizzledvThreadID_x, SwizzledvThreadID_y)

    return VGroupThreadID(groupID=SwizzledvThreadGroupID, threadID=SwizzledvThreadID)
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If `maxTileWidth` is 0 or `dispatchGridDim.x` is 0, the algorithm fails. `maxTileWidth` should be at least 1 [G].
- **Imperfect Tile Logic:** The logic for the last tile relies on `dispatchGridDim.x % maxTileWidth` [S1, unofficial]. If `maxTileWidth` divides `dispatchGridDim.x` evenly, the last tile is perfect, and the `else` branch is taken. If it does not divide evenly, the `if` branch handles the smaller width [S1, unofficial][G].
- **Precision:** All calculations use integer arithmetic. Ensure that `dispatchGridDim` and `maxTileWidth` are within the range of the integer type used to avoid overflow in intermediate products like `Total_CTAs_in_all_perfect_tiles` [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per thread group. The calculation involves a fixed number of arithmetic operations [G].
- **Memory Complexity:** $O(1)$ auxiliary memory. No additional data structures are allocated [G].
- **Strengths:** Simple to implement, no dynamic memory allocation, effective for load balancing in 2D grids [G].
- **Limitations:** Only optimizes for 2D grid layouts. The effectiveness depends on the choice of `maxTileWidth` relative to the hardware's cache line size and shared memory bank conflicts [G].

## Background
Thread Group Tiling is a utility function used in GPU compute shaders to reorder thread group execution for tiled parallel compositing frameworks [S1, unofficial]. It builds on the concept of thread block configuration [21615-thread-block-configuration.md] [G].

## Sources
[S1] AdamYuan/VkDiffGaussianRasterizer, https://github.com/AdamYuan/VkDiffGaussianRasterizer, fetched 2026-11-05 (unofficial)
