# Choosing Alternative Resolutions

Also called: Choosing an alternate resolution given a node’s bitmap, Finding Lower Resolution Levels

## Overview
This method selects a valid, cache-resident resolution level for volume rendering when the desired resolution is not available in the cache [S1, unofficial]. It solves the problem of missing data bricks by iteratively searching for alternative resolutions based on a node's residency bitmap, prioritizing lower resolutions before higher ones [S1, unofficial]. It sets itself apart from sibling methods by using explicit bitwise masks on a node's partial-mapping state to filter candidates before performing cache lookups, avoiding exhaustive searches [S1, unofficial].

## How it works
**Inputs:**
*   `node.bitmap`: A bitmask representing the resolution levels for which the node is partially mapped in the cache [S1, unofficial].
*   `resolutionLevel`: The index of the desired resolution level (which is currently unmapped or failed) [S1, unofficial].
*   `ray`: The current ray being processed (used to determine specific page mapping status) [S1, unofficial].

**Outputs:**
*   `nextResolution`: The index of the next valid resolution level to attempt, or `NONE` if no valid level exists [S1, unofficial].

**Data Structures:**
*   **Resolution Ordering:** Resolution levels are indexed from $0$ (highest resolution) to $k$ (lowest resolution) [S1, unofficial].
*   **Bitmap:** An integer or bit-array where the $i$-th bit is set if the node is partially mapped at resolution level $i$ [S1, unofficial].

**Algorithm Steps:**
1.  **Attempt Lower Resolutions:**
    *   Compute a mask of resolution levels that are strictly lower than `resolutionLevel` and for which the node is partially mapped. This is done by performing a logical AND between `node.bitmap` and a precomputed constant mask representing all resolutions lower than `resolutionLevel` [S1, unofficial].
    *   If the resulting mask is zero, no lower resolutions are available; proceed to Step 2 [S1, unofficial].
    *   Otherwise, identify the index of the first trailing one-bit in the mask. This index corresponds to the next lower resolution level [S1, unofficial].
    *   Check if the page for this resolution is unmapped for the current ray. If it is unmapped, repeat the search for the next lower resolution (iterating through the bitmap) until a mapped page is found or no lower resolutions remain [S1, unofficial].

2.  **Attempt Higher Resolutions:**
    *   If all lower resolution attempts fail (or if the initial lower resolution search yields no mapped pages), attempt higher resolutions [S1, unofficial].
    *   Compute a mask of resolution levels strictly higher than `resolutionLevel` that are partially mapped [S1, unofficial].
    *   Identify the index of the first trailing one-bit in this mask (which corresponds to the next higher resolution, i.e., the smallest index less than `resolutionLevel` that is set) [S1, unofficial].
    *   Check if the page for this resolution is unmapped. If unmapped, iterate to the next higher resolution until a mapped page is found or no higher resolutions remain [S1, unofficial].

3.  **Return Result:**
    *   If a valid resolution with a mapped page is found, return its index [S1, unofficial].
    *   If no valid resolution is found in either direction, return `NONE` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
NONE = -1

def choose_alternate_resolution(node_bitmap, resolution_level, ray):
    # Step 1: Try lower resolutions (higher indices) first
    lower_mask = node_bitmap & get_lower_resolutions_mask(resolution_level)
    current_resolution = first_trailing_bit(lower_mask)

    while current_resolution != NONE:
        page = get_page(ray, current_resolution)
        if not page.unmapped:
            return current_resolution
        # Clear the current bit to find the next candidate
        lower_mask &= ~(1 << current_resolution)
        current_resolution = first_trailing_bit(lower_mask)

    # Step 2: If lower resolutions failed, try higher resolutions (lower indices)
    higher_mask = node_bitmap & get_higher_resolutions_mask(resolution_level)
    current_resolution = first_trailing_bit(higher_mask)

    while current_resolution != NONE:
        page = get_page(ray, current_resolution)
        if not page.unmapped:
            return current_resolution
        # Clear the current bit to find the next candidate
        higher_mask &= ~(1 << current_resolution)
        current_resolution = first_trailing_bit(higher_mask)

    return NONE

def get_lower_resolutions_mask(resolution_level):
    # Returns a bitmask with all bits set for resolutions strictly lower than resolution_level.
    # Since 0 is highest and k is lowest, 'lower' means index > resolution_level.
    # Implemented as a precomputed constant mask per resolution level [G].
    # Assuming a maximum resolution index of 31 for a 32-bit integer:
    return ((1 << 32) - 1) ^ ((1 << (resolution_level + 1)) - 1)

def get_higher_resolutions_mask(resolution_level):
    # Returns a bitmask with all bits set for resolutions strictly higher than resolution_level.
    # 'Higher' means index < resolution_level.
    return (1 << resolution_level) - 1

def first_trailing_bit(value):
    # Returns the index of the least significant set bit (first trailing one-bit).
    # If value is 0, returns NONE.
    # S1 notes this equals the number of consecutive trailing zero bits from LSB [G].
    if value == 0:
        return NONE
    return (value & -value).bit_length() - 1

def get_page(ray, resolution_level):
    # Queries the residency cache for the brick corresponding to the ray and resolution level.
    # Returns a page object where page.unmapped is True if the ray falls in an unmapped region [G].
    class Page:
        def __init__(self, unmapped):
            self.unmapped = unmapped
    # Implementation depends on renderer's cache state and ray-node intersection [G].
    return Page(unmapped=False)
```

**Parameters:**
*   **Resolution Ordering:** $0$ is the highest resolution, $k$ is the lowest [S1, unofficial].
*   **Search Strategy:** The method prioritizes lower resolutions (coarser) before higher resolutions (finer) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **No Valid Resolution:** If the bitmap is zero or no mapped pages are found for any candidate resolution, the method returns `NONE` [S1, unofficial].
*   **Unmapped Pages:** The node's bitmap only indicates partial mapping at the node level [S1, unofficial]. A specific ray may still fall into an unmapped region within a partially mapped node [S1, unofficial]. The algorithm must iterate through candidates to find a mapped page [S1, unofficial].
*   **Bit Manipulation:** If `firstTrailingBit` is not available, the index can be computed as the number of consecutive trailing zero bits from the least significant bit [S1, unofficial].

## Subtopics

### [Level-of-detail texture mapping](13614-level-of-detail-texture-mapping.md)
Level-of-detail texture mapping reduces fragment shader load by rasterizing lower-resolution texture blocks whenever local volume detail or projected resolution allows. It differs from brute-force volume rendering by adapting the sampling density to the visual significance of the region, rather than processing every voxel at full resolution. Choose it when fragment shader load is the bottleneck and projected resolution permits [G].

### Screen-Space Adaptive Resolution
Screen-Space Adaptive Resolution techniques adaptively render depending on screen resolution, rendering display-aware resolutions potentially lower than data resolution to reduce computation and texture memory requirements [S2, unofficial]. It uses deeper level values (higher resolution) for areas closer to regions of interest and lower resolution for other areas [S2, unofficial]. Choose it when display resolution limits visual benefit or memory bandwidth is constrained [G].

### Multiresolution AMR Rendering for Interactivity
Multiresolution AMR Rendering for Interactivity renders lower-resolution approximations by ignoring some of the more refined levels during grid homogenization [S3, unofficial]. Coarser-resolution cells overlaid by finer-resolution cells contain valid data, so ignoring finer levels gracefully decreases image quality and rendering time [S3, unofficial]. Choose it for interactive AMR visualization where frame rate is prioritized over full detail [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The search for an alternative resolution is bounded by the number of resolution levels $k$ [S1, unofficial]. In the worst case, it iterates through all lower and higher levels, resulting in $O(k)$ operations per ray, where each operation involves bitwise logic and page lookup [S1, unofficial].
*   **Memory Complexity:** The method requires storing a bitmap per node in the residency octree, which is $O(1)$ per node relative to the number of resolution levels [S1, unofficial].
*   **Performance:** By avoiding random searches through all resolution levels and using bitmaps, the method efficiently finds cache-resident bricks [S1, unofficial].
*   **Strengths:** Efficient fallback mechanism for missing cache data; leverages hardware bitwise operations for speed [S1, unofficial].
*   **Limitations:** Does not guarantee optimal visual quality; may result in rendering at significantly lower resolutions if higher ones are not cached [S1, unofficial].
*   **When to Use:** When using a mixed-resolution multi-volume renderer with a residency octree and cache misses occur [S1, unofficial].

## Background
The method originates from research on scalable web-based volume rendering of large biomedical datasets [S1, unofficial]. It is part of a mixed-resolution multi-volume rendering system that uses a residency octree to manage cache efficiency [S1, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S3] Remote Interactive Direct Volume Rendering of AMR Data, https://www.osti.gov/servlets/purl/799586, fetched 2026-10-26 (unofficial)
