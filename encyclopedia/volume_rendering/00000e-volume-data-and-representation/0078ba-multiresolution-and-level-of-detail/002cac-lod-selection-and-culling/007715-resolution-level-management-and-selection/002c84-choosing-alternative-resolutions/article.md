# Choosing Alternative Resolutions

Also called: Choosing an alternate resolution given a node’s bitmap, Finding Lower Resolution Levels

## Overview
This method selects a valid, cache-resident resolution level for a volume brick when the desired resolution is unavailable in the cache [S1, unofficial]. It leverages a bitmask of partially mapped resolutions stored in a residency-octree node to efficiently identify alternative levels without performing a random search through all hierarchy depths [S1, unofficial]. It is distinguished from sibling methods by its specific strategy of prioritizing lower-resolution (coarser) candidates before higher-resolution (finer) ones, and by its direct use of bitwise operations on the node's bitmap to determine the next candidate [S1, unofficial].

## How it works
**Inputs:**
*   `node.bitmap`: A bitmask where the $i$-th bit is set if the node is partially mapped at resolution level $i$ [S1, unofficial].
*   `resolutionLevel`: The index of the desired resolution level (currently unmapped or not cache-resident) [S1, unofficial].
*   `ray`: The current ray being processed, used to determine if a specific resolution page is unmapped for this ray [S1, unofficial].

**Outputs:**
*   `nextResolution`: The index of the next valid resolution level to attempt, or `NONE` if no valid alternative exists [S1, unofficial].

**Data Structures:**
*   **Resolution Order:** Levels are indexed from $0$ (highest resolution) to $k$ (lowest resolution) [S1, unofficial].
*   **Bitmap:** An integer or bitset where bit $i$ corresponds to resolution level $i$ [G].

**Algorithm:**
The method attempts to find a valid resolution by first searching for lower resolutions (coarser levels) and then, if necessary, higher resolutions (finer levels) [S1, unofficial].

1.  **Attempt Lower Resolutions:**
    *   Compute a mask of all resolution levels strictly lower than `resolutionLevel` and marked as partially mapped in `node.bitmap` using a logical AND with a precomputed constant mask [S1, unofficial].
    *   If the resulting mask is zero, no lower resolutions are available [S1, unofficial]. Proceed to Step 2.
    *   Otherwise, identify the index of the first trailing one-bit in the mask, which corresponds to the next lower resolution level [S1, unofficial].
    *   Check if the page for this resolution is unmapped for the current ray [S1, unofficial]. If it is unmapped, repeat the search for the next lower resolution by calling the lower-resolution finder with the current candidate as the new reference [S1, unofficial].
    *   If a valid resolution is found (page is mapped), return it [S1, unofficial].

2.  **Attempt Higher Resolutions:**
    *   If all lower resolutions were unmapped or none existed, attempt to find a higher resolution (finer level) [S1, unofficial].
    *   Compute a mask of all resolution levels strictly higher than `resolutionLevel` and marked as partially mapped [S1, unofficial].
    *   Identify the index of the first leading one-bit (highest set bit below the current level) to find the closest finer resolution [G].
    *   Check if the page is unmapped [S1, unofficial]. If so, iterate to the next higher valid resolution in the bitmap by repeating the mask and bit-position step [S1, unofficial].
    *   If a valid resolution is found, return it [S1, unofficial].

3.  **Failure:**
    *   If no valid resolution is found in either direction, return `NONE` [S1, unofficial].

**Pseudocode:**
The following pseudocode implements the core logic described in Algorithms 7.2 and 7.3 of [S1, unofficial]. It is self-contained and uses standard Python bit manipulation.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def choose_alternate_resolution(node_bitmap, resolution_level, ray):
    """
    Selects an alternative resolution level for a brick given the node's bitmap
    and the desired resolution level.
    
    Args:
        node_bitmap (int): Bitmask of partially mapped resolutions.
        resolution_level (int): The desired resolution index (0=highest, k=lowest).
        ray (Ray): The current ray, used to check page residency.
        
    Returns:
        int: The index of the next valid resolution level, or None if none found.
    """
    
    def get_lower_mask(level):
        """Returns a mask with bits set for all indices > level (coarser resolutions)."""
        return ~((1 << (level + 1)) - 1)

    def get_higher_mask(level):
        """Returns a mask with bits set for all indices < level (finer resolutions)."""
        return (1 << level) - 1

    def first_trailing_bit_index(n):
        """Returns the index of the least significant bit set to 1."""
        if n == 0:
            return None
        return (n & -n).bit_length() - 1

    def first_leading_bit_index(n):
        """Returns the index of the most significant bit set to 1."""
        if n == 0:
            return None
        return n.bit_length() - 1

    def next_lower(bitmap, last_tested):
        """Finds the next lower (coarser) resolution index from the bitmap."""
        candidates = bitmap & get_lower_mask(last_tested)
        if candidates == 0:
            return None
        return first_trailing_bit_index(candidates)

    def next_higher(bitmap, last_tested):
        """Finds the next higher (finer) resolution index from the bitmap."""
        candidates = bitmap & get_higher_mask(last_tested)
        if candidates == 0:
            return None
        return first_leading_bit_index(candidates)

    # [G] Queries the residency cache for the brick page at the given resolution and ray.
    def get_page(node, ray, res):
        return node.cache.query(ray, res)

    # Step 1: Try lower resolutions (coarser, higher index)
    next_res = next_lower(node_bitmap, resolution_level)
    page = get_page(None, ray, next_res) if next_res is not None else None
    
    while next_res is not None and page.unmapped:
        next_res = next_lower(node_bitmap, next_res)
        page = get_page(None, ray, next_res) if next_res is not None else None
        
    if next_res is not None and not page.unmapped:
        return next_res

    # Step 2: Try higher resolutions (finer, lower index)
    next_res = next_higher(node_bitmap, resolution_level)
    page = get_page(None, ray, next_res) if next_res is not None else None
    
    while next_res is not None and page.unmapped:
        next_res = next_higher(node_bitmap, next_res)
        page = get_page(None, ray, next_res) if next_res is not None else None
        
    return next_res
```

**Parameters:**
*   **Resolution Ordering:** $0$ is the highest resolution, $k$ is the lowest [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **No Hardware Support:** If the `firstTrailingBit` instruction is not available on the target platform, the index must be computed as the number of consecutive trailing zero-bits from the least significant bit [S1, unofficial].
*   **Unmapped Regions:** The bitmap only indicates if a node is *partially* mapped [S1, unofficial]. A specific ray may still fall into an unmapped region within a partially mapped brick [S1, unofficial]. The algorithm must iterate through candidates until a mapped page is found or all candidates are exhausted [S1, unofficial].
*   **None Return:** If no valid resolution is found in either direction, the method returns `NONE` [S1, unofficial].

## Subtopics

### Screen-Space Adaptive Resolution
Techniques that adaptively render depending on screen resolution, rendering display-aware resolutions potentially lower than data resolution to reduce computation and texture memory requirements [S2, unofficial]. Deeper level values (higher resolution) are used for areas closer to regions of interest, while lower resolution is applied elsewhere [S2, unofficial].

### Multiresolution AMR Rendering for Interactivity
To render lower-resolution approximations, some refined levels are ignored during grid homogenization, as coarser-resolution cells overlaid by finer-resolution cells contain valid data, gracefully decreasing image quality and rendering time [S3, unofficial]. Two user-adjustable settings control the resolution level for still images and transient images during interactive viewpoint changes [S3, unofficial]. Image resolution can be reduced during interaction and enlarged using OpenGL’s pixel zoom feature [S3, unofficial]. Combining these techniques achieves interactive rendering rates of at least five frames per second [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The bitwise operations (AND, trailing bit count) are $O(1)$ or $O(\log k)$ depending on the bit width $k$ [G]. The iteration depends on the number of unmapped resolutions, which is typically small [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space per node (the bitmap) [G].
*   **Strengths:** Efficiently finds cache-resident resolutions without random searches [S1, unofficial]. Leverages hardware bit manipulation instructions [G].
*   **Limitations:** Relies on the accuracy of the bitmap [S1, unofficial]. May result in suboptimal resolution if the closest levels are unmapped [G].
*   **When to Use:** When rendering large volumes with mixed-resolution data and cache residency is managed via octrees/bitmaps [S1, unofficial].
*   **When Not to Use:** When the bitmap is not available or when a different strategy (e.g., always preferring higher resolution) is required [S1, unofficial].

## Background
The method originates from mixed-resolution multi-volume rendering systems, specifically described in the context of residency-octrees and bitmap-based cache management [S1, unofficial]. It is part of a broader family of LOD selection and culling techniques that map continuous geometric metrics to discrete resolution levels [G].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S3] Remote Interactive Direct Volume Rendering of AMR Data, https://www.osti.gov/servlets/purl/799586, fetched 2026-10-26 (unofficial)
