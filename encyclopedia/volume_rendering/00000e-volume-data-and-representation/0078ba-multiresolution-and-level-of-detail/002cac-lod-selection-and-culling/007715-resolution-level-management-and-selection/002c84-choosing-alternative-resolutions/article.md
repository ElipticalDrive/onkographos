# Choosing Alternative Resolutions

Also called: Choosing an alternate resolution given a node’s bitmap, Finding Lower Resolution Levels

## Overview
This method selects a valid, cache-resident resolution level for a volume brick when the desired resolution is not available in memory [S1, unofficial]. It leverages the node's bitmap of partially mapped resolutions to efficiently identify candidate levels, prioritizing lower resolutions before attempting higher ones [S1, unofficial]. It avoids random searches through all resolution levels by using local bitmask arithmetic to find the nearest available resolution within the hierarchy, ensuring that the selected brick is at least partially mapped [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** `node.bitmap` (bitmask of partially mapped resolutions), `resolutionLevel` (the index of the desired resolution level, which is currently unmapped or not resident), and a ray context for page fetching [S1, unofficial].
- **Output:** The index of a valid resolution level where the brick is partially mapped and resident, or `NONE` if no such level exists [S1, unofficial].

**Data Structures:**
- **Bitmap:** A bitmask where bit $i$ is set to $1$ if the node is partially mapped at resolution level $i$, and $0$ otherwise [G]. Resolution indices follow the convention where $0$ is the highest (finest) resolution and $k$ is the lowest (coarsest) [S1, unofficial].

**Algorithm Steps:**
The method implements a two-phase fallback strategy: first searching for lower resolutions, then higher resolutions [S1, unofficial].

1. **Attempt Lower Resolution:**
   - Compute a mask of resolutions that are both partially mapped in the node and strictly lower than the current `resolutionLevel` [S1, unofficial]. This is done by performing a bitwise AND between `node.bitmap` and a precomputed constant mask representing all resolutions lower than `resolutionLevel` [S1, unofficial].
   - If the resulting mask is zero, no lower resolution is available. Proceed to Step 2 [S1, unofficial].
   - Otherwise, identify the index of the first trailing one-bit in the mask. This index corresponds to the next lower resolution level [S1, unofficial].
   - Fetch the page for this candidate resolution [S1, unofficial].
   - If the page is unmapped, repeat the search for the next lower resolution by iterating through the bitmap until a mapped page is found or no lower resolutions remain [S1, unofficial].

2. **Attempt Higher Resolution:**
   - If the lower resolution search fails (either because no lower resolutions exist or all candidate lower resolutions resulted in unmapped pages), attempt to find a higher resolution [S1, unofficial].
   - Compute a mask of resolutions that are partially mapped and strictly higher than `resolutionLevel` [S1, unofficial].
   - Identify the index of the first leading one-bit (most significant set bit) in this mask, which corresponds to the next higher resolution index [S1, unofficial].
   - Fetch the page for this candidate resolution [S1, unofficial].
   - If the page is unmapped, iterate through higher resolutions until a mapped page is found or no higher resolutions remain [S1, unofficial].

3. **Result:**
   - Return the index of the first resolution level where a mapped page was successfully fetched [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def choose_alternative_resolution(node_bitmap, resolution_level, ray):
    # Phase 1: Try lower resolutions (higher index values)
    next_resolution = next_lower(node_bitmap, resolution_level)
    page = get_page(node, ray, next_resolution)
    while next_resolution is not None and page.unmapped:
        next_resolution = next_lower(node_bitmap, next_resolution)
        page = get_page(node, ray, next_resolution)
    
    if page.unmapped:
        # Phase 2: Try higher resolutions (lower index values) if lower failed
        next_resolution = next_higher(node_bitmap, resolution_level)
        page = get_page(node, ray, next_resolution)
        while next_resolution is not None and page.unmapped:
            next_resolution = next_higher(node_bitmap, next_resolution)
            page = get_page(node, ray, next_resolution)
            
    return next_resolution

def next_lower(partially_mapped, resolution):
    # Mask bits strictly greater than resolution (lower resolutions)
    lower = partially_mapped & get_lower_mask(resolution)
    if lower == 0:
        return None
    return first_trailing_bit_index(lower)

def next_higher(partially_mapped, resolution):
    # Mask bits strictly less than resolution (higher resolutions)
    higher = partially_mapped & get_higher_mask(resolution)
    if higher == 0:
        return None
    return first_leading_bit_index(higher)

def get_lower_mask(resolution):
    # Returns a mask with bits set for all indices > resolution
    # Assumes a fixed maximum number of levels (e.g., 32)
    return ~((1 << (resolution + 1)) - 1) & ((1 << 32) - 1)

def get_higher_mask(resolution):
    # Returns a mask with bits set for all indices < resolution
    return (1 << resolution) - 1

def first_trailing_bit_index(mask):
    """
    Returns the index of the first trailing one-bit (least significant set bit).
    If not available as a CPU instruction, compute as number of consecutive 
    trailing zero-bits from LSB.
    """
    if mask == 0:
        return None
    # Standard bit hack for LSB index
    return (mask & -mask).bit_length() - 1

def first_leading_bit_index(mask):
    """
    Returns the index of the first leading one-bit (most significant set bit).
    """
    if mask == 0:
        return None
    return mask.bit_length() - 1

def get_page(node, ray, resolution_level):
    # Fetches the brick page for the given resolution level.
    # Returns an object with an .unmapped attribute indicating residency.
    # Actual implementation queries the residency manager or cache.
    return Page(unmapped=False)

class Page:
    def __init__(self, unmapped):
        self.unmapped = unmapped
```

**Parameters:**
- **Resolution Ordering:** Index $0$ represents the highest resolution; index $k$ represents the lowest [S1, unofficial].
- **Fallback Strategy:** The default strategy prioritizes lower resolutions before higher ones [S1, unofficial]. Other strategies (e.g., alternating, or closest first) are possible but not the primary method described [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Unmapped Pages:** The bitmap only indicates partial mapping of the node, not ray-specific residency [S1, unofficial]. A candidate resolution may still be unmapped for the specific ray sample [S1, unofficial]. The algorithm must iterate through candidates, not just pick the first one from the mask [S1, unofficial].
- **No Available Resolutions:** If the bitmap is zero or no bits correspond to mapped pages in either direction, the method returns `NONE` [S1, unofficial].
- **Bitwise Operations:** If `firstTrailingBit` is not available as a hardware instruction, it must be computed as the number of consecutive trailing zero-bits from the least significant bit [S1, unofficial].

## Subtopics

### [Level-of-detail texture mapping](13614-level-of-detail-texture-mapping.md)
Level-of-detail texture mapping reduces fragment shader load by rasterizing lower-resolution texture blocks whenever local volume detail or projected resolution allows. It uses deeper level values (higher resolution) for areas closer to regions of interest and lower resolution for other areas.

### Screen-Space Adaptive Resolution
Techniques that adaptively render depending on screen resolution, rendering display-aware resolutions potentially lower than data resolution to reduce computation and texture memory requirements [S2, unofficial]. It effectively reduces the amount of samples in the data, decreasing computation and texture memory requirements, making it possible to render larger datasets and achieve interactive frame rates [S2, unofficial].

### Multiresolution AMR Rendering for Interactivity
To render lower-resolution approximations, this method ignores some of the more refined levels during grid homogenization [S3, unofficial]. Coarser-resolution cells overlaid by finer-resolution cells contain valid data, so ignoring finer levels gracefully decreases image quality and rendering time [S3, unofficial]. It also reduces image resolution during interaction and enlarges the resulting image using OpenGL’s pixel zoom feature [S3, unofficial]. Two user-adjustable settings control the resolution level for still images and transient images during interactive viewpoint changes [S3, unofficial]. This approach achieved interactive rendering rates of at least five frames per second for all data sets used [S3, unofficial].

## Operating characteristics
- **Time Complexity:** The bitmask operations (AND, trailing/leading bit extraction) are $O(1)$ or $O(\log k)$ depending on implementation, where $k$ is the number of resolution levels [G]. The iteration depends on the number of unmapped candidate levels, which is typically small [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per node (the bitmap) [G].
- **Performance:** By avoiding random searches through all resolution levels, this method significantly reduces cache misses and page fetch overhead [S1, unofficial].
- **Strengths:** Efficiently finds available resolutions using local node information; prevents unnecessary page faults by iterating through known partially mapped levels [S1, unofficial].
- **Limitations:** Relies on the accuracy of the bitmap; if the bitmap is stale or incorrect, the method may fail to find a valid resolution [S1, unofficial].

## Background
This method is part of mixed-resolution multi-volume rendering systems, specifically designed for residency management in octree-based volume data structures [S1, unofficial]. It was developed to handle the complexity of multi-resolution datasets where bricks may be available at different resolution levels in memory [S1, unofficial]. The approach is detailed in the context of scalable web-based volume rendering of large biomedical datasets [S1, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S3] Remote Interactive Direct Volume Rendering of AMR Data, https://www.osti.gov/servlets/purl/799586, fetched 2026-10-26 (unofficial)
