# Heightmap Combination & Seamless Terrain Generation

Also called: Map Generation from Heightmaps, Seamless Terrain Generation via Heightmap Stitching

## Overview
This method generates macroscopic terrain by stitching together multiple pre-existing heightmaps into a single seamless composite, using simplex noise to guide region selection and blending [S1, unofficial]. It differs from pure procedural noise generation by leveraging high-fidelity source data and optimizes memory bandwidth by packing multiple heightmaps into a single RGB or RGBA texture for simultaneous retrieval [S1, unofficial]. It builds on [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md) and relates to [Terrain Generation via Noise](2412-terrain-generation-via-noise.md), [Procedural Terrain Feature Generation](2572-procedural-terrain-feature-generation.md), [Smooth Terrain Grid](5026-smooth-terrain-grid.md), [Heightmap generation via circular displacements](5186-heightmap-generation-via-circular-displacements.md), [Terrain Skinning via Perturbation Function](13510-terrain-skinning-via-perturbation-function.md), [Far-Terrain Grid Generation](15837-far-terrain-grid-generation.md), [Heightmap-based Chunk Processing](18783-heightmap-based-chunk-processing.md), [Procedural Island Generation](21427-procedural-island-generation.md), [Diamond-Square Heightmap Generation](21582-diamond-square-heightmap-generation.md), and [Heightmap Terrain](22654-heightmap-terrain.md).

## How it works
**Inputs:**
*   $N$ source heightmaps (typically $N=6$ in the reference implementation, each of large resolution) [S1, unofficial].
*   A simplex noise function $S(x, y, z)$ [S1, unofficial].
*   Target water coverage percentage $P_{\text{water}}$ (e.g., $0.5$ for $50\%$) [S1, unofficial].

**Outputs:**
*   A final terrain heightmap at the desired resolution [S1, unofficial].
*   A determined sea level threshold [S1, unofficial].

**Data Structures:**
*   **Combined Texture:** A single RGB or RGBA image where each channel stores one of the source heightmaps (the first heightmap maps to the Red channel, the second to Green, the third to Blue, and an optional fourth to Alpha) [S1, unofficial]. This allows a single texture fetch to retrieve $N$ height values simultaneously [S1, unofficial].
*   **Height Histogram:** An array counting pixel occurrences per height value, used to derive the sea level [S1, unofficial].

**Preprocessing:**
1.  **Seamless Stitching:** The source heightmaps are combined and made seamless in an image editor (e.g., Photoshop) to facilitate the stitching process [S1, unofficial].

**Algorithm Steps:**
1.  **Macroscopic Terrain Generation:** For each output pixel $(x, y)$, compute a simplex noise value $n = S(x, y, z_{\text{offset}})$ [S1, unofficial]. Use $n$ to sample from random areas on the combined texture and stitch them together, analogous to using a clone stamp tool [S1, unofficial].
2.  **Recursive Detail Generation:** Recursively sample from the generated macroscopic map to produce finer details down to the voxel level [S1, unofficial].
3.  **Sea Level Determination:** Generate a histogram of terrain heights, counting the number of pixels $C(h)$ for each height value $h$ [S1, unofficial]. Line up the histogram amounts to form a cumulative distribution [S1, unofficial]. Find the height threshold $H_{\text{sea}}$ such that the cumulative distribution reaches the target water coverage percentage of the total pixel count [S1, unofficial]. For a $50\%$ target, this corresponds to looking halfway down the cumulative line [S1, unofficial].

**Parameters:**
*   Number of source heightmaps: $6$ (reference) [S1, unofficial].
*   Target water coverage: Arbitrary (e.g., $50\%$) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The author notes the method is not physically correct, treating it as a visual approximation [S1, unofficial].
*   **Seamless Requirement:** Source heightmaps must be made seamless in an image editor before combination to prevent boundary artifacts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_terrain(heightmaps, simplex_noise_func, target_water_pct):
    # Combine N heightmaps into a single RGB or RGBA image
    # Channels map directly to heightmaps: R->H0, G->H1, B->H2, A->H3
    combined_tex = heightmaps  # Conceptual combined texture structure
    H, W = len(heightmaps[0]), len(heightmaps[0][0])
    macro_map = [[0.0 for _ in range(W)] for _ in range(H)]
    
    for y in range(H):
        for x in range(W):
            # Compute simplex noise value to guide sampling
            noise_val = simplex_noise_func(x, y, 0.0)
            # Sample from random areas on the combined texture and stitch
            # Exact blending/selection logic is not specified in the source [G]
            h = sample_and_stitch(combined_tex, x, y, noise_val)
            macro_map[y][x] = h
            
    # Recursively sample from the macroscopic map for finer details down to voxel level
    # Specific recursive parameters are not provided [G]
    final_map = recursive_detail_pass(macro_map)
    
    # Sea level determination
    hist = compute_histogram(final_map)
    cum = [0] * len(hist)
    cum[0] = hist[0]
    for i in range(1, len(hist)):
        cum[i] = cum[i-1] + hist[i]
    total_pixels = cum[-1]
    target_count = int(total_pixels * target_water_pct)
    sea_level = find_value_at_percentile(cum, target_count)
    
    return final_map, sea_level

def sample_and_stitch(tex, x, y, noise_val):
    # Use noise to select region/channel from combined texture
    # Source describes cloning/stitching regions guided by simplex noise [G]
    channel_idx = int(((noise_val + 1.0) / 2.0) * (len(tex) - 1))
    return tex[channel_idx][y][x]

def recursive_detail_pass(map_data):
    # Recursively sample for finer details down to voxel level
    # Exact recursion depth and interpolation method not specified [G]
    return map_data

def compute_histogram(data):
    # Count occurrences of each height value
    counts = [0] * 256
    for row in data:
        for h in row:
            idx = int(h) % 256
            counts[idx] += 1
    return counts

def find_value_at_percentile(cum_counts, target_count):
    # Find height index where cumulative count meets target
    for i, c in enumerate(cum_counts):
        if c >= target_count:
            return i
    return len(cum_counts) - 1
```

## Subtopics

### Sea Level Determination via Height Histogram
This step calculates the sea level threshold to achieve a specific water coverage percentage by analyzing the height distribution of the generated terrain [S1, unofficial]. It involves generating a histogram of terrain heights, computing the cumulative distribution, and selecting the height value corresponding to the target percentage (e.g., $50\%$ water coverage) [S1, unofficial].

## Operating characteristics
Memory bandwidth is optimized by packing $N$ heightmaps into a single texture, reducing the number of texture fetches per pixel [S1, unofficial]. The reference implementation uses $6$ large heightmaps but retrieves them simultaneously [S1, unofficial]. The method requires pre-processing source heightmaps to be seamless and is a visual approximation rather than a physically based simulation [S1, unofficial]. It is suitable when high-fidelity terrain features from existing data are desired and performance optimization via texture packing is needed [S1, unofficial].

## Background
The method was described in a technical overview of a game's map and world generation pipeline [S1, unofficial]. It operates as part of a procedural generation system that also handles city placement and road generation [S1, unofficial].

## Sources
[S1] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
