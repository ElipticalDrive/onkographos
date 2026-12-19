# Heightmap Combination & Seamless Terrain Generation

Also called: Map Generation from Heightmaps, Seamless Terrain Generation via Heightmap Stitching

## Overview
This method generates macroscopic terrain by stitching together multiple pre-existing heightmaps into a single seamless composite, using simplex noise to guide region selection and blending [S1, unofficial]. It differs from pure procedural noise generation by leveraging high-fidelity source data and optimizes memory bandwidth by packing multiple heightmaps into a single RGB or RGBA texture for simultaneous retrieval [S1, unofficial].

## How it works
**Inputs:**
*   $N$ source heightmaps (typically $N=6$ in the reference implementation, each of significant resolution) [S1, unofficial].
*   A simplex noise function $S(x, y, z)$ [S1, unofficial].
*   Target water coverage percentage $P_{\text{water}}$ (e.g., $0.5$ for $50\%$) [S1, unofficial].

**Outputs:**
*   A final terrain heightmap at the desired resolution [S1, unofficial].
*   A determined sea level threshold [S1, unofficial].

**Data Structures:**
*   **Combined Texture:** A single RGB or RGBA image where each channel stores one of the source heightmaps [S1, unofficial]. This allows a single texture fetch to retrieve $N$ height values simultaneously [S1, unofficial].
*   **Height Histogram:** An array or map counting pixel occurrences per height value, used to derive the sea level [S1, unofficial].

**Preprocessing:**
1.  **Seamless Stitching:** The source heightmaps are combined and made seamless in an image editor (e.g., Photoshop) to facilitate the stitching process [S1, unofficial].

**Algorithm Steps:**
1.  **Macroscopic Terrain Generation:**
    For each output pixel $(x, y)$:
    a.  Compute a simplex noise value $n = S(x, y, z_{\text{offset}})$ [S1, unofficial].
    b.  Use $n$ to sample from random areas on the combined texture and stitch them together, analogous to using a clone stamp tool [S1, unofficial].
    c.  Retrieve the height value $h$ from the combined texture at the corresponding UV coordinate [S1, unofficial].
2.  **Recursive Detail Generation:**
    a.  Recursively sample from the generated macroscopic map to produce finer details down to the voxel level [S1, unofficial].
3.  **Sea Level Determination:**
    a.  Generate a histogram of terrain heights, counting the number of pixels $C(h)$ for each height value $h$ [S1, unofficial].
    b.  Line up the histogram amounts to form a cumulative distribution [S1, unofficial].
    c.  Normalize the cumulative distribution by the total number of pixels $T$ [S1, unofficial].
    d.  Find the height threshold $H_{\text{sea}}$ such that the normalized cumulative distribution equals $P_{\text{water}}$ [S1, unofficial]. For a $50\%$ target, this corresponds to looking halfway down the cumulative line [S1, unofficial].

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
    # Source does not specify which heightmap maps to which channel [S1, unofficial]
    combined_tex = create_rgb_image(heightmaps)
    
    macro_map = create_empty_grid()
    for x, y in macro_map:
        # Compute simplex noise value to guide sampling
        noise_val = simplex_noise_func(x, y, 0.0)
        # Sample from random areas on the combined texture and stitch
        # Exact blending/selection logic is not specified in the source [S1, unofficial]
        h = sample_texture_at_noise_guided_uv(combined_tex, x, y, noise_val)
        macro_map[x, y] = h
        
    # Recursively sample from the macroscopic map for finer details down to voxel level
    # Specific recursive parameters are not provided [S1, unofficial]
    final_map = recursive_detail_pass(macro_map)
    
    # Sea level determination
    hist = compute_histogram(final_map)
    cum = cumulative_sum(hist)
    total = sum(hist)
    norm_cum = cum / total
    sea_level = find_value_at_percentile(norm_cum, target_water_pct)
    
    return final_map, sea_level
```

## Subtopics

### Sea Level Determination via Height Histogram
This variant focuses specifically on the statistical method for setting sea level [S1, unofficial]. It calculates the sea level threshold to achieve a specific water coverage percentage by analyzing the height distribution of the generated terrain [S1, unofficial]. It involves generating a histogram of terrain heights, computing the cumulative distribution, and selecting the height value corresponding to the target percentage (e.g., $50\%$ water coverage) [S1, unofficial].

## Operating characteristics
Memory bandwidth is optimized by packing $N$ heightmaps into a single texture, reducing the number of texture fetches per pixel [S1, unofficial]. The reference implementation uses $6$ large heightmaps but retrieves them simultaneously [S1, unofficial]. The method requires pre-processing source heightmaps to be seamless and is a visual approximation rather than a physically based simulation [S1, unofficial]. It is suitable when high-fidelity terrain features from existing data are desired and performance optimization via texture packing is needed [S1, unofficial].

## Background
The method was described in a technical overview of a game's map and world generation pipeline [S1, unofficial]. It operates as part of a procedural generation system that also handles city placement and road generation [S1, unofficial].

## Sources
[S1] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
