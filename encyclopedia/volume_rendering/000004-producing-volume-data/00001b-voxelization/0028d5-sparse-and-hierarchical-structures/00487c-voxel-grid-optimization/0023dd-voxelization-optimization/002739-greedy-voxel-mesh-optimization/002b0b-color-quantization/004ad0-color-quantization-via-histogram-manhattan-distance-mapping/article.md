# Color Quantization via Histogram & Manhattan Distance Mapping

Also called: Frequency-based color mapping, Palette reduction

## Overview
This method reduces the number of unique colors in a voxel list to a specified limit by selecting the most frequent colors as a palette and mapping all other colors to the nearest palette entry using Manhattan distance [S1, unofficial]. It prioritizes color frequency for palette generation, making it computationally efficient for voxel datasets where exact color fidelity is secondary to reducing palette size [S1, unofficial].

## How it works
**Inputs:**
- A list of voxels, each containing a position $(x, y, z)$ and an RGB color $(R, G, B)$ [G].
- An integer `colorLimit`: The maximum number of unique colors allowed in the output palette [S1, unofficial].

**Outputs:**
- A modified list of voxels where each voxel's color has been replaced by the closest color from the generated palette [S1, unofficial].

**Data Structures:**
- `histogram`: A dictionary mapping `Color` objects to integer frequencies [S1, unofficial].
- `palette`: A list of `Color` objects containing the top `colorLimit` entries sorted by frequency [S1, unofficial].
- `colorMap`: A dictionary mapping original `Color` objects to their nearest `Color` in the `palette` [S1, unofficial].

**Parameters:**
- `colorLimit`: Maximum palette size. The implementation enforces a hard cap of 256 via `colorLimit = Math.Min(colorLimit, 256)` [S1, unofficial].

**Steps:**
1. **Handle Edge Cases:** If the voxel list is empty or quantization is disabled, return the original list unchanged [S1, unofficial].
2. **Build Histogram:** Iterate through all voxels. For each voxel color $c$, increment its count in the `histogram` dictionary [S1, unofficial].
3. **Sort and Select Palette:** Sort the entries in `histogram` by frequency in descending order. Select the top `min(colorLimit, 256)` colors to form the `palette` [S1, unofficial].
4. **Compute Mapping:** For each unique color $c_{orig}$ in the sorted histogram:
   - Compute the Manhattan distance to every color $c_{pal}$ in the `palette`.
   - The Manhattan distance is defined as:
     $$ d(c_1, c_2) = |R_1 - R_2| + |G_1 - G_2| + |B_1 - B_2| $$
     where $R, G, B$ are the red, green, and blue channel values of colors $c_1$ and $c_2$ [S1, unofficial].
   - Select the palette color $c_{best}$ that minimizes $d(c_{orig}, c_{pal})$.
   - Store the mapping $c_{orig} \to c_{best}$ in `colorMap` [S1, unofficial].
5. **Apply Mapping:** Iterate through the original voxel list. Replace each voxel's color with the value found in `colorMap` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quantize_colors(voxels, color_limit):
    if not voxels:
        return voxels

    # Step 2: Build Histogram
    histogram = {}
    for voxel in voxels:
        color = voxel.color
        histogram[color] = histogram.get(color, 0) + 1

    # Step 3: Sort and Select Palette
    sorted_colors = sorted(histogram.items(), key=lambda item: item[1], reverse=True)
    effective_limit = min(color_limit, 256)
    palette = [color for color, _ in sorted_colors[:effective_limit]]

    # Step 4: Compute Mapping
    color_map = {}
    for orig_color, _ in sorted_colors:
        min_dist = float('inf')
        best_color = None
        for pal_color in palette:
            dist = abs(orig_color.r - pal_color.r) + abs(orig_color.g - pal_color.g) + abs(orig_color.b - pal_color.b)
            if dist < min_dist:
                min_dist = dist
                best_color = pal_color
        color_map[orig_color] = best_color

    # Step 5: Apply Mapping
    quantized_voxels = []
    for voxel in voxels:
        new_voxel = voxel.copy()
        new_voxel.color = color_map[voxel.color]
        quantized_voxels.append(new_voxel)
    return quantized_voxels
```

**Edge Cases and Pitfalls:**
- Empty voxel lists bypass the algorithm and return the original list unchanged [S1, unofficial].
- Boundary checks are implicit since the algorithm only processes existing voxels [S1, unofficial].

## Subtopics

### [Octree Color Quantization](22129-octree-color-quantization.md)
Octree color quantization is a method for reducing the number of unique colors in an image or voxel dataset by encoding color data into a hierarchical octree structure. It solves the problem of palette generation by dynamically partitioning the RGB color space based on input colors, allowing the tree size to be constrained to a specific number of palette entries. The algorithm adapts to the input distribution by pruning less significant branches when the desired number of palette colors is exceeded.

### Voxel Color Palette Mapping
A method to map 2D image pixels to solid block colors using high-precision Euclidean distance matching in RGB space against a central engine block database [S2, unofficial]. It calculates the Euclidean distance between the image pixel color and each color in the voxel registry, selecting the closest solid block color as the mapped voxel color [S2, unofficial]. Compiled 3D voxel textures may experience subtle color adjustments to align with the active voxel registry [S2, unofficial].

## Operating characteristics
**Time Complexity:** $O(N + C \log C + N \cdot M)$, where $N$ is the number of voxels, $C$ is the number of unique colors, and $M$ is `colorLimit` [S1, unofficial]. Histogram construction is $O(N)$, sorting is $O(C \log C)$, and mapping is $O(N \cdot M)$ [S1, unofficial].

**Memory Complexity:** Not given in the sources.

**Strengths:** Frequency-based selection ensures the most common colors are preserved [S1, unofficial].

**Limitations:** Performance degrades if $M$ is large relative to $C$, as the mapping step becomes $O(N \cdot M)$ [S1, unofficial].

**When to Use:** Not given in the sources.

**When Not to Use:** Not given in the sources.

## Background
This method is derived from the implementation details of the FileToVox tool, which converts file formats to Voxel format [S1, unofficial]. It is used to reduce the number of unique colors in a voxel list to a specified limit [S1, unofficial].

## Sources
[S1] FileToVox, https://github.com/Zarbuz/FileToVox, fetched 2026-10-29 (unofficial)
[S2] herbal1st/pyvorengi-sdk-demo, https://github.com/herbal1st/pyvorengi-sdk-demo, fetched 2026-10-27 (unofficial)
