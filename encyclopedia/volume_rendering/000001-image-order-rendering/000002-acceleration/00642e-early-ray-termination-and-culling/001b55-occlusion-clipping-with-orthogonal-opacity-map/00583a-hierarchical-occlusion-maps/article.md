# Hierarchical Occlusion Maps

Also called: HOM, Hierarchical opacity map

## Overview
Hierarchical Occlusion Maps (HOM) is a technique for accelerating volume rendering by storing the volume as a set of bricks and rendering them in conjunction with a dynamically computed hierarchical opacity map to quickly cull voxels within occluded bricks from the rendering pipeline [S1, book]. Hierarchical occlusion maps are continuously updated during rendering, storing a hierarchical opacity map of the image rendered so far [S1, book]. Regions with high opacity are tagged, and octree nodes falling within such regions can be immediately culled [S1, book].

## How it works
**Inputs:** A volume dataset decomposed into bricks or octree nodes, and a dynamically computed hierarchical occlusion map (HOM) texture [S1, book].
**Outputs:** A subset of bricks or nodes that are not fully occluded, ready for rendering [G].

**Data Structures:**
*   **Hierarchical Occlusion Map (HOM):** A mipmap chain where each level $L$ stores boolean or accumulated opacity values. At coarser mipmap levels, a texel is set to 1 (opaque) only if all covered texels in the previous finer level are 1 [S2].
*   **Brick/Node Representation:** Each brick or octree node has a defined screen-space bounding circle [S2].

**Steps:**
1.  **Initialization:** Initialize the HOM texture to zero (transparent) before rendering begins [G].
2.  **Bounding Circle Construction:** For each brick or octree node to be rendered, construct its screen-space bounding circle [S2].
3.  **Mipmap Level Selection:** Determine the appropriate mipmap level $L$ for the test. Select the first level where the bounding circle radius is below half the texel width of that mipmap level [S2].
4.  **Occlusion Test:**
    *   Sample the HOM texture at the center of the bounding circle using bilinear interpolation at level $L$ [S2].
    *   Bilinear interpolation effectively analyzes the 4 child texels in the finer level that are possibly covered by the circle [S2].
    *   If the bounding circle covers only mipmap texels marked by 1, the object is safely discarded [S2].
    *   If the brick/node is not fully occluded, it is marked for rendering [S1, book].
5.  **Recursive Subdivision (for Octree Nodes):** If an octree node does not fall into a fully opaque region, subdivide it and subject its children to the same test [S1, book].
6.  **Rendering:** Render the culled bricks/nodes [G].
7.  **HOM Update:** After rendering a batch of nodes (e.g., every $n$-th node), update the HOM texture with the accumulated opacity of the newly rendered geometry. This involves converting the rendered opacity into the boolean mipmap structure [S2].

**Parameters:**
*   $n$: The frequency of HOM updates (e.g., update after every $n$-th node). Not given in the sources.
*   Error threshold: A pre-set error used in some variants to select nodes based on standard deviation, though HOM primarily uses opacity [S1, book].

**Edge Cases and Pitfalls:**
*   **Non-Power-of-Two Textures:** The algorithm must handle non-power-of-two textures correctly when constructing mipmaps and performing bilinear interpolation [S2].
*   **Precision:** Using boolean mipmaps (1 for opaque, 0 for transparent) simplifies the test but may lose partial opacity information. The sources specify using 1 for opaque only if *all* covered texels are 1, ensuring conservative culling [S2].
*   **Degenerate Input:** If a brick has zero size or is completely outside the view frustum, it should be culled before HOM testing [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_with_hom(bricks, hom_texture, n_update):
    """
    Render bricks using Hierarchical Occlusion Maps.
    bricks: list of dicts with keys 'cx', 'cy', 'r' (screen-space bounding circle)
    hom_texture: list of 2D lists representing mipmap levels 0 (finest) to N (coarsest).
                 Each texel is 0.0 or 1.0.
    n_update: integer, update HOM every n_update bricks
    """
    rendered_count = 0
    
    for brick in bricks:
        cx, cy, r = brick['cx'], brick['cy'], brick['r']
        
        # Step 3: Find appropriate mipmap level
        level = 0
        while level < len(hom_texture) - 1:
            texel_width = 1.0 / (len(hom_texture[level]) * (2 ** level))
            if r >= texel_width / 2.0:
                level += 1
            else:
                break
        
        # Step 4: Occlusion Test
        opacity_sample = sample_bilinear(hom_texture, level, cx, cy)
        
        # Check if fully opaque
        if opacity_sample >= 1.0:
            continue
        
        # Brick is visible, render it
        # Actual rendering logic not specified in sources [G]
        rendered_count += 1
        
        # Step 7: Update HOM periodically
        if rendered_count % n_update == 0:
            update_hom_texture(hom_texture, brick)

def sample_bilinear(texture, level, cx, cy):
    """Perform bilinear interpolation on the mipmap level at (cx, cy)."""
    width = len(texture[level])
    height = len(texture[level][0])
    x0, y0 = int(cx), int(cy)
    x1, y1 = (x0 + 1) % width, (y0 + 1) % height
    dx, dy = cx - x0, cy - y0
    return ((1 - dx) * (1 - dy) * texture[level][y0][x0] +
            dx * (1 - dy) * texture[level][y0][x1] +
            (1 - dx) * dy * texture[level][y1][x0] +
            dx * dy * texture[level][y1][x1])

def update_hom_texture(texture, brick):
    """Update the HOM texture with the opacity of the rendered brick."""
    # Mark the finest level (level 0) where the brick covers
    # Actual coverage calculation not specified in sources [G]
    x0, y0, x1, y1 = 0, 0, 10, 10 
    for y in range(y0, y1):
        for x in range(x0, x1):
            texture[0][y][x] = 1.0
    
    # Rebuild mipmap: level L is 1 only if all covered texels in L-1 are 1
    for level in range(1, len(texture)):
        prev_level = texture[level - 1]
        curr_level = texture[level]
        for y in range(len(curr_level)):
            for x in range(len(curr_level[0])):
                y0, y1 = 2 * y, 2 * y + 1
                x0, x1 = 2 * x, 2 * x + 1
                if (prev_level[y0][x0] == 1.0 and prev_level[y0][x1] == 1.0 and
                    prev_level[y1][x0] == 1.0 and prev_level[y1][x1] == 1.0):
                    curr_level[y][x] = 1.0
                else:
                    curr_level[y][x] = 0.0
```

## Subtopics

### Hierarchical Opacity-Buffer Occlusion Culling
A variant that uses a hierarchical opacity-buffer similar to a hierarchical depth-buffer [S2]. It stores accumulated opacity in a separate texture after every $n$-th node, converts it to a boolean mipmap, and uses bilinear texture interpolation to test 4 child texels with one lookup [S2]. It constructs a screen-space bounding circle for each node and particle, sampling the first mipmap level where the circle radius is below half the texel width [S2]. If the bounding circle covers only mipmap texels marked by 1, the object is discarded [S2]. This method is applied first to visible octree nodes, then per-particle to avoid resampling occluded particles, and is used to avoid ray traversal in occluded areas [S2].

## Operating characteristics
*   **Time Complexity:** The occlusion test is $O(1)$ per brick/node per mipmap level, with the number of levels being logarithmic in the resolution [G]. The update cost depends on the frequency $n$ and the cost of rebuilding the mipmap chain [G].
*   **Memory Complexity:** Requires storage for the HOM texture, which is proportional to the screen resolution and the number of mipmap levels [G].
*   **Performance:** Effectively reduces the number of rendered particles and ray traversals in occluded areas [S2]. Efficiency depends on the density of opaque structures and the update frequency $n$ [S2].
*   **Strengths:** Dynamic culling based on actual rendered content; efficient bilinear interpolation for batch testing [S2].
*   **Limitations:** Handling non-power-of-two textures adds complexity [S2].
*   **When to use:** When rendering large volumes with significant occlusion, especially with particle-based or brick-based representations where dynamic culling can save significant rendering time [G].
*   **When not to use:** For fully transparent volumes or when the overhead of updating the HOM texture outweighs the culling benefits [G].

## Background
Hierarchical Occlusion Maps were introduced by Lee and Ihm [170] and Mora et al. [222] as a method to store volumes as sets of bricks and render them with dynamically computed hierarchical opacity maps to cull occluded voxels [S1, book]. The technique builds on the concept of hierarchical depth-buffering, adapting it for opacity accumulation in volume rendering [S2]. It is used in the context of efficient high-quality volume rendering of SPH data [S2].

## Sources
[S1] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S2] PDF Efficient High-Quality Volume Rendering of SPH Data, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2010/Volume_Rendering/Vis10EfficientSPHRendering.pdf, fetched 2026-12-26
