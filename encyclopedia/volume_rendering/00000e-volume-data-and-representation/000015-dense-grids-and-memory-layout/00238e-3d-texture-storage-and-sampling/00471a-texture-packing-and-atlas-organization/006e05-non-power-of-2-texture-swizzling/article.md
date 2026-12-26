# Non-Power-of-2 Texture Swizzling

Also called: Swizzled Texture Addressing with Bitwise Carry Propagation (for non-power-of-2) [S1, unofficial]

## Overview
Non-Power-of-2 Texture Swizzling maps logical 2D coordinates to physical memory offsets in textures whose dimensions are not powers of two [S1, unofficial]. It maintains cache-friendly, swizzled access patterns while handling arbitrary image or volume sizes that do not align with tile boundaries [S1, unofficial]. It sets itself apart from standard power-of-2 swizzling by encoding the tile index in the higher bits of the address and requiring explicit carry propagation when crossing tile row boundaries [S1, unofficial].

## How it works
The method maps logical coordinates $(x, y)$ to a linear byte offset [S1, unofficial]. The texture is padded to the nearest top-level tile boundary [S1, unofficial]. The lower bits of the address follow the standard bit-swizzle pattern for tile-local coordinates, while the higher bits encode the tile index in row-major order ($tileY \times tilesPerRow + tileX$) [S1, unofficial].

### Inputs and Outputs
- **Inputs:** Logical starting coordinates $(x_0, y_0)$, texture dimensions $W \times H$, tile size $T$, swizzle functions $swizzle_x(\cdot)$ and $swizzle_y(\cdot)$, and the number of tiles per row $tilesPerRow = \lceil W / T \rceil$ [S1, unofficial].
- **Output:** Linear byte offset $offs$ [S1, unofficial].

### Data Structures
- **Offsets:** 32-bit unsigned integers ($U32$) for $offs\_x$, $offs\_y$, and $offs\_x0$ [S1, unofficial].
- **Masks:** 32-bit unsigned integers ($U32$) for $x\_mask$ and $y\_mask$ [S1, unofficial].
- **Swizzle Functions:** Deterministic bitwise permutations that map linear bit positions to swizzled bit positions [G]. For a standard 4x4 tile, they perform 2-bit interleaving [G].

### Steps
1. **Initialize Base Offsets:** Compute the swizzled offsets for the starting coordinates in bytes [S1, unofficial].
   $$ offs\_x0 = swizzle\_x(x_0) $$
   $$ offs\_y = swizzle\_y(y_0) $$
   $$ offs\_x = swizzle\_x(x_0) $$
2. **Initialize Masks:** Set up masks to isolate the swizzled bits [S1, unofficial].
   $$ x\_mask = swizzle\_x(\sim 0u) $$
   $$ y\_mask = swizzle\_y(\sim 0u) $$
   The $x\_mask$ includes both the swizzled x-bits and the tile index bits, while the $y\_mask$ includes only the swizzled y-bits, excluding the tile index bits [S1, unofficial].
3. **Compute Increment for Y:** Determine the byte increment required to move to the next row of tiles [S1, unofficial].
   $$ incr\_y = swizzle\_y(tilesPerRow \times T) $$
   This value represents the swizzled width of one tile row and is added to $offs\_x0$ when a tile row wrap occurs [S1, unofficial].
4. **Iterate and Update:** For each pixel, update the offset using addition instead of bitwise OR to handle carries [S1, unofficial].
   - Increment $offs\_x$ by the tile size $T$ and mask with $x\_mask$.
   - Increment $offs\_y$ by $T$ and mask with $y\_mask$.
   - If $offs\_y$ wraps to zero, it indicates a transition to the next row of tiles [S1, unofficial].
   - When a wrap is detected, add $incr\_y$ to $offs\_x0$ to advance the base x-offset to the correct row of tiles [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def swizzle_npot_offset(x0, y0, width, height, tile_size=4):
    # Standard 4x4 bit-interleave helpers [G]
    def swizzle_x(val):
        return ((val & 0x3) << 2) | ((val >> 2) & 0x3)
    def swizzle_y(val):
        return ((val & 0x3) << 2) | ((val >> 2) & 0x3)

    tiles_per_row = (width + tile_size - 1) // tile_size
    offs_x0 = swizzle_x(x0)
    offs_y = swizzle_y(y0)
    x_mask = swizzle_x(~0)  # All-ones mask covering swizzled x-bits and tile index
    y_mask = swizzle_y(~0)  # All-ones mask covering only swizzled y-bits
    incr_y = swizzle_y(tiles_per_row * tile_size)  # Swizzled stride for one tile row

    for y in range(height):
        for x in range(width):
            offset = offs_x0 + offs_y
            offs_x = (offs_x + tile_size) & x_mask
            offs_y = (offs_y + tile_size) & y_mask
            if offs_y == 0:
                offs_x0 += incr_y
    return offset
```

### Parameters
- **Tile Size:** Configurable; the algorithm handles any tile dimension that fits within the swizzle pattern [S1, unofficial].
- **Swizzle Pattern:** Supports any nested tiling pattern expressible via swizzle functions [S1, unofficial].

### Edge Cases and Pitfalls
- **Non-Aligned Dimensions:** The texture must be padded to the nearest tile boundary to prevent sampling into adjacent data [S1, unofficial].
- **Non-Power-of-2 Steps:** Stepping by non-power-of-2 increments requires an extra register and a modified increment formula [S1, unofficial].
- **Wrap Detection:** The detection of tile row wraps must be precise, relying on the $y\_mask$ excluding tile index bits so that a wrap correctly yields zero [S1, unofficial].

## Subtopics

### Variable Step Swizzling
A generalization of the swizzling loop that allows stepping by powers of 2 (e.g., processing 8x4 tiles) or non-powers of 2 by modifying the mask initialization or increment formula [S1, unofficial]. For power-of-2 steps, initialize $x\_mask$ by shifting the all-1s value before swizzling: $x\_mask = swizzle\_x(\sim 0u \ll 3)$ or $swizzle\_x((U32) -8)$ [S1, unofficial]. For non-power-of-2 steps (e.g., 5 pixels in x), use the formula $offs\_x = (offs\_x - swizzle\_x(-5)) \& swizzle\_x(-1)$ and require an extra register for constants [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel for offset calculation, assuming swizzle functions are $O(1)$ [G].
- **Memory Complexity:** $O(1)$ additional memory for masks and offsets [G].
- **Performance:** Efficient for cache-friendly access patterns [S1, unofficial].
- **Strengths:** Handles arbitrary texture sizes without requiring power-of-2 padding in the logical domain [S1, unofficial].
- **Limitations:** More complex to implement than power-of-2 swizzling due to explicit tile row wrap handling [S1, unofficial].

## Background
The method was described in a blog post on texture tiling and swizzling [S1, unofficial]. It extends the concept of bit-interleaved swizzling to non-power-of-2 dimensions by treating the texture as a grid of tiles and encoding the tile index in the higher bits of the address [S1, unofficial].

## Sources
[S1] Texture tiling and swizzling | The ryg blog, https://fgiesen.wordpress.com/2011/01/17/texture-tiling-and-swizzling/, fetched 2026-10-26 (unofficial)
