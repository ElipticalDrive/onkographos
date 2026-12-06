# Swizzling
Also called: Bit-interleaved addressing with hole-skipping, Bit-swizzling, Bulk Processing, Software Swizzling, Subtract-and-mask swizzling, Swizzled Texture Addressing, Swizzled Texture Addressing with Bitwise Carry Propagation

## Overview
Swizzling is a memory layout optimization technique where the linear memory address bits are rearranged (swizzled) to improve spatial locality and cache performance [S1, unofficial]. It effectively forms the linear address then swaps some of the memory address bits around [S1, unofficial]. Unlike simple tiling, which chops images into subrects, swizzling is a broader category involving bit rearrangement, including nested tiling schemes [S1, unofficial]. It is particularly effective for 2D data traversed in both row and column directions, such as textures in GPU rendering or matrices in BLAS libraries [S1, unofficial].

## How it works
### Inputs and Outputs
The method takes source data in standard linear (row-major) order and swizzle pattern parameters as input, and produces data stored in a swizzled memory layout with destination pointers updated using optimized arithmetic [S1, unofficial].

### Data Structures
The algorithm uses 32-bit unsigned integers for offsets and masks [S1, unofficial]. `offs_x0` and `offs_y` store the byte offsets for the current x and y coordinates [S1, unofficial]. `x_mask` and `y_mask` are bitmasks where bits are set to 1 at positions corresponding to the x and y coordinate bits in the swizzled address, while bits for "holes" (reserved for other coordinates or tile indices) are 0 [S1, unofficial]. `incr_y` stores the byte increment required to move from one tile row to the next in non-power-of-2 layouts [S1, unofficial].

### Algorithm Steps
1. Initialize `offs_x0` and `offs_y` using swizzle functions for the starting tile $(x_0, y_0)$ [S1, unofficial].
2. Compute `x_mask` and `y_mask` by swizzling all 1s (`~0u`) [S1, unofficial].
3. For non-power-of-2 textures, compute `incr_y` using the padded width, and adjust `offs_x0` by adding `incr_y * (y0 / tile_height)` to account for the starting tile row [S1, unofficial].
4. Iterate $y$ from $y_0$ to $y_1$, resetting the source pointer to the start of the current row and setting the destination line base to `dest + offs_y` [S1, unofficial].
5. Iterate $x$ from $x_0$ to $x_1$, reading pixels from the source and writing them to the destination at `dest_line + offs_x` [S1, unofficial].
6. Update `offs_x` using the subtract-and-mask formula: `offs_x = (offs_x - x_mask) & x_mask` [S1, unofficial].
7. At the end of each row, update `offs_y` using `offs_y = (offs_y - y_mask) & y_mask` [S1, unofficial].
8. If `offs_y` wraps to zero (indicating a transition to the next tile row in non-power-of-2 layouts), increment `offs_x0` by `incr_y` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def swizzle_texture(src, dest, x0, y0, x1, y1, src_pitch, padded_width, tile_height, swizzle_x, swizzle_y):
    # src_pitch: stride in bytes for the source row-major array
    # dest: byte array for the swizzled destination
    # pixel_size: 4 bytes for 32bpp (assumed from evidence)
    pixel_size = 4

    # Initialization
    offs_x0 = swizzle_x(x0)
    offs_y = swizzle_y(y0)
    x_mask = swizzle_x(~0)  # All 1s
    y_mask = swizzle_y(~0)  # All 1s

    # Non-power-of-2 handling
    incr_y = swizzle_x(padded_width)
    offs_x0 += incr_y * (y0 // tile_height)

    for y in range(y0, y1):
        src_row_base = src + y * src_pitch + x0 * pixel_size
        dest_line_base = dest + offs_y
        offs_x = offs_x0

        for x in range(x0, x1):
            # Read pixel (4 bytes)
            pixel = src_row_base[x * pixel_size : (x + 1) * pixel_size]
            # Write pixel to swizzled destination
            dest[dest_line_base + offs_x : dest_line_base + offs_x + pixel_size] = pixel
            # Core update rule: offs' = (offs - mask) & mask
            offs_x = (offs_x - x_mask) & x_mask

        # Update y-offset
        offs_y = (offs_y - y_mask) & y_mask

        # Handle wrap-around for non-power-of-2 textures
        if offs_y == 0:
            offs_x0 += incr_y
```

### Formulas
The core update rule for the offset is $offs' = (offs - mask) \land mask$, where $mask$ is the bit mask for the coordinate being incremented [S1, unofficial]. This works because $-mask$ in two's complement has 1-bits in all 'hole' positions and the LSB of the coordinate, allowing carries to ripple through holes to the next valid coordinate bit [S1, unofficial].

### Parameters
- **Inner loop tile size**: Depends on cache line size and texture format; for Morton order, 32bpp, and 64-byte cache lines, the size is 4x4 pixels [S1, unofficial]. For 128-byte cache lines, it is 8x4 pixels [S1, unofficial].
- **swizzle_x**: Maps an x-coordinate to its bit-interleaved position, handling both the swizzled x-part and the tile index for non-power-of-2 textures [S1, unofficial].
- **swizzle_y**: Maps a y-coordinate to its bit-interleaved position, ignoring the tile index bits [S1, unofficial].

### Edge Cases and Pitfalls
- **Non-power-of-2 textures**: The y-mask cannot overlap with the x-mask because the y-increment involves adding `tilesPerRow` (not a power of 2), which breaks the simple carry trick [S1, unofficial]. The solution is to detect the wrap-around ($offs\_y == 0$) and manually adjust $offs\_x0$ [S1, unofficial].
- **Non-square power-of-2 textures**: Straight Morton order swizzling only works well with square dimensions [S1, unofficial]. Non-square power-of-2 textures require padding or a nested tiling approach [S1, unofficial].

## Subtopics

### Nested Tiling
Nested Tiling is a swizzle construction method where different tile sizes are nested (e.g., 8x8 tiles inside 32x32 tiles) [S1, unofficial]. Morton order is viewed as 2x2 tiles inside 4x4 tiles inside 8x8 tiles, etc. [S1, unofficial]. It is chosen for non-square power-of-2 textures (W > H) by using tiles of HxH pixels with Morton-order swizzling inside them, avoiding padding to square size [S1, unofficial]. For non-power-of-2 textures, a top-level tile size (e.g., 32x32) is defined, textures are padded to multiples of this size, and regular 2D row-major order is used for areas above this tile size [S1, unofficial]. Nested tiling schemes consume bits from x and y coordinates in order, never swapping the relative order of bits inside a coordinate [S1, unofficial].

### Morton Order Swizzling
Morton Order Swizzling is a swizzle pattern that interleaves the x and y coordinate bits, also called Z-order because the storage order follows a recursive Z-shaped pattern [S1, unofficial]. For a 256x256 32bpp texture, the linear address bits (y7..y0, x7..x0, c1..c0) are rearranged to: y7, x7, y6, x6, y5, x5, y4, x4, y3, x3, y2, x2, y1, x1, y0, x0, c1, c0 [S1, unofficial]. Straight Morton order swizzling only works well with square dimensions, so non-square power-of-2 textures require padding or a nested tiling approach [S1, unofficial].

## Operating characteristics
- **Time Complexity**: The inner loop update is $O(1)$ per pixel, using only addition, subtraction, and bitwise AND operations [S1, unofficial]. This replaces the more expensive bitwise OR addressing computation `dest + (offs_y | offs_x)` with a sum `(dest + offs_y) + offs_x` [S1, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary space for masks and offsets [S1, unofficial].
- **Performance**: On PowerPC, the inner loop can be compiled into four instructions per pixel (lwzu, subf, stwx, and) [S1, unofficial]. Writing full aligned cache lines allows skipping around in memory without incurring performance penalties due to write combining [S1, unofficial].
- **Strengths**: High cache locality for 2D access patterns; efficient hardware implementation (no logic required for bit swapping) [S1, unofficial].
- **Limitations**: Complex software implementation for arbitrary swizzle patterns; requires careful handling of non-power-of-2 and non-square dimensions [S1, unofficial].
- **When to use**: When accessing 2D data in both row and column directions, such as GPU textures or tiled matrices in BLAS [S1, unofficial].
- **When not to use**: When data access is primarily 1D or random, as the overhead of bit manipulation may not be justified [S1, unofficial].

## Background
Swizzling was described by RasterGarden (Felix K.) in a 2011 blog post titled "Texture tiling and swizzling" [S1, unofficial]. The technique is used in Vivante GPUs for the 'supertiling' layout and is referenced in Intel Developer Documentation as a recommended optimization for accessing shared GPU/CPU resources [S1, unofficial]. The "subtract-and-mask" method for incrementing offsets is a generalization of techniques used for Morton codes, applicable to arbitrary bit-skip patterns [S1, unofficial].

## Sources
[S1] Texture tiling and swizzling | The ryg blog, https://fgiesen.wordpress.com/2011/01/17/texture-tiling-and-swizzling/, fetched 2026-10-26 (unofficial)
