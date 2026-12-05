# Non-Power-of-2 Texture Swizzling

Also called: Swizzled Texture Addressing with Bitwise Carry Propagation (for non-power-of-2)

## Overview
Non-Power-of-2 Texture Swizzling computes linear memory offsets for swizzled textures with arbitrary dimensions by padding the texture to tile boundaries and encoding the remaining higher bits as a row-major tile index [S1, unofficial]. It differs from standard power-of-2 swizzling by requiring explicit carry propagation logic when transitioning between tile rows, since the tile stride is not a power of two and cannot be handled by simple bitwise masking [S1, unofficial]. This builds on [Texture Packing and Atlas Organization](11925-texture-packing-and-atlas-organization.md) by extending the swizzle pattern to accommodate irregular dimensions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Logical texture coordinates $(x, y)$, texture width $W$, texture height $H$, tile width $T_x$, tile height $T_y$ (powers of two), and swizzle functions $swizzle_x, swizzle_y$ [S1, unofficial].
- Output: Linear byte offset in the texture memory [S1, unofficial].

**Data Structures:**
- `U32`: 32-bit unsigned integer for offsets and masks [S1, unofficial].
- `swizzle_x(v)`, `swizzle_y(v)`: Functions that permute the bits of $v$ according to the hardware's swizzle pattern for the x and y dimensions respectively [S1, unofficial]. These are computed once at initialization [S1, unofficial].

**Steps:**
1. **Padding:** The texture dimensions $W$ and $H$ are padded to the nearest multiples of $T_x$ and $T_y$ respectively [S1, unofficial].
2. **Tile Index Calculation:** The number of tiles per row is $TilesPerRow = W_{pad} / T_x$ [S1, unofficial].
3. **Offset Initialization:** Compute initial x-offset $offs\_x0 = swizzle\_x(x)$ and y-offset $offs\_y = swizzle\_y(y)$ [S1, unofficial].
4. **Mask Setup:** Initialize $x\_mask = swizzle\_x(\sim 0u)$ to cover swizzled x-bits and tile index bits, and $y\_mask = swizzle\_y(\sim 0u)$ to cover only swizzled y-bits, excluding tile index bits [S1, unofficial].
5. **Increment Logic:** The inner loop increments $offs\_x$ and $offs\_y$ using bitwise operations [S1, unofficial]. When $offs\_y$ wraps to zero, indicating a transition to the next tile row, add $incr\_y$ to $offs\_x0$ to advance to the correct offset [S1, unofficial].

**Formulas:**
- $W_{pad} = \lceil W / T_x \rceil \times T_x$
- $TilesPerRow = W_{pad} / T_x$
- $offs\_x0 = swizzle\_x(x)$
- $offs\_y = swizzle\_y(y)$
- $x\_mask = swizzle\_x(\sim 0u)$
- $y\_mask = swizzle\_y(\sim 0u)$
- $incr\_y = TilesPerRow \ll \text{shift}$, where $\text{shift}$ is the number of bits covered by $y\_mask$ [G]
- If $offs\_y == 0$: $offs\_x0 \leftarrow offs\_x0 + incr\_y$

**Parameters:**
- $T_x, T_y$: Tile dimensions, typically 4, 8, or 16 pixels [S1, unofficial].
- $swizzle\_x, swizzle\_y$: Hardware-specific bit permutation functions [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Ensure offset calculations do not overflow 32-bit integers for large textures [G].
- **Boundaries:** Padding must be consistent across all dimensions to maintain correct tile indexing [S1, unofficial].
- **Degenerate Input:** If $W$ or $H$ is zero, the method is undefined [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_offset(x, y, W, H, Tx, Ty, swizzle_x, swizzle_y):
    # Pad dimensions to tile boundaries
    W_pad = (W + Tx - 1) // Tx * Tx
    H_pad = (H + Ty - 1) // Ty * Ty
    tiles_per_row = W_pad // Tx

    # Initial offsets
    offs_x0 = swizzle_x(x)
    offs_y = swizzle_y(y)

    # Masks: x_mask covers swizzled x-bits and tile index bits
    # y_mask covers only swizzled y-bits, excluding tile index bits
    x_mask = swizzle_x(~0)
    y_mask = swizzle_y(~0)

    # Calculate increment for y-wrap
    # Shift amount equals the number of bits covered by y_mask
    shift = y_mask.bit_length()
    incr_y = tiles_per_row << shift

    # Base offset
    offset = offs_x0 + offs_y

    # Handle tile row wrap
    if offs_y == 0:
        offset += incr_y

    return offset
```

## Subtopics

### Variable Step Swizzling
A generalization of the swizzling loop that allows stepping by powers of 2 (e.g., processing 8×4 tiles) or non-powers of 2 by modifying the mask initialization or increment formula [S1, unofficial]. For power-of-2 steps, initialize $x\_mask$ by shifting the all-1s value before swizzling: $x\_mask = swizzle\_x(\sim 0u \ll 3)$ or $swizzle\_x((U32) -8)$ [S1, unofficial]. For non-power-of-2 steps (e.g., 5 pixels in x), use the formula $offs\_x = (offs\_x - swizzle\_x(-5)) \& swizzle\_x(-1)$ and require an extra register for constants [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel for offset calculation, assuming swizzle functions are $O(1)$ [G].
- **Memory Complexity:** $O(1)$ additional memory for masks and constants [G].
- **Performance:** The method adds a few bitwise operations per pixel and is most effective when combined with optimized loops that write whole destination cache lines [S1, unofficial].
- **Strengths:** Handles arbitrary texture dimensions without requiring power-of-2 padding in the shader logic, reducing memory waste compared to full power-of-2 padding [S1, unofficial].
- **Limitations:** Requires explicit handling of tile row transitions, which can be complex to implement correctly. The swizzle functions must be known and consistent [S1, unofficial].

## Background
The method was described in a blog post on texture tiling and swizzling [S1, unofficial]. It extends the concept of swizzled addressing to non-power-of-2 dimensions by treating the higher bits as a tile index in row-major order [S1, unofficial].

## Sources
[S1] Texture tiling and swizzling | The ryg blog, https://fgiesen.wordpress.com/2011/01/17/texture-tiling-and-swizzling/, fetched 2026-10-26 (unofficial)
