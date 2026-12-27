# Brick Active Check
## Overview
Brick Active Check determines whether a specific brick in a hierarchical volume grid contains active data by querying the world tile occupancy mask [S1, unofficial]. It serves as a filtering step in ray-grid traversal to skip stale or unloaded bricks during ray casting [S1, unofficial].
## How it works
**Inputs:**
- `bi`: Linear brick index (integer) [S1, unofficial].
- `WORLD_BRICKS_X`, `WORLD_BRICKS_Y`, `WORLD_BRICKS_Z`: Grid dimensions along each axis (constants) [S1, unofficial].
- `tile_occupancy_mask`: Bit-field array representing brick presence per tile [S1, unofficial].

**Outputs:**
- Boolean indicating if the brick is active in the current tile [S1, unofficial].

**Data Structures:**
- **Tile Occupancy Mask**: A bit-field array where each bit represents the presence of a child brick within a tile [S1, unofficial].

**Steps:**
1. **Calculate Brick Coordinates**: Decompose the linear brick index `bi` into 3D coordinates `(bx, by, bz)` within the world tile grid [S1, unofficial]:
   $$bx = bi \pmod{\text{WORLD\_BRICKS\_X}}$$
   $$by = \left\lfloor \frac{bi}{\text{WORLD\_BRICKS\_X}} \right\rfloor \pmod{\text{WORLD\_BRICKS\_Y}}$$
   $$bz = \left\lfloor \frac{bi}{\text{WORLD\_BRICKS\_X} \times \text{WORLD\_BRICKS\_Y}} \right\rfloor$$
2. **Calculate Tile Index**: Determine the parent tile index `ti` containing the brick by shifting the coordinates right by 2 bits (grouping bricks into $4 \times 4 \times 4$ tiles) [S1, unofficial]:
   $$ti = \text{world\_tile\_idx}\left(\left\lfloor \frac{bx}{4} \right\rfloor, \left\lfloor \frac{by}{4} \right\rfloor, \left\lfloor \frac{bz}{4} \right\rfloor\right)$$
3. **Calculate Linear Offset**: Compute the linear offset `lin` within the tile's occupancy mask using the brick's position modulo 4 [S1, unofficial]:
   $$lin = (bx \ \& \ 3) + (bz \ \& \ 3) \times 4 + (by \ \& \ 3) \times 16$$
   Here, `&` denotes bitwise AND. The coefficients indicate that X varies fastest, followed by Z, then Y [G].
4. **Check Active Status**: Return the result of testing the bit at `lin` in tile `ti` [S1, unofficial]:
   $$\text{return } \text{tile\_has\_child}(ti, lin)$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def brick_active_check(bi, WORLD_BRICKS_X, WORLD_BRICKS_Y, WORLD_BRICKS_Z, tile_occupancy_mask):
    # Step 1: Calculate brick coordinates
    bx = bi % WORLD_BRICKS_X
    by = (bi // WORLD_BRICKS_X) % WORLD_BRICKS_Y
    bz = bi // (WORLD_BRICKS_X * WORLD_BRICKS_Y)

    # Step 2: Calculate tile index
    # Exact formula for world_tile_idx is not given in the sources [G]
    ti = world_tile_idx(bx >> 2, by >> 2, bz >> 2)

    # Step 3: Calculate linear offset within the tile
    lin = (bx & 3) + (bz & 3) * 4 + (by & 3) * 16

    # Step 4: Check active status
    # tile_has_child(ti, lin) performs a bit test on the occupancy mask [G]
    return tile_has_child(ti, lin)
```

**Parameters:** Not given in the sources.
**Edge cases and pitfalls:** Not given in the sources.

## Subtopics

### [Transparent Brick Culling](17148-transparent-brick-culling.md)
Transparent Brick Culling discards bricks that contain no visible data by comparing encoded brick histograms against encoded transfer functions using bitwise operations. It operates on the value distribution within a brick to determine visibility.

## Operating characteristics

## Background

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
