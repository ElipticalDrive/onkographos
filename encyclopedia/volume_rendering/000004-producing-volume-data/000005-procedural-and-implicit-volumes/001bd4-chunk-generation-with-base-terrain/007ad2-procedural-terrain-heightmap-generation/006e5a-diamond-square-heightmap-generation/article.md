# Diamond-Square Heightmap Generation

Also called: Midpoint Displacement, Random Midpoint Displacement

## Overview
Diamond-Square Heightmap Generation is a procedural terrain generation algorithm that recursively subdivides a grid, calculating new vertex heights based on the average of surrounding vertices plus a random offset [S1, unofficial]. It creates a heightmap by iteratively subdividing a grid and displacing the center of diamond and square shapes with an average of surrounding points plus a random offset [S1, unofficial]. It differs from noise-based alternatives by relying on explicit geometric subdivision and controlled displacement rather than continuous function evaluation [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md).

## How it works
**Inputs:**
- `dimensions_x`, `dimensions_y`: Grid dimensions in vertices [S1, unofficial].
- `SEED`: Initial height value for the four corners of the grid. Typical value: `rand() % 10 + 55` [S1, unofficial].
- `initial_h`: The initial maximum random offset range. Typical value: $20.0$ [S1, unofficial].

**Outputs:**
- `height_map`: A 1D array of doubles representing the 2D heightmap grid [S1, unofficial].

**Data Structures:**
- `height_map`: 1D array of `double`. Access to coordinate $(x, y)$ is calculated as `height_map[(x & (dimensions_x - 1)) + (y & (dimensions_y - 1)) * dimensions_x]` [S1, unofficial].
- `side_length`: Integer tracking the current subdivision step size [S1, unofficial].
- `h`: Float tracking the current random offset magnitude [S1, unofficial].

**Numbered Steps:**
1. **Initialization**: Set the four corners of the heightmap grid to the `SEED` value: `SetSample(0, 0, SEED)`, `SetSample(0, dimensions_y, SEED)`, `SetSample(dimensions_x, 0, SEED)`, `SetSample(dimensions_x, dimensions_y, SEED)` [S1, unofficial].
2. **Iteration Loop**: Loop while `side_length >= 2` [S1, unofficial]. In each iteration, halve `side_length` (`side_length /= 2`) and halve `h` (`h /= 2.0`) [S1, unofficial].
3. **Square Step**: Iterate through the grid to calculate the centers of the squares formed by the previous iteration's points [S1, unofficial]. Calculate the average of the four corners (top-left, top-right, bottom-left, bottom-right) and add a random offset [S1, unofficial].
4. **Diamond Step**: Iterate through the grid using a loop where $y$ increments by `side_length`: `for (int y = (x + half_side) % side_length; y < DATA_SIZE - 1; y += side_length)` [S1, unofficial]. Calculate the average of the four surrounding points (top, right, bottom, left) and add a random offset [S1, unofficial].
5. **Set Center**: Set the calculated center value: `SetSample(x, y, avg, height_map)` [S1, unofficial].
6. **Edge Wrapping**: Handle edge wrapping: if $x$ is $0$, set the value at `DATA_SIZE - 1` for the same $y$; if $y$ is $0$, set the value at `DATA_SIZE - 1` for the same $x$ [S1, unofficial].

**Formulas:**
- Random offset generation: $\text{offset} = (\text{f\_rand}() \times 2 \times h) - h$, generating a value in the range $(-h, +h)$ [S1, unofficial].
- Square step average: $\text{avg} = \frac{1}{4}(h_{\text{tl}} + h_{\text{tr}} + h_{\text{bl}} + h_{\text{br}})$ [S1, unofficial].
- Diamond step average: $\text{avg} = \frac{1}{4}(h_{\text{top}} + h_{\text{right}} + h_{\text{bottom}} + h_{\text{left}})$ [S1, unofficial].

**Parameters:**
- `dimensions_x`, `dimensions_y`: Grid dimensions. Must satisfy $D_x + 1 = 2^n + 1$ [S1, unofficial].
- `seed`: Initial corner height. Typical: `rand() % 10 + 55` [S1, unofficial].
- `initial_h`: Initial roughness magnitude. Typical: $20.0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Wrapping**: The indexing uses bitwise AND (`&`) with `(dimensions_x - 1)` to wrap coordinates, implying dimensions are powers of two for the mask, while the logical grid size is $2^n + 1$ [S1, unofficial]. The diamond loop explicitly handles wrapping for edges using modulo arithmetic [S1, unofficial].
- **Precision**: Using `double` for height values maintains precision during recursive averaging [S1, unofficial].
- **Degenerate Input**: If dimensions are not of the form $2^n + 1$, the algorithm may fail or produce incorrect results due to the bitwise wrapping and subdivision logic [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def diamond_square_heightmap(dimensions_x, dimensions_y, seed, initial_h):
    # DATA_SIZE must be 2^n + 1. Calculated as dimensions.x + 1 [S1, unofficial].
    data_size = dimensions_x + 1
    side_length = dimensions_x
    h = initial_h
    # Array size matches dimensions for bitwise wrapping [S1, unofficial].
    height_map = [0.0] * (dimensions_x * dimensions_y)

    def set_sample(x, y, value):
        wx = x & (dimensions_x - 1)
        wy = y & (dimensions_y - 1)
        height_map[wy * dimensions_x + wx] = value

    def get_sample(x, y):
        wx = x & (dimensions_x - 1)
        wy = y & (dimensions_y - 1)
        return height_map[wy * dimensions_x + wx]

    # 1. Initialization: Set four corners to SEED [S1, unofficial].
    set_sample(0, 0, seed)
    set_sample(0, dimensions_y, seed)
    set_sample(dimensions_x, 0, seed)
    set_sample(dimensions_x, dimensions_y, seed)

    while side_length >= 2:
        half_side = side_length // 2
        h = h / 2.0

        # Square Step: Calculate centers of squares formed by previous points [S1, unofficial].
        for y in range(half_side, side_length + 1, side_length):
            for x in range(half_side, side_length + 1, side_length):
                tl = get_sample(x - half_side, y - half_side)
                tr = get_sample(x + half_side, y - half_side)
                bl = get_sample(x - half_side, y + half_side)
                br = get_sample(x + half_side, y + half_side)
                avg = (tl + tr + bl + br) / 4.0
                offset = (random.random() * 2 * h) - h
                set_sample(x, y, avg + offset)

        # Diamond Step: Calculate midpoints of edges [S1, unofficial].
        for x in range(0, side_length + 1, side_length):
            # Loop y starting from (x + halfSide) % sideLength, incrementing by sideLength, up to DATA_SIZE - 2 [S1, unofficial].
            for y in range((x + half_side) % side_length, data_size - 1, side_length):
                top = get_sample(x, y - half_side)
                right = get_sample(x + half_side, y)
                bottom = get_sample(x, y + half_side)
                left = get_sample(x - half_side, y)
                avg = (top + right + bottom + left) / 4.0
                offset = (random.random() * 2 * h) - h
                set_sample(x, y, avg + offset)

        side_length = side_length // 2

    return height_map
```

## Operating characteristics
- Time and memory complexity: Not given in the sources. [S1, unofficial]
- Measured performance: Not given in the sources. [S1, unofficial]
- Scaling: Not given in the sources. [S1, unofficial]
- Strengths and limitations: Not given in the sources. [S1, unofficial]
- When to use it and when not: Not given in the sources. [S1, unofficial]

## Background
- Origin (who, when, which paper): Not given in the sources. [S1, unofficial]
- History and development: Not given in the sources. [S1, unofficial]
- Where it is used: Not given in the sources. [S1, unofficial]

## Sources
[S1] GitHub - MitchellHansen/voxel-raycaster: Hardware accelerated voxel ray ..., https://github.com/MitchellHansen/voxel-raycaster, fetched 2026-10-25 (unofficial)
