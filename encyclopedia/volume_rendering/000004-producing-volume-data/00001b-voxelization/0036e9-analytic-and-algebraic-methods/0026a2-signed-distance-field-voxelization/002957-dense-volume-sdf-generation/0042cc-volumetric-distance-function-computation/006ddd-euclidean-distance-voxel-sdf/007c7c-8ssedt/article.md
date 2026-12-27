# 8SSEDT

Also called: 8-way Signed Euclidean Distance Transform

## Overview
8SSEDT is a linear-time CPU algorithm for computing a signed Euclidean distance field (SDF) on a 2D grid [S1, unofficial]. It solves the problem of determining the exact Euclidean distance from every voxel to the nearest boundary, assigning positive values to outside points and negative values to inside points [S1, unofficial]. It differs from its sibling [One-shot Euclidean Signed Distance Field (ESDF)](23515-one-shot-euclidean-signed-distance-field-esdf.md) by using a two-grid propagation approach rather than a single-pass or GPU-optimized method, making it suitable for CPU-based workflows where simplicity and exactness are prioritized over parallel throughput [S1, unofficial].

## How it works
The algorithm computes the signed distance by running two separate positive distance transforms (one for the "inside" region and one for the "outside" region) and subtracting the results [S1, unofficial]. It relies on two passes (forward and backward sweeps) over the grid to propagate distance information from boundary pixels to all other pixels [S1, unofficial].

### Inputs and Outputs
- **Input**: A 2D grid of size $WIDTH \times HEIGHT$. Each cell contains a binary classification: "inside" (e.g., pixel value < 128) or "outside" (e.g., pixel value $\ge$ 128) [S1, unofficial].
- **Output**: A 2D grid of signed integer distances.

### Data Structures
The algorithm uses two grids, `grid1` and `grid2`, both of type `Grid` [S1, unofficial]. Each grid stores a 2D array of `Point` structs [S1, unofficial].

**Point Struct**:
- `dx` (int): The x-offset from the current pixel to the nearest pixel on the opposing side.
- `dy` (int): The y-offset from the current pixel to the nearest pixel on the opposing side.
- `DistSq()`: A method returning $dx^2 + dy^2$.

**Grid Struct**:
- `grid[HEIGHT][WIDTH]`: A 2D array of `Point` structs.

### Parameters
- `+INF`: An initial value representing infinity. It must be chosen carefully to avoid integer overflow when squared in `DistSq()` [S1, unofficial].

### Steps

1. **Initialization**:
   Create `grid1` and `grid2`.
   - If the input pixel is **inside**:
     - `grid1[x, y] = (0, 0)`
     - `grid2[x, y] = (+INF, +INF)`
   - If the input pixel is **outside**:
     - `grid1[x, y] = (+INF, +INF)`
     - `grid2[x, y] = (0, 0)`

2. **Propagation**:
   Run the propagation algorithm on both `grid1` and `grid2` [S1, unofficial]. The propagation consists of two main phases (Pass 0 and Pass 1), each containing a forward sweep and a backward sweep [S1, unofficial].

   **Pass 0 Forward Sweep**:
   Iterate $y$ from $0$ to $HEIGHT-1$.
   Iterate $x$ from $0$ to $WIDTH-1$.
   For each pixel $(x, y)$, compare with neighbors at offsets $(-1, 0)$, $(0, -1)$, $(-1, -1)$, and $(1, -1)$ [S1, unofficial]. Update the current point if a neighbor provides a smaller squared distance [S1, unofficial].

   **Pass 0 Backward Sweep**:
   Iterate $y$ from $0$ to $HEIGHT-1$.
   Iterate $x$ from $WIDTH-1$ down to $0$.
   For each pixel $(x, y)$, compare with neighbor at offset $(1, 0)$ [S1, unofficial]. Update if better [S1, unofficial].

   **Pass 1 Forward Sweep**:
   Iterate $y$ from $HEIGHT-1$ down to $0$.
   Iterate $x$ from $WIDTH-1$ down to $0$.
   For each pixel $(x, y)$, compare with neighbors at offsets $(1, 0)$, $(0, 1)$, $(-1, 1)$, and $(1, 1)$ [S1, unofficial]. Update if better [S1, unofficial].

   **Pass 1 Backward Sweep**:
   Iterate $y$ from $HEIGHT-1$ down to $0$.
   Iterate $x$ from $0$ to $WIDTH-1$.
   For each pixel $(x, y)$, compare with neighbor at offset $(-1, 0)$ [S1, unofficial]. Update if better [S1, unofficial].

3. **Reconstruction**:
   For each pixel $(x, y)$:
   - Calculate $dist1 = \lfloor \sqrt{grid1[x, y].dx^2 + grid1[x, y].dy^2} \rfloor$ [S1, unofficial]
   - Calculate $dist2 = \lfloor \sqrt{grid2[x, y].dx^2 + grid2[x, y].dy^2} \rfloor$ [S1, unofficial]
   - Final signed distance $D = dist1 - dist2$ [S1, unofficial]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_sdf(input_grid, width, height):
    class Point:
        def __init__(self, dx, dy):
            self.dx = dx
            self.dy = dy
        def dist_sq(self):
            return self.dx * self.dx + self.dy * self.dy

    class Grid:
        def __init__(self, w, h):
            self.w = w
            self.h = h
            self.data = [[Point(0, 0) for _ in range(w)] for _ in range(h)]
        def get(self, x, y):
            return self.data[y][x]
        def put(self, x, y, point):
            self.data[y][x] = point

    def get_safe(grid, x, y, inf_val):
        if 0 <= x < grid.w and 0 <= y < grid.h:
            return grid.get(x, y)
        return Point(inf_val, inf_val)

    INF = 100000  # Must be small enough to avoid overflow in dist_sq, large enough for scene
    grid1 = Grid(width, height)
    grid2 = Grid(width, height)

    for y in range(height):
        for x in range(width):
            is_inside = input_grid[y][x] < 128
            if is_inside:
                grid1.put(x, y, Point(0, 0))
                grid2.put(x, y, Point(INF, INF))
            else:
                grid1.put(x, y, Point(INF, INF))
                grid2.put(x, y, Point(0, 0))

    def propagate(grid):
        # Pass 0 Forward Sweep
        for y in range(height):
            for x in range(width):
                p = grid.get(x, y)
                for dx_off, dy_off in [(-1, 0), (0, -1), (-1, -1), (1, -1)]:
                    other = get_safe(grid, x + dx_off, y + dy_off, INF)
                    other.dx += dx_off
                    other.dy += dy_off
                    if other.dist_sq() < p.dist_sq():
                        p = Point(other.dx, other.dy)
                grid.put(x, y, p)

        # Pass 0 Backward Sweep
        for y in range(height):
            for x in range(width - 1, -1, -1):
                p = grid.get(x, y)
                other = get_safe(grid, x + 1, y, INF)
                other.dx += 1
                other.dy += 0
                if other.dist_sq() < p.dist_sq():
                    p = Point(other.dx, other.dy)
                grid.put(x, y, p)

        # Pass 1 Forward Sweep
        for y in range(height - 1, -1, -1):
            for x in range(width - 1, -1, -1):
                p = grid.get(x, y)
                for dx_off, dy_off in [(1, 0), (0, 1), (-1, 1), (1, 1)]:
                    other = get_safe(grid, x + dx_off, y + dy_off, INF)
                    other.dx += dx_off
                    other.dy += dy_off
                    if other.dist_sq() < p.dist_sq():
                        p = Point(other.dx, other.dy)
                grid.put(x, y, p)

        # Pass 1 Backward Sweep
        for y in range(height - 1, -1, -1):
            for x in range(width):
                p = grid.get(x, y)
                other = get_safe(grid, x - 1, y, INF)
                other.dx += -1
                other.dy += 0
                if other.dist_sq() < p.dist_sq():
                    p = Point(other.dx, other.dy)
                grid.put(x, y, p)

    propagate(grid1)
    propagate(grid2)

    output_grid = [[0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            p1 = grid1.get(x, y)
            p2 = grid2.get(x, y)
            dist1 = int(math.sqrt(p1.dist_sq()))
            dist2 = int(math.sqrt(p2.dist_sq()))
            output_grid[y][x] = dist1 - dist2

    return output_grid
```

### Edge Cases and Pitfalls
- **Overflow**: The `+INF` value used for initialization must not be too large. If `+INF` is squared in `DistSq()`, it may cause integer overflow, leading to incorrect distance comparisons [S1, unofficial].
- **Boundary Conditions**: The algorithm assumes access to neighbors. Out-of-bounds pixels should be treated as having infinite distance to prevent invalid updates [G].
- **Precision**: The final distance is computed using integer square roots, which introduces quantization error. For higher precision, floating-point arithmetic should be used during reconstruction [G].

## Operating characteristics
- **Time Complexity**: Linear time $O(N)$, where $N$ is the number of pixels in the grid [S1, unofficial].
- **Memory Complexity**: $O(N)$, requiring two grids of the same size as the input [S1, unofficial].
- **Performance**: Suitable for CPU-based processing. The algorithm is simple and cache-friendly due to its sequential access patterns [S1, unofficial].
- **Strengths**: Exact Euclidean distances; simple implementation; no need for complex data structures like priority queues [S1, unofficial].
- **Limitations**: Limited to 2D grids; not directly applicable to 3D without extension; integer arithmetic limits precision [S1, unofficial].

## Background
The 8SSEDT algorithm was described by Richard Mitton in an article on codersnotes.com [S1, unofficial]. It is based on the principles of the Euclidean Distance Transform, specifically adapted for signed distance fields. The algorithm is designed for CPU execution and is noted for its simplicity compared to GPU-optimized or more complex algorithms [S1, unofficial].

## Sources
[S1] http://www.codersnotes.com/notes/signed-distance-fields/, fetched 2026-11-08 (unofficial)
