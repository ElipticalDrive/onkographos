# Procedural 3D Grid Expansion with Noise

Also called: recursive grid expansion

## Overview
Procedural 3D Grid Expansion with Noise generates a 3D scalar field (density grid) representing volumetric terrain by recursively doubling grid dimensions along each axis and injecting procedural noise [S1, unofficial]. It solves the problem of creating high-resolution volumetric data from a coarse initial state without requiring external texture maps or pre-baked heightmaps [S1, unofficial]. The method relies on deterministic 1D line expansion and hash-based noise, making it suitable for CPU reference implementations and GPU kernels [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A coarse 3D grid of floats (`Grid3D<float>`), initialized with a base ground plane at $y=3$ and simplified noise [S1, unofficial].
*   **Output**: A refined 3D grid of floats with doubled dimensions along the processed axis [S1, unofficial].
*   **Parameters**:
    *   `step`: Expansion step index controlling noise frequency and amplitude scaling. Typical sequence: 0, 1, 5, 10, 20, 30, 40... [S1, unofficial].
    *   `seed`: Deterministic seed for noise generation, calculated as $seed = step \times stride \times stride$, where $stride$ is the product of the two non-expanding dimensions [S1, unofficial].
    *   `N`: Length of the 1D line being processed [S1, unofficial].

**Data Structures**
*   `Grid3D<float>`: A 3D array of floats accessed via coordinates $(x, y, z)$. The size is dynamic, determined by `sizeX()`, `sizeY()`, and `sizeZ()` [S1, unofficial].
*   `float4`: A struct for vertex data in the viewer, containing x, y, z, w floats. Size is exactly 16 bytes [S1, unofficial].

**Algorithm Steps**
1.  **Initialization**: Create a coarse 3D grid (default size $16 \times 6 \times 16$) and fill it with a base ground plane at $y=3$ plus simplified noise [S1, unofficial].
2.  **Expansion Sequence**: Iterate through a predefined sequence of expansion steps (0, 1, 5, 10, 20, plus $30 + i \times 10$ for extra expansions) [S1, unofficial].
3.  **Axis Processing**: For each expansion step, process the three spatial axes (X, Y, Z) sequentially [S1, unofficial].
4.  **Line Extraction**: Extract 1D lines along the current axis from the source grid [S1, unofficial].
5.  **1D Expansion and Noise**: Apply the `expand_and_noise_1D` function to each line [S1, unofficial]. This involves:
    *   Calculating new dimension length: $newLength = (oldLength - 2) \times 2$ [S1, unofficial].
    *   Computing odd-indexed values using noise:
        $$odd[i] = -0.25 \times (input[i-1] - input[i+1]) + \frac{0.02 \times random\_normal(i + step \times N + seed)}{1 + step}$$
    *   Updating even-indexed values:
        $$even[i] = even[i] - 0.5 \times odd[i]$$
    *   Updating odd-indexed values:
        $$odd[i] = odd[i] + even[i]$$
6.  **Grid Update**: Write the expanded lines into a new grid with updated dimensions along the current axis [S1, unofficial].
7.  **Swap**: Replace the old grid with the new grid and proceed to the next axis or step [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_random(n: int) -> float:
    """Deterministic pseudo-random number generator based on Wang Hash [G]."""
    n = n ^ (n >> 16)
    n = n * 0x85ebca6b
    n = n ^ (n >> 13)
    n = n * 0xc2b2ae35
    n = n ^ (n >> 16)
    return (n & 0x7fffffff) / 0x7fffffff

def random_normal(seed: int) -> float:
    """Approximation of normal distribution using sum of uniforms [G]."""
    u = 0.0
    for i in range(12):
        u += hash_random(seed + i)
    return u - 6.0

class Grid3D:
    """Simple 3D grid container for pseudocode implementation."""
    def __init__(self, x, y, z):
        self.size_x = x
        self.size_y = y
        self.size_z = z
        self.data = [0.0] * (x * y * z)
    def sizeX(self): return self.size_x
    def sizeY(self): return self.size_y
    def sizeZ(self): return self.size_z
    def get(self, x, y, z): return self.data[x + y * self.size_x + z * self.size_x * self.size_y]
    def set(self, x, y, z, val): self.data[x + y * self.size_x + z * self.size_x * self.size_y] = val

def expand_and_noise_1D(input_line: list, step: int, seed: int) -> list:
    """Expands a 1D line by doubling its size and injecting noise [S1, unofficial]."""
    N = len(input_line)
    if N < 3:
        return input_line
    new_length = (N - 2) * 2
    output = [0.0] * new_length
    for i in range(1, N - 1):
        noise_term = (0.02 * random_normal(i + step * N + seed)) / (1 + step)
        odd_val = -0.25 * (input_line[i - 1] - input_line[i + 1]) + noise_term
        even_val = input_line[i] - 0.5 * odd_val
        odd_val = odd_val + even_val
        output[2 * (i - 1)] = even_val
        output[2 * (i - 1) + 1] = odd_val
    return output

def expand_3D(grid: Grid3D, steps: list) -> Grid3D:
    """Expands a 3D grid over a sequence of steps [S1, unofficial]."""
    current_grid = grid
    for step in steps:
        new_grid = Grid3D(0, 0, 0)
        for axis in range(3):
            if axis == 0:
                stride = current_grid.sizeY() * current_grid.sizeZ()
                dim_in = current_grid.sizeX()
                dim_out = (dim_in - 2) * 2
                new_grid = Grid3D(dim_out, current_grid.sizeY(), current_grid.sizeZ())
            elif axis == 1:
                stride = current_grid.sizeX() * current_grid.sizeZ()
                dim_in = current_grid.sizeY()
                dim_out = (dim_in - 2) * 2
                new_grid = Grid3D(current_grid.sizeX(), dim_out, current_grid.sizeZ())
            else:
                stride = current_grid.sizeX() * current_grid.sizeY()
                dim_in = current_grid.sizeZ()
                dim_out = (dim_in - 2) * 2
                new_grid = Grid3D(current_grid.sizeX(), current_grid.sizeY(), dim_out)

            seed = step * stride * stride

            if axis == 0:
                for y in range(current_grid.sizeY()):
                    for z in range(current_grid.sizeZ()):
                        line = [current_grid.get(x, y, z) for x in range(current_grid.sizeX())]
                        expanded = expand_and_noise_1D(line, step, seed)
                        for x in range(len(expanded)):
                            new_grid.set(x, y, z, expanded[x])
            elif axis == 1:
                for x in range(current_grid.sizeX()):
                    for z in range(current_grid.sizeZ()):
                        line = [current_grid.get(x, y, z) for y in range(current_grid.sizeY())]
                        expanded = expand_and_noise_1D(line, step, seed)
                        for y in range(len(expanded)):
                            new_grid.set(x, y, z, expanded[y])
            else:
                for x in range(current_grid.sizeX()):
                    for y in range(current_grid.sizeY()):
                        line = [current_grid.get(x, y, z) for z in range(current_grid.sizeZ())]
                        expanded = expand_and_noise_1D(line, step, seed)
                        for z in range(len(expanded)):
                            new_grid.set(x, y, z, expanded[z])
            current_grid = new_grid
    return current_grid
```

**Edge Cases and Pitfalls**
*   **Small Grids**: If `oldLength < 3`, expansion is skipped to prevent out-of-bounds access in the 1D loop, as the loop runs from $i=1$ to $i < N-1$ [S1, unofficial].
*   **Boundary Conditions**: The 1D expansion loop excludes boundary elements ($i=0$ and $i=N-1$) to avoid index overflow when accessing $i-1$ and $i+1$ [S1, unofficial].
*   **Noise Determinism**: The `hash_random` function must be consistent across CPU and GPU implementations to ensure reproducible results [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity**
*   **Memory**: Scales as $O(N^3)$ where $N$ is the final grid dimension. Each expansion step doubles the grid size along one axis, requiring allocation of a new grid and copying/expanding all lines [S1, unofficial].
*   **Time**: The complexity is dominated by the number of voxels processed in each expansion step. With $K$ expansion steps, the total work is proportional to the sum of the grid sizes at each step [S1, unofficial].

**Measured Performance**
*   **Hardware**: Benchmarked on NVIDIA H100 GPU [S1, unofficial].
*   **Resolution**: Tested on grids $>500^3$ voxels [S1, unofficial].
*   **Performance**: Procedural terrain generation was moved to the GPU to eliminate PCIe transfer bottlenecks. The CPU implementation becomes a bottleneck for large grids due to $O(N^3)$ complexity and memory allocation overhead [S1, unofficial].

**Strengths and Limitations**
*   **Strengths**: Deterministic noise generation allows for reproducible results. GPU implementation reduces memory traffic and leverages parallel processing [S1, unofficial].
*   **Limitations**: High memory usage for large grids. The CPU implementation is inefficient for large-scale generation [S1, unofficial].

**When to Use**
*   Use for procedural volumetric terrain generation before isosurface extraction (e.g., Marching Cubes) [S1, unofficial].
*   Suitable for applications requiring deterministic, noise-based volumetric data without external assets [S1, unofficial].

## Background
**Origin**
The method was implemented in the "Marching Cubes CUDA Project" by Ilya Nyrkov [S1, unofficial]. It was designed to procedurally generate volumetric terrain and extract 3D surfaces using the Marching Cubes algorithm [S1, unofficial].

**History and Development**
The project aimed to reduce global memory traffic and optimize performance through multi-pass compaction and GPU-side terrain generation [S1, unofficial]. The CPU implementation served as a reference, while the GPU implementation used parallel expansion and ping-pong buffering [S1, unofficial].

**Usage**
The method is used in the Marching Cubes CUDA Project for procedural volumetric terrain generation [S1, unofficial].

## Sources
[S1] IlyaNyrkov/marching-cubes, https://github.com/IlyaNyrkov/marching-cubes, fetched 2026-10-31 (unofficial)
