# ImageState Buffer Layout

Also called: CudaRasterizer::ImageState, ImageState

## Overview
The ImageState Buffer Layout defines the memory structure for per-pixel accumulation state in GPU-based rasterizers [S1, unofficial][S2, unofficial]. It provides a shared, device-accessible buffer that tracks pixel-level accumulation results [S1, unofficial][S2, unofficial]. It differs from sibling layouts like [Camera Uniform Layout](3619-camera-uniform-layout.md) by storing runtime accumulation results rather than static camera parameters, and from [Global Uniform Data Layout](2955-global-uniform-data-layout.md) by being indexed by pixel coordinates rather than being a single global block [G].

## How it works
**Inputs and Outputs:**
Inputs are image dimensions `width` and `height` [G]. The output is an `ImageState` struct containing pointers to device memory [S1, unofficial][S2, unofficial].

**Data Structures:**
The layout is a C++ struct containing three fields, each of size $N = \text{width} \times \text{height}$ [S1, unofficial][S2, unofficial]:
1. `accum_alpha`: A pointer to a `float` array of size $N$ [S1, unofficial][S2, unofficial].
2. `n_contrib`: A pointer to a `uint32_t` array of size $N$ [S1, unofficial][S2, unofficial].
3. `ranges`: A pointer to a `uint2` array of size $N$ [S1, unofficial][S2, unofficial].

**Numbered Steps:**
1. Allocate device memory for the three arrays based on $N$ [G].
2. Initialize `accum_alpha` and `n_contrib` to zero [G].
3. Initialize `ranges` to valid depth bounds or zero [G].
4. Access buffers via linear index $idx = y \times \text{width} + x$ during rasterization [G].

**Formulas:**
The linear index for a pixel at $(x, y)$ is $idx = y \times \text{width} + x$ [G].
Not given in the sources.

**Parameters:**
- `width`, `height`: Image dimensions [G].
- `N`: Total number of pixels, $N = \text{width} \times \text{height}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero-width/height:** Allocation fails or produces empty buffers [G].
- **Out-of-bounds access:** Threads must check $idx < N$ [G].
- **Precision:** `accum_alpha` uses `float` (32-bit) [S1, unofficial]. Not given in the sources for other fields.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import List

@dataclass
class uint2:
    x: int
    y: int

class ImageState:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.N = width * height
        self.accum_alpha: List[float] = [0.0] * self.N
        self.n_contrib: List[int] = [0] * self.N
        self.ranges: List[uint2] = [uint2(0, 0)] * self.N

    def initialize(self):
        """Allocate and zero-initialize device memory buffers."""
        # [G] Standard device memory allocation (e.g., cudaMalloc) and zeroing.
        pass

    def update_pixel(self, idx: int, alpha: float, depth_start: int, depth_end: int):
        """Update state for a single pixel index."""
        if 0 <= idx < self.N:
            self.accum_alpha[idx] += alpha
            self.n_contrib[idx] += 1
            self.ranges[idx] = uint2(depth_start, depth_end)
```

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: $O(N)$ where $N = \text{width} \times \text{height}$ [S1, unofficial].
- **Performance**: Not given in the sources.
- **Strengths**: Simple, compact, directly maps to pixel grid [G].
- **Limitations**: Requires $16$ bytes per pixel overhead (assuming `uint2` is 8 bytes) [G]. Not suitable for sparse representations [G].
- **When to use**: Dense volume rendering or Gaussian splatting where per-pixel accumulation is required [G].
- **When not to use**: Sparse voxel grids or hierarchical representations [G].

## Background
The ImageState layout originates from GPU-based differentiable rasterizers [G]. It is implemented in libraries such as `diff-gaussian-rasterization` and its forks [G]. The structure facilitates the parallel accumulation of color and opacity from multiple primitives into a final image buffer [G].

## Sources
[S1] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
[S2] SYJINTW/diff-gaussian-rasterization-lapisgs, https://github.com/SYJINTW/diff-gaussian-rasterization-lapisgs, fetched 2026-11-05 (unofficial)
