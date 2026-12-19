# 2D Histogram Generation

Also called: hist2D

## Overview
Computes a 2D histogram of voxel values across all sub-volumes, applies logarithmic scaling, and normalizes to 8-bit output [S1, unofficial].

## How it works
**Inputs:**
- `d`: Array of voxel data values [S1, unofficial].
- `xiSize`, `yiSize`: Dimensions of the sub-volume in x and y [S1, unofficial].
- `nelts`: Number of elements per voxel (must be $\ge 2$) [S1, unofficial].

**Outputs:**
- `hist`: 8-bit unsigned char array of size $256 \times 256$ representing the normalized 2D histogram [S1, unofficial].

**Data Structures:**
- `ih`: Float array of size $256 \times 256 = 65536$, initialized to 0.0 [S1, unofficial].
- `hist`: Unsigned char array of size 65536 [S1, unofficial].

**Steps:**
1. Validate that `nelts >= 2`. If not, return error [S1, unofficial].
2. Initialize `ih` array to zeros [S1, unofficial].
3. Iterate over all voxels in the sub-volume [S1, unofficial]. For each voxel at indices $(i, j, k)$:
   - Compute linear index: `vox = i * xiSize * yiSize * nelts + j * xiSize * nelts + k * nelts` [S1, unofficial].
   - Read values `v1 = d[vox]` and `v2 = d[vox+1]` [S1, unofficial].
   - Increment bin: `ih[v1 + v2 * 256] += 1` [S1, unofficial].
4. Apply logarithmic scaling: `ih[i] = log(ih[i])` for all $i \in [0, 65535]$ [S1, unofficial].
5. Find maximum value `max_val` in `ih` [S1, unofficial].
6. Normalize to 8-bit: `hist[i] = (unsigned char)(ih[i] / max_val * 255)` for all $i$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_2d_histogram(d, xi_size, yi_size, nelts):
    if nelts < 2:
        raise ValueError("nelts must be >= 2")

    ih = [0.0] * (256 * 256)

    # Bounds for i and j not specified in source [G]
    for i in range(xi_size):
        for j in range(yi_size):
            for k in range(nelts):
                vox = i * xi_size * yi_size * nelts + j * xi_size * nelts + k * nelts
                v1 = d[vox]
                v2 = d[vox + 1]
                bin_idx = v1 + v2 * 256
                if 0 <= bin_idx < 65536:
                    ih[bin_idx] += 1.0

    for i in range(65536):
        ih[i] = math.log(ih[i]) if ih[i] > 0 else 0.0  # Guard against log(0) [G]

    max_val = max(ih)

    hist = [0] * 65536
    if max_val > 0:
        for i in range(65536):
            hist[i] = int(ih[i] / max_val * 255)
    return hist
```

**Parameters:**
- `nelts`: Must be $\ge 2$ [S1, unofficial].

**Edge Cases:**
- If `nelts < 2`, the function returns an error [S1, unofficial].
- If `max_val` is 0 (all bins empty), division by zero is avoided by checking `max_val > 0` [G].
- If any bin count is 0, logarithmic scaling would produce $-\infty$; a guard sets it to 0.0 [G].

## Subtopics

### Summary Atlas Encoding
A 4-byte per-voxel summary structure stored in a texture, encoding class ID, confidence, observation count, and ambiguity margin to support fast downstream queries without accessing full histograms [S2, unofficial]. It replaces full per-block class histograms for read-hot operations, reducing lookup from sparse-tree traversal to a single texture sample [S2, unofficial]. The layout is RGBA8: R=mode class id, G=mode confidence, B=observation count (log-scaled), A=ambiguity margin [S2, unofficial]. Priority for active view selection is calculated as $\text{priority} = (1 - \frac{A}{255}) \times (1 - \frac{B}{255})$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels, for the histogram generation [S1, unofficial]. The summary atlas encoding is $O(1)$ per voxel for lookup [S2, unofficial].
- **Memory Complexity:** $O(1)$ for the histogram array (fixed $256 \times 256$ float array) [S1, unofficial]. The summary atlas requires 4 bytes per voxel, totaling 16 MB for a $256^3$ voxel grid [S2, unofficial].
- **Limitations:** The 2D histogram generation assumes paired voxel values are available and normalized [S1, unofficial]. The summary atlas is a lossy compression of the full histogram [S2, unofficial].

## Background
The 2D histogram generation method is described in the `simian-spacemonkey` repository [S1, unofficial]. The summary atlas encoding is proposed in an RFC for the Lyra project [S2, unofficial].

## Sources
[S1] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
[S2] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
