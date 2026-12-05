# Mask Cleaning (Speckle Kill and Grow)

Also called: Speckle Kill and Grow

## Overview
Mask Cleaning (Speckle Kill and Grow) is a post-processing method for dynamism masks in volume rendering that removes isolated noise artifacts ("speckles"), expands the mask to cover blur halos, and softens edges via feathering [S1, unofficial]. It differs from standard binary morphological operations by combining a support-based speckle kill with an iterative growth phase that blends the original mask with its filtered version, preserving the underlying intensity distribution [S1, unofficial]. It builds on [Foreground Selection with Cleanup](11591-foreground-selection-with-cleanup.md) [G].

## How it works
**Inputs:**
- `m`: A 3D volume of float values (the dynamism mask), typically in range $[0, 1]$.
- `GROW_ITERS`: Integer number of growth iterations.
- `SMOOTH_MIX`: Float mixing factor for edge feathering.

**Outputs:**
- `m_clean`: The cleaned 3D volume.

**Data Structures:**
- `m`: Input mask volume.
- `strong_mask`: Binary volume for thresholding.
- `support`: Volume storing the neighbor sum of `strong_mask`.
- `box_filtered_m`: Temporary volume for iterative updates.

**Steps:**
1. **Strong Mask Creation:** Create a binary strong mask $s$ where $s_{i,j,k} = 1$ if $m_{i,j,k} \ge 0.5$, else $0$ [S1, unofficial].
2. **Support Calculation:** Compute the 3x3 box filter of the strong mask $s$. Let $support_{i,j,k}$ be the sum of the 27 neighbors (including self) in $s$ [S1, unofficial].
3. **Speckle Kill:** For each voxel $(i,j,k)$:
   - If $m_{i,j,k} > 0$ AND $support_{i,j,k} < 2.5/9.0$:
     - $m_{i,j,k} \leftarrow m_{i,j,k} \times 0.2$ [S1, unofficial].
   - Else:
     - $m_{i,j,k}$ remains unchanged [S1, unofficial].
4. **Iterative Growth:** Iterate $GROW\_ITERS$ times:
   - Compute $b = \text{BoxFilter}(m)$, where $\text{BoxFilter}$ averages the 27 neighbors (including self) [S1, unofficial].
   - Update $m$: $m_{i,j,k} \leftarrow \max(m_{i,j,k}, 0.9 \times b_{i,j,k})$ [S1, unofficial].
5. **Feathering:** Compute $f = \text{BoxFilter}(m)$ [S1, unofficial].
   - $m_{clean, i,j,k} = (1 - SMOOTH\_MIX) \times m_{i,j,k} + SMOOTH\_MIX \times f_{i,j,k}$ [S1, unofficial].

**Parameters:**
- `GROW_ITERS`: Not specified in the sources [S1, unofficial]. [G] Typical values range from 1 to 5 depending on desired halo coverage.
- `SMOOTH_MIX`: Not specified in the sources [S1, unofficial]. [G] Typical values range from 0.1 to 0.5 for subtle edge softening.

**Edge Cases and Pitfalls:**
- **Precision:** The threshold $2.5/9.0 \approx 0.2778$ [S1, unofficial]. Floating point comparisons should account for precision [G].
- **Boundaries:** Box filters require handling of volume boundaries [G]. Standard practice is to clamp or reflect boundary conditions, or treat out-of-bounds voxels as 0 [G].
- **Degenerate Input:** If the mask is entirely empty or full, the method has minimal effect [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Volume:
    """Minimal 3D volume container for self-contained pseudocode."""
    def __init__(self, dims):
        self.dims = dims
        self.data = [[[0.0 for _ in range(dims[2])] for _ in range(dims[1])] for _ in range(dims[0])]
    def __getitem__(self, idx):
        return self.data[idx[0]][idx[1]][idx[2]]
    def __setitem__(self, idx, val):
        self.data[idx[0]][idx[1]][idx[2]] = val
    def zeros_like(self):
        return Volume(self.dims)
    def indices(self):
        for i in range(self.dims[0]):
            for j in range(self.dims[1]):
                for k in range(self.dims[2]):
                    yield (i, j, k)

def mask_cleaning(m: Volume, grow_iters: int, smooth_mix: float) -> Volume:
    # Step 1: Create strong binary mask
    strong_mask = m.zeros_like()
    for i, j, k in m.indices():
        if m[i, j, k] >= 0.5:
            strong_mask[i, j, k] = 1.0

    # Step 2: Compute 3x3x3 box filter of strong mask (support)
    support = box_filter_3x3x3(strong_mask)

    # Step 3: Kill lone speckles
    for i, j, k in m.indices():
        if m[i, j, k] > 0 and support[i, j, k] < 2.5 / 9.0:
            m[i, j, k] *= 0.2

    # Step 4: Iterative growth
    for _ in range(grow_iters):
        box_filtered_m = box_filter_3x3x3(m)
        for i, j, k in m.indices():
            m[i, j, k] = max(m[i, j, k], 0.9 * box_filtered_m[i, j, k])

    # Step 5: Feather the edge
    box_filtered_m = box_filter_3x3x3(m)
    m_clean = m.zeros_like()
    for i, j, k in m.indices():
        m_clean[i, j, k] = (1.0 - smooth_mix) * m[i, j, k] + smooth_mix * box_filtered_m[i, j, k]

    return m_clean

def box_filter_3x3x3(volume: Volume) -> Volume:
    """Computes a 3x3x3 box filter (average of 27 neighbors including self).
    Handles boundaries by treating out-of-bounds voxels as 0."""
    result = volume.zeros_like()
    dims = volume.dims
    for i, j, k in volume.indices():
        total = 0.0
        count = 0
        for di in range(-1, 2):
            for dj in range(-1, 2):
                for dk in range(-1, 2):
                    ni, nj, nk = i + di, j + dj, k + dk
                    if 0 <= ni < dims[0] and 0 <= nj < dims[1] and 0 <= nk < dims[2]:
                        total += volume[ni, nj, nk]
                        count += 1
        result[i, j, k] = total / count
    return result
```

## Subtopics

### Object Extraction (Despeckling)
A technique to eliminate air speckles (salt and pepper noise) from images to extract objects (e.g., bone from CT) when simple thresholding fails due to noise spikes [S2]. It uses a sequence of smoothing, thresholding, erosion, and dilation [S2]. The smoothing step computes the mean of a voxel and its 6 surface-sharing neighbors [S2]. Unlike the Speckle Kill and Grow method which blends intensities, this method operates on binary masks during processing but restores original voxel values in the final step [S2]. It is chosen when extracting a solid object from noisy background, particularly in medical imaging like CT scans [S2]. Parameters include an air/surface threshold and 2-3 erode/dilate cycles [S2].

## Operating characteristics
- **Time Complexity:** $O(N)$ per iteration, where $N$ is the number of voxels [G]. The box filter is $O(N)$ with a constant factor of 27 [G]. Total time is $O(N \times (GROW\_ITERS + 1))$ [G].
- **Memory Complexity:** $O(N)$ for storing the mask, strong mask, support, and temporary volumes [G].
- **Measured Performance:** Not given in the sources [S1, unofficial][S2].
- **Strengths:** Effectively removes isolated noise speckles while preserving the main object structure. The iterative growth helps cover blur halos without aggressive binary dilation [S1, unofficial]. Feathering provides smooth edges [G].
- **Limitations:** The choice of parameters ($GROW\_ITERS$, $SMOOTH\_MIX$) can significantly affect the result. The support threshold ($2.5/9.0$) is fixed and may not be optimal for all noise distributions [G].
- **When to Use:** When cleaning dynamism masks for volume rendering where isolated noise artifacts are present and edge softening is desired [G].
- **When Not to Use:** When preserving sharp, binary boundaries is critical, or when the noise is not isolated (e.g., structured noise) [G].

## Background
The method is described in the context of cleaning dynamism masks for volumetric video processing [S1, unofficial]. The related Object Extraction technique is documented in the MRIcro manual for volume rendering, specifically for removing air speckles in medical images like CT scans [S2].

## Sources
[S1] devarshh/volumetric-video-4dgs, https://github.com/devarshh/volumetric-video-4dgs, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering the Cortex - University of South Carolina, https://people.cas.sc.edu/rorden/mricro/render/index.html, fetched 2026-10-27
