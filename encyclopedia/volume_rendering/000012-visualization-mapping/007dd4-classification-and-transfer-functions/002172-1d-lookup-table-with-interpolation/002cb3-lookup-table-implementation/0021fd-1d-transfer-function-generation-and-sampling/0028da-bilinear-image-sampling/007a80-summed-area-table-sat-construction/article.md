# Summed-Area Table (SAT) Construction

Also called: Integral Image, SAT Construction, Summed Area Table

## Overview
A Summed-Area Table (SAT) is a 2D grid data structure where each cell stores the cumulative sum of all elements in a source table from the origin to that cell, enabling constant-time filtering of arbitrary rectangular regions [S1, unofficial]. It is primarily used in pre-integrated volume rendering to efficiently sample 2D transfer functions, allowing for accurate integration of color and opacity over texture coordinates [S2]. Unlike standard mip-maps which were historically preferred for filtering, SATs leverage modern GPU texture support to provide approximate integral values with minimal memory overhead, though sampling error cannot be undone [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D source table $t$ of dimensions $W \times H$. In volume rendering, this is typically an RGBA floating-point image of size $1024 \times 1024$ containing sampled 2D transfer functions [S2]. The alpha channel stores $\tau(s_1, s_2)$ and the RGB channels store $\tau(s_1, s_2)c(s_1, s_2)$, where $\tau$ is opacity and $c$ is color [S2].
*   **Output:** A 2D SAT grid $SAT$ of the same dimensions $W \times H$, where $SAT[x, y]$ contains the sum of all $t[i, j]$ for $0 \le i \le x$ and $0 \le j \le y$ [S1, unofficial].

**Data Structures:**
The SAT is stored as a 2D array of the same dimensions as the source table [S1, unofficial]. The source data uses 32-bit floating-point precision, which is sufficient for images up to $2^{10} \times 2^{10}$ given the sparse nature of many transfer functions [S2].

**Formulas:**
The value of a cell in the SAT is defined as the sum of the source table elements from the origin to that cell [S1, unofficial]:
$$ SAT[x, y] = \sum_{i=0}^{x} \sum_{j=0}^{y} t[i, j] $$
To compute the sum of a rectangular region defined by corners $(x_0, y_0)$ and $(x_1, y_1)$, the inclusion-exclusion principle is used, requiring only 4 SAT accesses regardless of region size [S1, unofficial]:
$$ Sum = SAT[x_1, y_1] - SAT[\max(0, x_0-1), y_1] - SAT[x_1, \max(0, y_0-1)] + SAT[\max(0, x_0-1), \max(0, y_0-1)] $$ [G]

**Algorithm Steps:**
The SAT is constructed incrementally in a single pass over the source table [S1, unofficial][S2]. For each pixel $(x, y)$, the value is computed by summing the current source value with its immediate left and upper neighbors in the SAT [S1, unofficial]:
1.  Initialize $SAT[0, 0] = t[0, 0]$ [S1, unofficial].
2.  For $x$ from 0 to $W-1$:
    a. For $y$ from 0 to $H-1$:
        i. If $x > 0$ and $y > 0$: $SAT[x, y] = t[x, y] + SAT[x-1, y] + SAT[x, y-1] - SAT[x-1, y-1]$ [S1, unofficial].
        ii. If $x > 0$ and $y = 0$: $SAT[x, 0] = t[x, 0] + SAT[x-1, 0]$ [S1, unofficial].
        iii. If $x = 0$ and $y > 0$: $SAT[0, y] = t[0, y] + SAT[0, y-1]$ [S1, unofficial].
        iv. If $x = 0$ and $y = 0$: $SAT[0, 0] = t[0, 0]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sat(source_table, width, height):
    # Initialize SAT with zeros
    sat = [[0.0 for _ in range(height)] for _ in range(width)]
    
    for x in range(width):
        for y in range(height):
            # Base value from source
            val = source_table[x][y]
            
            # Add left neighbor if it exists
            if x > 0:
                val += sat[x-1][y]
            
            # Add upper neighbor if it exists
            if y > 0:
                val += sat[x][y-1]
            
            # Subtract diagonal neighbor if it exists (to avoid double counting)
            if x > 0 and y > 0:
                val -= sat[x-1][y-1]
            
            sat[x][y] = val
            
    return sat
```

**Parameters:**
*   **Texture Format:** 32-bit floating-point (RGBA) [S2].
*   **Typical Dimensions:** $1024 \times 1024$ ($2^{10} \times 2^{10}$) [S2].
*   **Precision:** 32-bit float is sufficient for most images, including those up to $2^8 \times 2^8 \times 8$ bit, and often larger due to transparency in transfer functions [S2].

**Edge Cases and Pitfalls:**
*   **GPU Interpolation:** Many GPUs do not support linear interpolation for 32-bit float textures, only nearest-neighbor [S2]. If texture coordinates for $s_{max}$ and $s_{min}$ are closer than one texel, their difference is zero [S2].
*   **Mitigation:** To prevent this and overestimate opacities, ensure $s_{max}$ coordinates are at least one texel greater than $s_{min}$ coordinates [S2].
*   **Numerical Robustness:** If the difference is zero due to nearest-neighbor sampling, the resulting color will be transparent black, which is numerically robust but may not be visually desirable if opacity overestimation is preferred [S2].

## Operating characteristics
**Time Complexity:**
*   **Construction:** Linear $O(N)$ with respect to the number of cells in the original table $t$, as it requires only one pass over the image [S1, unofficial][S2].
*   **Query:** Constant $O(1)$ for computing the sum of any rectangular region, requiring at most 4 accesses regardless of region size [S1, unofficial].

**Memory Complexity:**
*   Requires storage for one additional 2D array of the same size as the source table [S1, unofficial].

**Performance:**
*   Computation in software (CPU) is extremely efficient, requiring only one pass [S2].
*   GPU computation is possible but may not offer significant advantages over CPU due to the bottleneck of transferring texture data to graphics memory [S2].

**Strengths:**
*   Enables constant-time filtering of arbitrarily large rectangular regions [S1, unofficial].
*   Efficient for pre-integrated volume rendering of 2D transfer functions [S2].

**Limitations:**
*   Limited to rectangular regions.
*   Precision issues may arise with very large dimensions if not using sufficient bit-depth, though 32-bit float is generally sufficient [S2].
*   GPU interpolation limitations for 32-bit floats require careful coordinate management [S2].

## Background
Summed-area tables were proposed by Crow in 1984 for efficient filtering of texture images using texture-based representations [S2]. Historically, mip-map representations were preferred for this purpose [S2]. The technique was revived by Hensley et al. in 2005 due to the flexibility of modern GPUs in supporting 32-bit floating-point textures [S2]. In computer vision, the 2D case is also known as an integral image [S1, unofficial]. In volume rendering, SATs are used to compute pre-integrated transfer functions, allowing for more accurate visualization of volume data by integrating color and opacity over texture coordinates [S2].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] Pre-Integrated Volume Rendering for Multi-Dimensional ..., https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2008/Pre-Integrated_Volume_Rendering/vg08-kraus.pdf, fetched 2026-10-29
