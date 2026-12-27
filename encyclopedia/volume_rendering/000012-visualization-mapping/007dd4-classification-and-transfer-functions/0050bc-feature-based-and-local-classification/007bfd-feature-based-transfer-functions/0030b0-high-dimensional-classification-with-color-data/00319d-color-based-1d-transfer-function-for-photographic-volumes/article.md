# Color-Based 1D Transfer Function for Photographic Volumes

Also called: Color mapping approach, Non-linear color mapping method

## Overview
This method creates an interactive 1D opacity transfer function for photographic volumes by mapping 3D RGB colors to a 1D axis of 256 representative colors, allowing users to classify voxels based on color intuition rather than abstract scalar values [S1]. Unlike local decolorization methods which apply different mapping functions in different regions, this method uses a global non-linear mapping to ensure same colors map to the same value [S1]. It builds on [High-Dimensional Classification with Color Data](6327-high-dimensional-classification-with-color-data.md) by providing the specific mechanism to reduce the 3D color space to a 1D index for classification [S1].

## How it works
**Inputs:**
- Volume data $V$ containing voxels with RGB color values $(r, g, b)$ [S1].
- Number of bins $N = 256$ [S1].
- Weights $(w_r, w_g, w_b)$ for linear projection [S1].

**Outputs:**
- A 1D axis consisting of $N$ representative colors and their corresponding opacity values [S1].
- A mapping function that assigns each voxel to a bin index [S1].

**Data Structures:**
- **Bins:** An array of size 256. Each bin stores a list of colors mapped to it and a representative color [S1].
- **Representative Colors:** An array of 256 RGB values, one per bin [S1].
- **Weights:** A triplet $(w_r, w_g, w_b)$ used for linear projection [S1].

**Parameters:**
- Number of bins: 256. This is chosen because the index of these representative colors can be represented by a byte (8 bits) [S1].
- Weights $(w_r, w_g, w_b)$: Subject to $w_r + w_g + w_b = 1$, $w_r \ge 0$, $w_g \ge 0$, $w_b \ge 0$ [S1]. The specific selection method for weights is discussed in the source but not detailed in the provided notes [S1].

**Steps:**
1. **Linear Projection:** Map all voxel colors from the volume data to a 1D value $C$ using a linear combination of RGB components [S1].
   $$ C = w_r \cdot r + w_g \cdot g + w_b \cdot b $$
   where $r, g, b$ are the color components and $w_r, w_g, w_b$ are the weights [S1].
2. **Binning:** Divide the 1D axis into 256 uniform segments (bins) [S1]. Assign each mapped color $C$ to the corresponding bin based on its value [S1].
3. **Remove Empty Bins:** Identify and remove empty bins from the sequence to compact the axis [S1]. The remaining bins form a contiguous sequence of non-empty bins [S1].
4. **Calculate Variance:** For each non-empty bin, calculate the variance of the colors within it to measure color difference [S1]. To measure perceptual difference, convert colors to the CIELUV color space, as it is perceptually uniform [S1]. Let $\Delta E(c_1, c_2)$ denote the Euclidean distance between color $c_1$ and $c_2$ in the CIELUV space [S1]. The variance is computed based on these distances [S1].
5. **Non-linear Adjustment:** Apply a non-linear mapping adjustment strategy to move quite different colors from crowded bins (high variance) into empty bins [S1]. This ensures better use of the 1D space and preserves more color information [S1].
6. **Select Representative Colors:** For each bin, select one color from the colors mapped to that bin to serve as the representative color [S1]. The selection minimizes color loss when the representative color substitutes for others in the bin [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rgb_to_cieluv(rgb):
    # Standard sRGB to CIELUV conversion [G]
    r, g, b = rgb
    # Linearize sRGB
    r = 1.055 * (r ** (1/2.4)) - 0.055 if r > 0.04045 else r / 12.92
    g = 1.055 * (g ** (1/2.4)) - 0.055 if g > 0.04045 else g / 12.92
    b = 1.055 * (b ** (1/2.4)) - 0.055 if b > 0.04045 else b / 12.92
    # RGB to XYZ (D65)
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    # XYZ to CIELUV
    xn, yn, zn = 0.95047, 1.00000, 1.08883
    u = 4 * x / (x + 15 * y + 3 * z) if (x + 15 * y + 3 * z) != 0 else 0
    v = 9 * y / (x + 15 * y + 3 * z) if (x + 15 * y + 3 * z) != 0 else 0
    un = 4 * xn / (xn + 15 * yn + 3 * zn)
    vn = 9 * yn / (xn + 15 * yn + 3 * zn)
    L = 116 * (y / yn) ** (1/3) - 16 if y > 0.008856 else 903.3 * (y / yn)
    L = max(0, L)
    U = 13 * L * (u - un)
    V = 13 * L * (v - vn)
    return (L, U, V)

def euclidean_distance(c1, c2):
    return math.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2 + (c1[2]-c2[2])**2)

def color_based_1d_tf(volume_data, num_bins=256, weights=(1/3, 1/3, 1/3)):
    wr, wg, wb = weights
    bins = [[] for _ in range(num_bins)]
    
    # Step 1 & 2: Linear Projection and Binning
    c_values = [wr * r + wg * g + wb * b for r, g, b in volume_data]
    min_c, max_c = min(c_values), max(c_values)
    range_c = max_c - min_c if max_c != min_c else 1.0
    
    for i, c in enumerate(c_values):
        bin_idx = int(((c - min_c) / range_c) * num_bins)
        if bin_idx >= num_bins: bin_idx = num_bins - 1
        bins[bin_idx].append(volume_data[i])
        
    # Step 3: Remove Empty Bins
    non_empty_bins = [bin for bin in bins if len(bin) > 0]
    
    # Step 4: Calculate Variance in CIELUV space
    bin_variances = []
    for bin_colors in non_empty_bins:
        luv_colors = [rgb_to_cieluv(c) for c in bin_colors]
        mean_luv = (sum(c[0] for c in luv_colors)/len(luv_colors),
                    sum(c[1] for c in luv_colors)/len(luv_colors),
                    sum(c[2] for c in luv_colors)/len(luv_colors))
        variance = sum(euclidean_distance(c, mean_luv)**2 for c in luv_colors) / len(luv_colors)
        bin_variances.append((variance, bin_colors))
        
    # Step 5: Non-linear Adjustment
    # Move quite different colors from crowded bins to empty bins
    # The exact redistribution algorithm is not specified in the source [S1]
    empty_bin_indices = [i for i, b in enumerate(bins) if len(b) == 0]
    for variance, bin_colors in sorted(bin_variances, reverse=True):
        if not empty_bin_indices: break
        if variance == 0: break
        # Find the color most distant from the bin's mean in CIELUV
        luv_colors = [rgb_to_cieluv(c) for c in bin_colors]
        mean_luv = (sum(c[0] for c in luv_colors)/len(luv_colors),
                    sum(c[1] for c in luv_colors)/len(luv_colors),
                    sum(c[2] for c in luv_colors)/len(luv_colors))
        max_dist = -1
        outlier_idx = 0
        for i, c_luv in enumerate(luv_colors):
            d = euclidean_distance(c_luv, mean_luv)
            if d > max_dist:
                max_dist = d
                outlier_idx = i
        # Move outlier to first empty bin
        target_bin_idx = empty_bin_indices.pop(0)
        bins[target_bin_idx].append(bin_colors[outlier_idx])
        
    # Step 6: Select Representative Colors
    representative_colors = []
    for bin_colors in non_empty_bins:
        luv_colors = [rgb_to_cieluv(c) for c in bin_colors]
        min_loss = float('inf')
        best_color = bin_colors[0]
        for i, c_luv in enumerate(luv_colors):
            loss = sum(euclidean_distance(c_luv, other_luv) for j, other_luv in enumerate(luv_colors) if i != j)
            if loss < min_loss:
                min_loss = loss
                best_color = bin_colors[i]
        representative_colors.append(best_color)
        
    return representative_colors, weights
```

**Edge Cases and Pitfalls:**
- **Empty Bins:** Linear mapping may result in empty bins and uneven histogram distribution if colors are clustered, leading to inefficient use of the 1D space [S1]. The method explicitly addresses this by removing empty bins and redistributing colors [S1].
- **Perceptual Uniformity:** RGB space is not perceptually uniform [S1]. Variance calculations must use CIELUV space to ensure equal distances correspond to equal perceptual differences [S1].
- **Color Consistency:** Local decolorization methods are unsuitable because they map the same color to different values depending on the region [S1]. This method uses global mapping to ensure consistency [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Fixed at $O(1)$ relative to volume size, requiring storage for 256 representative colors and bin indices (1 byte each) [S1].
- **Measured Performance:** Not given in the sources [S1].
- **Strengths:** Intuitive for general users; 1D transfer function is easy to understand and convenient for interaction; global mapping ensures color consistency; effective use of 1D space through non-linear adjustment [S1].
- **Limitations:** Requires selection of weights $w_r, w_g, w_b$; non-linear adjustment strategy is complex to implement precisely [S1].
- **When to use:** When designing interactive transfer functions for photographic volumes where user intuition on color is preferred over abstract scalar values [S1].
- **When not to use:** When local contrast preservation is prioritized, as local decolorization methods apply different mapping functions in different regions, mapping identical colors to different values and breaking global consistency [S1].

## Background
The method was proposed to address the difficulty of creating intuitive interactive transfer functions for photographic volumes, as existing methods often require interaction in derived 3D spaces which are not convenient for general users [S1]. It builds on the concept of decolorization, adapting global linear parametric grayscale models and non-linear adjustments to the volume rendering context [S1].

## Sources
[S1] Intuitive transfer function design for photographic volumes, https://doi.org/10.1007/s12650-014-0267-5, fetched 2026-10-27
