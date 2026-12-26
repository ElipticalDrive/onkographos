# 2D Histogram Visualization

Also called: 2D Histogram for Volume Rendering, 2D Transfer Function Histogram, Joint Histogram, Scatterplot of Gradient Magnitude and Intensity

## Overview
2D Histogram Visualization is a precomputed 2D histogram used as a visual aid to convey sparse regions of the range space, colored by the number of voxels in each bin [S1]. It serves as the basis for 2D transfer functions in volume rendering, allowing users to filter pixels or assign opacities based on intensity and gradient magnitude attributes [S2, unofficial]. Unlike continuous scatterplots, this method uses discrete bins for ease of implementation and to better convey sparse regions of the range space [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D scalar field (volume data) and optionally a precomputed gradient magnitude field [S2, unofficial].
*   **Output:** A 2D image where pixel intensity represents the count of voxels falling into the corresponding bin of the attribute space [S1][S2, unofficial].

**Data Structures**
*   **Histogram Grid:** A 2D array of size $W \times H$, where $W$ and $H$ are the number of bins for intensity and gradient magnitude respectively [S2, unofficial].
*   **Bin Counts:** Each cell stores an integer count of voxels [S1].
*   **Visualization Buffer:** A 2D image buffer where each pixel's grayscale value is mapped from the bin count [S2, unofficial].

**Steps**
1.  **Initialize Histogram:** Create a 2D array `hist[W][H]` initialized to zero [G]. Define the range $[min_I, max_I]$ for intensity and $[min_G, max_G]$ for gradient magnitude [G].
2.  **Compute Attributes:** For each voxel, retrieve its scalar value $I$ and gradient magnitude $G$ [S2, unofficial].
3.  **Bin Voxels:** For each voxel with attributes $(I, G)$, calculate bin indices $i = \lfloor (I - min_I) / (max_I - min_I) \times W \rfloor$ and $j = \lfloor (G - min_G) / (max_G - min_G) \times H \rfloor$ [G]. Clamp $i$ to $[0, W-1]$ and $j$ to $[0, H-1]$ to handle boundary cases [G]. Increment the counter: `hist[i][j] += 1` [S2, unofficial].
4.  **Render Histogram:** Iterate through each pixel $(i, j)$ of the histogram grid [G]. Map the count `hist[i][j]` to a visual intensity (e.g., grayscale value) [S2, unofficial]. Brighter pixels indicate higher voxel counts [S2, unofficial].

**Parameters**
*   **Bin Resolution ($W, H$):** Not given in the sources [S1].
*   **Attribute Ranges:** Determined by the min/max values of the scalar field and gradient magnitude [G].

**Edge Cases and Pitfalls**
*   **Floating Point Error:** Discretization and floating-point precision may affect bin assignment [S1].
*   **Sparse Regions:** The histogram effectively conveys sparse regions, which is its primary advantage [S1].
*   **Homogeneous Areas:** Low gradient magnitudes in homogeneous areas can cause normals to flip due to small noise, affecting lighting calculations; the histogram helps identify these areas to assign lower opacities [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_gradient_magnitude(volume):
    """Computes gradient magnitude using central differences [G]."""
    dx, dy, dz = volume.shape
    grad = [[0.0] * dz for _ in range(dy)]
    for y in range(dy):
        for z in range(dz):
            gx = 0.0
            gy = 0.0
            gz = 0.0
            if x > 0: gx -= volume[x-1, y, z]
            if x < dx - 1: gx += volume[x+1, y, z]
            if y > 0: gy -= volume[x, y-1, z]
            if y < dy - 1: gy += volume[x, y+1, z]
            if z > 0: gz -= volume[x, y, z-1]
            if z < dz - 1: gz += volume[x, y, z+1]
            grad[y][z] = math.sqrt(gx*gx + gy*gy + gz*gz)
    return grad

def compute_2d_histogram(volume, width_bins, height_bins):
    """
    Computes a 2D histogram of intensity and gradient magnitude.
    
    Args:
        volume: 3D array of scalar values.
        width_bins: Number of bins for intensity.
        height_bins: Number of bins for gradient magnitude.
        
    Returns:
        hist: 2D array of bin counts.
        min_I, max_I: Range of intensity.
        min_G, max_G: Range of gradient magnitude.
    """
    # Step 1: Compute gradient magnitude
    grad_mag = compute_gradient_magnitude(volume)
    
    # Determine ranges
    min_I = min(min(row) for row in volume)
    max_I = max(max(row) for row in volume)
    min_G = min(min(row) for row in grad_mag)
    max_G = max(max(row) for row in grad_mag)
    
    # Handle edge case where min == max
    if min_I == max_I:
        max_I += 1
    if min_G == max_G:
        max_G += 1
        
    # Step 2: Initialize histogram
    hist = [[0 for _ in range(height_bins)] for _ in range(width_bins)]
    
    # Step 3: Bin voxels
    for x in range(len(volume)):
        for y in range(len(volume[0])):
            for z in range(len(volume[0][0])):
                I = volume[x][y][z]
                G = grad_mag[y][z]
                
                # Calculate bin indices
                i = int((I - min_I) / (max_I - min_I) * width_bins)
                j = int((G - min_G) / (max_G - min_G) * height_bins)
                
                # Clamp indices to [0, bins-1]
                i = min(width_bins - 1, max(0, i))
                j = min(height_bins - 1, max(0, j))
                
                hist[i][j] += 1
                
    return hist, min_I, max_I, min_G, max_G

def render_histogram(hist, width_bins, height_bins):
    """
    Renders the histogram as a grayscale image.
    
    Args:
        hist: 2D array of bin counts.
        width_bins: Width of the histogram.
        height_bins: Height of the histogram.
        
    Returns:
        image: 2D array of grayscale values.
    """
    # Find max count for normalization
    max_count = max(max(row) for row in hist)
    
    # Handle empty histogram
    if max_count == 0:
        return [[0 for _ in range(height_bins)] for _ in range(width_bins)]
        
    image = [[0 for _ in range(height_bins)] for _ in range(width_bins)]
    
    for i in range(width_bins):
        for j in range(height_bins):
            # Map count to grayscale intensity (0-255)
            count = hist[i][j]
            intensity = int(255 * (count / max_count))
            image[i][j] = intensity
            
    return image
```

## Subtopics

### [Line-based Histogram for 2D Scalar Pairs](6702-line-based-histogram-for-2d-scalar-pairs.md)
A visualization technique for the domain of the Lighting Transfer Function (LTF) that uses lines connecting two parallel axes to represent scalar value pairs $(S_1, S_2)$ sampled along the gradient direction, making material boundaries intuitive to select. It addresses the unintuitive nature of standard 2D histograms where both axes represent the same data type (scalar value), which makes it difficult to distinguish homogeneous regions from boundaries.

### [Sorted Histogram Visualization](10660-sorted-histogram-visualization.md)
Sorted Histogram Visualization is a Multi-Dimensional Transfer Function (MDTF) design tool that displays a 2D histogram where voxels are sorted by a second attribute value within each intensity bin. It solves the problem that traditional 2D histograms obscure the primary intensity distribution and smear intensity peaks across the second dimension, making it difficult to assess voxel counts at a glance. Unlike traditional 2D histograms, which can be cluttered in medical imaging, sorted histograms maintain a consistent 1D histogram shape when changing the second attribute, facilitating an exploratory workflow.

### [Multi-dimensional Profiles](19566-multi-dimensional-profiles.md)
Multi-dimensional Profiles compute weighted averages or distributions of a dependent variable with respect to one, two, or three independent variables, effectively creating a binned profile in phase space. Unlike [2D Histogram Visualization](2863-2d-histogram-visualization.md), which visualizes the count of voxels per bin, Multi-dimensional Profiles allow the bin values to represent the weighted sum or average of an additional quantity (e.g., mass, temperature), enabling the analysis of physical properties within specific regions of the independent variable space.

## Operating characteristics
*   **Time Complexity:** Histogram computation is $O(N)$, where $N$ is the number of voxels [S1]. It is generally on the order of seconds for large datasets and can be computed simultaneously alongside other preprocessing steps like macrocell computation [S1].
*   **Memory Complexity:** $O(W \times H)$ for the histogram grid, where $W$ and $H$ are the number of bins [G]. This is typically small compared to the volume data [G].
*   **Performance:** The histogram is a visual aid and not necessary for actual rendering, so its computation time is often omitted from rendering performance metrics [S1].
*   **Strengths:** Discrete histograms better convey sparse regions of the range space compared to continuous scatterplots [S1]. They are easy to implement [S1].
*   **Limitations:** The choice of bin resolution can affect the clarity of the distribution [G].
*   **Use Cases:** Real-time volume rendering with lighting, particularly for handling homogeneous areas where low gradient magnitudes can cause issues with normal estimation [S2, unofficial].

## Background
The method was introduced in the context of direct multifield volume ray casting of fiber surfaces [S1]. It was chosen over continuous scatterplots for its ease of implementation and ability to better convey sparse regions of the range space [S1]. The technique is also discussed in the context of 2D transfer functions for volume rendering, where it helps users filter pixels or assign opacities based on intensity and gradient magnitude [S2, unofficial].

## Sources
[S1] Direct Multifield Volume Ray Casting of Fiber Surfaces, https://doi.org/10.1109/tvcg.2016.2599040, fetched 2026-10-26
[S2] How to generate a 2d histogram?, https://computergraphics.stackexchange.com/questions/5022/how-to-generate-a-2d-histogram, fetched 2026-10-27 (unofficial)
