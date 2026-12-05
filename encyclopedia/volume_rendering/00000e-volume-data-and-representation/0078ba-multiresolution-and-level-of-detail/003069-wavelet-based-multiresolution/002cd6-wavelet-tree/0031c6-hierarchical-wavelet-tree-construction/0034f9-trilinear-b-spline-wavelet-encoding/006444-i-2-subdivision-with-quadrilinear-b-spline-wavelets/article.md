# i/2-subdivision with quadrilinear B-spline wavelets

Also called: 4D subdivision, four-dimensional subdivision

## Overview
This method constructs a multiresolution hierarchy for four-dimensional data sets (3D space plus 1 time dimension) by combining $i/2$ subdivision with quadrilinear B-spline wavelets [S1, unofficial]. It solves the problem of preserving fine spatial and temporal details during aggressive downsampling, which standard subdivision without wavelet encoding fails to do [S1, unofficial]. It sets itself apart from octree-based generalizations to four dimensions by doubling the data points per step rather than increasing them by a factor of 16, providing finer granularity [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A four-dimensional data set $F$ defined on a rectilinear grid with dimensions $n_x \times n_y \times n_z \times n_t$ [S1, unofficial]. The values are discrete samples at locations $x_i$ [S1, unofficial].
*   **Output:** A hierarchical representation organized for spatial locality, enabling progressive visualization and out-of-core exploration [S1, unofficial].

**Data Structures and Layout**
The data is reorganized to group values belonging to the same level of detail (LOD) together [S1, unofficial]. This layout ensures spatial locality, allowing data to be loaded from external memory in a continuous stream without reading data multiple times [S1, unofficial]. The scheme is decomposed into four-dimensional, three-dimensional, two-dimensional, and one-dimensional steps, allowing integration of linear B-spline wavelet schemes of any dimension [S1, unofficial].

**Numbered Steps**
1.  **Four-Dimensional Downsampling:** Perform downsampling by a factor of two in every spatial dimension ($x, y, z$) and the temporal dimension ($t$) using the $i/2$-subdivision scheme combined with quadrilinear B-spline wavelets [S1, unofficial]. This treats all four dimensions equally [S1, unofficial].
2.  **Optional Temporal Downsampling:** If further downsampling in time is desired after the 4D step, continue by using one-dimensional downsampling combined with linear B-spline wavelets [S1, unofficial].
3.  **Progressive Visualization:** Load data starting from the coarsest level and progressively add finer levels to generate images [S1, unofficial].

**Formulas**
The approximation quality is quantified using the Root Mean Square (RMS) error [S1, unofficial]:

$$
\text{RMS} = \sqrt{\frac{1}{N} \sum_{i} (F(x_i) - f(x_i))^2}
$$

Where:
*   $F$ is the original four-variate function [S1, unofficial].
*   $x_i$ are the sample locations [S1, unofficial].
*   $f(x_i)$ is the approximated function value obtained by quadrilinear interpolation applied to a hypercuboid in the coarser level of resolution [S1, unofficial]. Specifically, $f(x_i)$ is obtained by performing quadrilinear interpolation of the 16 function values associated with the corners of the hypercuboid containing the point $x_i$ [S1, unofficial].
*   $N$ is the total number of sample locations [S1, unofficial].

**Parameters**
*   **Downsampling Ratio:** Defined as the original number of vertices divided by the number of vertices at the used coarser resolution [S1, unofficial].
*   **Typical Data Set:** A simulation of Richtmyer-Meshkov instability with 450 time steps, each having a $640 \times 256 \times 256$ rectilinear grid, with density values between 0 and 255 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Loss of Detail:** Without wavelet encoding, detailed features such as fine connections indicating offspring bubbles get lost during downsampling [S1, unofficial].
*   **Temporal Averaging:** The wavelet encoding in the temporal dimension leads to an averaging over several time steps, which must be considered when interpreting the approximation [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def i2_subdivision_4d_wavelet(data_4d):
    """
    Performs i/2 subdivision with quadrilinear B-spline wavelets on 4D data.
    data_4d: numpy array of shape (nt, nz, ny, nx)
    Returns: list of coarse grids at each level
    """
    levels = []
    current_data = data_4d
    
    # Step 1: Four-dimensional downsampling
    # The source describes a lifting scheme using narrow masks for quadrilinear B-spline wavelets.
    # Since the exact lifting coefficients are not provided in the notes, 
    # we denote the wavelet transform step as a black box operation 
    # that computes detail coefficients and updates the approximation.
    
    while current_data.shape[0] > 1 and current_data.shape[1] > 1 and \
          current_data.shape[2] > 1 and current_data.shape[3] > 1:
        
        # Compute approximation (coarse grid) and detail coefficients
        # This step combines downsampling by 2 in all 4 dimensions with wavelet encoding
        coarse_grid, detail_coeffs = apply_quadrilinear_wavelet_transform(current_data)
        
        levels.append(coarse_grid)
        
        # Prepare for next iteration
        current_data = coarse_grid
        
        # Note: The source mentions that for further temporal downsampling,
        # one can switch to 1D linear wavelets. This loop handles the 4D case.
        # If only temporal downsampling is needed after 4D reduction, 
        # a separate 1D wavelet pass would be applied to the time axis of the coarsest level.

    # If the data set is large, the hierarchy is stored/reorganized for spatial locality.
    # The reorganization ensures that data belonging to the same LOD is contiguous.
    return reorganize_for_spatial_locality(levels)

def apply_quadrilinear_wavelet_transform(data):
    """
    Applies the i/2 subdivision with quadrilinear B-spline wavelets.
    Uses a lifting scheme with narrow masks.
    Returns coarse grid and detail coefficients.
    """
    # Implementation detail: The source states a lifting scheme is developed.
    # Without the specific mask values, this is a placeholder for the core algorithm.
    # The operation effectively averages neighbors to create the coarse grid
    # and computes differences (wavelets) for the detail coefficients.
    pass

def compute_rms_error(original_data, approximated_data):
    """
    Computes the RMS error between original and approximated data.
    """
    # f(xi) is obtained by quadrilinear interpolation of the 16 corners
    # of the hypercuboid in the coarser level containing xi.
    # For implementation, one would interpolate the coarse grid to the 
    # resolution of the original grid to get f(xi).
    pass
```

## Subtopics

### Trilinear B-spline Wavelet Encoding
The parent method for 3D data. Use this when dealing with static 3D volumes. [Trilinear B-spline Wavelet Encoding](7390-trilinear-b-spline-wavelet-encoding.md)

### Octree-based Multiresolution
Generalization of octree refinement to 4D. Use this when adaptive spatial refinement is prioritized over the fine granularity of subdivision.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The reorganization ensures spatial locality, facilitating efficient out-of-core data exploration by loading data in a continuous stream [S1, unofficial].
*   **Measured Performance:** On a data set of 450 time steps ($640 \times 256 \times 256$), the method provides smaller RMS errors compared to subdivision without wavelets, with benefits increasing as resolution decreases [S1, unofficial].
*   **Scaling:** The scheme allows integration of linear B-spline wavelet schemes of any dimension, enabling flexible downsampling strategies (e.g., 4D then 1D) [S1, unofficial].
*   **Strengths:** Fine granularity (doubling data points per step vs. factor of 16 for octree generalization); better approximation quality on coarser levels; preserves fine details (e.g., offspring bubbles) that are lost without wavelets [S1, unofficial].
*   **Limitations:** Requires reorganization of data for optimal performance; temporal encoding involves averaging over time steps [S1, unofficial].
*   **When to use:** Time-varying volume data where both spatial and temporal details must be preserved at low resolutions, and progressive visualization is required.
*   **When not to use:** Static 3D data (use parent method); when adaptive spatial refinement is more critical than uniform subdivision granularity.

## Background
The method was introduced in a paper by The Center for Computational Sciences and Engineering, Lawrence Berkeley National Laboratory, as part of the research on hierarchical representation of time-varying volume data [S1, unofficial]. It was developed to handle large-scale simulations, such as the Richtmyer-Meshkov instability and shock wave interactions with argon bubbles, where standard downsampling techniques failed to preserve critical features [S1, unofficial]. The lifting scheme using narrow masks facilitates view-dependent, adaptive multiresolution visualization [S1, unofficial].

## Sources
[S1] Hierarchical Representation of Time-Varying Volume Data with Fourth-Root-of-Two Subdivision and Quadrilinear B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1398031/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
