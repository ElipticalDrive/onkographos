# MultiVariateTransferFunction

Also called: Multi-Variate Transfer Function (MVTF) Channel Mapping, Multi-dimensional Transfer Function for Multivariate Fields, Multi-dimensional transfer functions for multi-fields

## Overview
MultiVariateTransferFunction is a volume rendering classification method that maps multiple input data fields to RGBA optical properties using separate transfer function tables and explicit channel linkages [S1, unofficial][S3]. It solves the problem of visualizing multivariate fields where a single variable is insufficient to classify features of interest, such as atmospheric frontal zones or complex simulation data [S3]. Unlike [1D Lookup Table with Interpolation](2528-1d-lookup-table-with-interpolation.md) which operates on a single scalar, this method supports up to three axes directly (e.g., data values, gradient magnitude, signed second derivative) and treats additional axes as separable portions [S3]. It distinguishes itself from [3D Transfer Function Classification](12376-3d-transfer-function-classification.md) by its specific implementation of channel mapping and weighting heuristics for gradient estimation in multivariate spaces [S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A multi-valued 3D field $\Phi(u_1, u_2, u_3) : \mathfrak{R}^3 \rightarrow \mathfrak{R}^m$ where each sample point contains a vector of $m$ data values [S3].
*   **Outputs:** RGBA optical properties (color and opacity) for each sample point, determined by querying linked transfer function tables [S1, unofficial][S3].

**Data Structures:**
The method relies on a `MultiVariateTransferFunction` object containing:
1.  **Field Tables:** A collection of `TransferFunction` objects (typically `ColorTransferFunction` instances for `.red`, `.green`, `.blue`, `.alpha`) [S1, unofficial]. Each table is registered with a `field_id` and default weight parameters (`weight_field_id=-1`, `weight_table_id=-1`) [S1, unofficial].
2.  **Channel Links:** A mapping from `table_id` to output channel indices (0-5 for RGBA) [S1, unofficial].
3.  **Scale Matrix ($W$):** An $m \times m$ diagonal matrix storing per-channel weight constants derived from data ranges [S3].

**Numbered Steps:**

1.  **Initialize Field Tables:** For each color component (Red, Green, Blue, Alpha), call `add_field_table` with the corresponding `TransferFunction` object, the `field_id` of the input data, and default weight parameters [S1, unofficial].
    *   Example: `mv.add_field_table(tf_temp.red, field_id=0, weight_field_id=-1, weight_table_id=-1)` [S1, unofficial].
    *   Example: `mv.add_field_table(tf_density.red, field_id=1, weight_field_id=-1, weight_table_id=-1)` [S1, unofficial].

2.  **Link Channels:** Call `link_channels` to map each `table_id` to specific output channels [S1, unofficial].
    *   Example: `mv.link_channels(table_id=0, channels=[0])` maps table 0 to Red [S1, unofficial].
    *   Example: `mv.link_channels(table_id=3, channels=[3, 4, 5])` maps table 3 to Alpha and additional channels [S1, unofficial].

3.  **Compute Multivariate Gradient:** For a multi-valued 3D field $\Phi(u_1, u_2, u_3) : \mathfrak{R}^3 \rightarrow \mathfrak{R}^m$, compute the differential $d\Phi$ and its squared norm to determine gradient magnitude [S3].
    *   Define the difference between points $P$ and $Q$: $\Delta\Phi = \Phi(P) - \Phi(Q)$ [S3].
    *   As distance tends to zero, the differential is:
        $$d\Phi = \sum_{i=1}^3 \frac{\delta\Phi}{\delta u_i} du_i$$ [S3].
    *   The squared norm is:
        $$d\Phi^2 = \sum_{i=1}^3 \sum_{j=1}^3 \frac{\delta\Phi}{\delta u_i} \cdot \frac{\delta\Phi}{\delta u_j} du_i du_j$$ [S3].

4.  **Apply Metric Tensor:** Define the metric tensor components $g_{ij}$:
    $$g_{ij} = \frac{\delta\Phi}{\delta u_i} \cdot \frac{\delta\Phi}{\delta u_j}$$ [S3].
    Then:
    $$d\Phi^2 = \sum_{i=1}^3 \sum_{j=1}^3 g_{ij} du_i du_j = \begin{bmatrix} du_1 \\ du_2 \\ du_3 \end{bmatrix}^T \begin{bmatrix} g_{11} & g_{12} & g_{13} \\ g_{21} & g_{22} & g_{23} \\ g_{31} & g_{32} & g_{33} \end{bmatrix} \begin{bmatrix} du_1 \\ du_2 \\ du_3 \end{bmatrix}$$ [S3].

5.  **Weight Channels:** To handle different dynamic ranges across the $m$ channels, multiply each data channel's derivative by a weight constant $w_k$ [S3]. The weight is the reciprocal of the channel's data range:
    $$w_k = \frac{1}{\max_k - \min_k}$$ [S3].
    Express this as a scale matrix $W$:
    $$d\Phi = W \left( \sum_{i=1}^3 \frac{\delta\Phi}{\delta u_i} du_i \right), \quad W := \begin{bmatrix} w_1 & 0 & \cdots \\ 0 & w_2 & \cdots \\ \vdots & \vdots & \ddots \end{bmatrix}$$ [S3].

6.  **Evaluate Transfer Function:** Query the linked transfer function tables using the original data values or the computed weighted gradient magnitude to retrieve RGBA components [S3].

7.  **Dual-Domain Interaction (Optional):** For complex datasets, use dual-domain interaction to set transfer functions based on values queried or pointed at in the spatial domain of the volume rendering [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class TransferFunction:
    def __init__(self, keypoints):
        self.keypoints = keypoints  # List of (input_value, output_value)

    def evaluate(self, x):
        # Standard piecewise linear interpolation [G]
        if not self.keypoints: return 0.0
        if x <= self.keypoints[0][0]: return self.keypoints[0][1]
        if x >= self.keypoints[-1][0]: return self.keypoints[-1][1]
        for i in range(len(self.keypoints) - 1):
            x0, y0 = self.keypoints[i]
            x1, y1 = self.keypoints[i+1]
            if x0 <= x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return 0.0

def compute_multivariate_transfer_function(field_values, field_ranges, transfer_tables, channel_links, sample_idx):
    """
    Computes RGBA output for a multivariate volume rendering sample.
    
    Args:
        field_values: List of m 1D arrays representing data fields along a ray.
        field_ranges: List of m tuples (min, max) for each field.
        transfer_tables: List of TransferFunction objects indexed by table_id.
        channel_links: Dict mapping table_id to list of output channels [0..5].
        sample_idx: Index of the current sample point in the field arrays.
        
    Returns:
        RGBA tuple (r, g, b, a)
    """
    m = len(field_values)
    
    # Step 5: Compute weights
    weights = []
    for i in range(m):
        min_val, max_val = field_ranges[i]
        range_val = max_val - min_val
        if range_val == 0:
            weights.append(1.0)  # Guard against division by zero [G]
        else:
            weights.append(1.0 / range_val)
            
    # Step 3 & 4: Compute weighted gradient magnitude
    # Gradient computation requires neighboring voxel access; sources do not specify the exact finite-difference stencil [G]
    grad_components = []
    for i in range(m):
        # Forward difference along the ray for gradient component
        if sample_idx + 1 < len(field_values[i]):
            grad_i = field_values[i][sample_idx + 1] - field_values[i][sample_idx]
        else:
            grad_i = 0.0
        grad_components.append(grad_i)
        
    # Apply weight matrix W (diagonal) and compute squared norm
    grad_magnitude_sq = 0.0
    for i in range(m):
        grad_magnitude_sq += (weights[i] * grad_components[i]) ** 2
    weighted_gradient_magnitude = math.sqrt(grad_magnitude_sq)
    
    # Step 6: Evaluate Transfer Function
    r, g, b, a = 0.0, 0.0, 0.0, 0.0
    for table_id, tf in enumerate(transfer_tables):
        affected = channel_links.get(table_id, [])
        # Query TF with data value or weighted gradient magnitude [S3]
        val = field_values[table_id][sample_idx]
        color_val = tf.evaluate(val)
        
        if 0 in affected: r = color_val
        if 1 in affected: g = color_val
        if 2 in affected: b = color_val
        if 3 in affected: a = color_val
        
    return (r, g, b, a)
```

**Parameters:**
*   **Number of Axes:** Up to three axes are supported directly in the transfer function domain. Additional axes are treated as separable portions [S3].
*   **Weight Constants:** $w_k = 1 / (\max_k - \min_k)$ [S3].

**Edge Cases and Pitfalls:**
*   **Channel Dominance:** Channels with very high dynamic range can dominate the derivative calculation [S3]. The weighting heuristic assumes equal influence relative to other channels and no outliers [S3].
*   **Heuristic Limitations:** The weighting heuristic may not be desirable if domain-specific knowledge suggests different relative importance for features [S3]. Domain-specific weights may be required [S3].
*   **Zero Range:** If a field has zero range (constant value), the weight calculation $1/0$ is undefined [S3]. A guard value (e.g., 1.0) should be used [G].

## Subtopics

### Inline Uncertainty Rendering via 2D Transfer Functions
A method using 2D transfer functions that map pairs of (data value, uncertainty value) to color, primarily using color to show regions with varying uncertainty rather than opacity [S5]. It generates a 2D scatter plot of mean data values versus uncertainty values and uses this plot as the basis for the transfer function, mapping different regions to different color values [S5]. Opacity can optionally be used to emphasize uncertainty (e.g., step function mapping low uncertainty to transparent and high uncertainty to opaque) [S5].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Allows classification of features that are not localized in any single variable's data space, increasing the likelihood of accurate feature identification [S3]. Handles multivariate data naturally [S3].
*   **Limitations:** Complex to specify manually; requires dual-domain interaction for effective tuning [S3]. The weighting heuristic is a simplification that may not reflect domain-specific physics [S3].
*   **When to Use:** When visualizing multivariate simulation data (e.g., atmospheric, fluid dynamics) where features depend on the relationship between multiple variables [S3].
*   **When Not to Use:** When data is strictly scalar and a 1D TF suffices, or when domain-specific knowledge contradicts the equal-influence weighting heuristic [S3].

## Background
The method originates from research on volume rendering multivariate data to visualize features like atmospheric frontal zones, where single-variable classification is insufficient [S3]. It was developed to allow users to specify fully general multi-dimensional transfer functions with up to three axes, leveraging gradient magnitude for classification [S3]. The implementation details, including `add_field_table` and `link_channels`, are documented in the context of the yt-project visualization tools [S1, unofficial][S2, S4].

## Sources
[S1] Volume rendering colormap is not directly exposed, https://github.com/yt-project/yt/issues/2804, fetched 2026-10-27 (unofficial)
[S2] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S3] Volume Rendering Multivariate Data to Visualize ..., https://publications.sci.utah.edu/publications/jmk02/jmk_vissym02.pdf, fetched 2026-10-28
[S4] https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
[S5] Volume Rendering Data with Uncertainty Information, https://doi.org/10.2312/vissym/vissym01/243-252, fetched 2026-10-26
