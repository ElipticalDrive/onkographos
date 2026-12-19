# Frequency Distribution-based Transfer Function

Also called: Frequency-based Transfer Function, GPU-based FFT Transfer Function Design, TF considering frequency distribution

## Overview
This method maps voxel values to colors and transparencies based on the frequency distribution of the scalar field to express subtle spatial differences in narrow-range data [S2, unofficial]. It enhances conventional volume visualization by utilizing GPU-based fast Fourier transformation (FFT) to support interactive frequency-based transfer function design [S1, unofficial]. Unlike standard piecewise mappings that rely on absolute intensity thresholds, this approach normalizes the mapping probabilities according to the statistical prevalence of values in the dataset, making it particularly effective for data with small spatial differences and narrow distribution ranges [S2, unofficial].

## How it works
**Inputs:** A 3D scalar volume dataset $V$ [G].
**Outputs:** A rendered image where each sample point is assigned a color $\mathbf{c}$ and opacity $\alpha$ derived from its value's frequency distribution [S2, unofficial].

**Data Structures:**
1. **Scalar Field $V$**: The input volume data [G].
2. **Frequency Histogram $H$**: A 1D array storing the count of voxels for each scalar value or binned range [G].
3. **Coloring Probability Map $P$**: A lookup table mapping scalar value ranges to rendering probabilities [S2, unofficial].

**Steps:**
1. **Frequency Counting**: Count the frequency distribution of the scalar field values in $V$ by binning scalar values and counting the number of voxels falling into each bin [S2, unofficial].
2. **Probability Calculation**: Calculate the voxel ratios and the coloring probabilities of the frequency ranges [S2, unofficial].
3. **Mapping**: Map the voxel values to colors and transparencies according to the coloring probabilities [S2, unofficial].
4. **Rendering**: Perform volume rendering using the generated transfer function, optionally leveraging GPU-based FFT for interactive design or spatial frequency analysis [S1, unofficial].

**Formulas:**
Let $N$ be the total number of voxels. Let $n_i$ be the count of voxels in frequency bin $i$ [S2, unofficial].
The voxel ratio $r_i$ for bin $i$ is:
$$ r_i = \frac{n_i}{N} $$
The coloring probability $P_i$ for bin $i$ is calculated from the voxel ratio $r_i$ [S2, unofficial].

**Parameters:**
- **Histogram Bins**: The number of bins for the frequency distribution. Not given in the sources. [G]
- **FFT Size**: The size of the FFT window if used for spatial frequency analysis. Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- **Narrow Distribution**: Narrow distribution ranges and small spatial differences of the scalar field make perspective expression of subtle differences difficult [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def frequency_based_tf(volume, num_bins):
    # Step 1: Frequency Counting
    min_val = min(v for dim in volume for row in dim for v in row)
    max_val = max(v for dim in volume for row in dim for v in row)
    bin_width = (max_val - min_val) / num_bins
    histogram = [0] * num_bins
    total_voxels = 0
    for dim in volume:
        for row in dim:
            for v in row:
                bin_idx = int((v - min_val) / bin_width)
                if bin_idx == num_bins:
                    bin_idx -= 1
                histogram[bin_idx] += 1
                total_voxels += 1

    # Step 2: Probability Calculation
    probabilities = [count / total_voxels for count in histogram]

    # Step 3: Mapping (Build TF lookup table)
    tf_table = probabilities

    return tf_table, min_val, bin_width

def render_volume(volume, tf_table, min_val, bin_width, origin, direction, max_depth, step_size):
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    t = 0.0
    while t < max_depth:
        pos = [origin[i] + direction[i] * t for i in range(3)]
        # Clamp to volume bounds [0, Dx-1], [0, Dy-1], [0, Dz-1]
        x = max(0, min(len(volume[0][0]) - 1, int(pos[0])))
        y = max(0, min(len(volume[0]) - 1, int(pos[1])))
        z = max(0, min(len(volume) - 1, int(pos[2])))
        val = volume[z][y][x]
        bin_idx = int((val - min_val) / bin_width)
        if bin_idx == num_bins:
            bin_idx -= 1
        if 0 <= bin_idx < len(tf_table):
            prob = tf_table[bin_idx]
            c_sample = [prob, prob, prob]
            a_sample = prob * 0.5
            alpha_new = alpha + (1.0 - alpha) * a_sample
            color = [color[i] + (1.0 - alpha) * a_sample * c_sample[i] for i in range(3)]
            alpha = alpha_new
        t += step_size
    return color, alpha
```

## Subtopics

### [Multi-dimensional Transfer Function](1217-multi-dimensional-transfer-function.md)
Multi-dimensional Transfer Functions (MTF) map voxel data to color and opacity using more than one scalar attribute, typically density and gradient magnitude, to resolve ambiguities inherent in 1D transfer functions where distinct materials may share identical scalar values[G]. Unlike standard piecewise mappings, MTFs utilize 2D histograms to visualize the joint frequency distribution of feature pairs, allowing users to identify homogeneous materials as spots and boundaries as arcs, and to control not only color and opacity but also illustrative effects like sketching and illumination [G]. Choose MTF when scalar values alone cannot distinguish materials, and frequency-based TF when narrow-range scalar distributions require statistical normalization for visibility.

## Operating characteristics
- **Time Complexity**: The method involves histogramming the volume, which is $O(N)$ where $N$ is the number of voxels [G]. If GPU-based FFT is used for spatial frequency analysis, the complexity is $O(N \log N)$ [G].
- **Memory Complexity**: Requires storage for the histogram and the transfer function lookup table [G]. The histogram size depends on the number of bins, which is typically much smaller than $N$ [G].
- **Strengths**: Effective for expressing subtle spatial differences in narrow-range data [S2, unofficial]. Interactive design support via GPU-based FFT [S1, unofficial].
- **Limitations**: The effectiveness is highly dependent on the quality of the frequency distribution analysis [G].
- **When to Use**: When visualizing data with narrow distribution ranges and small spatial differences, such as lake water quality models [S2, unofficial].
- **When Not to Use**: When the scalar field has a wide, uniform distribution where frequency-based weighting does not provide meaningful differentiation [G].

## Background
The method was proposed to address the difficulty of expressing subtle differences in volume rendering for data with narrow distribution ranges and small spatial differences, such as lake water quality models [S2, unofficial]. It builds on the concept of using frequency distributions to guide transfer function design [G]. Vucini et al. [94] utilized GPU-based fast Fourier transformation to support interactive frequency-based transfer function design, enhancing conventional volume visualization [S1, unofficial]. The specific application to lake water quality was demonstrated by Wangjun He et al. in 2021 [S2, unofficial].

## Sources
[S1] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S2] Holographic display method for volume data by volume rendering, https://www.researchgate.net/publication/330223296_Holographic_display_method_for_volume_data_by_volume_rendering, fetched 2026-10-27 (unofficial)
