# Parallel Coordinates based Transfer Function Design

Also called: PCbTF (Parallel Coordinates based Transfer Function), PCbTF Design, Parallel Coordinates based Transfer Function (PCbTF)

## Overview
Parallel Coordinates based Transfer Function Design (PCbTF) is a method for designing multi-dimensional transfer functions (TFs) by visualizing high-dimensional parameter spaces and spatial voxel positions as polylines in a parallel coordinates (PC) plot [S1, S2]. It solves the complexity of nD TF design by allowing users to identify and remove correlated parameters via polyline patterns and to define TF primitives (lines, planes, filters) directly in the PC space [S1, S2]. Unlike methods that operate solely in parameter space, PCbTF integrates spatial information as explicit parameters and uses dimension reduction techniques (LLE) or manual pattern analysis to manage high-dimensional complexity [S2].

## How it works

### Inputs and Outputs
**Inputs:**
*   A volumetric dataset (e.g., CT or MRI) [S1, S2].
*   A set of $n$ high-dimensional parameters extracted for each voxel, typically 16 statistical attributes: angular second moment, contrast, correlation, variance, inverse difference moment, individual entropy, sum average, sum variance, sum entropy, skewness, kurtosis, correlation information measurements, intensity, gradient, and second order derivative [S1, S2].
*   Spatial coordinates (voxel position) may be included as parameters [S1, S2].

**Outputs:**
*   A multi-dimensional transfer function mapping nD voxel parameters to color and opacity [S1, S2].
*   A 3D classification texture stored in the frame buffer [S1].
*   A 3D RGB texture storing the user-picked colors and opacities [S1].

### Data Structures
*   **Voxel Parameters:** For each voxel $v$, a vector $P_v = [p_1, p_2, ..., p_n]$ containing the extracted attributes [S1, S2].
*   **Parallel Coordinates Plot:** A visualization where each axis represents one parameter $p_i$, and polylines connect the values of each voxel across these axes to represent the nD parameter space [S1, S2].
*   **2D Joint Histogram:** Used for energy calculation during sorting, defined by bins $N = N_1 \times N_2$ for adjacent coordinates [S2].
*   **TF Primitives:** Defined as geometric shapes in the PC space: 2D lines defined by slope $b$ and rate $a$ ($y=ax+b$) [S2]. 2D rectangles and polygons defined by control points [S2]. 3D planes defined by intersection points of vertical dashed lines [S2]. 1D Gaussian/Laplacian curves drawn in neighboring coordinates to adjust opacity smoothly [S1, S2].

### Numbered Steps

1.  **Parameter Extraction:** Calculate the high-dimensional parameters for each voxel in the input dataset [S1, S2].
2.  **Background Removal:** Remove background voxels (e.g., air in CT/MRI) using a region growing method with selected seeds to decrease computational time and clutter [S1, S2].
3.  **Noise Removal:** Identify and erase outlier polylines to remove randomly distributed noise [S1, S2].
4.  **Parameter Sorting (Simulated Annealing):** Sort the parameters in the Parallel Coordinates to minimize internal energy (clutter), optimizing the order to reveal correlations between neighboring coordinates [S1, S2]. The internal energy $f(h)$ between neighboring coordinates is calculated as:
    $$f(h)=\frac{1}{\sum_{i=1}^{N}(p_i - \frac{1}{N})^2}$$
    where $N = N_1 \times N_2$ is the pre-defined bin number of adjacent coordinates, $p_i$ is the 2D joint histogram distribution probability, and $p_i = \frac{l_i}{\sum_{i=1}^{N} l_i}$, with $l_i$ being the total polyline number in the $i$-th bin [S2]. The goal is to maximize polyline aggregation in single bins, minimizing $f(h)$ [S2].
5.  **Parameter Selection/Dimension Reduction:** Manual path identifies correlated patterns (inverse linear, direct linear, elliptical, hyperbolic, quadratic, parabola) in the sorted PC and removes correlated parameters [S1, S2]. Automatic path projects all attribute parameters to 2D space using Local Linear Embedding (LLE) for dimension reduction [S1, S2].
6.  **TF Design:** Interactive path designs primitives (lines, planes, polygons, Gaussian/Laplacian filters) directly on the PC coordinates [S1, S2]. Automatic path assigns colors and opacities to classes calculated by a k-means algorithm in the 2D reduced space [S1, S2]. Constraints extend 2D/3D patterns to nD by setting relationships between neighboring coordinates: $x_2 = f_1(x_1)$, $x_3 = f_2(x_2)$, ..., $x_n = f_{n-1}(x_{n-1})$, where functions are pre-defined by the user, so adjusting $x_1$ automatically controls the selection of other parameters [S1, S2].
7.  **Rendering Update:** Recompute and redraw the classification texture on the GPU whenever the TF changes [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def pc_btf_pipeline(volumetric_data, T0, Tmin, Td, N1, N2, k):
    # Step 1: Extract parameters
    voxel_params = extract_statistical_attributes(volumetric_data)

    # Step 2: Remove background
    voxel_params = remove_background_region_growing(voxel_params, seeds)

    # Step 3: Remove noise
    voxel_params = remove_outlier_polylines(voxel_params)

    # Step 4: Sort parameters using Simulated Annealing
    sorted_param_indices = simulated_annealing_sort(voxel_params, T0, Tmin, Td, N1, N2)

    # Step 5: Dimension Reduction / Selection
    reduced_params, lle_mapping = apply_dimension_reduction(voxel_params, method='LLE')

    # Step 6: Design TF
    if method == 'LLE':
        classes = k_means(reduced_params, k=k)
        tf_colors = assign_colors(classes)
        tf_opacities = assign_opacities(classes)
    else:
        tf_primitives = user_draw_primitives(sorted_param_indices)
        tf_colors, tf_opacities = map_primitives_to_values(tf_primitives, voxel_params)

    # Step 7: Update GPU textures
    classification_texture = compute_classification_texture(voxel_params, tf_colors, tf_opacities)
    return classification_texture

def extract_statistical_attributes(data):
    # Extract 16 statistical attributes + spatial coords for each voxel [S1, S2]
    return [[attr for attr in compute_attributes(v)] for v in data]

def remove_background_region_growing(params, seeds):
    # Region growing from user-selected seeds to remove air voxels [S1, S2]
    # Implementation uses standard region growing algorithm [G]
    return [p for i, p in enumerate(params) if is_in_region(i, seeds)]

def remove_outlier_polylines(params):
    # Erase outlier polylines to remove randomly distributed noise [S1, S2]
    # Implementation uses statistical outlier detection [G]
    return [p for p in params if not is_outlier(p)]

def simulated_annealing_sort(params, T0, Tmin, Td, N1, N2):
    current_order = list(range(len(params)))
    best_order = current_order[:]
    T = T0
    while T > Tmin:
        k, m = random.sample(range(len(current_order)), 2)
        new_order = current_order[:]
        new_order[k], new_order[m] = new_order[m], new_order[k]
        energy_current = calculate_internal_energy(current_order, params, N1, N2)
        energy_new = calculate_internal_energy(new_order, params, N1, N2)
        df = energy_new - energy_current
        if df < 0:
            current_order = new_order
            best_order = new_order
        elif math.exp(-df / T) > random.random():
            current_order = new_order
        T = T - Td
    return best_order

def calculate_internal_energy(param_order, params, N1, N2):
    total_energy = 0.0
    for i in range(len(param_order) - 1):
        axis1 = param_order[i]
        axis2 = param_order[i+1]
        histogram = compute_2d_joint_histogram(params, axis1, axis2, N1, N2)
        N = N1 * N2
        total_polylines = sum(histogram)
        sum_sq_diff = 0.0
        for count in histogram:
            p_i = count / total_polylines
            sum_sq_diff += (p_i - 1.0 / N) ** 2
        if sum_sq_diff == 0:
            return 0.0
        total_energy += 1.0 / sum_sq_diff
    return total_energy

def compute_2d_joint_histogram(params, axis1, axis2, N1, N2):
    histogram = [0] * (N1 * N2)
    for p in params:
        bin_x = int((p[axis1] - min(p[axis1])) / (max(p[axis1]) - min(p[axis1])) * N1)
        bin_y = int((p[axis2] - min(p[axis2])) / (max(p[axis2]) - min(p[axis2])) * N2)
        histogram[bin_x * N2 + bin_y] += 1
    return histogram

def apply_dimension_reduction(params, method):
    # Project parameters to 2D space using Local Linear Embedding (LLE) [S1, S2]
    if method == 'LLE':
        return reduce_lle(params, n_components=2), None
    return params, None

def k_means(data, k):
    # Assign colors and opacities to classes calculated by k-means [S1, S2]
    return assign_clusters(data, k)

def assign_colors(classes):
    return [color_map[c] for c in classes]

def assign_opacities(classes):
    return [opacity_map[c] for c in classes]

def user_draw_primitives(order):
    # User draws lines, planes, or Gaussian curves in PC space [S1, S2]
    return []

def map_primitives_to_values(primitives, params):
    # Map primitives to color and opacity values [S1, S2]
    return [], []

def compute_classification_texture(params, colors, opacities):
    # Recompute and redraw classification texture on GPU [S1]
    return [color for color in colors]
```

### Parameters
*   **Initial Temperature ($T_0$):** Not given in the sources.
*   **Minimum Temperature ($T_{min}$):** Not given in the sources.
*   **Cooling Rate ($T_d$):** Not given in the sources.
*   **Bin Numbers ($N_1, N_2$):** Pre-defined bin numbers for adjacent coordinates in the joint histogram [S2].
*   **K-means Clusters ($k$):** Number of classes for automatic TF assignment [S1, S2].

### Edge Cases and Pitfalls
*   **Background Noise:** Background voxels (e.g., air) significantly affect visualization and computational speed. Region growing must be seeded correctly to avoid removing relevant data [S1, S2].
*   **Local Optimization:** Random swapping in Simulated Annealing can suffer from repetition; nearest neighbor and greedy algorithms may get stuck in local optima. Simulated Annealing is used to mitigate this [S2].
*   **High Dimensionality:** Without sorting or dimension reduction, the PC plot becomes cluttered, making pattern identification difficult [S1, S2].
*   **Constraint Definition:** The functions $f_i$ in the nD constraints $x_{i+1} = f_i(x_i)$ must be pre-defined by the user. Incorrect constraints lead to invalid TF mappings [S1, S2].

## Operating characteristics

### Time and Memory Complexity
*   **Sorting Complexity:** The complexity of the Simulated Annealing sorting is $O(n \cdot p \cdot 2^n)$, where $n$ is related to the number of parameters and $p$ is a factor in the energy calculation [S2].
*   **Memory:** Requires storing 3D textures for classification and color/opacity in the frame buffer [S1].

### Measured Performance
*   **Hardware:** Tested on Intel Xeon CPU 3.60GHz, 3GB memory, Nvidia GeForce GTX 285 graphic card [S1].
*   **Speed:** The approach is fast enough for real-time interaction to modify the TF design and update volume rendering results [S1].

### Strengths and Limitations
*   **Strengths:** Combines spatial and parameter space information [S1, S2]. Allows sophisticated data classification by selecting high-dimensional parameters [S1]. Preserves hypersurface properties via polyline patterns, making nD TF design intuitive [S1, S2]. Supports both interactive (widgets) and automatic (LLE + k-means) design [S1, S2].
*   **Limitations:** Requires extra work such as sorting coordinates [S1]. High-dimensional TF design is still complex without dimension reduction [S1]. Dependent on the quality of parameter extraction and background removal [S1, S2].

### When to Use
*   Use when designing multi-dimensional transfer functions for volumetric data (e.g., medical imaging like CT/MRI) where spatial context and multiple statistical attributes are important [S1, S2].
*   Use when users need to visually identify and remove correlated parameters [S2].

## Background

### Origin
The method was proposed by X. Zhao and A. Kaufman in 2010 [S1, S2]. The paper "Multi-dimensional Reduction and Transfer Function Design using Parallel Coordinates" was published in the Proceedings of the Eurographics Symposium on Visualization (VG10) [S1].

### History and Development
The method builds on the use of parallel coordinates for multivariate data analysis [S1]. It extends previous TF design methods by adding spatial information as new parameters and analyzing polyline structural patterns for dimension reduction [S2]. It utilizes Local Linear Embedding (LLE) for automatic dimension reduction and Simulated Annealing for coordinate sorting [S1, S2].

### Usage
The method has been applied to bladder cancer detection (highlighting high intensity/gradient areas) and MRI prostate zone detection (enhancing opacity/color in specific intensity/gradient regions) [S2].

## Sources

[S1] Multi-dimensional Reduction and Transfer Function Design using Parallel Coordinates, https://doi.org/10.2312/vg/vg10/069-076, fetched 2026-10-26
[S2] Multi-dimensional Reduction and Transfer Function Design using Parallel ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC4536824/, fetched 2026-10-27
