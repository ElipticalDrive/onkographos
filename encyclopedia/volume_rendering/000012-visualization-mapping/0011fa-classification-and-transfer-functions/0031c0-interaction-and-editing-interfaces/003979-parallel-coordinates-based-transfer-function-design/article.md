# Parallel Coordinates based Transfer Function Design

Also called: PCbTF Design, Parallel Coordinates based Transfer Function (PCbTF)

## Overview
Parallel Coordinates based Transfer Function Design (PCbTF) is a method for multi-dimensional transfer function (TF) design that visualizes high-dimensional parameter spaces and spatial data using parallel coordinates (PC) [S1, S2]. It solves the complexity of designing nD transfer functions by combining spatial information (voxel position) with parameter space, allowing users to select high-dimensional parameters via polyline patterns or automatic dimension reduction [S1, S2]. Unlike methods that only specify classification in parameter space, PCbTF adds spatial information as new parameters and allows analysis of polyline structural patterns for dimension reduction [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset (e.g., CT or MRI) [S1, S2].
*   **Output:** A 3D texture storing the classification of each voxel, and a 3D RGB texture storing colors and opacities [S1].

**Data Structures:**
*   **Voxel Parameters:** For each voxel, a vector of 16 statistical attributes is calculated [S1, S2].
*   **Parallel Coordinates Plot:** Coordinates represent the 16 attributes [S1, S2]. Each polyline represents the nD parameter vector of a single voxel plotted across the parallel axes [S1, S2].
*   **3D Classification Texture:** Stored in the frame buffer, mapping each voxel to a class [S1].
*   **3D RGB Texture:** Stores the user-picked colors and opacities [S1].

**Parameters:**
*   **Simulated Annealing (SA):** Initial temperature $T_0$, minimum temperature $T_{min}$, temperature decrement $T_d$ [S1, S2].
*   **Binning:** $N_1, N_2$ are pre-defined bin numbers for adjacent coordinates; total bins $N = N_1 \times N_2$ [S2].
*   **LLE (Local Linear Embedding):** Used for automatic dimension reduction to 2D [S1, S2].
*   **K-means:** Used to assign colors/opacities to classes in the reduced 2D space [S1, S2].

**Steps:**

1.  **Calculate High-Dimensional Parameters:**
    For each voxel in the input dataset, calculate 16 statistical attributes [S1, S2]. The statistical attributes are: angular second moment, contrast, correlation, variance, inverse difference moment, individual entropy, sum average, sum variance, sum entropy, skewness, kurtosis, correlation information measurements, intensity, gradient, and second order derivative [S1, S2]. Spatial information is combined with the parameter space to embed prior knowledge [S2].

2.  **Remove Background Voxels:**
    Use a region growing method with selected seeds to eliminate air voxels (e.g., in CT/MRI datasets) [S2]. This decreases computational time and operation complexity [S1, S2].

3.  **Remove Noise:**
    Apply the concept of an outlier to remove randomly distributed noise by erasing outlier polylines from the PC plot [S1, S2].

4.  **Sort Parameters using Simulated Annealing:**
    Sort the parameters (coordinates) in the Parallel Coordinates plot to minimize internal energy (clutter) [S1, S2].
    
    **Energy Function:**
    The internal energy $f(h)$ between neighboring coordinates is defined as [S2]:
    $$ f(h) = \frac{1}{\sum_{i=1}^{N} (p_i - \frac{1}{N})^2} $$
    Where:
    *   $N = N_1 \times N_2$ is the pre-defined bin number of adjacent coordinates [S2].
    *   $p_i$ is the 2D joint histogram distribution probability [S2].
    *   $p_i = \frac{l_i}{\sum_{j=1}^{N} l_j}$, where $l_i$ is the total polyline number in the $i$-th bin [S2].
    
    **Simulated Annealing Algorithm:**
    ```python
    import random
    import math

    def compute_joint_histogram_counts(attr1_vals, attr2_vals, N1, N2):
        # Returns a flat list of N1*N2 bin counts
        counts = [0] * (N1 * N2)
        for v1, v2 in zip(attr1_vals, attr2_vals):
            # Assume values are normalized to [0, 1) for binning
            b1 = int(v1 * N1) % N1
            b2 = int(v2 * N2) % N2
            counts[b1 * N2 + b2] += 1
        return counts

    def calculate_energy_for_pair(attr1_vals, attr2_vals, N1, N2):
        N = N1 * N2
        counts = compute_joint_histogram_counts(attr1_vals, attr2_vals, N1, N2)
        total_polylines = sum(counts)
        if total_polylines == 0:
            return float('inf')
        # p_i = l_i / total_polylines
        sum_sq_diff = 0.0
        for l_i in counts:
            p_i = l_i / total_polylines
            sum_sq_diff += (p_i - 1.0 / N) ** 2
        if sum_sq_diff == 0:
            return float('inf')
        return 1.0 / sum_sq_diff

    def total_energy(sequence, voxel_data, N1, N2):
        # sequence is a list of attribute indices
        energy = 0.0
        for i in range(len(sequence) - 1):
            idx1 = sequence[i]
            idx2 = sequence[i+1]
            attr1_vals = [voxel[idx1] for voxel in voxel_data]
            attr2_vals = [voxel[idx2] for voxel in voxel_data]
            energy += calculate_energy_for_pair(attr1_vals, attr2_vals, N1, N2)
        return energy

    def simulated_annealing_sorting(voxel_data, attribute_indices, T0, Tmin, Td, N1, N2):
        current_sequence = list(attribute_indices)
        best_sequence = list(attribute_indices)
        current_energy = total_energy(current_sequence, voxel_data, N1, N2)
        best_energy = current_energy
        T = T0

        while T > Tmin:
            k = random.randint(0, len(current_sequence) - 1)
            m = random.randint(0, len(current_sequence) - 1)
            if k == m:
                T -= Td
                continue
            if k > m:
                k, m = m, k

            neighbor_sequence = current_sequence[:]
            neighbor_sequence[k], neighbor_sequence[m] = neighbor_sequence[m], neighbor_sequence[k]

            neighbor_energy = total_energy(neighbor_sequence, voxel_data, N1, N2)
            df = neighbor_energy - current_energy

            if df < 0:
                current_sequence = neighbor_sequence
                current_energy = neighbor_energy
                best_sequence = neighbor_sequence
                best_energy = neighbor_energy
            elif df > 0:
                if math.exp(-df / T) > random.random():
                    current_sequence = neighbor_sequence
                    current_energy = neighbor_energy

            T -= Td

        return best_sequence
    ```
    The complexity of SA sorting is $O(n \cdot p \cdot 2^n)$, where $n$ is related to the number of parameters and $p$ is a factor in the energy calculation [S2].

5.  **Select Important Parameters (Manual Path):**
    Identify and remove correlated patterns (e.g., parallel lines, inverse linear, direct linear, elliptical, hyperbolic, quadratic, or parabola correlations) in the sorted PC [S2]. These patterns are identified according to precise definitions by Inselberg [S1, S2]. This can be done manually or via dimension reduction [S1, S2].

6.  **Design Transfer Function Primitives (Manual Path):**
    Design TFs in PC space using widgets [S1, S2]. Primitives include:
    *   **2D Lines:** Defined by slope $a$ and intercept $b$ ($y = ax + b$) [S2].
    *   **2D Rectangles/Polygons:** Defined by control points [S2].
    *   **3D Planes:** Defined by vertical dashed lines/intersection points [S2].
    *   **1D Gaussian/Laplacian Curves:** Drawn in neighboring coordinates to adjust opacity smoothly [S1, S2].
    
    **nD Constraints:**
    Extend 2D/3D patterns to nD by setting constraints between neighboring coordinates:
    $$ x_2 = f_1(x_1), \quad x_3 = f_2(x_2), \quad \dots, \quad x_n = f_{n-1}(x_{n-1}) $$
    Where functions $f_i$ are pre-defined by the user [S1, S2]. Adjusting $x_1$ automatically controls the selection of other parameters [S1, S2].

7.  **Dimension Reduction (Automatic Path):**
    Project all attribute parameters to 2D space using Local Linear Embedding (LLE) [S1, S2].

8.  **Assign Colors and Opacities (Automatic Path):**
    Assign colors and opacities to classes calculated by a k-means algorithm in the 2D reduced space [S1, S2].

9.  **Render:**
    The classification of each voxel forms a 3D texture stored in the frame buffer [S1]. A new 3D RGB texture stores colors and opacities picked by the user [S1]. New textures are recomputed and redrawn on the screen by the GPU whenever the TF changes [S1].

**Edge Cases and Pitfalls:**
*   **Background Noise:** Background voxels (e.g., air in CT/MRI) significantly affect visualization and computational speed [S1, S2]. Region growing is required to remove them [S1, S2].
*   **Random Noise:** Randomly distributed noise appears as outlier polylines and must be erased [S1, S2].
*   **Local Optimization:** Random swapping in SA can suffer from repetition; nearest neighbor and greedy algorithms can get stuck in local optimization [S2]. SA is modified to find a fast global optimal solution [S2].
*   **High Dimensionality:** Designing nD TFs is complicated [S1, S2]. PCbTF reduces this burden by using PC visualization and LLE for dimension reduction [S1].

## Operating characteristics
*   **Time Complexity:** The Simulated Annealing sorting has a complexity of $O(n \cdot p \cdot 2^n)$, where $n$ is related to the number of parameters and $p$ is a factor in the energy calculation [S2].
*   **Memory:** Requires storing 16 statistical attributes per voxel, plus 3D classification and RGB textures [S1].
*   **Performance:** Tested on an Intel Xeon CPU 3.60GHz, 3GB memory, and Nvidia GeForce GTX 285 graphic card [S1]. The approach is fast enough for real-time interaction to modify the design of TF and update volume rendering results [S1].
*   **Strengths:** Combines spatial and parameter space; allows sophisticated data classification; preserves hypersurface properties via polyline patterns; easy identification and modification of parameter correlations; supports both manual and automatic design [S1, S2].
*   **Limitations:** Requires calculation of 16 statistical attributes; sorting coordinates is inevitable; high-dimensional parameter space can be burdensome without dimension reduction [S1].
*   **When to Use:** When designing multi-dimensional transfer functions for volumetric data, especially when spatial information is relevant (e.g., medical imaging like CT/MRI) [S1, S2].

## Background
*   **Origin:** Proposed by X. Zhao and A. Kaufman in 2010 [S1, S2].
*   **Paper:** "Multi-dimensional Reduction and Transfer Function Design using Parallel Coordinates" [S1, S2].
*   **History:** The method builds on the use of parallel coordinates for visualizing multivariate data [S1]. It addresses the complexity of multi-dimensional transfer function design by introducing spatial parameters and polyline pattern analysis [S2].
*   **Usage:** Used for bladder cancer detection (highlighting high intensity/gradient areas) and MRI prostate zone detection (enhancing opacity/color in specific intensity/gradient regions) [S2].
*   **Libraries:** Implemented using OpenGL and FLTK for the interface, and Cg for rendering [S1].

## Sources
[S1] Multi-dimensional Reduction and Transfer Function Design using Parallel Coordinates, https://doi.org/10.2312/vg/vg10/069-076, fetched 2026-10-26
[S2] Multi-dimensional Reduction and Transfer Function Design using Parallel ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC4536824/, fetched 2026-10-27
