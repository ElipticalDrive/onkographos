# Histogram Spectra for LOD Selection

Also called: Histogram Spectra Computation, Histogram Spectra Predicted Error

## Overview
Histogram Spectra for LOD Selection (HSPE) is a method for selecting the optimal Level of Detail (LOD) for multivariate, time-varying volume data by estimating sampling error using precomputed statistical metadata, thereby avoiding direct access to the volume data during selection [S1]. Unlike direct error estimation methods that require reading the entire volume dataset to compute metrics like RMS error, HSPE uses compact histogram spectra to predict error, enabling interactive LOD selection under a size constraint [S1]. It sets itself apart by posing the LOD selection problem as an integer programming problem solved via a greedy heuristic based on error density, allowing for user-defined "intervals of interest" to prioritize specific data ranges [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   A multiresolution bricked volume dataset, where each subvolume (brick) exists at $M$ levels of detail with distinct sampling frequencies [S1].
*   Precomputed histogram spectra for each subvolume [S1].
*   A maximum working set size constraint $S_{max}$ (in bytes) [S1].
*   User-defined weighting function $w(x)$, typically defining intervals of interest [S1].

**Outputs:**
*   An LOD assignment vector $B$, where $B_i$ is the selected LOD index for subvolume $i$ [S1].

### Data Structures
**Histogram Spectrum Storage:**
*   Stored as a uniformly sampled 2D array of floats for each subvolume [S1].
*   **Columns:** Represent value intervals (bins). The number of columns determines the resolution of the histogram and the narrowest interval of interest [S1].
*   **Rows:** Represent sampling frequencies. There are $M$ rows for $M$ LODs, but if the highest sampling frequency matches the ground truth frequency, that row is zero and need not be stored [S1].
*   **Size:** In the source implementation, 128 bins and 7 frequencies were used per subvolume [S1].

### Formulas
The core metric is the **histogram spectrum**, defined as the absolute difference between the Probability Density Functions (PDFs) of a subvolume sampled at a high frequency $b$ (reference) and a lower frequency $a$ [S1]:

$$ h(x, a) = | f_b(x) - f_a(x) | $$

where $x$ is the value parameter, and $a, b$ are sampling frequencies [S1].

The **weighted histogram spectrum** incorporates user-defined importance weights $w(x)$:

$$ h_w(x, a) = w(x)h(x, a) $$

The **predicted error** $E(a)$ for a subvolume at sampling frequency $a$ is the integral of the weighted histogram spectrum:

$$ E(a) = \int_{-\infty}^{\infty} h_w(x, a) \, dx $$

In discrete implementation, this is the sum of the weighted histogram bins [S1].

The **heuristic value** (error density) $A_{i,j}$ for assigning LOD $j$ to subvolume $i$ is defined as:

$$ A_{i,j} = \frac{E(a_j)}{S_{i,j}} $$

where $a_j$ is the sampling frequency of LOD $j$, and $S_{i,j}$ is the size in bytes of LOD $j$ for subvolume $i$ [S1].

### Parameters
*   **$S_{max}$:** Maximum working set size constraint [S1].
*   **Intervals of Interest:** Defined by $w(x)$. Typically, $w(x) = 1$ if $x \in Y$ (interval) and $0$ otherwise [S1].
*   **Histogram Resolution:** Number of columns in the spectrum array. Must be chosen to reflect the minimum width of intervals of interest [S1].

### Pseudocode
The algorithm consists of precomputation (offline) and interactive selection (online).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_histogram_spectrum(subvolume_data, frequencies):
    """
    Precomputation step.
    Computes the histogram spectrum for a single subvolume.
    frequencies: list of sampling frequencies [a_1, a_2, ..., a_M]
    Returns: 2D array spectrum[M][bins]
    """
    # Determine ground truth frequency (highest resolution)
    b = max(frequencies)
    
    # Compute PDF for ground truth
    pdf_b = compute_pdf(subvolume_data, b)
    
    spectrum = empty_array(shape=(len(frequencies), num_bins))
    
    for idx, a in enumerate(frequencies):
        # Compute PDF for current frequency a
        pdf_a = compute_pdf(subvolume_data, a)
        
        # Calculate absolute difference |f_b(x) - f_a(x)|
        # Note: If a == b, the difference is 0
        diff = abs(pdf_b - pdf_a)
        
        # Store in spectrum
        spectrum[idx] = diff
        
    return spectrum

def select_lod(spectra, subvolume_sizes, s_max, w_func, num_subvols, num_lods):
    """
    Interactive LOD selection using greedy algorithm.
    spectra: list of 2D arrays, one per subvolume
    subvolume_sizes: 2D array [subvol_idx][lod_idx] -> size in bytes
    s_max: maximum working set size
    w_func: weighting function w(x)
    """
    
    # Step 1: Estimate result error for every LOD for every subvolume
    # Complexity: O(N)
    errors = empty_array(shape=(num_subvols, num_lods))
    for i in range(num_subvols):
        spec = spectra[i]
        for j in range(num_lods):
            # Weighted histogram spectrum
            weighted_spec = spec[j] * w_func
            # Predicted error is sum of weighted bins
            errors[i][j] = sum(weighted_spec)
            
    # Step 2: Compute error density and sort
    # Complexity: O(N log N)
    # Heuristic A_i,j = E(a_j) / S_i,j
    entries = []
    for i in range(num_subvols):
        for j in range(num_lods):
            if subvolume_sizes[i][j] > 0:
                heuristic = errors[i][j] / subvolume_sizes[i][j]
                entries.append({
                    'heuristic': heuristic,
                    'lod': j,
                    'subvol': i
                })
    
    # Sort in ascending order of heuristic value
    entries.sort(key=lambda x: x['heuristic'])
    
    # Step 3: Assign LODs using greedy approach
    # Complexity: O(N)
    B = [1] * num_subvols  # Initialize with LOD 1 (lowest detail)
    S_total = sum(subvolume_sizes[i][1] for i in range(num_subvols))
    
    for entry in entries:
        if S_total > s_max:
            break
            
        i = entry['subvol']
        j = entry['lod']
        
        # If current LOD is better (higher index) than assigned LOD
        if B[i] < j:
            # Remove old LOD size
            S_total -= subvolume_sizes[i][B[i]]
            # Assign new LOD
            B[i] = j
            # Add new LOD size
            S_total += subvolume_sizes[i][j]
            
    return B
```

### Edge Cases and Pitfalls
*   **Undersampling:** Constructing the cut from the lowest level of detail (bottom-up) may miss features at higher levels of detail if the lowest level is sufficiently undersampled [S1].
*   **Zero Rows:** If the highest sampling frequency of an LOD matches the ground truth frequency, its histogram spectrum row is zero and does not need to be stored [S1].
*   **Prediction Accuracy:** The linear relationship between histogram spectrum predicted error and RMS error holds for sampling frequencies $a > 0.1b$. Below this threshold, the prediction may be inaccurate [S1].
*   **Performance Bottleneck:** The computation of histogram spectra is likely read-bound rather than compute-bound [S1].

## Operating characteristics
*   **Time Complexity:** The total complexity of the greedy LOD selection is dominated by sorting, $O(N \log N)$, where $N$ is the number of potential LOD assignments (subvolumes $\times$ LODs) [S1]. Error estimation is $O(N)$, and assignment is $O(N)$ [S1].
*   **Memory Complexity:** The histogram spectra are compact metadata. For the Climate dataset (117 GiB volume), spectra were 67 MiB (0.056% of volume size). For the Combustion dataset (69 GiB volume), spectra were 60 MiB (0.085% of volume size) [S1].
*   **Measured Performance:** On a Linux PC with an Intel Core 2 6600 CPU, HSPE LOD selection took 0.1s for the Climate dataset and 0.2s for the Combustion dataset, compared to 1782.0s and 3900.3s respectively for direct RMSE estimation [S1].
*   **Strengths:** Enables interactive LOD selection for large, out-of-core volumes by avoiding full data reads; embarrassingly parallel precomputation; supports multivariate data and intervals of interest [S1].
*   **Limitations:** Requires precomputation pass (either in-situ or separate); accuracy degrades for very low sampling frequencies ($a \le 0.1b$); linear relationship assumption may not hold for all data types [S1].
*   **When to use:** When interactive LOD selection is required for large multivariate time-varying volumes and the working set size is constrained [S1].
*   **When not to use:** When the lowest LOD is too coarse to represent features, or when the data does not exhibit a linear relationship between histogram spectrum error and RMS error [S1].

## Background
*   **Origin:** Introduced by [S1] in "Histogram spectra for multivariate time-varying volume LOD selection" [S1].
*   **History:** The method addresses challenges in interactive visualization of large, out-of-core volumes by decoupling error estimation from data access [S1]. It contrasts with error-constrained approaches by being size-constrained, maximizing quality under a working set size limit [S1].
*   **Usage:** Applied to Climate QVAPOR and Combustion MIXFRAC datasets [S1]. Can be computed in-situ during data generation or as a separate precomputation pass [S1].

## Sources
[S1] Histogram spectra for multivariate time-varying volume LOD selection, https://zenodo.org/records/1275223, fetched 2026-10-26
