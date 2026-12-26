# Histogram Spectra for LOD Selection

Also called: HSPE, Histogram Spectra Computation, Histogram Spectra Predicted Error

## Overview
Histogram Spectra for LOD Selection (HSPE) is a method for selecting the optimal Level of Detail (LOD) for multivariate, time-varying volume data by estimating sampling error using precomputed statistical metadata, thereby avoiding direct access to the volume data during selection [S1]. Unlike direct error estimation methods that require reading the entire volume dataset to compute metrics like RMS error, HSPE uses compact histogram spectra to predict error, enabling interactive LOD selection under a size constraint [S1]. It formulates the selection problem as an integer programming problem and solves it using a greedy algorithm that ranks potential LOD assignments by error density, incorporating user-defined intervals of interest to maximize quality within specific data ranges [S1].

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

The RMS error of a subvolume is proportional to $E(a)$ [S1]. A linear relationship between histogram spectrum predicted error and RMS error holds for sampling frequencies $a > 0.1b$ [S1].

The **heuristic value** (error density) $A_{i,j}$ for assigning LOD $j$ to subvolume $i$ is defined as:

$$ A_{i,j} = \frac{E(a_j)}{S_{i,j}} $$

where $a_j$ denotes the sampling frequency of LOD $j$, and $S_{i,j}$ denotes the size in bytes loaded for LOD $j$ [S1].

### Parameters
*   **$S_{max}$:** Maximum working set size constraint [S1].
*   **Intervals of Interest:** Defined by $w(x)$. Typically, $w(x) = 1$ if $x \in Y$ (interval) and $0$ otherwise [S1].
*   **Histogram Resolution:** Number of columns in the spectrum array. Must be chosen to reflect the minimum width of intervals of interest [S1].

### Pseudocode
The algorithm consists of precomputation (offline) and interactive selection (online) [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_histogram_spectrum(subvolume_data, frequencies, num_bins):
    """Precomputation step. Computes the histogram spectrum for a single subvolume [S1]."""
    b = max(frequencies)
    pdf_b = _compute_pdf(subvolume_data, b, num_bins)
    spectrum = [[0.0] * num_bins for _ in range(len(frequencies))]
    for idx, a in enumerate(frequencies):
        pdf_a = _compute_pdf(subvolume_data, a, num_bins)
        for k in range(num_bins):
            spectrum[idx][k] = abs(pdf_b[k] - pdf_a[k])
    return spectrum

def _compute_pdf(data, frequency, num_bins):
    """Downsample data at the given frequency, compute histogram, and normalize to a PDF [G]."""
    stride = max(1, int(1.0 / frequency)) if frequency < 1.0 else 1
    sampled = data[::stride]
    min_val, max_val = min(sampled), max(sampled)
    range_val = max_val - min_val
    if range_val == 0:
        return [1.0 / num_bins] * num_bins
    hist = [0.0] * num_bins
    for val in sampled:
        bin_idx = int((val - min_val) / range_val * num_bins)
        if 0 <= bin_idx < num_bins:
            hist[bin_idx] += 1.0
    total = sum(hist)
    return [h / total for h in hist] if total > 0 else [0.0] * num_bins

def select_lod(spectra, subvolume_sizes, s_max, w_func, num_subvols, num_lods, num_bins):
    """Interactive LOD selection using greedy algorithm [S1]."""
    # Step 1: Estimate result error for every LOD for every subvolume [S1]
    errors = [[0.0] * num_lods for _ in range(num_subvols)]
    for i in range(num_subvols):
        spec = spectra[i]
        for j in range(num_lods):
            # Weighted histogram spectrum: h_w(x, a) = w(x)h(x, a) [S1]
            weighted_spec = [spec[j][k] * w_func((k + 0.5) / num_bins) for k in range(num_bins)]
            # Predicted error is proportional to the integral of the weighted spectrum [S1]
            errors[i][j] = sum(weighted_spec)

    # Step 2: Compute error density and sort [S1]
    entries = []
    for i in range(num_subvols):
        for j in range(num_lods):
            if subvolume_sizes[i][j] > 0:
                heuristic = errors[i][j] / subvolume_sizes[i][j]
                entries.append((heuristic, j, i))

    # Sort in ascending order of heuristic value [S1]
    entries.sort(key=lambda x: x[0])

    # Step 3: Assign LODs using greedy approach [S1]
    B = [0] * num_subvols
    S_total = sum(subvolume_sizes[i][0] for i in range(num_subvols))

    for heuristic, j, i in entries:
        if S_total <= s_max:
            break
        if B[i] < j:
            S_total -= subvolume_sizes[i][B[i]]
            B[i] = j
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
*   **Memory Complexity:** The histogram spectra are compact metadata [S1]. For the Climate dataset (117 GiB volume), spectra were 67 MiB (0.056% of volume size) [S1]. For the Combustion dataset (69 GiB volume), spectra were 60 MiB (0.085% of volume size) [S1].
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
