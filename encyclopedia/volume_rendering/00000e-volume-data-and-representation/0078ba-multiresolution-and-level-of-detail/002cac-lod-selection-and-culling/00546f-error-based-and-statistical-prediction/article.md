# Error-based and Statistical Prediction
## Overview
This family provides methods to predict the rendering error of coarser Level of Detail (LOD) representations without accessing the full high-resolution volume data, enabling efficient LOD selection under memory constraints . It differs from [Level-of-Detail Selection](6114-level-of-detail-selection.md) by using statistical metadata (histogram spectra) rather than image-based metrics, and from [Histogram Spectra for LOD Selection](11687-histogram-spectra-for-lod-selection.md) by defining the underlying error estimation mechanism that the assignment algorithm consumes .

## Shared principles
The core mechanism relies on precomputing statistical summaries of the volume data to estimate sampling error . The primary method uses **Histogram Spectra**, which represent the difference in probability density functions (PDFs) between different sampling frequencies .

**Histogram Spectrum Definition:**
For a subvolume, the histogram spectrum $h(x, a)$ is defined as the absolute difference between the PDF of the reference (highest) frequency $b$ and a lower sampling frequency $a$:
$$ h(x, a) = | f_b(x) - f_a(x) | $$
where $x$ is the data value parameter .

**Predicted Error Calculation:**
The predicted error $E(a)$ for a sampling frequency $a$ is the integral of the weighted histogram spectrum:
$$ E(a) = \int_{-\infty}^{\infty} w(x) h(x, a) \, dx $$
In discrete form, this is the sum of weighted spectrum values over $K$ bins: $E(a_j) = \sum_{k=1}^{K} h_w(x_k, a_j) \Delta x_k$ . A weighting function $w(x)$ allows focusing on specific intervals of interest $Y$, where $w(x) = 1$ if $x \in Y$ and $0$ otherwise .

**Heuristic (Error Density):**
To optimize LOD assignment under a size constraint $S_{max}$, the method computes a heuristic value $A_{i,j}$ for each subvolume $i$ and LOD $j$:
$$ A_{i,j} = \frac{E(a_j)}{S_{i,j}} $$
where $S_{i,j}$ is the size in bytes of the LOD . This represents error per byte.

**Accuracy Constraint:**
The linear relationship between predicted error and actual RMS error holds for sampling frequencies $a > 0.1b$ . Predictions are inaccurate below this threshold .

**Greedy Assignment Algorithm:**
The selection problem is solved by sorting potential LOD assignments by heuristic value and greedily upgrading subvolumes until the size constraint is met .
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assign_lod(L, B, S_max, get_subvol_size):
    # L: List of (heuristic, lod_idx, subvol_idx) sorted ascending by heuristic
    # B: Array of current LOD assignments, initialized to baseline LOD
    # S_max: Maximum working set size in bytes
    # get_subvol_size(lod_idx, subvol_idx): Returns size in bytes
    S_total = sum(get_subvol_size(B[i], i) for i in range(len(B)))
    for heuristic_val, lod_idx, subvol_idx in L:
        if S_total <= S_max:
            break
        if B[subvol_idx] < lod_idx:
            old_size = get_subvol_size(B[subvol_idx], subvol_idx)
            new_size = get_subvol_size(lod_idx, subvol_idx)
            if S_total + (new_size - old_size) <= S_max:
                S_total += new_size - old_size
                B[subvol_idx] = lod_idx
    return B
```

## Subtopics

### [Level-of-Detail Selection](6114-level-of-detail-selection.md)
Uses image-based quality metrics to select LODs for real-time rendering. Chosen when final pixel fidelity is prioritized over memory constraints.

### [Histogram Spectra for LOD Selection](11687-histogram-spectra-for-lod-selection.md)
Precomputes histogram spectra to estimate sampling error under a strict working set size constraint. Chosen for interactive LOD selection where memory budget is fixed.

### [LOD Assignment Algorithm](11688-lod-assignment-algorithm.md)
Greedy method assigning LODs to subvolumes to minimize error density subject to $S_{max}$. Chosen as the efficient solver for the underlying integer programming problem.

### [Low Volume Resolution-based Prediction](17890-low-volume-resolution-based-prediction.md)
Predicts rendering time by rendering at low resolution and applying a linear transformation. Chosen for hardware-agnostic performance estimation without statistical error modeling.

## Background
Originating from research on multivariate, time-varying volume visualization, this approach addresses the bottleneck of computing LODs for large datasets where direct error calculation is too expensive . It enables interactive LOD selection by shifting computation to a preprocessing phase .

## Sources
