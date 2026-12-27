# Multi-dimensional Profiles

Also called: Weighted Histograms

## Overview
Multi-dimensional Profiles compute weighted averages or distributions of a dependent variable with respect to one, two, or three independent variables, effectively creating a binned profile in phase space [S1]. Unlike [2D Histogram Visualization](2863-2d-histogram-visualization.md), which visualizes the count of voxels per bin, Multi-dimensional Profiles allow the bin values to represent the weighted sum or average of an additional quantity (e.g., mass, temperature), enabling the analysis of physical properties within specific regions of the independent variable space [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A data container (set of points/voxels), up to three independent variables (axes $x, y, z$), one dependent variable to be profiled, and bin boundaries for each axis [S1].
*   **Outputs:** For each bin $j$ along the defined axes, the weighted average $V_j$ or the unweighted sum of the dependent variable for points falling into that bin [S1].

**Data Structures:**
The implementation uses classes such as `BinnedProfile1D`, `BinnedProfile2D`, or `BinnedProfile3D` [S1]. Each class stores bin boundaries for each axis ($x_0 \dots x_{n-1}$, where $n$ is the number of bins) and accumulators for the weighted sum and the weight sum for each bin [S1].

**Steps:**
1.  **Define Axes:** Define up to three independent axes of comparison ($x, y, z$) [S1]. These are distinct from spatial coordinates and represent physical quantities (e.g., density, temperature) [S1]. Discretize each axis into bins defined by boundaries $x_0 \dots x_{n-1}$ [S1].
2.  **Bin Assignment:** For each point $i$ in the dataset with value $v_i$ along a specific axis, determine the bin index $j$ such that $x_j \le v_i < x_{j+1}$ [S1].
3.  **Accumulation:** Calculate the value for each bin $j$ using the points assigned to it [S1]. Let $N$ be the number of points in bin $j$, $v_i$ be the dependent variable value for point $i$, and $w_i$ be the weight for point $i$ [S1]. The weighted average $V_j$ is:
    $$ V_j = \frac{\sum_{i=1}^{N} v_i w_i}{\sum_{i=1}^{N} w_i} $$
    [S1]. To compute a non-averaged distribution (count or total mass), set all weights $w_i = 1.0$ in the numerator and omit the denominator calculation (effectively summing $v_i$ directly) [S1].
4.  **Extension:** This process is trivially extended to multiple dimensions by assigning points to multi-dimensional bins based on their indices along all defined axes [S1].

**Parameters:**
*   **Weights ($w_i$):** For weighted averages, weights typically represent cell mass or volume [S1]. For unweighted distributions, weights are implicitly 1.0 [S1].
*   **Bin Boundaries:** Defined as part of the profile configuration for each independent variable [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multi_dimensional_profile(independent_vars, dependent_var, weights, bin_edges, weighted=True):
    """
    Compute multi-dimensional profiles.
    
    Args:
        independent_vars: List of arrays for each independent axis (x, y, z).
        dependent_var: Array of values to profile.
        weights: Array of weights for each point.
        bin_edges: List of arrays defining bin boundaries for each axis.
        weighted: Boolean. If False, computes unweighted sum (histogram).
    
    Returns:
        Dictionary mapping bin index tuples to computed values.
    """
    num_axes = len(independent_vars)
    num_points = len(independent_vars[0])
    bin_accumulators = {}  # key: tuple of bin indices, value: [sum_vw, sum_w]

    for i in range(num_points):
        bin_indices = []
        valid = True
        for axis_idx in range(num_axes):
            val = independent_vars[axis_idx][i]
            edges = bin_edges[axis_idx]
            # Find j such that edges[j] <= val < edges[j+1]
            j = None
            for b in range(len(edges) - 1):
                if edges[b] <= val < edges[b+1]:
                    j = b
                    break
            if j is None:
                valid = False
                break
            bin_indices.append(j)

        if not valid:
            continue

        v_i = dependent_var[i]
        w_i = weights[i] if weights else 1.0

        key = tuple(bin_indices)
        if key not in bin_accumulators:
            bin_accumulators[key] = [0.0, 0.0]  # [sum_vw, sum_w]

        bin_accumulators[key][0] += v_i * w_i
        if weighted:
            bin_accumulators[key][1] += w_i

    results = {}
    for key, (sum_vw, sum_w) in bin_accumulators.items():
        if weighted:
            results[key] = sum_vw / sum_w if sum_w != 0 else 0.0
        else:
            # Unweighted: sum_vw is just sum of v_i (since w_i=1)
            results[key] = sum_vw
    return results
```

## Subtopics

### Weighted Average Profile
A method that calculates the distribution of a quantity as a function of one or more axes by binning data points and computing weighted averages within each bin [S1]. It differs from simple averaging by using weights (e.g., cell mass or volume) to account for varying cell sizes, allowing for the examination of mass distribution in phase space rather than just point count [S1]. Choose this when the physical quantity of interest is distributed unevenly across cells with different volumes or masses [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of points $N$ and the number of bins, as each point is assigned to a bin and accumulators are updated [S1].
*   **Memory Complexity:** Proportional to the number of bins in the multi-dimensional space [S1].
*   **Strengths:** Allows for the analysis of physical properties (like mass distribution) in phase space defined by non-spatial variables (e.g., density vs. temperature) [S1].
*   **Limitations:** Requires iterating over all points to assign bins and accumulate values [S1].
*   **Use Cases:** Astrophysical simulations (e.g., galaxy mergers) to analyze equation of state, molecular hydrogen fractions, or velocity distributions [S1].

## Background
The concept originates from the analysis of astrophysical simulation data, where multi-dimensional histograms are constructed to study phenomena such as the mass of collapse and effective equation of state [S1]. The term "profile" is used in the `yt` toolkit to describe these weighted averages or distributions [S1]. The method was formalized in the context of the `yt` analysis toolkit, which provides `BinnedProfile` classes for 1D, 2D, and 3D profiles [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
