# Multi-Axis Sampling Extension

Also called: Adaptive Multi-Axis Sampling for Discontinuities

## Overview
This method extends adaptive volume sampling to scenarios involving multiple sampling axes, such as 2D image grids, by using separate 1D kernels for each axis and combining gradient approximations [S1]. It solves the problem where a naive choice of a single axis risks ignoring discontinuities parallel to that axis, while multidimensional prefiltering kernels require computationally challenging $n-1$ dimensional integration [S1]. Unlike its siblings, it ensures discontinuities in any orientation can be sampled with nonzero probability by adaptively selecting the axis closest to perpendicular to the discontinuity [S1].

## How it works
**Inputs:**
- A set of $n$ sampling axes [S1].
- A discontinuity function $d(x)$ [S1].
- Evaluation locations on the grid [S1].

**Outputs:**
- Combined gradient approximations derived from the selected sampling axis [S1].

**Data Structures:**
- The method operates on local evaluation locations and draws samples dynamically [S1].
- For $n$ sampling axes, the compiler draws $2n + 1$ samples per location [S1]. These samples can be potentially shared between neighboring locations [S1].

**Steps:**
1. **Quantify Discontinuity Feature:** For a discontinuity $d(x)$, calculate the feature value for each sampling axis as $\left| \frac{dx}{d\theta} \right|$ [S1]. This term corresponds to the denominator in the gradient approximation formula (Equation 1 in the source) [S1].
2. **Select Axis:** Choose the sampling axis that yields the largest value of $\left| \frac{dx}{d\theta} \right|$ [S1]. A larger value in the denominator leads to approximate gradients with smaller magnitude and, consequently, smaller variance [S1]. The chosen axis is ideally the one closest to perpendicular to the discontinuity, allowing fixed-size small steps along that axis to have a larger probability of sampling the discontinuity [S1].
3. **Sample:** Draw $2n + 1$ samples using the selected axis's 1D kernel [S1].
4. **Combine:** Combine the gradient approximations from the different sampling axes afterwards [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_axis_sampling(discontinuity_function, axes, location):
    """
    Selects the best sampling axis for a discontinuity at a given location
    and returns the combined gradient approximation.
    """
    best_axis = None
    max_feature_value = float('-inf')
    
    # Step 1 & 2: Quantify and Select Axis
    for axis in axes:
        # Quantify feature: | dx / dθ |
        # [G] Standard derivative of the discontinuity parameterization along the axis
        feature_value = abs(discontinuity_function.derivative(axis, location))
        
        if feature_value > max_feature_value:
            max_feature_value = feature_value
            best_axis = axis
            
    n = len(axes)
    # Step 3: Sample
    # Draw 2n + 1 samples along best_axis
    # [S1] Compiler draws 2n + 1 samples per location
    # [G] Standard 1D kernel sampling along the axis direction
    samples = [location + (i - n) * best_axis for i in range(2 * n + 1)]
    
    # Step 4: Combine
    # Combine gradient approximations from the selected axis
    # [G] Combine sampled values into final gradient approximation
    gradient_approx = sum(samples) / len(samples)
    return gradient_approx
```

**Edge Cases and Pitfalls:**
- **Parallel Discontinuities:** Naively choosing one axis risks ignoring discontinuities parallel to that axis, resulting in measure-zero sampling [S1]. This method mitigates this by adaptively choosing the perpendicular axis [S1].
- **Precision:** The choice of axis depends on the magnitude of $\left| \frac{dx}{d\theta} \right|$ [S1]. Small errors in this calculation could lead to suboptimal axis selection [G].
- **Sample Sharing:** The method notes that samples can be shared between neighboring locations [S1]. Implementers must ensure consistent coordinate management to enable this sharing [G].

## Operating characteristics
**Time and Memory Complexity:**
- The method draws $2n + 1$ samples per location for $n$ axes [S1]. This is linear in the number of axes [S1].
- It avoids the computational burden of $n-1$ dimensional integration required by multidimensional prefiltering kernels [S1].

**Strengths and Limitations:**
- **Strengths:** Robustly samples discontinuities in any orientation without the complexity of multidimensional integration [S1]. Simpler to implement than multidimensional prefiltering [S1].
- **Limitations:** Relies on separate 1D kernels for each axis [S1]. The adaptive choice requires calculating the discontinuity feature for all axes [S1].

**When to Use:**
- Use when dealing with multiple sampling axes (e.g., 2D image grids) and discontinuities that may be parallel to any of the axes [S1].
- Use when multidimensional prefiltering is too computationally expensive [S1].

**When Not to Use:**
- If only a single sampling axis is available, this extension is not applicable [G].
- If the discontinuity is known to be aligned with a specific axis and that axis is always chosen, the adaptive overhead may be unnecessary [G].

## Background
**Origin:**
- The method is described in the paper "A $\delta$" [S1].
- It extends the techniques discussed in Section 4.2 of the source to handle multiple sampling axes [S1].

**History and Development:**
- The problem of handling multiple sampling axes arises in shader applications where the program is evaluated on a multi-dimensional grid [S1].
- Previous approaches included naively choosing one axis (risking missed discontinuities) or using multidimensional prefiltering kernels (requiring challenging integration) [S1].
- The multi-axis extension was proposed as a simpler alternative to multidimensional prefiltering, using separate 1D kernels and adaptive selection [S1].

**Usage:**
- Used in volume rendering and shader applications where discontinuities need to be sampled robustly across multiple dimensions [S1].

## Sources
[S1] A $\delta$, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
