# Fast-Oriented LIC (Fast-OLIC)

Also called: Asymmetric Fast-LIC, Exponential Fast-LIC

## Overview
Fast-Oriented LIC (Fast-OLIC) is a modification of the fast-LIC algorithm that uses an asymmetric filter derived from an exponential function to convey forward and backward flow direction via intensity variations, similar to OLIC but with incremental calculation efficiency [S1, unofficial]. It solves the problem of conveying flow direction in 3D vector fields, which standard fast-LIC cannot do because it relies on a symmetric box filter [S1, unofficial].

## How it works
### Inputs and Outputs
The method takes as input a 3D texture containing scalar field values to be convolved and a 3D texture defining streamline paths [S1, unofficial]. It outputs a 3D texture containing the integrated intensity values for the LIC visualization [S1, unofficial].

### Data Structures
The method operates on a sliding window of sample values along a streamline [S1, unofficial]. A window array $v$ of fixed size `flength + 1` stores the input texture values $v_i$ at the $i$-th sample point along the streamline [S1, unofficial]. A current intensity scalar $I'$ represents the integrated intensity at the current voxel [S1, unofficial].

### Steps
1. Initialize the window array with `flength + 1` consecutive sample values from the streamline [S1, unofficial].
2. Compute the initial integrated intensity $I_0'$ using the exponential filter kernel formula [S1, unofficial].
3. For each subsequent voxel along the streamline, apply the incremental update formula to compute the new intensity $I_1'$ or $I_{-1}'$ without re-summing the entire window [S1, unofficial].
4. Store the computed intensity in the output texture at the corresponding voxel location [S1, unofficial].

### Formulas
The core of Fast-OLIC is the exponential filter kernel and its incremental update rules [S1, unofficial].

**Initial Filter Kernel:**
The integrated intensity $I_0'$ at the current position is calculated as:
$$ I_0' = \frac{1}{c^{flength+1}} \sum_{i=0}^{flength} v_i c^i $$
where:
* $v_i$ is the input texture value at the $i$-th sample point [S1, unofficial].
* $c$ is the exponential decay constant ($c < 1$) [S1, unofficial].
* $flength$ is the kernel length [S1, unofficial].

**Incremental Update (Forward):**
When moving to the next voxel along the streamline (forward direction), the new intensity $I_1'$ is computed from the previous intensity $I_0'$ without re-summing the entire window:
$$ I_1' = \frac{I_0' - v_0}{c} + v_{flength+1} c^{flength} $$
where:
* $v_0$ is the value leaving the window (the oldest sample) [S1, unofficial].
* $v_{flength+1}$ is the new value entering the window (the newest sample) [S1, unofficial].

**Incremental Update (Backward):**
When moving to the previous voxel (backward direction), the new intensity $I_{-1}'$ is computed as:
$$ I_{-1}' = (I_0' - v_{flength} c^{flength}) c + v_{-1} $$
where:
* $v_{flength}$ is the value leaving the window [S1, unofficial].
* $v_{-1}$ is the new value entering the window [S1, unofficial].

### Parameters
* $c$: A constant controlling the rate of decrease in contribution for samples farther along the streamline. Must satisfy $c < 1$ [S1, unofficial].
* $flength$: The length of the filter kernel, defined as the number of weighted samples in the forward direction along the streamline from each point that combine to determine the value at the corresponding point in the output texture [S1, unofficial].

### Pseudocode
The following Python-like pseudocode demonstrates the forward incremental update logic [S1, unofficial]. It assumes a function `trace_streamline` yields sample values $v$ sequentially.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_olic_forward(v_stream, flength, c):
    """
    Computes Fast-OLIC texture values using incremental updates.
    
    Args:
        v_stream: Iterator yielding input texture values v_i along the streamline.
        flength: Integer, length of the filter kernel.
        c: Float, exponential decay constant (0 < c < 1).
        
    Returns:
        List of integrated intensity values I'.
    """
    # Initialize the window with the first flength + 1 samples
    window = []
    for i in range(flength + 1):
        window.append(next(v_stream))
        
    # Calculate initial intensity I_0'
    # Formula: I_0' = (1 / c^(flength+1)) * sum(v_i * c^i) for i=0 to flength
    sum_val = 0.0
    for i in range(flength + 1):
        sum_val += window[i] * (c ** i)
        
    current_intensity = sum_val / (c ** (flength + 1))
    results = [current_intensity]
    
    # Incremental updates for subsequent samples
    while True:
        try:
            new_val = next(v_stream)
        except StopIteration:
            break
            
        # The value leaving the window is the oldest one (index 0)
        v_out = window[0]
        
        # Shift window: remove oldest, append new
        window.pop(0)
        window.append(new_val)
        
        # Incremental update formula:
        # I_1' = (I_0' - v_0) / c + v_{flength+1} * c^{flength}
        # Note: v_{flength+1} in the formula corresponds to the new_val just entered.
        # In the shifted window, new_val is at index flength.
        
        current_intensity = (current_intensity - v_out) / c + new_val * (c ** flength)
        results.append(current_intensity)
        
    return results
```

### Edge Cases and Pitfalls
* **Precision:** Division by $c$ in the forward update can amplify numerical errors if $c$ is very small [G]. Ensure $c$ is not too close to 0 to maintain stability.
* **Boundary Conditions:** The initial calculation requires `flength + 1` samples [S1, unofficial]. At the start or end of a streamline segment, padding or clamping may be required if the source does not provide sufficient samples [G].
* **Degenerate Input:** If the streamline length is less than `flength + 1`, the filter cannot be applied as defined [Not given in the sources.].

## Operating characteristics
* **Time Complexity:** $O(N)$ where $N$ is the number of voxels along the streamline, due to the incremental update which is $O(1)$ per step [S1, unofficial].
* **Memory Complexity:** $O(1)$ auxiliary memory per streamline for the window and intensity, plus storage for the output texture [G].
* **Strengths:** Conveys flow direction via intensity variations while retaining the high performance of fast-LIC [S1, unofficial].
* **Limitations:** Orientation is implicit in the intensity gradient rather than explicit directional markers [G]. The visual balance depends on the choice of $c$ [S1, unofficial].
* **When to use:** When visualizing 3D flow fields where directionality is critical and performance constraints favor incremental texture generation over full re-integration [G].

## Background
Fast-Oriented LIC was introduced in 1998 by Interran et al. in the paper "Visualizing 3D Flow" published in *IEEE Computer Graphics and Applications* [S1, unofficial]. The method was developed to address the limitation of the fast-LIC algorithm, which used a symmetric box filter and thus could not distinguish flow direction [S1, unofficial]. By adapting the filter to an asymmetric exponential function, the authors achieved the orientation capabilities of OLIC (Oriented LIC) by Wegenkittl et al. while preserving the incremental calculation efficiency of fast-LIC [S1, unofficial].

## Sources
[S1] Visualizing 3D Flow, https://www-users.cse.umn.edu/~interran/papers/cga98.pdf, fetched 2026-10-29 (unofficial)
