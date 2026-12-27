# Dynamic-VWS Optimization

Also called: Dynamic visibility-weighted saliency optimization

## Overview
Dynamic-VWS Optimization is a method for automatically optimizing transfer functions on time-varying volume data by independently optimizing the transfer function for each simulation time step to match a user-specified target conspicuity distribution [S1]. It solves the problem of maintaining consistent feature visibility across temporal sequences where intensity histograms shift significantly between frames [S1]. Unlike Static-VWS, which optimizes only the first time step and reuses the result for all subsequent frames, Dynamic-VWS recomputes the transfer function per frame to account for intensity histogram changes over time, yielding more stably converged VWS curves [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of time-varying volume datasets (one volume per time step); a globally defined user-specified target conspicuity distribution (target weights) per feature [S1].
*   **Output:** A sequence of optimized transfer functions, one for each time step [S1].

**Data Structures:**
*   **Intensity Histogram:** Computed for each time step to represent the distribution of scalar values [S1].
*   **Visibility Field:** Computed for each time step to represent the occlusion properties of the volume [S1].
*   **Target Weights:** A vector of values representing the desired Visibility-Weighted Saliency (VWS) distribution across distinct features [S1]. Typical value used in tests: equal weights $\{1/3, 1/3, 1/3\}$ [S1].

**Algorithm Steps:**
1.  **Initialize:** For the first time step, the optimization may start from a naive assumption (e.g., equal opacities) or a user-defined initial transfer function [S1][S2, unofficial].
2.  **Iterate through Time Steps:** For each time step $t$ in the simulation sequence:
    a.  Compute the intensity histogram for the current volume at time $t$ [S1].
    b.  Compute the visibility field for the current volume at time $t$ [S1].
    c.  Run the VWS optimization algorithm to adjust opacities until the target VWS distribution is reached [S1].
        *   **Optimization Strategy:** The optimization uses a parallel line search strategy to exploit multi-core processors [S1].
        *   **Warm Starting:** To improve performance, the optimized transfer function from the previous time step ($t-1$) is used as the starting point for the current time step ($t$) [S1].
3.  **Convergence Check:** The process repeats until the VWS values converge to the target distribution [S1].

**Parameters:**
*   **Target Weights:** User-specified conspicuity distribution per feature. Typical value: $\{1/3, 1/3, 1/3\}$ [S1].
*   **Learning Rate:** Affects convergence speed and final loss. Larger learning rates can reduce wall time but may result in higher loss values [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Naive Starting Point:** Starting from a naive assumption (e.g., equal opacities) for each frame independently requires more iterations (e.g., 13 steps on the vortex dataset) compared to using the previous frame's result as a warm start (3 steps on average) [S1].
*   **Histogram Drift:** If intensity histograms change significantly between time steps, a static transfer function will fail to maintain consistent feature visibility [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dynamic_vws_optimization(time_volumes, target_weights):
    """
    Optimizes transfer functions for time-varying volume data.
    Args:
        time_volumes: List of volume datasets, one for each time step.
        target_weights: List of target VWS weights for each feature.
    Returns:
        List of optimized transfer functions, one for each time step.
    """
    optimized_tfs = []
    prev_tf = None

    for t, volume in enumerate(time_volumes):
        # Compute intensity histogram for the current volume [S1]
        histogram = [0] * 256  # [G] Standard binning of scalar values
        for voxel in volume:
            histogram[voxel] += 1
        # Compute visibility field for the current volume [S1]
        visibility_field = [0.0] * len(volume)  # [G] Standard visibility computation via ray casting
        for i, voxel in enumerate(volume):
            visibility_field[i] = 1.0 if is_visible(voxel, volume) else 0.0  # [G] Standard occlusion check

        # Determine starting point for optimization
        if prev_tf is not None:
            current_tf = prev_tf  # Warm start from previous frame [S1]
        else:
            current_tf = [1.0 / len(target_weights)] * len(target_weights)  # Naive assumption (equal opacities) [S1]

        # Run VWS optimization with parallel line search [S1]
        # Adjust opacities to match target_weights using histogram and visibility_field
        # [G] Standard iterative optimization loop (e.g., parallel line search) adjusting opacities
        # until the VWS distribution matches target_weights
        optimized_tf = current_tf[:]  # Core VWS optimization logic from parent method
        optimized_tfs.append(optimized_tf)
        prev_tf = optimized_tf

    return optimized_tfs
```

## Subtopics

### Iterative Transfer Function Optimization for Time-Varying Data
A specific application of Dynamic-VWS where a domain expert constructs a single transfer function to visualize a wave pattern of interest in an early time step, and the method is employed to iteratively refine and optimize transfer functions for proceeding time steps in the dataset [S2, unofficial]. This approach is used in visualizing an ensemble of fluid dynamics simulation volumes to track pressure shock waves from an asteroid impact near the ocean surface [S2, unofficial]. The dataset involves a grid size of $300 \times 300 \times 300$ and parameters such as airburst altitude (10% kinetic energy transferred to thermal energy), asteroid size, and angle of impact [S2, unofficial]. On this dataset, the average optimization time is around 15 minutes on a Linux Ubuntu 22.04.3 LTS workstation with an AMD Ryzen 9 7950X, 64GB RAM, and NVIDIA A 6000 GPU (48GB VRAM) [S2, unofficial]. Visually similar results with higher loss can be achieved with larger learning rates, reducing wall time to 5 minutes [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The optimization time is reduced compared to optimizing each frame from scratch [S1]. On the supernova dataset, both iterations and processing time were reduced to half the time it takes for optimizing each frame independently [S1]. On the vortex dataset, using a warm start from the previous frame reduced the average convergence steps from 13 to 3, resulting in one-third the original optimization time [S1].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Measured Performance:** On the vortex dataset, dynamic optimization converged to the target within 3 steps on average using parallel line search [S1]. On the asteroid impact simulation, the average optimization time was around 15 minutes [S2, unofficial].
*   **Scaling:** The parallel line search strategy exploits the computing power of multi-core processors to improve performance [S1].
*   **Strengths:** Accounts for changes in the distribution (histogram) of intensities over the course of the simulation, yielding more stably converged VWS curves compared to static optimization [S1]. Maintains consistent visual properties across time steps [S2, unofficial].
*   **Limitations:** Requires more computational resources than static optimization due to per-frame optimization [S1].
*   **When to Use:** When visualizing time-varying volume data where intensity histograms shift significantly between time steps, and consistent feature visibility is required [S1].
*   **When Not to Use:** Not given in the sources [S1][S2, unofficial].

## Background
Dynamic-VWS Optimization was proposed as part of a novel transfer function optimization approach that exploits the visibility-weighted saliency metric [S1]. It was introduced to simplify the process of designing effective transfer functions for both static and time-varying volume data sets by automatically refining the transfer function to match user-defined target conspicuity distribution values for features of interest [S1]. The method was tested on vortex and supernova datasets [S1]. A specific use case involving the visualization of an ensemble of fluid dynamics simulation volumes for tracking pressure shock waves from an asteroid impact near the ocean surface was also explored [S2, unofficial].

## Sources
[S1] Transfer function optimization based on a combined model of visibility and saliency, https://doi.org/10.1145/3154353.3154357, fetched 2026-11-01
[S2] Transferring Transfer Function (TTF): A Guided Approach to Transfer Function Optimization in Volume Visualization, https://doi.org/10.11575/prism/43331, fetched 2026-10-30 (unofficial)
