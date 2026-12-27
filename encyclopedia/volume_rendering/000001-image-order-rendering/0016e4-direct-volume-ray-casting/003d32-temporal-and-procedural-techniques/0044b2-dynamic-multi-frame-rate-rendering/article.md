# Dynamic Multi-Frame Rate Rendering

Also called: Dynamic single and multi-frame rate rendering

## Overview
Dynamic Multi-Frame Rate Rendering is a hybrid rendering system that dynamically switches between multi-frame rate rendering (using image-based warping for low latency) and single-frame rate parallel raycasting (using all GPUs for high quality) based on current workload complexity [S1]. It solves the trade-off between the low latency of fast-node rendering and the high throughput of parallel raycasting by selecting the optimal method for the current frame's specific parameters [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current rendering parameters including sampling rate, zoom level (resolution), occlusion, dataset size, and transfer function [S1].
*   **Outputs:** A categorical decision indicating whether to use Multi-Frame Rate (MFR) rendering or Single-Frame Rate (SFR) parallel raycasting [S1].

**Data Structures:**
*   **Decision Function:** A lookup table or mathematical model mapping input parameters to the best rendering method, derived from empirical performance measurements across the parameter space [S1].

**Steps:**
1.  Collect performance data for the relevant parameters (sampling rate, zoom level, occlusion, dataset size, transfer function) to form a decision function [S1].
2.  Evaluate the decision function periodically during runtime using the current values of the input parameters [S1].
3.  If the volume rendering complexity exceeds a break-even point, use multi-frame rate rendering [S1].
4.  Otherwise, converge to single-frame rate multi-GPU raycasting to utilize all available resources and avoid image warping artifacts [S1].
5.  Recompute the performance data for the decision function if any performance-relevant parameters not input to the function change [S1].

**Formulas:**
*   $R = \text{pixel area of the bounding rectangle}$, where $R$ is the resolution metric used to measure the model's zoom level [S1].

**Parameters:**
*   **Sampling Rate:** Ranges from 6x undersampling to 6x oversampling compared to the Nyquist rate sampling [S1].

**Edge Cases and Pitfalls:**
*   **Idle GPUs in SFR:** When converging to single-frame rate rendering (e.g., $m=0$ in the quality map approach), additional GPUs become useless as raycasting is performed entirely by the fast node [S1].
*   **Stale Decision Function:** Performance data for the decision function must be recomputed if performance-relevant parameters not input to the function change [S1].
*   **Evaluation Overhead:** The decision function evaluation has virtually no performance impact during runtime [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed decision function mapping (sampling_rate, resolution) -> best_method
# Derived from empirical measurements across the parameter space [S1]
decision_function = {}

def evaluate_decision_function(sampling_rate, resolution):
    """Queries the decision function for the best rendering method [S1]."""
    return decision_function.get((sampling_rate, resolution), 'MFR')

def check_params_changed(other_params, last_params):
    """Checks if performance-relevant parameters not in the function key have changed [S1]."""
    return other_params != last_params

def recompute_decision_function(all_params):
    """Rebuilds the decision function from empirical measurements [S1]."""
    # Full evaluation takes ~2 minutes; a good approximation takes ~10 seconds [S1]
    # The exact measurement procedure is not given in the sources.
    pass

def render_mfr(scene_data, camera):
    """Executes multi-frame rate rendering using image-based warping for low latency [S1]."""
    # Fast node renders low-latency frame; slow nodes act as frame source [S1]
    # The exact warping implementation is not given in the sources.
    pass

def render_sfr_parallel(scene_data, camera):
    """Executes single-frame rate parallel raycasting to utilize all GPUs and avoid warping artifacts [S1]."""
    # Sort-first or sort-last parallel volume raycasting [S1]
    # The exact parallelization strategy is not given in the sources.
    pass

def main_loop(sampling_rate, resolution, other_params, last_params):
    if check_params_changed(other_params, last_params):
        recompute_decision_function(other_params)
    method = evaluate_decision_function(sampling_rate, resolution)
    if method == 'MFR':
        render_mfr(scene_data, camera)
    else:
        render_sfr_parallel(scene_data, camera)
```

## Operating characteristics
*   **Time Complexity:** The decision function evaluation has virtually no performance impact [S1]. The full evaluation of the decision function takes approximately 2 minutes, but a good approximation can be obtained within 10 seconds [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In tests with the MANIX dataset (256x256x230 voxels) and the dice dataset (64^3 voxels), multi-frame rate rendering was superior when volume rendering complexity was high, while sort-first parallel raycasting was superior when complexity was low [S1]. The performance was measured for sampling rates ranging from 6x undersampling to 6x oversampling compared to Nyquist rate sampling [S1].
*   **Scaling:** The system is designed for multi-GPU setups where a fast node handles low-latency rendering and slow nodes act as frame sources [S1]. The fast node is not synchronized with any of the slow nodes to uncouple their rendering cycles and increase speed [S1].
*   **Strengths:** Provides stable frame rates and low latency to user input using a multi-frame rate approach combined with image-based rendering techniques [S1]. Avoids image warping artifacts when converging to single-frame rate rendering [S1].
*   **Limitations:** When converging to single-frame rate rendering, additional GPUs become useless as raycasting is performed entirely by the fast node [S1]. Requires periodic re-evaluation of the decision function if parameters change [S1].
*   **When to use:** Use multi-frame rate rendering when volume rendering complexity is high [S1]. Use single-frame rate parallel raycasting when complexity is low to utilize all available resources [S1].

## Background
Dynamic Multi-Frame Rate Rendering was introduced by S. Hauswiesner, D. Kalkofen, and D. Schmalstieg in 2010 [S1]. It is part of a broader effort to display transparent volumetric scenes at high frame rates and little latency to user input [S1]. The method builds on the principles of multi-frame rate rendering and parallel volume raycasting [S1].

## Sources
[S1] Multi-Frame Rate Volume Rendering, https://doi.org/10.2312/egpgv.egpgv10.019-026, fetched 2026-10-29
