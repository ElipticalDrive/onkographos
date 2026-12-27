# GPU-adaptive Volume Downsampling

Also called: volumeDownsampling

## Overview
GPU-adaptive Volume Downsampling reduces GPU load during volume rendering by dynamically adjusting sample distance multipliers based on a one-time hardware performance test [S1, unofficial]. It differs from sibling methods like [VTK Frame Rate Targeting & Adaptive Sampling](12375-vtk-frame-rate-targeting-adaptive-sampling.md) which react to frame time budgets, by using a static classification of the GPU's capability to select a fixed configuration tier [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A one-time GPU performance score (percentage) and a configuration object defining tier thresholds and multipliers [S1, unofficial].
*   **Output:** Two multipliers: `rotateSampleDistanceFactor` (used during viewport rotation) and `sampleDistanceMultiplier` (used during static rendering) [S1, unofficial]. These modify the base step size $\Delta t$ in the ray marching loop [S1, unofficial].

**Data Structures:**
The configuration is stored in a JSON-like structure under `customizationService` [S1, unofficial]. The relevant layout is:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```json
{
  "volumeDownsampling": {
    "highGpu": {
      "rotateSampleDistanceFactor": <number>,
      "sampleDistanceMultiplier": <number>
    },
    "midGpu": {
      "rotateSampleDistanceFactor": <number>,
      "sampleDistanceMultiplier": <number>
    },
    "lowGpu": {
      "rotateSampleDistanceFactor": <number>,
      "sampleDistanceMultiplier": <number>
    },
    "thresholdHighPercent": <number>,
    "thresholdMidPercent": <number>
  }
}
```

**Steps:**
1.  **Initialization:** Upon application or viewer startup, execute a GPU performance test to determine the hardware's capability score $S$ (expressed as a percentage, $0 \le S \le 100$) [S1, unofficial].
2.  **Classification:** Compare $S$ against the configured thresholds to assign a tier $T$ [S1, unofficial]:
    *   If $S \ge \text{thresholdHighPercent}$, then $T = \text{highGpu}$ [S1, unofficial].
    *   If $\text{thresholdMidPercent} \le S < \text{thresholdHighPercent}$, then $T = \text{midGpu}$ [S1, unofficial].
    *   If $S < \text{thresholdMidPercent}$, then $T = \text{lowGpu}$ [S1, unofficial].
3.  **Configuration Retrieval:** Retrieve the configuration block corresponding to tier $T$ [S1, unofficial]. Let the retrieved values be $F_{\text{rot}}$ (`rotateSampleDistanceFactor`) and $M_{\text{static}}$ (`sampleDistanceMultiplier`) [S1, unofficial].
4.  **Application:**
    *   During static rendering, the effective sample distance is $\Delta t_{\text{static}} = \Delta t_{\text{base}} \times M_{\text{static}}$ [S1, unofficial].
    *   During viewport rotation, the effective sample distance is $\Delta t_{\text{rot}} = \Delta t_{\text{base}} \times F_{\text{rot}}$ [S1, unofficial].

**Parameters and Typical Values:**
Based on the default configuration in the source [S1, unofficial]:
*   `thresholdHighPercent`: 100 [S1, unofficial]
*   `thresholdMidPercent`: 90 [S1, unofficial]
*   `highGpu` tier: `rotateSampleDistanceFactor` = 2, `sampleDistanceMultiplier` = 1 [S1, unofficial]
*   `midGpu` tier: `rotateSampleDistanceFactor` = 2, `sampleDistanceMultiplier` = 2 [S1, unofficial]
*   `lowGpu` tier: `rotateSampleDistanceFactor` = 3, `sampleDistanceMultiplier` = 2 [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_gpu_adaptive_downsampling(config, gpu_score):
    threshold_high = config['thresholdHighPercent']
    threshold_mid = config['thresholdMidPercent']
    
    if gpu_score >= threshold_high:
        tier = config['highGpu']
    elif gpu_score >= threshold_mid:
        tier = config['midGpu']
    else:
        tier = config['lowGpu']
        
    rotate_factor = tier['rotateSampleDistanceFactor']
    static_multiplier = tier['sampleDistanceMultiplier']
    
    return rotate_factor, static_multiplier

def apply_downsampling(base_step_size, is_rotating, config, gpu_score):
    rotate_factor, static_multiplier = initialize_gpu_adaptive_downsampling(config, gpu_score)
    
    if is_rotating:
        return base_step_size * rotate_factor
    else:
        return base_step_size * static_multiplier
```

**Edge Cases and Pitfalls:**
*   **Score Calculation:** The method relies on a one-time GPU performance test. The exact algorithm for deriving the percentage score $S$ is not specified in the sources [S1, unofficial]. Implementers must define this metric, ensuring it is consistent across runs [G].
*   **Threshold Boundaries:** The thresholds are inclusive/exclusive as defined in the classification step [S1, unofficial]. Note that `thresholdHighPercent` is 100, meaning only a perfect score qualifies for `highGpu` in the default config [S1, unofficial].
*   **Static vs. Dynamic:** The method does not adjust multipliers during the frame; it selects them once at initialization [S1, unofficial]. If GPU load changes significantly due to other processes, this method will not adapt until the next initialization/restart [G].

## Subtopics

### Volume Decimation
Reduces the voxel count of the volume dataset itself when it exceeds a threshold (`volumeAutoDecimationThreshold`), rather than adjusting sampling density [S1, unofficial]. It sets apart from this method by modifying the dataset geometry instead of the ray marching step size [G]. Chosen when dataset size exceeds memory or rendering limits [G]. [Volume Decimation](volume-decimation.md)

### Frame Rate Targeting
Adjusts sampling based on real-time frame time budgets to maintain a target FPS, offering dynamic adaptation compared to the static tier selection of this method [G]. It sets apart by reacting to per-frame performance metrics rather than a one-time hardware benchmark [G]. Chosen when frame rate consistency is prioritized over hardware-specific static configuration [G]. [VTK Frame Rate Targeting & Adaptive Sampling](12375-vtk-frame-rate-targeting-adaptive-sampling.md)

## Operating characteristics
*   **Time Complexity:** $O(1)$ for the classification and multiplier selection [G]. The GPU test is $O(1)$ relative to the rendering loop but may have a non-negligible one-time cost at initialization [G].
*   **Memory Complexity:** $O(1)$ for storing the configuration and multipliers [G].
*   **Performance:** Reduces GPU load by increasing sample distances (decreasing sampling density) on lower-tier GPUs [S1, unofficial]. The default configuration suggests a 2x to 3x increase in sample distance for mid/low GPUs during rotation, and 2x during static rendering for mid/low GPUs [S1, unofficial].
*   **Strengths:** Simple to implement; no runtime overhead for performance monitoring; predictable behavior based on hardware [G].
*   **Limitations:** Static adaptation; does not account for scene complexity changes within a session; relies on an external GPU benchmark [G].
*   **When to use:** When hardware heterogeneity is high and a simple, static configuration per hardware tier is sufficient [G].
*   **When not to use:** When scene complexity varies significantly within a single session or when real-time adaptation to frame rate drops is required [G].

## Background
This method originates from the OHIF Viewer project, specifically introduced in the `feat/decimated loading` pull request [S1, unofficial]. It is part of a broader effort to improve performance for large volume datasets by combining volume decimation (reducing dataset size) with adaptive sampling (reducing rendering cost) [S1, unofficial]. The approach reflects a common strategy in medical imaging viewers to accommodate a wide range of client hardware capabilities [G].

## Sources
[S1] feat/decimated loading, https://github.com/OHIF/Viewers/pull/6034, fetched 2026-10-27 (unofficial)
