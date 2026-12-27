# Texture-based Transfer Function

Also called: Texture-based TF, tbTF

## Overview
The Texture-based Transfer Function (tbTF) classifies volume data by analyzing local textural properties rather than just scalar intensity or gradient magnitude [S1]. It distinguishes features based on their texture statistics, mapping 20 specific texture metrics to color and opacity [S1]. Unlike sibling methods that rely on simple geometric or intensity-based metrics, tbTF requires significant preprocessing to compute these statistics, making it computationally expensive and generally unsuitable for real-time rendering without optimization [S1].

## How it works
### Inputs and Outputs
*   **Input:** A 3D scalar volume $V$.
*   **Output:** A classification result (color and opacity) for each sample point, typically stored in a label volume or derived from a 2D lookup table (LUT) [S1].

### Data Structures
The method requires extensive preprocessing data structures [S1]:
1.  **Metric Volumes:** 20 separate 3D volumes, one for each statistical metric (6 first-order, 7 second-order, 7 run-length) [S1].
2.  **GLCM Volume:** A volume storing Gray Level Co-occurrence Matrix statistics [S1].
3.  **Run-Length Volume:** A volume storing run-length matrix statistics [S1].
4.  **2D Look-up Table:** Used for mapping the final metric combinations to optical properties [S1].
5.  **Label Volume:** An optional 3D volume storing classification labels, used during rendering to reduce texture lookups [S1].

### Steps
1.  **Preprocessing (Metric Computation):** Compute the 20 texture metrics for the input volume [S1].
    *   This step generates up to 20 metric volumes [S1].
    *   Two additional volumes are generated for GLCM and run-length matrices [S1].
    *   *Note:* Texture analysis does not require full volume resolution; lower resolution can be used to trade precision for speed [S1].
2.  **Specification (Mapping Metrics to Optical Properties):** Choose one of the following specification modes [S1]:
    *   **Fully Automatic:** Uses clustering to recognize structures. The user provides only the number of structures [S1].
    *   **Semi-Automatic (Manual Weighting):** The user manually weights individual statistics [S1].
    *   **Semi-Automatic (Two Structures):** The user specifies two structures to be distinguished [S1].
    *   **Semi-Automatic (Single Structure):** The user marks a single structure to be separated from the rest [S1].
3.  **Rendering:**
    *   If using labels (from automatic or semi-automatic specification), perform 2 texture lookups per sample (data + label) [S1].
    *   If using raw metrics, perform 21 texture lookups per sample (data + 20 metrics) [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_based_transfer_function(volume, method="semi-automatic", num_structures=None):
    """
    volume: 3D numpy array of scalar values
    method: 'automatic' or 'semi-automatic'
    num_structures: int, required if method is 'automatic'
    """
    # Step 1: Preprocessing - Compute 20 texture metrics
    # Generates 20 metric volumes, 1 GLCM volume, 1 run-length volume
    metric_volumes = compute_texture_metrics(volume)
    
    # Step 2: Specification
    if method == "automatic":
        # Clustering-based classification
        # User input: num_structures
        labels = cluster_structures(metric_volumes, num_structures)
        label_volume = create_label_volume(labels)
        lookup_mode = "label"
    else:
        # Semi-automatic: Manual weighting or specific structure selection
        # User defines weights or target structures
        weights = get_user_weights() # Implementation detail not specified in sources
        metric_volume = combine_metrics(metric_volumes, weights)
        lookup_mode = "metrics"
        
    # Step 3: Rendering
    # Optical properties are determined by the lookup mode
    if lookup_mode == "label":
        # 2 lookups: data value and label
        color, opacity = lookup_label_and_data(volume, label_volume)
    else:
        # 21 lookups: data value and 20 metrics
        color, opacity = lookup_metrics_and_data(volume, metric_volumes)
        
    return color, opacity

def compute_texture_metrics(volume):
    """
    Computes 6 first-order, 7 second-order, and 7 run-length metrics.
    Returns a list of 20 metric volumes.
    """
    # Implementation of specific statistical metrics (e.g., GLCM, run-length)
    # Not detailed in sources, but requires 20 distinct volumes
    pass
```

### Parameters
*   **Number of Structures:** Integer, input for the fully automatic mode [S1].
*   **Metric Weights:** Floating-point values, input for semi-automatic manual weighting [S1].
*   **Resolution:** The resolution at which metrics are computed. Lower resolution trades precision for time [S1].

### Edge Cases and Pitfalls
*   **Noise Sensitivity:** Texture analysis is highly sensitive to noise; datasets must be very clean [S1].
*   **Automatic Mode Risks:** The fully automatic method is barely controllable, has poor ability to emphasize determined features, and carries a high risk of wrong results or misinterpretation [S1].
*   **Complexity:** Computing metrics and clustering is very expensive, leading to high preprocessing times and memory consumption [S1].

## Subtopics

### Texture-based Transfer Function (Convolutional Extractor)
A method that represents a transfer function as a raw discretized texture $T$, processed by a 1D convolutional extractor to produce a fixed-length TF descriptor [S2]. It passes the TF texture through three Conv blocks, each consisting of a 1D convolution (stride=2), Mish activation, and instance normalization [S2]. After the three Conv blocks, Average Pooling reduces the $32 \times 512$ feature to a spatial resolution of 16 [S2]. The pooled feature is flattened and fed into a final MLP which outputs a TF descriptor of size 64 [S2]. This approach is used for deep learning-based TF manipulation rather than direct volume rendering classification [S2].

## Operating characteristics
*   **Time Complexity:** Very high preprocessing time due to the computation of 20 metrics and potential clustering [S1]. Real-time capability is generally No [S1].
*   **Memory Complexity:** Very high memory consumption during preprocessing (up to 20 metric volumes + GLCM + run-length volumes) [S1]. During rendering, memory usage is comparable to other TFs if labels are used (1 additional label volume, not necessarily full size) [S1]. If metrics are used directly, memory and lookup costs are higher (21 lookups per sample) [S1].
*   **Strengths:** Can distinguish features based on texture, which intensity-based TFs cannot [S1].
*   **Limitations:** High computational cost, sensitivity to noise, poor controllability in automatic mode [S1].
*   **When to Use:** When texture is the primary distinguishing feature of the data and real-time performance is not critical [S1].
*   **When Not to Use:** When data is noisy, when real-time rendering is required, or when user control over feature emphasis is critical [S1].

## Background
The texture-based transfer function was introduced by [CR08] and is compared against other TF types (1D, gradient-based, curvature-based, size-based, distance-based) in a survey of transfer functions suitable for volume rendering [S1]. It is particularly relevant in medical visualization where texture differences between tissues are significant [S1].

## Sources
[S1] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S2] Deep Volumetric Ambient Occlusion, https://arxiv.org/abs/2008.08345v2, fetched 2026-10-26
