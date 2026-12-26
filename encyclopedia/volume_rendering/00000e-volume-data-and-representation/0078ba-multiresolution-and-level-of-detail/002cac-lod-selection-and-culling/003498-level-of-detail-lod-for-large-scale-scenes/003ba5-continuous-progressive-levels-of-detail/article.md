# Continuous (Progressive) Levels of Detail

Also called: Progressive Levels of Detail

## Overview
Continuous (Progressive) Levels of Detail (LoD) generates a multi-resolution hierarchy for 3D data volumes by precomputing a continuous-resolution representation that allows smooth transitions between approximations rather than discrete jumps [S5, unofficial]. It balances rendering performance and visual quality by adjusting sampling resolution based on distance, importance, or time allotments [S1, unofficial][S3, unofficial]. Unlike static LOD systems that cause popping artifacts when switching between discrete levels, continuous LoD interpolates properties or counts for fine-grained control, at the cost of higher precomputation time and runtime overhead [S4, unofficial][S5, unofficial].

## How it works
The method constructs a hierarchy where every detail level is derived directly from the original high-resolution dataset, rather than from previously computed lower-resolution levels [S1, unofficial][S2, unofficial]. This approach prevents error propagation and accumulation associated with non-ideal filters [S1, unofficial][S2, unofficial].

### Inputs and Outputs
*   **Input:** A high-resolution 3D dataset (volume) [S1, unofficial][S2, unofficial].
*   **Output:** A continuous-resolution representation of the dataset that allows smooth transition between approximations [S5, unofficial].

### Data Structures
The hierarchy consists of datasets at varying resolutions derived directly from the original [S1, unofficial][S2, unofficial]. The sampling resolution does not need to be a power of two [S1, unofficial][S2, unofficial]. A continuous budget parameter $c$ controls the memory-quality tradeoff in Gaussian Splatting contexts [S6, unofficial]. Exact memory layout is Not given in the sources.

### Steps
1.  **Low-Pass Filtering:** Convolve the original dataset with a low-pass filter of an appropriate support size to eliminate high-frequency features [S1, unofficial][S2, unofficial].
2.  **Sampling:** Sample the filtered data into a lower-resolution dataset [S1, unofficial][S2, unofficial].
3.  **Direct Derivation:** Repeat steps 1 and 2 for each target level, but always convolve the *original* dataset with the filter corresponding to the target resolution, never the previous level [S1, unofficial][S2, unofficial].
4.  **Mapping:** Establish a direct correspondence between the filter support size and the resulting resolution to construct the hierarchical representation [S2, unofficial].
5.  **Interpolation (Runtime):** During rendering, interpolate between precomputed levels or adjust a continuous budget parameter to select the appropriate detail level based on distance, importance, or time budget [S3, unofficial][S4, unofficial][S5, unofficial].

### Formulas and Parameters
*   **Filter Support vs. Resolution:** Let $S$ be the filter support size and $R$ be the resulting resolution. The hierarchy is constructed such that $R = f(S)$, where $f$ is a direct mapping [S2, unofficial].
*   **Continuous Budget Parameter ($c$):** A continuous budget parameter used to sweep a memory-quality curve, allowing the same model to be rendered at different LOD levels without retraining [S6, unofficial].
*   **Typical Values:** $c=4$ is lossless; at ~20.8 dB operating point, the method costs 110.6 MB against 1926 MB full resolution (17× reduction) [S6, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_continuous_lod(original_dataset, target_resolutions):
    """
    Builds a continuous LOD hierarchy by convolving the original dataset
    with low-pass filters of varying support for each target resolution.
    """
    hierarchy = {}
    for res in target_resolutions:
        # Map resolution to filter support size
        # [G] Standard downsampling: support radius scales inversely with resolution
        filter_support = original_dataset.width / res
        
        # Convolve the ORIGINAL dataset with the low-pass filter
        # This avoids error accumulation from previous levels [S1, unofficial][S2, unofficial]
        filtered_data = low_pass_convolve(original_dataset, filter_support)
        
        # Sample the filtered data into the target resolution grid
        sampled_data = grid_sample(filtered_data, res)
        
        hierarchy[res] = sampled_data
    return hierarchy

def low_pass_convolve(data, support_size):
    # [G] Standard 3D convolution with a box or Gaussian kernel of the given support
    kernel = create_box_kernel(support_size)
    return convolve_3d(data, kernel)

def grid_sample(data, resolution):
    # [G] Downsample by averaging values over spatial blocks matching the target resolution
    block_dim = data.width / resolution
    return average_downsample(data, block_dim)
```

### Edge Cases and Pitfalls
*   **Error Accumulation:** Unlike 3D mipmap approaches, this method does not accumulate errors from non-ideal filters because each level is derived directly from the original dataset [S1, unofficial][S2, unofficial].
*   **Resolution Granularity:** The resolution difference between adjacent levels is small, ensuring that quality changes are not significant [S2, unofficial].
*   **Precomputation Cost:** Continuous LOD takes longer to compute and has higher runtime overhead than static LODs [S5, unofficial].
*   **Memory Usage:** Not given in the sources.

## Subtopics

### Continuous LOD Parameter (c)
A continuous budget parameter used to sweep a memory-quality curve, allowing the same model to be rendered at different LOD levels without retraining [S6, unofficial]. Across the full ladder, a single model sweeps a continuous memory-quality curve; re-rendering through the GPS renderer reproduces it within 0.5 dB [S6, unofficial]. At ~20.8 dB operating point, the method costs 110.6 MB against GPS's full 1926 MB (17× reduction) [S6, unofficial]. $c=4$ is lossless under both renderers [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Runtime overhead is higher than static LODs due to interpolation or parameter selection [S5, unofficial].
*   **Memory Complexity:** Requires storing multiple resolutions or a parametric model. However, it allows for significant memory reduction (e.g., 17×) compared to full resolution by selecting lower detail levels [S6, unofficial].
*   **Performance:** Produces images with higher fidelity for a given polygon budget or memory constraint compared to static LODs [S5, unofficial]. Smooth transitions eliminate popping artifacts [S4, unofficial].
*   **Strengths:** Smooth quality transitions, no error accumulation, flexible resolution (not power-of-two), fine-grained control [S1, unofficial][S2, unofficial][S4, unofficial][S5, unofficial].
*   **Limitations:** Higher precomputation time, higher runtime overhead, potentially complex interpolation logic [S4, unofficial][S5, unofficial].

## Background
The concept of hierarchical level-of-detail representation for volume rendering was introduced in the context of time-critical volume rendering, where multi-resolution hierarchies are generated to allow fallback to lower resolutions if rendering time exceeds an allotment [S1, unofficial][S2, unofficial]. The specific technique of convolving the original dataset with low-pass filters to create each level, rather than using mipmap-like approaches, was proposed to prevent error propagation [S1, unofficial][S2, unofficial]. The term "continuous" or "progressive" LoD is used in broader computer graphics literature to describe systems that precompute a continuous-resolution representation for smooth transitions [S5, unofficial]. More recently, the concept has been applied to Gaussian Splatting, where a continuous budget parameter allows for fine-grained control over the number of Gaussians and memory usage [S4, unofficial][S6, unofficial].

## Sources
[S1] Time-Critical Volume Rendering, https://ntrs.nasa.gov/api/citations/19990040407/downloads/19990040407.pdf, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19990040407: Time-Critical Volume Rendering, https://archive.org/details/NASA_NTRS_Archive_19990040407, fetched 2026-10-26 (unofficial)
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S4] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
[S5] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
[S6] Budgeted-GS: Real-Time Large-Scale Gaussian Splatting via Factoring LOD, https://arxiv.org/abs/2610.03162, fetched 2026-10-29 (unofficial)
