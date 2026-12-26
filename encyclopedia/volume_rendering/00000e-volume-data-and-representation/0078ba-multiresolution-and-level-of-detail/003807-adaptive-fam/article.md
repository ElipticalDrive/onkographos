# Adaptive-FAM

Also called: Adaptive Functional Approximation Multi-resolution, Adaptive functional approximation multi-resolution encoding, Adaptive-FAM Encoding Pipeline [S1, unofficial]

## Overview
Adaptive-FAM is a multi-resolution encoding pipeline designed for the interactive, out-of-core visualization of large-scale volumetric datasets [S1, unofficial]. It partitions input data into blocks, downsamples them into micro-blocks, and encodes each micro-block into a compact micro-model using functional approximation with dynamically optimized Normalized Control Points (NCPs) [S1, unofficial]. Unlike traditional volume compressors like ZFP or SZ3, Adaptive-FAM avoids decompression overhead by storing directly queryable micro-models [S1, unofficial]. It is specifically optimized to reduce caching time and input latency in out-of-core rendering frameworks [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset of resolution $n^3$ [S1, unofficial].
*   **Output:** A collection of micro-models, one for each micro-block across all Levels of Detail (LOD), optimized for a specified error bound [S1, unofficial].

**Data Structures:**
*   **Micro-block:** A downsampled sub-region of the original data partition [S1, unofficial].
*   **Micro-model:** A functional approximation representation of a micro-block defined by a set of Normalized Control Points (NCPs) [S1, unofficial].
*   **Error Map:** A lookup structure mapping each valid NCP value in the range $[\text{degree} + 1, n]$ to its corresponding reconstruction error for a specific micro-block [S1, unofficial].

**Numbered Steps:**
1.  Partition the input 3D dataset of resolution $n^3$ into blocks for each LOD level [S1, unofficial].
2.  Ensure C0 continuity by sharing exactly one sample point on the boundary in each x, y, and z direction between neighboring blocks [S1, unofficial].
3.  Downsample each partitioned block into micro-blocks according to the resolution requirement of each LOD [S1, unofficial].
4.  Encode each micro-block into a micro-model using the adaptive encoding pipeline that incorporates in-level and cross-level adaptive strategies [S1, unofficial].

**Formulas:**
The optimal NCP count $NCP^*$ for a required error bound $e$ is determined by:
$$ NCP^* = \arg \min_{k \in [\text{degree}+1, n]} \{ k \mid \text{Error}(k) < e \} $$
where $\text{Error}(k)$ is the reconstruction error of the functional approximation model using $k$ NCPs, $\text{degree}$ is the basis function degree, and $n$ is the micro-block resolution [S1, unofficial].

**Parameters:**
*   **Error Bound ($e$):** The maximum allowable reconstruction error for a micro-block [S1, unofficial].
*   **NCP Range:** Valid NCP values are integers in the range $[\text{degree} + 1, n]$ [S1, unofficial].
*   **Sample Distance:** Used for quality evaluation (e.g., 0.000025) [S1, unofficial].
*   **Cache Size:** Fixed at 200 micro-blocks for the rendering pipeline [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Highly Dynamic Data:** The benefit of Adaptive-FAM's encoding time reduction is reduced when input dataset values are highly dynamic throughout the entire volumetric space [S1, unofficial].
*   **Aggressive Compression:** When the average compression ratio exceeds 40, Adaptive-FAM's rendering accuracy falls behind traditional compressors like SZ3 and TTHRESH [S1, unofficial].
*   **Boundary Artifacts:** Unlike traditional compressors (ZFP, SZ3), Adaptive-FAM avoids boundary artifacts because it explicitly shares boundary samples for C0 continuity rather than relying on inaccurate reconstruction [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_encode_micro_block(micro_block_data, degree, error_bound):
    """
    Encodes a micro-block into a micro-model using adaptive NCP selection.
    
    Args:
        micro_block_data: 3D array of voxel values for the micro-block.
        degree: Degree of the functional approximation basis.
        error_bound: Maximum allowable reconstruction error (e).
        
    Returns:
        micro_model: The encoded micro-model (represented by NCPs).
        ncp_count: The number of NCPs used.
    """
    n = micro_block_data.shape[0]
    valid_ncp_range = range(degree + 1, n + 1)
    error_map = {}
    
    # In-level adaptive encoding: exhaustive search for optimal NCP
    for k in valid_ncp_range:
        # [G] Standard functional approximation basis evaluation (e.g., tensor-product B-splines) with k control points
        approximation = evaluate_basis(micro_block_data, k, degree)  # [G] Standard basis evaluation
        # [G] Calculate reconstruction error (MSE) between original data and approximation
        error = sum((v - a)**2 for v, a in zip(micro_block_data.flatten(), approximation)) / len(micro_block_data)
        error_map[k] = error
        
    # Find optimal NCP* that satisfies error bound with minimum count
    ncp_star = None
    for k in sorted(error_map.keys()):
        if error_map[k] < error_bound:
            ncp_star = k
            break
            
    if ncp_star is None:
        ncp_star = degree + 1  # [G] Fallback to minimum valid NCP
        
    # [G] Standard micro-model construction using ncp_star control points
    micro_model = construct_micro_model(micro_block_data, ncp_star, degree)  # [G] Standard model serialization
    return micro_model, ncp_star
```

## Subtopics

### [Out-of-Core GPU-Accelerated Multi-Resolution Rendering Framework](8169-out-of-core-gpu-accelerated-multi-resolution-rendering-frame.md)
An out-of-core rendering pipeline that utilizes Adaptive-FAM's micro-models to enable multi-resolution visualization. It manages data movement between storage, RAM, and GPU VRAM, using prefetching algorithms to reduce cache miss rates.

## Operating characteristics
**Time and Memory Complexity:**
*   **Encoding Time:** Adaptive-FAM is significantly faster than the baseline FAM method [S1, unofficial]. On the Branch dataset, FAM took 18.29 hours while Adaptive-FAM took 2.26 hours [S1, unofficial]. On the Rotstrat dataset, FAM took 292.68 hours while Adaptive-FAM took 172.16 hours [S1, unofficial].
*   **Model Size:** Adaptive-FAM produces much smaller models than FAM [S1, unofficial]. For the ML dataset, FAM required 7.7GB while Adaptive-FAM required 232MB [S1, unofficial].
*   **Caching Time:** Due to smaller model sizes, Adaptive-FAM has significantly shorter caching times than FAM and traditional compressors, which is the primary bottleneck in out-of-core rendering [S1, unofficial].
*   **Rendering Time:** Rendering time is faster than FAM due to fewer average NCPs [S1, unofficial]. Querying time grows sub-linearly with NCP [S1, unofficial].

**Measured Performance:**
*   **Hardware:** Tested on NVIDIA GTX 1080 Ti GPU (8GB VRAM), Intel Core i7-7700K CPU, 16GB DDR4 RAM, 4TB HDD (5400 RPM) [S1, unofficial].
*   **Compression Ratios:** Typical compression ratios range from 15.71 to 35.31 for the tested datasets [S1, unofficial].
*   **Accuracy:** Adaptive-FAM achieves similar rendering accuracy to FAM [S1, unofficial]. It produces fewer artifacts than ZFP, SZ3, and TTHRESH at similar compression ratios (~20) [S1, unofficial]. It provides the best rendering accuracy when the average compression ratio is less than 40 [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:**
    *   Significantly reduced input latency due to smaller model sizes and no decompression overhead [S1, unofficial].
    *   Better cache miss rate reduction with prefetching algorithms compared to FAM [S1, unofficial].
    *   Avoids boundary artifacts common in other compressors [S1, unofficial].
    *   Faster than Down Sampling (DS) for large-scale datasets except on the Flame dataset [S1, unofficial].
*   **Limitations:**
    *   Accuracy degrades compared to SZ3/TTHRESH at compression ratios > 40 [S1, unofficial].
    *   Encoding time benefits diminish for highly dynamic data [S1, unofficial].
    *   DS is slightly faster on the Flame dataset [S1, unofficial].

**When to Use:**
*   Use Adaptive-FAM for interactive, out-of-core visualization of large-scale volumetric datasets where input latency and caching time are critical bottlenecks [S1, unofficial].
*   Use when compression ratios are moderate (< 40) and high rendering accuracy is required without boundary artifacts [S1, unofficial].

**When Not to Use:**
*   Avoid if extremely high compression ratios (> 40) are required and maximum accuracy is prioritized over latency [S1, unofficial].
*   Avoid if the dataset is highly dynamic throughout the entire volume, as encoding benefits are reduced [S1, unofficial].

## Background
Adaptive-FAM was proposed to address the impractical encoding times of traditional Functional Approximation Multi-resolution (FAM) methods for large-scale datasets [S1, unofficial]. It builds on the FAM representation but introduces adaptive encoding to dynamically compress micro-blocks based on their content [S1, unofficial]. The method is designed to integrate with GPU-accelerated out-of-core rendering frameworks to improve input latency [S1, unofficial].

## Sources
[S1] Adaptive Multi-Resolution Encoding for Interactive Large-Scale Volume ..., https://www.researchgate.net/publication/383700795_Adaptive_Multi-Resolution_Encoding_for_Interactive_Large-Scale_Volume_Visualization_through_Functional_Approximation, fetched 2026-10-30 (unofficial)
