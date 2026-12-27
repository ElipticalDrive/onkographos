# PseudoSeparable Cross Bilateral Filter

Also called: AOHorizontalH, AOHorizontalL, AOHorizontalM, AOVerticalH, AOVerticalL, AOVerticalM

## Overview
The PseudoSeparable Cross Bilateral Filter is a screen-space post-processing technique used to smooth ambient occlusion (AO) data while preserving geometric edges [S1, unofficial]. It approximates a non-separable bilateral filter by executing two sequential passes (horizontal and vertical), leveraging precomputed depth and normal information to weight neighboring pixels [S1, unofficial]. It is distinguished from standard separable blurs by its use of geometric consistency (depth and normal similarity) to prevent AO bleeding across object boundaries, and from joint upsampling methods by operating directly on the high-resolution AO buffer rather than resampling from a low-resolution map [S1, unofficial].

## How it works
The method operates on a tile-based GPU shader model, using shared memory to optimize memory bandwidth for the bilateral kernel [S1, unofficial]. It processes the AO buffer in two distinct passes: one horizontal and one vertical [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** Ambient Occlusion buffer (float4, containing AO value and potentially alpha) [S1, unofficial]. Normal buffer (float3) [S1, unofficial]. Depth/Trace Distance buffer (float) [S1, unofficial].
*   **Outputs:** Filtered Ambient Occlusion buffer (float4) [S1, unofficial].

### Data Structures
The implementation relies on a specific shared memory layout to store neighbor data for the current thread group [S1, unofficial].

**BilateralData Struct:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct BilateralData {
    float4 Ao;      // Ambient Occlusion value [S1, unofficial]
    float3 Normal;  // Surface normal [S1, unofficial]
    float TraceDistance; // Depth/Distance from camera [S1, unofficial]
};
```

**Shared Memory Array (`gsBilateralData`):**
*   **Type:** `BilateralData` array [S1, unofficial].
*   **Size:** $(2 \times \text{FilterSize}) + \text{ThreadLength}$ [S1, unofficial].
*   **ThreadLength:** Equal to `ThreadsX` for horizontal passes, `ThreadsY` for vertical passes [S1, unofficial].
*   **Indexing:** The center pixel for a thread with global ID `gtid` is stored at `PAD(gtid.xy)` [S1, unofficial].
*   **Padding Function:** `PAD(xy) = CASTDIR(xy) + FilterSize` [S1, unofficial]. `CASTDIR` maps the thread's local coordinate to the start of its allocated slot in the shared array [S1, unofficial].

**Precomputed Weights (`discreteWeights`):**
*   **Type:** `float` array [S1, unofficial].
*   **Size:** 15 elements (indices 0 to 14) [S1, unofficial].
*   **Content:** Kernel weights corresponding to distance $i$ from the center [S1, unofficial]. Index 0 is the center weight [S1, unofficial].

### Parameters
*   **FilterSize:** The radius of the filter kernel on each side of the center pixel [S1, unofficial]. Value: 14 [S1, unofficial].
*   **epsilon:** Small constant to prevent division by zero in depth weighting [S1, unofficial]. Value: 0.001 [S1, unofficial].
*   **RangeSigma:** Declared in source but not used in the visible implementation [S1, unofficial].

### Algorithm Steps
1.  **Load Center Data:** The thread loads the center pixel's AO, Normal, and TraceDistance from the input textures using point sampling with clamping (`sampler_point_clamp`) [S1, unofficial].
2.  **Store Center in Shared Memory:** Store the center data in shared memory at the padded index `PAD(gtid.xy)` [S1, unofficial].
3.  **Load Lower Neighbors:** Load neighbors at offsets $1$ to $\text{FilterSize}$ below the center using `uv - (i * uvstep)` [S1, unofficial].
4.  **Load Upper Neighbors:** Load neighbors at offsets $1$ to $\text{FilterSize}$ above the center using `uv + (i * uvstep)` [S1, unofficial].
5.  **Synchronize:** Ensure all threads in the group have finished writing to shared memory [S1, unofficial].
6.  **Initialize Accumulators:** Start with the center pixel's contribution, weighted by the center kernel weight `discreteWeights[0]` [S1, unofficial].
7.  **Compute Bilateral Weights and Accumulate:** Iterate through the kernel radius $i$ from 1 to $\text{FilterSize}$ [S1, unofficial]. For each $i$, process both the lower ($-1$) and upper ($+1$) neighbors [S1, unofficial]. Calculate depth weight, normal weight, and combined weight, then accumulate the weighted AO and total weight [S1, unofficial].
8.  **Normalize and Write:** Divide the accumulated AO by the total weight and write to the output buffer [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: ao_buffer, normal_buffer, depth_buffer, ao_target, gtid (thread ID), uv, uvstep
# Constants: FilterSize = 14, epsilon = 0.001, discreteWeights (array of 15 floats) [S1, unofficial]
# Shared memory array: gsBilateralData of size (2 * FilterSize) + ThreadLength [S1, unofficial]

# 1. Load center pixel data [S1, unofficial]
centerAo = texture_load(ao_buffer, uv)
centerNormal = texture_load(normal_buffer, uv)
centerTraceDistance = texture_load(depth_buffer, uv)

# 2. Store center data in shared memory at index PAD(gtid.xy) [S1, unofficial]
# PAD(xy) = CASTDIR(xy) + FilterSize, where CASTDIR maps local thread coordinate to shared array start [S1, unofficial]
gsBilateralData[PAD(gtid)] = (centerAo, centerNormal, centerTraceDistance)

# 3. Load lower neighbors (indices 1 to FilterSize) [S1, unofficial]
for i in range(1, FilterSize + 1):
    neighborUv = uv - (i * uvstep)
    neighborAo = texture_load(ao_buffer, neighborUv)
    neighborNormal = texture_load(normal_buffer, neighborUv)
    neighborDepth = texture_load(depth_buffer, neighborUv)
    gsBilateralData[PAD(gtid) - i] = (neighborAo, neighborNormal, neighborDepth)

# 4. Load upper neighbors (indices 1 to FilterSize) [S1, unofficial]
for i in range(1, FilterSize + 1):
    neighborUv = uv + (i * uvstep)
    neighborAo = texture_load(ao_buffer, neighborUv)
    neighborNormal = texture_load(normal_buffer, neighborUv)
    neighborDepth = texture_load(depth_buffer, neighborUv)
    gsBilateralData[PAD(gtid) + i] = (neighborAo, neighborNormal, neighborDepth)

# 5. Synchronize all threads in the group [S1, unofficial]
# (Standard GPU barrier: thread_barrier())

# 6. Initialize filtered AO and total weight with center pixel data multiplied by discreteWeights[0] [S1, unofficial]
filteredAo = centerAo * discreteWeights[0]
totalWeight = discreteWeights[0]

# 7. Loop i from 1 to FilterSize. For each i, iterate sign from -1 to 1 (step 2) [S1, unofficial]
for i in range(1, FilterSize + 1):
    for sign in [-1, 1]:
        neighborIndex = PAD(gtid) + sign * i
        bAo, bNormal, bDepth = gsBilateralData[neighborIndex]

        # Depth weight: 1.0 / (epsilon + centerData.TraceDistance * 0.01 + |centerData.TraceDistance - bData.TraceDistance|) [S1, unofficial]
        depthWeight = 1.0 / (epsilon + centerTraceDistance * 0.01 + abs(centerTraceDistance - bDepth))

        # Normal weight: |dot(centerData.Normal, bData.Normal)|^32 [S1, unofficial]
        normalWeight = pow(abs(dot(centerNormal, bNormal)), 32)

        # Combined weight: discreteWeights[i] * depthWeight * normalWeight [S1, unofficial]
        combinedWeight = discreteWeights[i] * depthWeight * normalWeight

        filteredAo += bAo * combinedWeight
        totalWeight += combinedWeight

# 8. Normalize filtered AO by dividing by total weight [S1, unofficial]
finalAo = filteredAo / totalWeight

# 9. Write result to AmbientOcclusionTarget [S1, unofficial]
texture_store(ao_target, uv, finalAo)
```

### Formulas
The bilateral weight is composed of a spatial kernel weight, a depth weight, and a normal weight [S1, unofficial].

**Depth Weight:**
$$ w_d = \frac{1}{\epsilon + d_c \cdot 0.01 + |d_c - d_b|} $$
Where:
*   $d_c$: Center pixel TraceDistance [S1, unofficial].
*   $d_b$: Neighbor pixel TraceDistance [S1, unofficial].
*   $\epsilon$: 0.001 [S1, unofficial].
*   $0.01$: Arbitrary linear factor scaling the center depth [S1, unofficial].

**Normal Weight:**
$$ w_n = |\mathbf{n}_c \cdot \mathbf{n}_b|^{32} $$
Where:
*   $\mathbf{n}_c$: Center pixel Normal [S1, unofficial].
*   $\mathbf{n}_b$: Neighbor pixel Normal [S1, unofficial].

**Combined Weight:**
$$ w_{combined} = w_{kernel}[i] \cdot w_d \cdot w_n $$

**Filtered Output:**
$$ AO_{out} = \frac{\sum_{i} AO_{neighbor} \cdot w_{combined}}{\sum_{i} w_{combined}} $$

### Edge Cases and Pitfalls
*   **Boundary Handling:** The implementation uses `sampler_point_clamp` for neighbor sampling [S1, unofficial]. This clamps UV coordinates to the texture edges, potentially causing artifacts at screen boundaries where neighbors are assumed to be identical to the edge pixel [S1, unofficial].
*   **Arbitrary Depth Factor:** The term $d_c \cdot 0.01$ in the depth weight denominator is an arbitrary linear factor with no theoretical basis provided in the source, potentially affecting depth sensitivity consistency across different scene scales [S1, unofficial].
*   **Unused Parameter:** `RangeSigma` is declared but not utilized, suggesting incomplete parameterization or a copy-paste artifact from a standard bilateral filter implementation [S1, unofficial].

## Subtopics

### Bilateral AO Map Filtering
An optimization strategy that generates a low-resolution AO map (typically 4x smaller than screen resolution) and uses joint bilateral upsampling to resample it to screen resolution while filtering noise [S2]. It approximates the non-separable bilateral filter in two passes (horizontal and vertical) to improve frame rate [S2]. The filter kernel is defined over object-space entities (position and normal) to avoid AO bleeding between distant objects projected closely in image space [S2]. The range weight $w_r$ is composed of normal similarity $w_n$, position similarity $w_p$, and AO value similarity $w_h$ [S2]. The formula for the filtered AO at pixel $x$ is:
$$ h_{m \times m}(x) = \frac{\sum_{y \in Q} w_d(x, y) w_r(x, y) h_0(y/k)}{\sum_{y \in Q} w_d(x, y) w_r(x, y)} $$
where $Q$ is the set of pixels in an $m \times m$ square centered on $x$, $h_0$ is the low-resolution AO map, and $k$ is the scale ratio [S2]. This method is chosen when performance is critical and the AO map generation is the bottleneck, as it reduces the number of rays and steps required during the initial sampling phase [S2].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot R)$, where $N$ is the number of pixels and $R$ is the filter radius (FilterSize) [S1, unofficial]. The pseudo-separable approach reduces the constant factor by splitting the 2D kernel into two 1D passes [S1, unofficial].
*   **Memory Complexity:** $O(R \cdot T)$ for shared memory, where $T$ is the thread group size (ThreadsX or ThreadsY) [S1, unofficial]. The shared memory array size is $(2 \cdot \text{FilterSize}) + T$ [S1, unofficial].
*   **Performance:** The implementation was tested on an NVIDIA 9600GT with an Intel Core2Quad Q6600 [S2]. The pseudo-separable approximation significantly improves frame rate compared to a full non-separable bilateral filter [S2].
*   **Strengths:** Preserves edges defined by depth and normal discontinuities, preventing AO bleeding [S1, unofficial]. Efficient due to shared memory usage and separable approximation [S1, unofficial].
*   **Limitations:** Sensitive to the arbitrary depth scaling factor [S1, unofficial]. Boundary handling via clamping may produce artifacts [S1, unofficial]. The method is specific to AO smoothing and not a general-purpose image filter [S1, unofficial].

## Background
The PseudoSeparable Cross Bilateral Filter is derived from techniques used in Hybrid Ambient Occlusion (HAO) rendering [S2]. The broader concept of using bilateral filtering for AO smoothing and upsampling was introduced in the context of HAO by the Eurographics Association in 2009 [S2]. The use of joint bilateral upsampling for AO maps was inspired by Kopf et al. [KCLU07] and builds upon the bilateral filtering course by Paris et al. [PKTD08] [S2].

## Sources
[S1] SphereTracing, https://github.com/nicoell/SphereTracing, fetched 2026-10-26 (unofficial)
[S2] Hybrid Ambient Occlusion, https://doi.org/10.2312/ega.20091008.051-057, fetched 2026-11-03
