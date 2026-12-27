# Temporal Axis Resolution Adjustment

Also called: Time Normalization Range Adjustment

## Overview
Temporal Axis Resolution Adjustment reduces the temporal axis resolution of K-Planes feature grids by narrowing the time normalization range to $[-0.8, 0.8]$ [S1]. This technique accommodates camera-specific time offsets in unsynchronized video data without degrading rendering performance [S1]. It modifies the coordinate normalization function for the temporal axis to prevent offset values from deviating outside the learned feature planes [S1].

## How it works
**Inputs and Outputs:**
- Input: A K-Planes feature grid initialized with a standard temporal normalization range of $[-1.0, 1.0]$ [S1].
- Input: Base time $t$ and camera-specific time offsets $\delta_k$ for each camera $k$ [S1].
- Output: Adjusted temporal coordinates mapped to $[-1, 1]$ using the narrowed range $[-0.8, 0.8]$ for grid sampling [S1].

**Data Structures:**
- The method modifies the coordinate normalization function applied to the temporal axis of the K-Planes feature grid [S1].
- No new data structures or bit-packing schemes are introduced; the adjustment is purely a parameter change in the normalization step [S1].

**Steps:**
1. Compute the camera-specific offset time $t_k$ by adding the offset $\delta_k$ to the base time $t$ [S1].
2. Narrow the temporal normalization range from the standard $[-1.0, 1.0]$ to $[-0.8, 0.8]$ [S1].
3. Map the offset time $t_k$ to a normalized grid coordinate $t_{norm} \in [-1, 1]$ using the adjusted range [G].
4. Use $t_{norm}$ to index and sample features from the temporal axis of the K-Planes grid [S1].

**Formulas:**
- Offset time: $t_k = t + \delta_k$ [S1].
- Normalization: $t_{norm} = \frac{2(t_k - (-0.8))}{0.8 - (-0.8)} - 1 = \frac{t_k + 0.8}{0.8} - 1$, which linearly maps $[-0.8, 0.8]$ to $[-1, 1]$ [G].

**Parameters:**
- Time normalization range: $[-0.8, 0.8]$ [S1].
- Original range (for comparison): $[-1.0, 1.0]$ [S1].

**Edge Cases and Pitfalls:**
- Large camera-specific offsets $\delta_k$ are contained within the $[-0.8, 0.8]$ bounds, preventing out-of-bounds grid access or interpolation errors [S1].
- Narrowing the range effectively reduces the temporal resolution of the feature grid [S1].
- Empirical results confirm that this resolution reduction does not degrade overall rendering quality [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normalize_time(t, delta_k, range_min=-0.8, range_max=0.8):
    """
    Normalize base time t with camera-specific offset delta_k
    to the range [-0.8, 0.8] and map to [-1, 1] for K-Planes grid lookup.
    """
    t_k = t + delta_k
    # Linearly map t_k from [range_min, range_max] to [-1, 1]
    t_norm = 2.0 * (t_k - range_min) / (range_max - range_min) - 1.0
    return t_norm
```

## Subtopics

### Sync-K-Planes Training
Sync-K-Planes Training adapts K-Planes for unsynchronized video by incorporating camera-specific time offsets and the adjusted time normalization range [S1]. It is chosen when processing imperfectly synchronized datasets like the Plenoptic Video Dataset, where fast dynamic contents such as flames exhibit different visual appearances across cameras in the same frame [S1]. The training procedure supports two grid versions: hybrid and explicit [S1]. The hybrid version trains for 90,000 iterations, while the explicit version trains for 120,000 iterations [S1]. An ISG sampling strategy is applied for the first 50,000 iterations alongside the time offset, after which both versions switch to the IST sampling strategy [S1]. The batch size is fixed at 4,096 rays [S1]. The time offset learning rate is set to $0.1\times$ the K-Planes backbone learning rate [S1]. The time normalization range is constrained to $[-0.8, 0.8]$ to prevent $t_k = t + \delta_k$ from deviating from the feature planes [S1]. On the flame salmon scene, the hybrid version renders in 15.2 minutes, trains in 2.0 hours, and uses 27.0 M parameters [S1]. The explicit version renders in 22.0 minutes, trains in 3.8 hours, and uses 50.7 M parameters [S1].

## Operating characteristics
**Time and Memory Complexity:**
- The method introduces negligible or tolerable differences in rendering and training time compared to baseline K-Planes [S1].
- On the flame salmon scene, the hybrid variant requires 27.0 M parameters, while the explicit variant requires 50.7 M parameters [S1].

**Measured Performance:**
- On the flame salmon scene, narrowing the normalization range to $[-0.8, 0.8]$ does not harm overall performance [S1].
- Sync-K-Planes hybrid PSNR remains stable between 28.56 and 28.95 [S1].
- Increasing the temporal-axis resolution back to the original settings yields similar performance metrics, confirming the adjustment's robustness [S1].

**Strengths and Limitations:**
- Strength: Effectively handles unsynchronized video data by accommodating camera-specific time offsets [S1].
- Strength: Maintains high rendering quality (PSNR, SSIM, LPIPS) despite the reduced temporal resolution [S1].
- Limitation: Not given in the sources.

**When to Use:**
- Use when training K-Planes on unsynchronized video data where camera-specific time offsets are present [S1].

**When Not to Use:**
- Not given in the sources.

## Background
**Origin:**
- The method was introduced in *Sync-NeRF: Generalizing Dynamic NeRFs to Unsynchronized Videos* [S1].

**History and Development:**
- The technique was developed to address imperfect hardware synchronization in video datasets, such as the Plenoptic Video Dataset [S1].
- It extends the K-Planes architecture and the Sync-NeRF approach to dynamic scene reconstruction [S1].

**Where it is Used:**
- Applied in dynamic NeRF reconstruction pipelines for unsynchronized video data [S1].
- Evaluated on the Plenoptic Video Dataset and the flame salmon scene [S1].

## Sources
[S1] Sync-NeRF: Generalizing Dynamic NeRFs to Unsynchronized Videos, https://doi.org/10.1609/aaai.v38i3.28057, fetched 2026-10-26
