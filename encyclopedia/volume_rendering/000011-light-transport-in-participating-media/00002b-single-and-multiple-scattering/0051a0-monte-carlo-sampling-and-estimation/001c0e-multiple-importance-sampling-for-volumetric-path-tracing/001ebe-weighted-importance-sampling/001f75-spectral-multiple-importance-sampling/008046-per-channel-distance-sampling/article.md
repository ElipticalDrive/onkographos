# Per-channel Distance Sampling

Also called: Per-channel distance sampling for participating media, RGB Channel Distance Sampling, Spectral Distance Sampling

## Overview
Per-channel Distance Sampling is a technique for sampling distances in participating media that operates independently per color channel (spectral or RGB) to handle spectral volume scattering [S1, unofficial]. It addresses the variance issues in Spectral Multiple Importance Sampling where a single sampling PDF based on one wavelength may be a poor match for others. It sets itself apart from siblings like Chromatic Null-Scattering Free-Flight Sampling by explicitly computing a density based on the minimum transmission across channels, rather than relying on null-scattering approximations or balance heuristics over wavelengths directly.

## How it works
**Inputs and Outputs:**
*   **Input:** `ray_transmission`: An array or spectrum of transmission values for each channel. `channel_count`: The number of color channels. `mis_weights`: A Spectrum object storing precomputed Multiple Importance Sampling weights.
*   **Output:** `density`: The sampled optical depth/density for the step. `current_mis_weight`: The weight for the current channel.

**Data Structures:**
*   `ray_transmission`: Array of floats, size `channel_count`.
*   `mis_weights`: Array/Spectrum of floats, size `channel_count`.

**Steps:**
1.  Initialize `density` to 0.0.
2.  Iterate over each channel index $i$ from 0 to `channel_count` - 1.
3.  Check if `density` is less than or equal to $1.0 - \text{ray\_transmission}[i]$.
4.  Compute `density` as $1.0 - \min(\text{ray\_transmission})$.
5.  Precompute MIS weights, initializing `mis_weights` with 1.0 [S1, unofficial].
6.  Accumulate MIS weights: `mis_weights_sum` += `mis_weights[i]` * `transmission[i]`.
7.  Calculate `current_mis_weight` using the formula:
    $$ \text{current\_mis\_weight} = \frac{\text{channel\_count} \times \text{mis\_weights}[\text{channel}] \times \text{transmission}[\text{channel}]}{\text{mis\_weights\_sum}} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def per_channel_distance_sampling(ray_transmission, channel_count, mis_weights):
    # Step 1: Initialize density
    density = 0.0
    
    # Step 2-4: Compute density based on minimum transmission
    # Note: The source logic implies finding the min transmission first
    min_transmission = min(ray_transmission)
    density = 1.0 - min_transmission
    
    # Step 5: Precompute MIS weights sum
    # Source suggests initializing mis_weights with scattering_coef to avoid multiplications [S1, unofficial]
    # Here we assume mis_weights is already populated or initialized to 1.0 as per source
    mis_weights_sum = 0.0
    for i in range(channel_count):
        mis_weights_sum += mis_weights[i] * ray_transmission[i]
        
    # Step 6-7: Calculate MIS weight for a specific channel
    # Note: The source code calculates this for a specific 'channel' index
    def get_mis_weight(channel):
        if mis_weights_sum == 0.0:
            return 0.0
        # Direct division is preferred over rcp (reciprocal) multiplication [S1, unofficial]
        return (channel_count * mis_weights[channel] * ray_transmission[channel]) / mis_weights_sum

    return density, get_mis_weight
```

**Parameters:**
*   `channel_count`: Integer, number of color channels.
*   `ray_transmission`: Float array, transmission values per channel.
*   `mis_weights`: Float array, MIS weights per channel.

**Edge Cases and Pitfalls:**
*   Use `size_t` for loop counters and array indices to avoid signed/unsigned comparison warnings or errors [S1, unofficial].
*   Store $1.0 - \text{ray\_transmission}[i]$ in a variable to avoid recomputation [S1, unofficial].
*   Use direct division instead of multiplying by the reciprocal (`rcp`) for clarity and potentially better precision [S1, unofficial].
*   Initializing `mis_weights` with `scattering_coef` is suggested to optimize performance by avoiding multiplications [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is based on the paper "Practical and Controllable Subsurface Scattering for Production Path Tracing" [S1, unofficial]. It was implemented in the open-source rendering engine Appleseed via Pull Request #1518 by biart in July 2017 [S1, unofficial].

## Sources
[S1] Implement clever per-channel distance sampling for participating media, https://github.com/appleseedhq/appleseed/pull/1518, fetched 2026-11-03 (unofficial)
