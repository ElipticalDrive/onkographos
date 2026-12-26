# Rotated Halton Sampling

Also called: Halton sampling with rotation hash

## Overview
Rotated Halton Sampling is a stratified sampling technique that generates low-discrepancy Halton sequences for multiple dimensions while avoiding sequence correlation by rotating the sequence per stream and dimension [S1, unofficial]. It falls back to white noise for high dimensions [S1, unofficial]. It builds on [Hammersley Sampling](8569-hammersley-sampling.md) by using the radical inverse function but introduces a rotation offset to decorrelate samples across different streams (e.g., pixels or rays) [S1, unofficial].

## How it works
**Inputs:**
- `sample_index`: The sample number within the stream (integer) [S1, unofficial].
- `dimension`: The dimension index of the sample (integer) [S1, unofficial].
- `stable_stream_id`: A unique identifier for the stream (e.g., pixel coordinate or ray ID) (integer) [S1, unofficial].
- `frame`: The current frame index (integer, used in multi-dimensional generation helpers) [S1, unofficial].
- `bounce`: The current bounce depth (integer, used in multi-dimensional generation helpers) [S1, unofficial].

**Outputs:**
- A floating-point value in $[0, 1)$ for a single dimension [S1, unofficial].
- A `float2` or `float3` for 2D or 3D sampling respectively [S1, unofficial].

**Data Structures:**
- No persistent data structures. The method is stateless per call, relying on the input indices [S1, unofficial].

**Steps:**

1.  **Dimension Check and Fallback:**
    If `dimension` $\ge 12$, the method falls back to white noise [S1, unofficial].
    -   Compute a hash: $h = \text{pcg}(\text{sample\_index} \oplus \text{pcg}(\text{dimension} \oplus \text{pcg}(\text{stable\_stream\_id}))$ [S1, unofficial].
    -   Convert $h$ to a normalized float in $[0, 1)$: $v = \text{as\_normalized\_float}(h)$ [S1, unofficial].
    -   Return $v$ [S1, unofficial].

2.  **Rotation Hash Calculation:**
    Compute a rotation hash to decorrelate the sequence for the specific stream and dimension [S1, unofficial].
    -   Compute inner hash: $h_1 = \text{pcg}(\text{dimension} + 0\text{x9E3779B9u})$ [S1, unofficial].
    -   Compute rotation hash: $h_{rot} = \text{pcg}(\text{stable\_stream\_id} \oplus h_1)$ [S1, unofficial].
    -   Convert to rotation offset: $r = \text{as\_normalized\_float}(h_{rot})$ [S1, unofficial].

3.  **Halton Radical Inverse:**
    Compute the base Halton value for the given sample index and dimension [S1, unofficial].
    -   Let $p$ be the prime number associated with `dimension` (e.g., 2 for dim 0, 3 for dim 1, etc.) [S1, unofficial].
    -   Compute $h_{base} = \text{radical\_inverse}(\text{sample\_index} + 1, p)$ [S1, unofficial].

4.  **Rotation Application:**
    Return the fractional part of the sum of the Halton value and the rotation offset [S1, unofficial]:
    $$ \text{result} = \text{frac}(h_{base} + r) $$

**Multi-dimensional Generation Helpers:**
To generate 2D or 3D samples, the following helpers are used [S1, unofficial]:

-   **2D Sampling (`halton_sample_2d`):**
    -   Wrap frame index: $f = \text{frame} \ \& \ 8191\text{u}$ [S1, unofficial].
    -   Calculate first dimension: $d = 2 \times \text{bounce}$ [S1, unofficial].
    -   Return $\text{float2}(\text{rotated\_halton}(f, d, \text{stable\_stream\_id}), \text{rotated\_halton}(f, d+1, \text{stable\_stream\_id}))$ [S1, unofficial].

-   **3D Sampling (`halton_sample_3d`):**
    -   Wrap frame index: $f = \text{frame} \ \& \ 8191\text{u}$ [S1, unofficial].
    -   Calculate first dimension: $d = 3 \times \text{bounce}$ [S1, unofficial].
    -   Return $\text{float3}(\text{rotated\_halton}(f, d, \text{stable\_stream\_id}), \text{rotated\_halton}(f, d+1, \text{stable\_stream\_id}), \text{rotated\_halton}(f, d+2, \text{stable\_stream\_id}))$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pcg_hash(x):
    """Standard PCG32 hash function [G]."""
    state = x
    state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    state = (state >> 33) ^ state
    state = (state * 277803737) & 0xFFFFFFFF
    return (state >> 22) ^ state

def as_normalized_float(h):
    return h / 4294967296.0

def radical_inverse(n, base):
    result = 0.0
    f = 1.0
    while n > 0:
        f /= base
        result += f * (n % base)
        n //= base
    return result

def halton_prime(d):
    return [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37][d]

def rotated_halton(sample_index, dimension, stable_stream_id):
    if dimension >= 12:
        h = pcg_hash(sample_index ^ pcg_hash(dimension ^ pcg_hash(stable_stream_id)))
        return as_normalized_float(h)
    rotation_hash = pcg_hash(stable_stream_id ^ pcg_hash(dimension + 0x9E3779B9))
    rotation = as_normalized_float(rotation_hash)
    p = halton_prime(dimension)
    h = radical_inverse(sample_index + 1, p)
    return (h + rotation) % 1.0

def halton_sample_2d(frame, bounce, stable_stream_id):
    frame_idx = frame & 8191
    first_dimension = 2 * bounce
    return (rotated_halton(frame_idx, first_dimension, stable_stream_id),
            rotated_halton(frame_idx, first_dimension + 1, stable_stream_id))

def halton_sample_3d(frame, bounce, stable_stream_id):
    frame_idx = frame & 8191
    first_dimension = 3 * bounce
    return (rotated_halton(frame_idx, first_dimension, stable_stream_id),
            rotated_halton(frame_idx, first_dimension + 1, stable_stream_id),
            rotated_halton(frame_idx, first_dimension + 2, stable_stream_id))
```

**Parameters:**
-   `dimension`: The dimension index. If $\ge 12$, white noise is used [S1, unofficial].
-   `frame`: Wrapped to 8191 to prevent robustness issues with very large frame indices [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **High Dimensions:** Halton sequences for dimensions $\ge 12$ produce poor results. The method explicitly falls back to white noise for these dimensions [S1, unofficial].
-   **Large Frame Indices:** Very large frame indices can cause robustness issues with Halton sequences. The implementation wraps the frame index using a bitwise AND with 8191 (`frame & 8191u`) [S1, unofficial].

## Subtopics

### Halton Sequence Seeding
A deterministic low-discrepancy sequence generator implemented in the vertex shader to seed particles uniformly without reducing pipeline efficiency [S2]. It streams vertices holding a 2D index corresponding to a texel in a 2D texture [S2]. For each vertex, it generates two Halton numbers for 2D flow or three for 3D flow, passes the value to the fragment shader, and renders to a texture containing the seed particle location in each texel [S2].

## Operating characteristics
-   **Time Complexity:** $O(1)$ per sample dimension, assuming constant-time hash and radical inverse computation [S1, unofficial].
-   **Memory Complexity:** $O(1)$, no persistent state [S1, unofficial].
-   **Performance:** The method effectively rotates the sequence of hashed values in a unit circle. Averaging neighboring streams yields white noise, but within a stream and dimension, a stable Halton sequence is obtained [S1, unofficial].
-   **Strengths:** Avoids sequence correlation between different streams (e.g., pixels) while maintaining low-discrepancy properties within a stream [S1, unofficial].
-   **Limitations:** Poor quality for dimensions $\ge 12$, requiring a fallback to white noise [S1, unofficial].

## Background
The method is described in a devlog for a voxel raytracer, detailing the implementation of Halton sampling with rotation hashes to improve sample quality in GPU-based ray tracing [S1, unofficial]. It is also referenced in the context of dense geometric flow visualization, where Halton sequences are used in vertex shaders for particle seeding [S2].

## Sources
[S1] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
[S2] Dense Geometric Flow Visualization, https://doi.org/10.2312/vissym/eurovis05/021-028, fetched 2026-10-26
