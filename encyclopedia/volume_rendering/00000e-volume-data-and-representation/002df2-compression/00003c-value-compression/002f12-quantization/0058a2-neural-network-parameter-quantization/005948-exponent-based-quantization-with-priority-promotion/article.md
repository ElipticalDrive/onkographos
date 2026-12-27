# Exponent-based Quantization with Priority Promotion

Also called: Exponent-based Quantization

## Overview
Exponent-based Quantization with Priority Promotion is a lossy compression technique for neural network weights that partitions floating-point numbers into buckets based on their exponent and sign, then reduces the number of buckets using priority promotion to limit indexing bits [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A tensor of floating-point weights $\delta_i$ [S1].
*   **Output:** A sequence of quantized values and bucket indices ready for entropy coding [S1].

**Data Structures:**
Not given in the sources [S1].

**Steps:**
1.  **Floating-Point Decomposition:** For each weight $v$ in the tensor, decompose it into sign $s$, mantissa $m$, and exponent $e$ according to the floating-point representation:
    $$v = (-1)^s \times m \times 2^e$$
    where $s$ is the sign, $m$ is the mantissa, and $e$ is the exponent [S1].
2.  **Bucket Partitioning:** Partition the floating-point numbers into multiple buckets based on their exponent $e$ and sign $s$ [S1]. Elements with the same exponent and sign are assigned to the same bucket [S1].
3.  **Bucket Value Calculation:** For each bucket, represent all elements by the average of the maximum and minimum values found in that bucket [S1].
4.  **Priority Promotion:** Limit the number of buckets using priority promotion: keep only $2^{N_b} - 1$ buckets that have larger exponents $e$, where $N_b$ is the number of bits for bucket indexing [S1]. Merge all remaining buckets into a single bucket represented by 0 [S1].
5.  **Entropy Coding:** Compress the quantized values using Huffman coding [S1].

**Parameters:**
*   $N_b$: Number of bits for bucket indexing. Typical range used in experiments is 3 to 5 [S1].

**Pitfalls:**
*   Using fewer than $2^2 - 1 = 3$ buckets results in substantial distortion because the bucket resolution is too coarse to represent the weight distribution accurately [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from collections import defaultdict

def exponent_based_quantization(weights, N_b):
    """
    Compress weights using exponent-based quantization with priority promotion.
    
    Args:
        weights: List of floating-point numbers.
        N_b: Number of bits for bucket indexing (typically 3-5).
        
    Returns:
        List of tuples (bucket_index, quantized_value) for each weight.
    """
    # Step 1 & 2: Partition into buckets based on sign and exponent
    buckets = defaultdict(list)
    weight_keys = []
    
    for v in weights:
        if v == 0.0:
            sign, exp, mant = 0, 0, 0.0
        else:
            sign = 1 if v < 0 else 0
            abs_v = abs(v)
            exp = math.floor(math.log2(abs_v))
            mant = abs_v / (2 ** exp)
        buckets[(sign, exp)].append(v)
        weight_keys.append((sign, exp))
        
    # Step 3: Calculate bucket values (average of max and min)
    bucket_values = {}
    for key, vals in buckets.items():
        bucket_values[key] = (min(vals) + max(vals)) / 2.0
        
    # Step 4: Priority Promotion
    # Sort buckets by exponent in descending order
    sorted_keys = sorted(buckets.keys(), key=lambda k: k[1], reverse=True)
    max_kept = (2 ** N_b) - 1
    
    kept_keys = sorted_keys[:max_kept]
    merged_keys = sorted_keys[max_kept:]
    
    # Assign indices 0 to max_kept-1 to kept buckets
    key_to_index = {key: i for i, key in enumerate(kept_keys)}
    
    # Assign the remaining index to the merged zero bucket
    merged_index = max_kept
    for key in merged_keys:
        key_to_index[key] = merged_index
        
    # Step 5: Generate output
    output = []
    for key in weight_keys:
        idx = key_to_index.get(key, merged_index)
        # Merged bucket is represented by 0 per the method definition
        q_val = 0.0 if idx == merged_index else bucket_values[key]
        output.append((idx, q_val))
        
    return output
# Note: Huffman coding is applied to the output indices and values as per the compression pipeline [S1].
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Rendered quality remains stable when $N_b$ exceeds 5, while dropping significantly below 3 [S1].
*   **Scaling:** The bitrate and distortion trade-off can be traced by changing $N_b$ to plot rate-distortion (R-D) curves [S1].
*   **Strengths and Limitations:** The method is lossy and provides a reasonable trade-off between bitrate and distortion when $N_b$ is kept between 3 and 5 [S1].

## Background
The method was proposed for volumetric video compression through neural-based representation, specifically targeting NeRF (Neural Radiance Field) models [S1]. It builds on the observation that not all neural network parameters are crucial for accurate rendering, allowing for significant model size reduction with limited performance impact when adapting network layers [S1]. The technique was evaluated across five NeRF architectures and multiple point cloud sequences [S1].

## Sources
[S1] Volumetric Video Compression Through Neural-based Representation, https://doi.org/10.1145/3652212.3652220, fetched 2026-11-05
