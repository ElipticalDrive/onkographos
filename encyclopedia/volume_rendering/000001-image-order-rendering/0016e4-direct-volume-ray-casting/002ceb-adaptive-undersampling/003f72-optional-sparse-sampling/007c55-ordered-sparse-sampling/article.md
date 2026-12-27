# Ordered Sparse Sampling

Also called: Post-process filtering with ordered sparse sampling, ordered kernel filtering, sparse disc filtering

## Overview
Ordered Sparse Sampling is a single-pass post-process filtering algorithm designed to smooth undersampled data, such as shadows or reflections, while preventing artifacts caused by abrupt filter radius changes at voxel boundaries [S1, unofficial]. It distinguishes itself from multi-pass smoothing methods by using a sparse, ordered set of sampling points stored in a look-up table, allowing the computation to be completed in a single pass [S1, unofficial].

## How it works
**Inputs and Outputs**
The algorithm takes the current pixel coordinates $(x, y)$, a result image where the alpha channel stores the logarithm of the voxel size (blur radius), and a pre-computed look-up table of 96 samples as input [S1, unofficial]. It outputs a filtered color value for the pixel [S1, unofficial].

**Data Structures**
The result image alpha channel stores the logarithm of the voxel size [S1, unofficial]. The value is packed into 1 byte using a 3.5 fixed-point format (3 integer bits, 5 fractional bits) [S1, unofficial]. This yields a range from 1 (no blur) to approximately 128 pixels [S1, unofficial]. The sample look-up table contains 96 samples distributed in a disc with a radius of 24 pixels [S1, unofficial]. The samples are sorted in ascending order according to their distance from the center [S1, unofficial]. The density of samples falls as the square root of the distance from the center [S1, unofficial]. Each sample $s$ has fields: $s.x$ and $s.y$ for offset coordinates, $s.dist$ for distance from the center, and $s.weight$ for the weight corresponding to the area of the disc the sample represents [S1, unofficial].

**Algorithm Steps**
1. Fetch the color $c$ and blur radius $r$ from the location $(x, y)$ in the result image [S1, unofficial].
2. If $r \le 1$, return the original color $c$ without filtering [S1, unofficial].
3. Initialize an accumulation buffer `accum` to $(0, 0, 0, 0)$ [S1, unofficial].
4. Iterate through each sample $s$ in the kernel in the order determined by the look-up table [S1, unofficial].
5. Fetch the color $c'$ and blur radius $r'$ from the location offset by the sample: $(x + s.x, y + s.y)$ [S1, unofficial].
6. Clamp the current filter radius $r$ to $\min(r, r')$ [S1, unofficial]. This ensures filter radius agreement between nearby regions, preventing visible seams [S1, unofficial].
7. If the sample distance $s.dist$ exceeds the clamped radius $r$, break the loop [S1, unofficial].
8. Calculate the weight $w$ using the formula:
   $$ w = s.weight \cdot \min(r - s.dist, 1) $$
   This tapers the weight linearly to zero between $r-1$ and $r$ for a smooth transition [S1, unofficial].
9. Accumulate the color: `accum.rgb` += $c' \cdot w$ [S1, unofficial].
10. Accumulate the weight: `accum.w` += $w$ [S1, unofficial].
11. After the loop, return the final color by dividing the accumulated RGB by the accumulated weight: `accum.rgb` / `accum.w` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ordered_sparse_sampling(x, y, result_image, sample_table):
    # Fetch color and radius from alpha channel (3.5 fixed point)
    c, r = result_image[y, x]
    
    # No filtering needed for small radii
    if r <= 1:
        return c
    
    accum_rgb = (0.0, 0.0, 0.0)
    accum_w = 0.0
    
    for s in sample_table:
        # Fetch neighbor color and radius
        c_prime, r_prime = result_image[y + s.y, x + s.x]
        
        # Clamp radius to prevent seams
        r = min(r, r_prime)
        
        # Stop if sample is outside the effective radius
        if s.dist > r:
            break
            
        # Calculate tapered weight
        w = s.weight * min(r - s.dist, 1.0)
        
        # Accumulate
        accum_rgb = (accum_rgb[0] + c_prime[0] * w,
                     accum_rgb[1] + c_prime[1] * w,
                     accum_rgb[2] + c_prime[2] * w)
        accum_w += w
        
    # Return weighted average
    return (accum_rgb[0] / accum_w, accum_rgb[1] / accum_w, accum_rgb[2] / accum_w)
```

**Parameters**
The number of samples is 96 [S1, unofficial]. The disc radius is 24 pixels [S1, unofficial]. The sample density falls as the square root of the distance from the center [S1, unofficial].

**Edge Cases and Pitfalls**
Precision is limited by the 3.5 fixed-point format for the radius, which caps the maximum blur at approximately 128 pixels [S1, unofficial]. Values outside this range may require scaling or different storage formats [G]. The algorithm assumes valid memory access for offsets $(x+s.x, y+s.y)$, so boundary checks are necessary for implementation [G]. If $r \le 1$, the algorithm returns the original color, avoiding division by zero or unnecessary computation [S1, unofficial].

## Operating characteristics
The time complexity is a single pass over the sample table, resulting in 96 iterations per pixel [S1, unofficial]. The memory complexity requires storage for the result image (with alpha channel for radius) and the sample look-up table [S1, unofficial]. Strengths include single-pass execution, prevention of artifacts from abrupt filter radius changes at voxel boundaries, and efficiency for sparse data like shadows or reflections [S1, unofficial]. Limitations include the maximum blur radius of approximately 128 pixels due to fixed-point storage and the requirement for a pre-computed sample table [S1, unofficial]. Performance was measured on an NVIDIA Quadro FX 5800 with CUDA 2.1 [S1, unofficial].

## Background
The method was introduced in the context of Efficient Sparse Voxel Octrees to handle variance in shading attributes [S1, unofficial]. It addresses the issue where desired filter radii vary across the surface, causing rendering artifacts due to abrupt changes in filter radius at voxel boundaries [S1, unofficial]. Unlike previous methods that required two passes for smoothing undersampled data, this approach leverages an ordered look-up table for single-pass computation [S1, unofficial].

## Sources
[S1] Efficient Sparse Voxel Octrees, https://www.computer.org/csdl/journal/tg/2011/08/ttg2011081048/13rRUILLkvm, fetched 2026-12-26 (unofficial)
