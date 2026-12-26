# Interval Distortion Metric

Also called: Interval Distortion

## Overview
The Interval Distortion Metric computes the mean absolute distance between two uniform distributions defined by intervals $[t0_{lo}, t0_{hi}]$ and $[t1_{lo}, t1_{hi}]$ [S1, S2, unofficial]. It serves as a shape and alignment metric by evaluating the 1D Wasserstein distance between the distribution of voxel values inside a target object and those outside, building on the Wasserstein Distance method [Parent]. Unlike the Wasserstein Distance which operates on full histograms, this metric focuses specifically on the distortion between interval bounds [Parent].

## How it works
**Inputs and Outputs**
- **Inputs**: Two intervals defined by their lower and upper bounds: $t0_{lo}, t0_{hi}$ for the first interval and $t1_{lo}, t1_{hi}$ for the second [S1, S2, unofficial].
- **Output**: A scalar value representing the mean absolute distance (interval distortion) between the two intervals [S1, S2, unofficial].

**Data Structures**
The method operates on scalar values or vectors of scalar values [S1, S2, unofficial]. If processing batches, inputs are arrays containing the bounds [S1, S2, unofficial].

**Steps**
1. **Check for Disjoint Intervals**: Determine if the two intervals do not overlap [S1, S2, unofficial]. The intervals are disjoint if the lower bound of one is strictly greater than the upper bound of the other [S1, S2, unofficial].
   $$ \text{are\_disjoint} = (t0_{lo} > t1_{hi}) \lor (t1_{lo} > t0_{hi}) $$
2. **Calculate Distance for Disjoint Intervals**: If the intervals are disjoint, the distance is the absolute difference between their centers (midpoints) [S1, S2, unofficial].
   $$ d_{disjoint} = \left| \frac{t1_{lo} + t1_{hi}}{2} - \frac{t0_{lo} + t0_{hi}}{2} \right| $$
3. **Calculate Distance for Overlapping Intervals**: If the intervals overlap, compute the mean absolute distance using the specific polynomial formula derived from integrating the absolute difference over the joint uniform distribution [S1, S2, unofficial].
   $$ d_{overlap} = \frac{2 (\min(t0_{hi}, t1_{hi})^3 - \max(t0_{lo}, t1_{lo})^3) + 3 (t1_{hi} t0_{hi} |t1_{hi} - t0_{hi}| + t1_{lo} t0_{lo} |t1_{lo} - t0_{lo}| + t1_{hi} t0_{lo} (t0_{lo} - t1_{hi}) + t1_{lo} t0_{hi} (t1_{lo} - t0_{hi}))}{6 (t0_{hi} - t0_{lo}) (t1_{hi} - t1_{lo})} $$
4. **Return Result**: Return $d_{disjoint}$ if the intervals are disjoint, otherwise return $d_{overlap}$ [S1, S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interval_distortion(t0_lo, t0_hi, t1_lo, t1_hi):
    """
    Computes the mean absolute distance between two uniform distributions
    defined by intervals [t0_lo, t0_hi] and [t1_lo, t1_hi].
    
    Args:
        t0_lo: Lower bound of the first interval.
        t0_hi: Upper bound of the first interval.
        t1_lo: Lower bound of the second interval.
        t1_hi: Upper bound of the second interval.
        
    Returns:
        The mean absolute distance (scalar).
    """
    # Check if intervals are disjoint
    is_disjoint = (t0_lo > t1_hi) or (t1_lo > t0_hi)
    
    if is_disjoint:
        # Distance between centers
        center0 = (t0_lo + t0_hi) / 2.0
        center1 = (t1_lo + t1_hi) / 2.0
        return abs(center1 - center0)
    else:
        # Overlapping case
        min_hi = min(t0_hi, t1_hi)
        max_lo = max(t0_lo, t1_lo)
        
        abs_diff_hi = abs(t1_hi - t0_hi)
        abs_diff_lo = abs(t1_lo - t0_lo)
        
        term1 = 2.0 * (min_hi**3 - max_lo**3)
        part_a = t1_hi * t0_hi * abs_diff_hi
        part_b = t1_lo * t0_lo * abs_diff_lo
        part_c = t1_hi * t0_lo * (t0_lo - t1_hi)
        part_d = t1_lo * t0_hi * (t1_lo - t0_hi)
        term2 = 3.0 * (part_a + part_b + part_c + part_d)
        
        numerator = term1 + term2
        
        width0 = t0_hi - t0_lo
        width1 = t1_hi - t1_lo
        
        # Guard against division by zero for degenerate intervals (points)
        # The sources do not explicitly define the behavior for point intervals [G].
        if width0 == 0 or width1 == 0:
            # Not given in the sources.
            return 0.0
            
        denominator = 6.0 * width0 * width1
        return numerator / denominator
```

**Parameters and Typical Values**
- No free parameters. The method is deterministic based on input bounds [S1, S2, unofficial].
- Inputs $t_{lo}, t_{hi}$ are typically floating-point numbers representing voxel intensities or density values [S1, S2, unofficial].

**Edge Cases and Pitfalls**
- **Degenerate Intervals**: If $t_{lo} = t_{hi}$, the interval width is zero [S1, S2, unofficial]. The denominator in the overlapping formula becomes zero [S1, S2, unofficial]. The sources do not explicitly define the behavior for point intervals [G].
- **Precision**: The formula involves cubic terms and differences of large numbers [S1, S2, unofficial]. Use double precision if intervals are large to avoid catastrophic cancellation [G].
- **Disjoint Check**: The condition is strict inequality ($>$) [S1, S2, unofficial]. If intervals touch at a single point (e.g., $t0_{hi} = t1_{lo}$), they are not disjoint, and the overlapping formula should be used [S1, S2, unofficial]. The overlapping formula yields 0 in this case if the intervals are identical, but for touching intervals, it yields the correct mean distance [S1, S2, unofficial].

## Operating characteristics
**Time and Memory Complexity**
- Time: $O(1)$ per interval pair [S1, S2, unofficial].
- Memory: $O(1)$ auxiliary space [S1, S2, unofficial].

**Measured Performance**
Not given in the sources.

**Scaling**
Scales linearly with the number of interval pairs if applied to vectors of intervals [S1, S2, unofficial].

**Strengths and Limitations**
- **Strengths**: Simple closed-form solution for the 1D Wasserstein distance between uniform distributions [S1, S2, unofficial]. Efficient for batch processing [S1, S2, unofficial].
- **Limitations**: Only applicable to 1D intervals [S1, S2, unofficial]. Not suitable for multi-dimensional distributions without decomposition [S1, S2, unofficial]. Sensitive to degenerate intervals (points) [S1, S2, unofficial].

**When to Use**
- When comparing the alignment of voxel value distributions between two regions (e.g., inside vs. outside a surface) in a 1D space [Parent].
- As a component in optimization loops for volume registration or shape matching [Parent].

**When Not to Use**
- For multi-dimensional distribution comparison [Parent].
- When intervals are frequently degenerate (points) and a robust point-to-interval distance is required without custom handling [G].

## Background
The Interval Distortion Metric is used in the context of 3D reconstruction and volume rendering [S1, S2, unofficial]. It is applied as a metric to evaluate the consistency of voxel values or density fields during the optimization of camera poses and scene geometry [S1, S2, unofficial]. The method is derived from the mathematical definition of the 1D Wasserstein distance (Earth Mover's Distance) between two uniform distributions [S1, S2, unofficial].

## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
