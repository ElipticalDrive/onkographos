# Difference encoding for time-variant volumes

Also called: Shen and Johnson difference encoding

## Overview
Difference encoding for time-variant volumes reduces storage and rendering time by exploiting temporal coherence in time-varying volumetric datasets [S1, unofficial]. It sets itself apart from spatial predictive methods by operating on sequences of values at a single spatial location across time steps, transforming the data to expose redundancy for compression [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A time-variant volume dataset $V(x, y, z, t)$, where $x, y, z$ are spatial coordinates and $t$ is the time index [S2, unofficial].
*   **Output:** A sequence of transformed coefficients suitable for entropy coding [S2, unofficial].

**Data Structures:**
The method processes data in the temporal domain [S2, unofficial]. For each fixed spatial coordinate $(x, y, z)$, a sequence of values $D(i)$ is extracted, where $i$ is the time step index ($0 \le i < n$) [S2, unofficial].

**Steps:**
1.  **Temporal Extraction:** For every spatial voxel, extract the time series $D(0), D(1), \dots, D(n-1)$ [S2, unofficial].
2.  **First Difference Transform:** Compute the first-order temporal difference $TC(i)$ for $i > 0$ [S2, unofficial].
3.  **Second Difference Transform (Double Differencing):** Apply a second difference transform to the coefficients $TC(i)$ to generate the final transform coefficients $TL(i)$ [S2, unofficial].

**Formulas:**
Let $D(i)$ be the original data value at time step $i$ [S2, unofficial].
The first difference transform $TC(i)$ is defined as:
$$ TC(i) = D(i) - D(i-1), \quad 0 < i < n $$
$$ TC(0) \text{ is not defined; } D(0) \text{ is passed unchanged.} $$

The second difference transform $TL(i)$ is defined as:
$$ TL(i) = \begin{cases} TC(i) & \text{if } i = 1 \\ T(i) - T(i-1) & \text{if } 1 < i < n \end{cases} $$
*Note: The source notation $T(i)$ in the second case refers to the sequence resulting from the first transform (i.e., $TC$) [S2, unofficial].*

The first data value at $i=0$ is passed along unchanged [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def double_difference_encode(time_series):
    """
    Applies double difference encoding to a 1D time series.
    time_series: list of numeric values [D(0), D(1), ..., D(n-1)]
    returns: list of transformed coefficients
    """
    n = len(time_series)
    if n == 0:
        return []
    
    # Step 1: First difference transform
    tc = [0] * n
    tc[0] = time_series[0]  # D(0) passed unchanged
    for i in range(1, n):
        tc[i] = time_series[i] - time_series[i-1]  # TC(i)
        
    # Step 2: Second difference transform (Double Differencing)
    tl = [0] * n
    tl[0] = tc[0]  # Preserve first value for invertibility
    if n > 1:
        tl[1] = tc[1]  # TL(1) = TC(1)
    for i in range(2, n):
        tl[i] = tc[i] - tc[i-1]  # TL(i) = T(i) - T(i-1)
        
    return tl
```

**Parameters:**
*   **Dataset Dimensions:** The method was demonstrated on a $256^3$ volume with 274 time steps [S2, unofficial].

**Edge Cases:**
*   **Single Time Step:** If $n=1$, the output is simply $[D(0)]$ [G].
*   **Precision:** The transform expands the range of coefficient magnitudes, though it groups them around zero [S2, unofficial]. Implementers must ensure sufficient bit-depth to handle the expanded range without overflow before entropy coding [G].

## Subtopics

### Double Difference Transform
A specific variant of difference encoding applied to time-varying data to expose redundancy by computing differences between temporal samples, specifically using double differencing to pull coefficients toward zero [S2, unofficial]. It is chosen when data varies smoothly over time, as it creates a histogram with values clustered close to zero, which compresses better than the original data [S2, unofficial].

## Operating characteristics
*   **Complexity:** The transform is $O(N)$ where $N$ is the total number of voxels across all time steps [G]. It requires minimal memory overhead as it can be applied in-place or with a single buffer per spatial location [G].
*   **Performance:** The decoder must be fast and small to fit in cache, as it processes large amounts of data [S2, unofficial].
*   **Strengths:** Effective for data that varies smoothly over time. It significantly reduces entropy by clustering coefficients around zero [S2, unofficial].
*   **Limitations:** The range of coefficient magnitudes may expand, requiring careful handling of precision [S2, unofficial]. It is less effective for data with high-frequency temporal noise or abrupt, non-smooth changes [G].
*   **When to use:** When temporal coherence is high and the primary goal is compression for storage or bandwidth reduction in time-variant volumes [S1, unofficial].

## Background
Shen and Johnson proposed this method to reduce storage and rendering time for time-variant volumes [S1, unofficial]. It generalizes the concept of difference encoding to n-dimensional time-varying data [S1, unofficial]. It is part of a broader effort to facilitate interactive rendering speeds by exploiting time-coherence [S1, unofficial].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Length-Limited Data Transformation and Compression, https://digital.library.unt.edu/ark:/67531/metadc874691/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
