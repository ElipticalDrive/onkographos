# Multivalued Volume Error Metric
Also called: Combined error metric for scalar and vector fields, Em(T), Multi-valued volume data error metric

## Overview
The Multivalued Volume Error Metric is a view-dependent aggregation function used to evaluate the geometric approximation error of multi-valued volume datasets, where multiple scalar and/or vector fields are stored per mesh vertex [S1, S2]. It combines individual error metrics for scalar and vector components into a single scalar value $E_m(T)$, enabling unified view-dependent visualization decisions such as adaptive mesh refinement or level-of-detail selection [S1, S2]. It differs from single-field error metrics by explicitly weighting and normalizing heterogeneous field types to ensure equal influence [S1, S2].

## How it works
**Inputs:**
- A tetrahedron $T$ from a mesh discretizing the volume [S1, S2].
- $k$ trivariate scalar functions $F_{s,1}, \dots, F_{s,k}$ defining scalar fields [S1, S2].
- $l$ trivariate vector functions $\mathbf{F}_{v,1}, \dots, \mathbf{F}_{v,l}$ defining vector fields [S1, S2].
- Pre-computed error values $E_{s,i}(T)$ for each scalar field $i$ and $E_{v,i}(T)$ for each vector field $i$, derived from their respective single-field error metrics [S1, S2].
- Normalization parameters: range values $v_{\delta,i}$ and power $\beta$ [S1, S2].

**Outputs:**
- A single scalar error value $E_m(T)$ representing the combined approximation error over tetrahedron $T$ [S1, S2].

**Data Structures:**
- The method assumes access to pre-calculated scalar errors $E_{s,i}$ and vector errors $E_{v,i}$ for the current tetrahedron [S1, S2].
- Coefficients $b_i$ are computed per field based on global or local range statistics [S1, S2].

**Steps:**
1. Determine the number of scalar fields $k$ and vector fields $l$ [S1, S2].
2. For each field $j \in \{1, \dots, k+l\}$, compute the normalization coefficient $b_j$ [S1, S2].
   - Identify the range of the error component for field $j$: $[v_{min,j}, v_{max,j}]$ [S1, S2].
   - Calculate the range width: $v_{\delta,j} = |v_{max,j} - v_{min,j}|$ [S1, S2].
   - Select the power parameter $\beta$ (used in the underlying error function $g$) [S1, S2].
   - Compute $b_j = \frac{1}{v_{\delta,j}^{2\beta}}$ [S1, S2]. (Note: Source notation $v_{2\beta,i}$ denotes $v_{\delta,i}^{2\beta}$ [S1, S2]).
3. Compute the weighted sum of errors:
   $$ E_m(T) = \sum_{i=1}^{k} b_i E_{s,i}(T) + \sum_{i=1}^{l} b_{k+i} E_{v,i}(T) $$
   where $b_i$ corresponds to the $i$-th scalar field and $b_{k+i}$ to the $i$-th vector field [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multivalued_error(scalar_errors, vector_errors, ranges, beta):
    """
    Compute the combined error metric for a multivalued volume dataset.
    
    Args:
        scalar_errors: List of pre-computed scalar errors [E_s1, ..., E_sk].
        vector_errors: List of pre-computed vector errors [E_v1, ..., E_vl].
        ranges: List of range widths [v_delta_1, ..., v_delta_(k+l)].
        beta: The power parameter used in the underlying error function g.
        
    Returns:
        float: The combined error Em(T).
    """
    k = len(scalar_errors)
    l = len(vector_errors)
    
    if k + l != len(ranges):
        raise ValueError("Number of ranges must match total number of fields")
        
    combined_error = 0.0
    
    # Process scalar fields
    for i in range(k):
        v_delta = ranges[i]
        # Guard against division by zero if range is zero [G]
        if v_delta == 0:
            b_i = 0.0
        else:
            # Formula from [S1, S2]: b_i = 1 / (v_delta_i^(2*beta))
            b_i = 1.0 / (v_delta ** (2 * beta))
        combined_error += b_i * scalar_errors[i]
        
    # Process vector fields
    for i in range(l):
        v_delta = ranges[k + i]
        if v_delta == 0:
            b_i = 0.0
        else:
            # Formula from [S1, S2]: b_(k+i) = 1 / (v_delta_(k+i)^(2*beta))
            b_i = 1.0 / (v_delta ** (2 * beta))
        combined_error += b_i * vector_errors[i]
        
    return combined_error
```

**Parameters:**
- $\beta$: Power parameter used in the underlying error function $g$. Typical values are not specified in the sources [S1, S2].
- $v_{\delta,i}$: Range of the $i$-th error component, calculated as $|v_{max,i} - v_{min,i}|$ [S1, S2].

**Edge Cases and Pitfalls:**
- If $v_{\delta,i} = 0$, the coefficient $b_i$ involves division by zero [G]. The implementation must handle this, e.g., by setting $b_i = 0$ or using a small epsilon [G].
- The method relies on pre-computed individual errors $E_{s,i}$ and $E_{v,i}$ [S1, S2]. These must be consistent with the error definitions used in the source [S1, S2].

## Subtopics

### [Error Metric for Vector Fields](7084-error-metric-for-vector-fields.md)
Computes the base error for individual vector fields, which serves as $E_{v,i}$ in the multivalued metric. It sets itself apart by handling directional data specifically, and should be chosen when vector field geometry drives the refinement [G].

### [Multi-field Visualization Combination](7061-multi-field-visualization-combination.md)
General approaches to combining multiple fields, of which this error metric is a specific quantitative variant. It differs by providing a mathematically normalized aggregation rather than heuristic blending, and is chosen when quantitative LOD control is required [G].

## Operating characteristics
- **Time Complexity:** $O(k + l)$ per tetrahedron, where $k$ is the number of scalar fields and $l$ is the number of vector fields [G]. The cost is dominated by the summation and normalization coefficient calculations [G].
- **Memory Complexity:** $O(k + l)$ to store the ranges and coefficients for the current tetrahedron [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Provides a unified metric for heterogeneous data, allowing simultaneous visualization of correlated scalar and vector fields [S1, S2]. Normalization ensures that fields with larger error ranges do not dominate the decision process [S1, S2].
- **Limitations:** Requires pre-computation of individual field errors [S1, S2]. The choice of $\beta$ and the method of determining global ranges $[v_{min}, v_{max}]$ can significantly impact the metric's sensitivity [S1, S2].
- **When to use:** When visualizing multivalued volume data where both scalar and vector components are important and need to be evaluated together for adaptive refinement or LOD selection [S1, S2].
- **When not to use:** When fields are independent and should be visualized separately, or when computational resources are too limited to pre-compute individual errors [G].

## Background
The Multivalued Volume Error Metric was introduced in the context of adaptive visualization of multi-valued volume data [S1, S2]. It addresses the need for a single error metric to guide view-dependent visualization decisions for datasets containing multiple correlated scalar and vector fields [S1, S2]. The method is based on the work by Gray, Linsen, Hamann, and Joy [S1, S2], specifically focusing on isosurface extraction using marching tetrahedra [S1, S2].

## Sources
[S1] Adaptive Multi-Valued Volume Data Visualization using Data-Dependent Error Metrics, https://doi.org/10.2316/journal.205.2005.2.205-4291, fetched 2026-10-26
[S2] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
