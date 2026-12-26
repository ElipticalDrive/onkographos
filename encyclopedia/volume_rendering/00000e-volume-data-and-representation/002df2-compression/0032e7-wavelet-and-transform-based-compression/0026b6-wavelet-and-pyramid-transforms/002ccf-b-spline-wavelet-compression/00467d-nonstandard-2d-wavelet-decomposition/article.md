# Nonstandard 2D Wavelet Decomposition

Also called: Alternating Row-Column Wavelet, Lifted 2D Wavelet

## Overview
Nonstandard 2D Wavelet Decomposition is a multi-dimensional extension strategy where 1D transforms are alternated between rows and columns at each resolution level [S1, unofficial]. It solves the problem of mixed-resolution basis functions found in standard decomposition, providing direct control of the resolution level $m$ and ensuring all basis functions have square support [S1, unofficial]. It is more computationally efficient than the standard row-then-column approach [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: A 2D data array $f(x,y)$ [S1, unofficial].
*   Output: Scaling coefficients $c_{mpq}$ and detail coefficients $d^{type}_{mpq}$ for types 1, 2, and 3, organized by resolution level $m$ [S1, unofficial].

**Data Structures:**
The decomposition generates coefficients arranged by resolution level [S1, unofficial]. The scaling coefficients $c_{mpq}$ represent the approximation at level $m$, while $d^{type}_{mpq}$ represent the details added at level $m$ [G].

**Basis Functions:**
The 2D basis functions are constructed as tensor products of 1D scaling functions $\phi$ and wavelets $\psi$ [S1, unofficial]:
$$
\begin{aligned}
\phi_{mpq}^2(x, y) &= \phi_{mp}(x)\phi_{mq}(y) \\
\psi_{mpq}^{2,1}(x, y) &= \psi_{mp}(x)\phi_{mq}(y) \\
\psi_{mpq}^{2,2}(x, y) &= \phi_{mp}(x)\psi_{mq}(y) \\
\psi_{mpq}^{2,3}(x, y) &= \psi_{mp}(x)\psi_{mq}(y)
\end{aligned}
$$

**Algorithm Steps:**
1.  Initialize the function approximation with the coarsest level scaling coefficients $c_{m_0 pq}$ [S1, unofficial].
2.  For each resolution level $m$ from $m_0 + 1$ upwards:
    a. Apply the 1D wavelet transform to all rows of the current approximation [S1, unofficial].
    b. Apply the 1D wavelet transform to all columns of the result [S1, unofficial].
    c. Extract the detail coefficients $d^{type}_{mpq}$ corresponding to the wavelet components generated in steps (a) and (b) [S1, unofficial].
    d. Update the scaling coefficients $c_{mpq}$ with the approximation components [S1, unofficial].
3.  The function representation is given by [S1, unofficial]:
    $$
    f(x, y) = \sum_{p, q} c_{m_0 pq} \phi_{m_0 pq}^2(x, y) + \sum_{m = m_0 + 1}^{\infty} \sum_{\text{type}=1}^{3} \sum_{p, q} d_{mpq}^{\text{type}} \psi_{mpq}^{2, \text{type}}(x, y)
    $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nonstandard_2d_wavelet_decomposition(data, transform_1d):
    """
    Performs nonstandard 2D wavelet decomposition.
    
    Args:
        data: 2D array of input values.
        transform_1d: Function performing one iteration of forward 1D wavelet transform.
                      Returns (approximation, detail).
    
    Returns:
        coefficients: Dictionary mapping resolution level m to a dict with
                      'scaling', 'type1', 'type2', 'type3' arrays.
    """
    coefficients = {}
    current_data = data.copy()
    level = 0

    while current_data.shape[0] > 1:
        row_approximations = []
        row_details = []

        # Step 2a: Apply 1D transform to each row
        for r in range(current_data.shape[0]):
            approx, detail = transform_1d(current_data[r, :])
            row_approximations.append(approx)
            row_details.append(detail)

        # Stack row approximations to form intermediate matrix for column transform
        intermediate_matrix = [list(row) for row in row_approximations]

        col_approximations = []
        col_details_v = []
        col_details_d = []

        # Step 2b: Apply 1D transform to each column of the row-approximated matrix
        for c in range(intermediate_matrix[0].shape[0]):
            col_data = [row[c] for row in intermediate_matrix]
            approx, detail = transform_1d(col_data)
            col_approximations.append(approx)
            col_details_v.append(detail)

        # Extract diagonal (type 3) details by transforming columns of row details
        if row_details:
            num_cols = row_details[0].shape[0]
            for c in range(num_cols):
                col_data = [row[c] for row in row_details]
                approx, detail = transform_1d(col_data)
                col_details_d.append(detail)

        # Step 2c/d: Store coefficients for this level
        coefficients[level] = {
            'scaling': col_approximations,
            'type1': row_details,
            'type2': col_details_v,
            'type3': col_details_d
        }

        # Prepare for next level
        current_data = col_approximations
        level += 1

    return coefficients
```

**Parameters:**
*   `transform_1d`: The 1D wavelet transform kernel [S1, unofficial].
*   Resolution levels: Determined by the data size and desired granularity [G].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The 1D transform must handle boundaries correctly [G].
*   **Precision:** Multi-level decomposition may accumulate errors [G].
*   **Degenerate Input:** If the data size is not a power of 2, the decomposition may require padding or truncation at the finest/coarsest levels [G].

## Subtopics

### Optimized Non-Standard 2D Wavelet Decomposition
A modification to the standard non-standard technique that reduces computational requirements by skipping columns that contain only wavelet coefficients [S2, unofficial]. In the standard algorithm, the 1D transform is applied to all columns after the row transform. In the optimized version, the 1D transform is applied only to columns comprising data values (i.e., every alternate column is skipped) [S2, unofficial]. For a data set size of $s \times s$, the number of data elements processed by the 1D transform reduces from $2s^2$ to $1.5s^2$, a 25% reduction in computational cost [S2, unofficial]. This modification generates the same multiresolution data sets as the original algorithm [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The nonstandard decomposition is slightly more efficient than the standard decomposition [S1, unofficial]. The optimized variant reduces the number of 1D transforms by 25% [S2, unofficial].
*   **Memory Complexity:** Requires storage for scaling and detail coefficients at all levels [S1, unofficial].
*   **Strengths:** Direct control of resolution level $m$; square support for all basis functions; computational efficiency [S1, unofficial].
*   **Limitations:** Requires careful handling of boundary conditions; the optimization assumes specific data structures (skipping columns) which may not apply to all data layouts [S2, unofficial].
*   **When to use:** When direct resolution control and square support are required, and computational efficiency is a priority [S1, unofficial].

## Background
The nonstandard decomposition was introduced as an alternative to the standard row-then-column decomposition to overcome the limitations of mixed-resolution basis functions [S1, unofficial]. It is widely used in multiresolution representation and compression of surfaces and volumes [S1, unofficial]. The optimized variant was developed to further reduce computational requirements in implementations like LJFIPACK [S2, unofficial].

## Sources
[S1] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S2] Seamless Multiresolution Isosurfaces Using Wavelets, https://digital.library.unt.edu/ark:/67531/metadc702274/, fetched 2026-10-26 (unofficial)
