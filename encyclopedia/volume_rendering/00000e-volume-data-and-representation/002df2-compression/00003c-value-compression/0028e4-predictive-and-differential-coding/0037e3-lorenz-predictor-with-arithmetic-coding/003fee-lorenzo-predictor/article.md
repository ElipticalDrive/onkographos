# Lorenzo Predictor

Also called: Lorenzo compression, n-dimensional Lorenzo predictor, n-dimensional parallelogram predictor

## Overview
The Lorenzo predictor is an isotropic predictive coding method for $n$-dimensional scalar fields that estimates a sample value from its $2^n - 1$ immediate neighbors in a regular grid to generate residuals for compression [S1, unofficial]. It is distinguished from anisotropic scanline predictors by exploiting data coherence in all dimensions and is the simplest isotropic predictor capable of exactly reconstructing all polynomials of degree less than $n$ [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An $n$-dimensional scalar field $F$ defined on a grid with dimensions $D_1 \times D_2 \times \dots \times D_n$ [S1, unofficial].
*   **Output:** A stream of encoded residuals (differences between actual values and predictions) [S1, unofficial].

**Data Structures:**
*   **Footprint Buffer:** A circular FIFO queue storing necessary neighbor values [S1, unofficial]. For a dataset of size $D^n$, the footprint size is $D^{n-1} + D^{n-2} + \dots + D + 1$ [S1, unofficial]. This allows out-of-core processing where only a single $(n-1)$-dimensional slice plus smaller sub-slices are kept in memory [S1, unofficial].
*   **Coordinates:** Traversal uses a recursive state $(d, x_1, \dots, x_n)$ where $d$ is the current recursion depth/dimension, $x_i$ are coordinates, and $-1$ indicates an unassigned coordinate [S1, unofficial].

**Numbered Steps:**
1.  Initialize the recursion with `Lorenzo(n, -1, -1, ..., -1)` [S1, unofficial].
2.  In `Lorenzo(d, x_1, ..., x_n)`:
    *   If all $x_i \neq -1$:
        *   Compute prediction $E$ using the formula below based on the $2^n - 1$ neighbors already in the footprint [S1, unofficial].
        *   Compute residual $R = F[x_1, \dots, x_n] - E$ [S1, unofficial].
        *   Encode $R$ (losslessly or lossily) [S1, unofficial].
        *   Update the footprint with the actual value $F[x_1, \dots, x_n]$ to be used by future predictions [S1, unofficial].
    *   Else (some $x_i = -1$):
        *   Identify $k$, the greatest index such that $x_k = -1$ [S1, unofficial].
        *   Recursively call `Lorenzo(d-1, x_1, ..., x_{k-1}, 0, x_{k+1}, ..., x_n)` to initialize the current dimension's start [S1, unofficial].
        *   Loop $i$ from $1$ to $d_{max}$ (size of dimension $d$):
            *   Recursively call `Lorenzo(d, x_1, ..., x_{k-1}, i, x_{k+1}, ..., x_n)` [S1, unofficial].

**Formulas:**
For a target vertex $v$ (represented as the all-ones vector $(1, 1, \dots, 1)$ in the local unit cube relative to the traversal order), the predicted value $E(v)$ is:
$$E(v) = \sum_{u \in U} (-1)^{c_0(u)+1} F(u)$$
Where:
*   $U = \mathbb{Z}_2^n - \{v\}$ is the set of $2^n - 1$ previously processed neighbors (vertices of the unit cube excluding $v$) [S1, unofficial].
*   $c_0(u)$ is the number of coordinates in $u$ that equal zero [S1, unofficial].
*   $c_0(u)$ can be computed as $n - c_1(u) = n - (u \cdot v)$, where $n$ is the dimension, $c_1(u)$ is the number of coordinates in $u$ equal to one, and $u \cdot v$ is the dot product of $u$ and $v=(1,1,\dots,1)$ [S1, unofficial].
*   Weights alternate by graph distance on the hypercube: immediate neighbors (1st degree) get $+1$, second-degree neighbors get $-1$, third-degree get $+1$, etc. [S1, unofficial].

**Parameters:**
*   $n$: Dimension of the predictor (and dataset) [S1, unofficial].
*   $d_{max}$: Number of samples in the current dimension [S1, unofficial].
*   $k$: Greatest index where $x_k = -1$, identifying the current dimension being iterated [S1, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Polynomial Degree Limit:** The predictor cannot recover the value of an $n$-th degree polynomial at the corner $v$ from the other corners because it cannot differentiate the monomial $x_1 x_2 \dots x_n$ (which is 1 at $v$ and 0 elsewhere on the cube) from the zero polynomial [S1, unofficial].
*   **Dimension Lengths:** If dimensions have different lengths, the footprint size depends on the traversal order [S1, unofficial]. The order should be chosen to minimize the footprint size [S1, unofficial].
*   **Memory Scarcity:** If memory is scarce for the arithmetic encoder's probability table, only frequently occurring small corrections around zero need to be compressed [S1, unofficial]. Occasional large corrections can be flagged and transmitted verbatim [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_prediction(coords, footprint):
    """Compute E(v) = sum_{u in U} (-1)^{c0(u)+1} F(u) using the footprint buffer."""
    n = len(coords)
    prediction = 0.0
    # Iterate over all 2^n - 1 neighbors in the unit cube
    for mask in range(1, 1 << n):
        u = []
        c0 = 0
        for j in range(n):
            if (mask >> j) & 1:
                u.append(coords[j])
            else:
                u.append(coords[j] - 1)
                c0 += 1
        # Weight is (-1)^(c0 + 1)
        weight = 1 if (c0 + 1) % 2 == 0 else -1
        # Retrieve value from footprint (standard FIFO lookup)
        prediction += weight * footprint[tuple(u)]
    return prediction

def lorenzo(d, coords, dmax_list, footprint, encoder):
    """Recursive traversal for Lorenzo compression."""
    n = len(dmax_list)
    # Find k: greatest index where coords[k] == -1
    k = -1
    for i in range(n - 1, -1, -1):
        if coords[i] == -1:
            k = i
            break
    if k == -1:
        # All coordinates assigned: predict, encode, update footprint
        prediction = compute_prediction(coords, footprint)
        actual = dataset[coords]  # Standard array access to scalar field
        encoder.encode(actual - prediction)
        # Update circular FIFO footprint with actual value
        footprint[tuple(coords)] = actual
    else:
        # Initialize current dimension start
        coords[k] = 0
        lorenzo(d - 1, coords, dmax_list, footprint, encoder)
        # Iterate through dimension d
        for i in range(1, dmax_list[k]):
            coords[k] = i
            lorenzo(d, coords, dmax_list, footprint, encoder)
```

## Subtopics

### Lorenzo Lossy Compression with Residual Encoding
Lossy compression using the Lorenzo predictor allows a small discrepancy between compressed and real data to improve the compression ratio, with a 5% tolerance reducing file size by half [S2, unofficial]. It supports two error metrics: $L_\infty$ (maximum error) and $L_2$ (root mean square error) [S2, unofficial]. To guarantee $L_\infty$ error does not exceed a threshold, residuals are quantized and values at the scalar field are readjusted to compensate for error accumulation, with adjusted corrections encoded losslessly [S2, unofficial]. Using a context arithmetic encoder (using the actual prediction as context) provides a 25% gain over an adaptive arithmetic encoder [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** The footprint size is $D^{n-1} + D^{n-2} + \dots + D + 1$ for a dataset of size $D^n$, allowing out-of-core processing with only a small buffer in core memory [S1, unofficial].
*   **Time:** Linear in the number of samples, with $O(2^n)$ operations per sample for prediction [S1, unofficial].

**Measured Performance:**
*   On a 4D house fire dataset (43,202,395 bytes uncompressed), 4D Lorenzo compression achieved 524,768 bytes (1.21% of total), outperforming 3D slice compression (1,076,587 bytes, 2.49%) by 50% [S1, unofficial].
*   On a LLNL fluid mixing dataset, 3D Lorenzo predictor on time slices produced 304,937,058 bytes (1.77 bits/symbol), while 4D prediction produced 318,871,620 bytes (1.85 bits/symbol) [S1, unofficial]. 3D was better due to temporal subsampling reducing coherence [S1, unofficial].
*   For a 3D predictor applied to a cubic function, the relative error is between 3% and 8% ($L_\infty$ sense) [S1, unofficial]. For a 4D predictor applied to a quartic function, the relative error is less than 1% [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Isotropic prediction exploits data coherence in all dimensions [S1, unofficial]. Exact reconstruction of polynomials of degree $< n$ [S1, unofficial]. Out-of-core capability [S1, unofficial].
*   **Limitations:** Cannot recover $n$-th degree polynomials [S1, unofficial]. Performance degrades if data coherence is low (e.g., due to subsampling) [S1, unofficial].

## Background
The Lorenzo predictor was introduced in the paper "Out-of-Core Compression and Decompression of Large n-Dimensional Scalar Fields" [S1, unofficial]. It extends a simple two-dimensional parallelogram predictor to higher dimensions [S1, unofficial]. The specific origin of the name is not given in the sources [S1, unofficial]. It is used for compressing large $n$-dimensional scalar fields [S1, unofficial].

## Sources
[S1] Out-of-Core Compression and Decompression of Large n-Dimensional Scalar Fields, https://digital.library.unt.edu/ark:/67531/metadc1406792/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
[S2] Out-of-Core Compression and Decompression of Large n-Dimensional Scalar Fields, https://digital.library.unt.edu/ark:/67531/metadc1404787/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
