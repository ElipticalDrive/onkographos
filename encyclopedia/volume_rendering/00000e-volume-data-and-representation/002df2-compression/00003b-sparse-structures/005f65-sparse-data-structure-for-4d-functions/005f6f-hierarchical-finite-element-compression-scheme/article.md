# Hierarchical Finite Element Compression Scheme

Also called: Sparse Data Structure Compression, Uniform 4D Compression Scheme

## Overview
The Hierarchical Finite Element Compression Scheme is a uniform 4D compression method that replaces traditional quantization and encoding steps with a dedicated sparse data structure, enabling efficient random access for hyperslice reconstruction of large multidimensional scalar fields [S1, unofficial]. It sets itself apart from wavelet-based approaches by constructing non-overlapping basis functions within a subvolume, which significantly reduces the computational cost of the reconstruction algorithm [S1, unofficial]. It builds on [Sparse Data Structure for 4D Functions](17886-sparse-data-structure-for-4d-functions.md) by providing the specific mathematical foundation and compression logic required to populate that structure [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A multidimensional scalar field defined on a domain $[a, b]^d$ (typically $d=4$) [S1, unofficial].
- **Output:** A compressed representation consisting of hierarchical coefficients stored in the sparse data structure [S1, unofficial].

**Data Structures:**
The core representation is a hierarchical basis over the approximation space $\mathcal{V}_h$ [S1, unofficial]. For a single dimension, the domain is subdivided into $N = 2^n$ subintervals [S1, unofficial]. The space $\mathcal{V}_h$ has dimension $2N + 1$, corresponding to the $(N+1)$ grid points $x_i$ and the $N$ midpoints $x_{i+1/2}$ [S1, unofficial]. Coefficients are stored in a flat array or tree structure aligned with the hierarchical basis functions $L_i(x)$ [S1, unofficial].

**Definitions:**
- Let $N = 2^n$ be the number of subintervals per dimension, where $n$ is an integer controlling the discretization resolution [S1, unofficial].
- The domain interval $[a, b]$ is subdivided into $N$ regularly spaced subintervals $I_i = [x_i, x_{i+1}]$ for $0 \le i < N$, with uniform step size $h = x_{i+1} - x_i$ [S1, unofficial].
- A scalar function $f: [a, b] \to \mathbb{R}$ is approximated by $f_h: [a, b] \to \mathbb{R}$ such that on each subinterval $I_i$, $f_h|_{I_i} \in \mathcal{P}_2$, where $\mathcal{P}_2$ is the vector space spanned by polynomials of degree at most 2 [S1, unofficial].
- The approximation is decomposed onto the basis as $f_h(x) = \sum_{i=0}^{2N} c_i L_i(x)$ [S1, unofficial].
- The basis functions satisfy a Kronecker delta relationship, meaning each coefficient $c_i$ directly corresponds to a function value at a specific node or midpoint [S1, unofficial].

**Algorithm Steps:**
1. **Discretization:** Subdivide the 1D domain $[a, b]$ into $N = 2^n$ uniform subintervals $I_i = [x_i, x_{i+1}]$ with step size $h = (b-a)/N$ [S1, unofficial].
2. **Basis Construction:** Construct the hierarchical basis $\{L_i(x)\}_{i=0}^{2N}$ for the space $\mathcal{V}_h$ using piecewise quadratic polynomials [S1, unofficial]. The basis functions are designed to be non-overlapping within a subvolume to minimize reconstruction cost [S1, unofficial].
3. **Hierarchical Refinement:** The basis is constructed by considering multiple levels of refinement [S1, unofficial]. Let $h_j = 2^{n-j} h$ for $0 \le j \le n$ [S1, unofficial].
4. **Compression (Coefficient Calculation):** Compute the coefficients $c_i$ by projecting the input function values onto the basis functions, leveraging the Kronecker delta property to map grid and midpoint values directly to coefficients [S1, unofficial]. This step replaces quantization and encoding [S1, unofficial].
5. **Storage:** Store the computed coefficients in the sparse data structure [S1, unofficial]. Extend the 1D scheme to 4D using tensor products of 1D transformations [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_1d(nodes, midpoints):
    """
    Compress a 1D function using hierarchical finite elements.
    Args:
        nodes: Array of function values at grid points x_i (size N+1).
        midpoints: Array of function values at midpoints x_{i+1/2} (size N).
    Returns:
        coeffs: Array of hierarchical coefficients (size 2N+1).
    """
    N = len(nodes) - 1
    coeffs = [0.0] * (2 * N + 1)
    # Map nodal and midpoint values to coefficients based on Kronecker delta property
    for i in range(N + 1):
        coeffs[2 * i] = nodes[i]
    for i in range(N):
        coeffs[2 * i + 1] = midpoints[i]
    return coeffs

def reconstruct_1d(coeffs):
    """
    Reconstruct function values from hierarchical coefficients.
    Args:
        coeffs: Array of hierarchical coefficients (size 2N+1).
    Returns:
        nodes: Array of reconstructed grid point values.
        midpoints: Array of reconstructed midpoint values.
    """
    N = (len(coeffs) - 1) // 2
    nodes = [0.0] * (N + 1)
    midpoints = [0.0] * N
    for i in range(N + 1):
        nodes[i] = coeffs[2 * i]
    for i in range(N):
        midpoints[i] = coeffs[2 * i + 1]
    return nodes, midpoints
```

**Edge Cases and Pitfalls:**
- **Precision:** The linear complexity relies on the sparsity of the coefficients; non-smooth functions may require more coefficients, reducing compression efficiency [S1, unofficial].
- **Boundary Conditions:** The uniform subdivision assumes the domain is $[a, b]$ [S1, unofficial].
- **Degenerate Input:** If $n=0$, $N=1$, the structure represents a single interval [S1, unofficial].

## Subtopics

### [Hierarchical Finite Element Slice Extraction](17924-hierarchical-finite-element-slice-extraction.md)
An algorithm for reconstructing a 2D slice from the compressed 4D function using Lagrange polynomials at the finest resolution level. It leverages the non-overlapping basis property for efficient random access. Choose this when you need to visualize specific hyperslices of the 4D data without reconstructing the entire volume.

## Operating characteristics
- **Time Complexity:** The compression and reconstruction algorithms operate with linear time complexity $O(N)$ with respect to the number of subintervals [S1, unofficial].
- **Memory Complexity:** The memory usage is proportional to the number of non-zero coefficients stored in the sparse structure [S1, unofficial].
- **Strengths:**
    - Linear complexity for both compression and reconstruction [S1, unofficial].
    - Non-overlapping basis functions reduce reconstruction cost compared to wavelets [S1, unofficial].
    - Locality enables efficient parallelization [S1, unofficial].
    - The scheme suppresses quantization and encoding steps [S1, unofficial].
- **Limitations:**
    - Requires a uniform grid structure [S1, unofficial].
- **When to Use:** Use this method when visualizing large 4D scalar fields where efficient random access for slice extraction is critical [S1, unofficial].
- **When Not to Use:** Avoid if adaptive grid resolution is required, as the scheme uses a uniform subdivision [S1, unofficial].

## Background
The hierarchical representation concept originates from reference [17] cited in [S1, unofficial], which shares similarities with wavelets and multiresolution analysis but prioritizes non-overlapping basis functions for reconstruction efficiency [S1, unofficial]. The compression scheme stays within the framework of multiresolution analysis and uses tensor products of 1D transformations to handle the 4D case [S1, unofficial]. The main motivation for avoiding wavelets was to build non-overlapping basis functions within a subvolume, reducing the computational cost of the reconstruction algorithm [S1, unofficial].

## Sources
[S1] A dedicated Compression Scheme for Large Multidimensional Functions Visualization, https://inria.hal.science/inria-00591076v1, fetched 2026-10-26 (unofficial)
