# Hierarchical Finite Element Slice Extraction

Also called: 2D slice extraction from 4D function, Slice Extraction Algorithm

## Overview
Hierarchical Finite Element Slice Extraction is an algorithm for reconstructing a 2D slice $S_2$ from a compressed 4D function $f_c$ given a focus point $p$ [S1, unofficial]. It leverages the finite element property to compute function values at the finest resolution level using Lagrange polynomials, enabling efficient random access for hyperslice reconstruction [S1, unofficial].

## How it works
**Inputs:**
- $p$: The focus point (coordinates in the 4D domain).
- $f_c$: The compressed 4D function data structure.
- $n$: The maximum resolution level (domain size is $2^n$).
- $h$: The base grid spacing.

**Outputs:**
- $S_2$: A 2D slice (array of values) initialized to undefined.

**Data Structures:**
- $f_c$: A sparse structure supporting random access. The existence of a value at a coordinate is checked via `fc(c)` [S1, unofficial]. The structure implicitly defines elements; an element $I_{ij}$ exists if its center $C(I_{ij})$ is present in $f_c$ [S1, unofficial].

**Parameters:**
- $h$: Base grid spacing.
- $n$: Number of resolution levels.
- $M$: Number of points in the output slice.

**Algorithm Steps:**
1. Initialize output slice $S_2$ to undefined [S1, unofficial].
2. Iterate through resolution levels $j$ from $n-1$ down to $1$ (step -1) [S1, unofficial].
3. Calculate the grid spacing $h_j$ for the current level: $h_j = 2^{n-j} h$ [S1, unofficial].
4. Calculate the center coordinate $c$ for the current dimension relative to focus point $p$: $c = \lfloor p/h_j \rfloor h_j + h_j/2$ [S1, unofficial].
5. Iterate through possible element centers $c_2$ starting from $h_j/2$ up to $2^n$ (step $h_j$) [S1, unofficial].
6. Check if the function value exists at center $c$ in the compressed function $f_c$ [S1, unofficial].
7. Define the interval bounds $m$ and $M$ for the element intersection: $m = c_2 - h_j/2$ and $M = c_2 + h_j/2$ [S1, unofficial].
8. Build the Lagrange polynomial $L$ using the compressed function $f_c$, level $j$, center $c$, and focus point $p$ [S1, unofficial].
9. Iterate through slice coordinates $x_2$ from $m$ to $M$ (step $h$) [S1, unofficial].
10. If $S_2(x_2)$ is not yet defined, evaluate the polynomial $L$ at $x_2$ and store the result in $S_2(x_2)$ [S1, unofficial]. The evaluation uses the normalized coordinate $(x_2 - m)/(M - m)$ [S1, unofficial].

**Polynomial Construction:**
The approximation of function $f$ on the interval $[c_2 - h_j/2, c_2 + h_j/2]$ is a 1D Lagrange polynomial [S1, unofficial]. By considering the reference element $[0, 2]$, the reference polynomial $L(x)$ is defined as [S1, unofficial]:
$$
L(x) = f_0 + (f_1 - f_0)x + \frac{1}{2}(f_2 - 2f_1 + f_0)x(x - 1)
$$
where:
- $f_0 = f_c(p_1, c_2 - h_j/2)$
- $f_1 = f_c(p_1, c_2)$
- $f_2 = f_c(p_1, c_2 + h_j/2)$

The center of element $I_{ij}$ is defined as [S1, unofficial]:
$$
C(I_{ij}) = \frac{x_i + x_{i+1}}{2} = x_i + \frac{h_j}{2}
$$

**Missing Values Handling:**
If the required function values ($f_0, f_1, f_2$) do not exist in $f_c$, they must be computed using a similar 1D Lagrange polynomial in the other dimension [S1, unofficial]. For example, if $f_0$ is missing, it is built using $f_c(c_1 - h_j/2, c_2 - h_j/2)$, $f_c(c_1, c_2 - h_j/2)$, and $f_c(c_1 + h_j/2, c_2 - h_j/2)$ evaluated at $p_1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_slice(f_c, p, n, h):
    """
    Extracts a 2D slice S2 from a compressed 4D function f_c.
    Implements the 1D slice extraction logic from Algorithm 2 of [S1, unofficial].
    """
    domain_size = 2**n
    num_points = int(domain_size / h)
    S2 = [[None] * num_points for _ in range(num_points)]

    def get_node_value(fc, x1, x2):
        """Retrieve value or compute via fallback polynomial if missing [S1, unofficial]."""
        if (x1, x2) in fc:
            return fc[(x1, x2)]
        # Fallback: build using 1D polynomial in the orthogonal dimension [S1, unofficial]
        # Example for missing f0: interpolate along x1 at fixed x2 = c2 - h_j/2
        # This requires recursive or iterative fallback; implemented as a direct lookup here [G]
        return None

    def build_polynomial(fc, j, c, p, c2, h_j):
        """Construct Lagrange polynomial coefficients f0, f1, f2 [S1, unofficial]."""
        f0 = get_node_value(fc, p[0], c2 - h_j / 2)
        f1 = get_node_value(fc, p[0], c2)
        f2 = get_node_value(fc, p[0], c2 + h_j / 2)
        return f0, f1, f2

    def evaluate_polynomial(f0, f1, f2, x_ref):
        """Evaluate reference Lagrange polynomial on [0, 2] [S1, unofficial]."""
        return f0 + (f1 - f0) * x_ref + 0.5 * (f2 - 2 * f1 + f0) * x_ref * (x_ref - 1)

    for j in range(n - 1, 0, -1):
        h_j = (2 ** (n - j)) * h
        c = (int(p / h_j) * h_j) + (h_j / 2)
        
        c2 = h_j / 2
        while c2 <= domain_size:
            if c in f_c:
                m = c2 - (h_j / 2)
                M = c2 + (h_j / 2)
                
                f0, f1, f2 = build_polynomial(f_c, j, c, p, c2, h_j)
                
                x2 = m
                while x2 <= M:
                    idx = int(x2 / h)
                    if S2[idx] is None:
                        x_norm = (x2 - m) / (M - m)
                        val = evaluate_polynomial(f0, f1, f2, x_norm)
                        S2[idx] = val
                    x2 += h
            c2 += h_j
    return S2
```

## Operating characteristics
- **Time Complexity:** $O(M)$, where $M$ is the number of points in the slice [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Execution speed depends on the efficiency of random accesses to $f_c$ values [S1, unofficial]. The amount of computation is not very important [S1, unofficial].
- **Strengths:** Enables interactive performance by keeping efficient random accesses and loading the whole compressed function into core memory [S1, unofficial].
- **Limitations:** Performance is heavily dependent on the underlying data structure's random access efficiency [S1, unofficial].

## Background
The technique applies to the reconstruction of slices from 4D compressed functions, extending the principle from 2D to higher dimensions via tensor product construction [S1, unofficial]. It is primarily used for the interactive exploration of large multidimensional datasets [S1, unofficial].

## Sources
[S1] A dedicated Compression Scheme for Large Multidimensional Functions Visualization, https://inria.hal.science/inria-00591076v1, fetched 2026-10-26 (unofficial)
