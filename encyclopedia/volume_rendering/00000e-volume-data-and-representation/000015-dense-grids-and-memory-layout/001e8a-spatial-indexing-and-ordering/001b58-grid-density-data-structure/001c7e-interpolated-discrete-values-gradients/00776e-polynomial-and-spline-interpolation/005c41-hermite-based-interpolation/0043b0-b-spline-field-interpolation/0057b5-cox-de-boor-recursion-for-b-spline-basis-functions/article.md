# Cox-de Boor recursion for B-spline basis functions

Also called: B-spline Evaluation via de Boor's Algorithm, Cox-de Boor algorithm, Cox-de Boor recursion, de Boor's algorithm

## Overview
The Cox-de Boor recursion is a numerically stable algorithm for evaluating B-spline basis functions [S2, unofficial]. It generalizes de Casteljau's algorithm for Bezier curves to B-splines [S2, unofficial]. It sets itself apart from direct polynomial evaluation by using local support properties to limit computation to only $n+1$ control points per segment, ensuring efficiency and numerical stability [S2, unofficial].

## How it works
**Inputs:**
- $x$: The parameter value at which to evaluate the basis functions [S2, unofficial].
- $n$: The degree of the B-spline [S2, unofficial].
- $U = \{u_0, u_1, \dots, u_{m}\}$: The knot vector, a non-decreasing sequence of knot values [S2, unofficial].

**Outputs:**
- $N_{i,n}(x)$: The value of the B-spline basis function of degree $n$ with index $i$ evaluated at $x$ [S2, unofficial].

**Data Structures:**
- A 2D array `basis` where `basis[i][r]` stores the value of the basis function $N_{i,r}(x)$ for degree $r$ and index $i$ [G].
- The knot vector $U$ is stored as a 1D array [G].

**Numbered Steps:**
1. **Initialize Degree 0:** Compute the basis functions of degree 0 ($r=0$) as piecewise constants: $N_{i,0}(x) = 1$ if $u_i \le x < u_{i+1}$, else 0 [S2, unofficial].
2. **Recursive Step:** For degrees $r = 1$ to $n$, compute the basis functions of degree $r$ using the linear combination of degree $r-1$ functions [S2, unofficial].
3. **Handle Zero Denominators:** If a denominator in the recursive formula is zero, the corresponding term is defined as zero [S1, unofficial].
4. **Result:** The value $N_{i,n}(x)$ is found in `basis[i][n]` [G].

**Formulas:**
The degree-0 basis functions are defined as piecewise constants [S2, unofficial]:
$$
N_{i,0}(x) = \begin{cases} 
1 & \text{if } u_i \le x < u_{i+1} \\
0 & \text{otherwise}
\end{cases}
$$
The recursive step for degree $r$ ($1 \le r \le n$) is [S2, unofficial]:
$$
N_{i,r}(x) = \frac{x - u_i}{u_{i+r} - u_i} N_{i,r-1}(x) + \frac{u_{i+r+1} - x}{u_{i+r+1} - u_{i+1}} N_{i+1,r-1}(x)
$$

**Parameters:**
- $n$: The degree of the B-spline. This determines the number of control points ($n+1$) influencing a segment [S2, unofficial].
- $u_i$: Knot values. Typically uniformly distributed between 0 and 1 for normalized parameter spaces [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $u_{i+r} = u_i$ or $u_{i+r+1} = u_{i+1}$, the denominator is zero. The implementation must explicitly check for this and set the corresponding term to zero [S1, unofficial].
- **Locality:** Only $n+1$ control points influence the curve segment for a given interval $[u_l, u_{l+1}]$. Specifically, the value is determined by control points $d_{l-n}, \dots, d_l$. Other control points have no influence [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cox_de_boor(x, knots, degree):
    """
    Evaluates B-spline basis functions using Cox-de Boor recursion.
    
    Args:
        x (float): The parameter value.
        knots (list of float): The knot vector U.
        degree (int): The degree n of the B-spline.
        
    Returns:
        list of float: The values of the basis functions N[i][degree] for all i.
    """
    num_knots = len(knots)
    # Number of basis functions of degree 0 is num_knots - 1
    num_basis_0 = num_knots - 1
    
    # Initialize basis array: basis[i][r] stores N_{i,r}(x)
    # Dimensions: (num_basis_0) x (degree + 1)
    basis = [[0.0] * (degree + 1) for _ in range(num_basis_0)]
    
    # Step 1: Initialize degree 0 basis functions
    for i in range(num_basis_0):
        if knots[i] <= x < knots[i+1]:
            basis[i][0] = 1.0
        else:
            basis[i][0] = 0.0
            
    # Step 2: Recursive step for degrees 1 to degree
    for r in range(1, degree + 1):
        # Number of basis functions of degree r is num_basis_0 - r
        for i in range(num_basis_0 - r):
            # First term: N_{i,r-1}(x)
            denom1 = knots[i + r] - knots[i]
            if denom1 == 0:
                term1 = 0.0
            else:
                term1 = ((x - knots[i]) / denom1) * basis[i][r-1]
                
            # Second term: N_{i+1,r-1}(x)
            denom2 = knots[i + r + 1] - knots[i + 1]
            if denom2 == 0:
                term2 = 0.0
            else:
                term2 = ((knots[i + r + 1] - x) / denom2) * basis[i+1][r-1]
                
            basis[i][r] = term1 + term2
            
    return basis
```

## Subtopics

### [Magnification-driven B-spline Interpolation](18904-magnification-driven-b-spline-interpolation.md)
Magnification-driven B-spline interpolation is a spatial resampling technique for homography, projection, and backprojection operations that adapts to local magnification factors to reduce edge artifacts and aliasing compared to linear interpolation. It solves the problem of nonstationarity in linear interpolation, which causes missing features during homography and artificial high-frequency patterns in adjoint operations. It sets itself apart from standard B-spline interpolation by explicitly incorporating the local Jacobian of the transformation into the sampling step and the correlation functions, ensuring that the interpolation kernel adapts to the local density of the source or detector grid.

### B-spline Interpolation via Inverse Filtering
This variant computes B-spline values recursively using a specific initialization for cardinal B-splines [S3, unofficial]. For degree 0, $\phi_0^{[2]}(k) = \delta_{k,1}$ [S3, unofficial]. The recursive step is $\phi_0^{[i+1]}(k) = \frac{k}{j} \phi_0^{[i]}(k) + \frac{j-k+1}{j} \phi_0^{[i]}(k-1)$ [S3, unofficial]. For cubic B-splines with torus topology, the system matrix $\mathbf{M}$ is a banded circulant matrix with coefficients $[1/6, 2/3, 1/6]$ shifted per row [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S#].
- **Memory Complexity:** Not given in the sources [S#].
- **Strengths:** Numerically stable and fast [S2, unofficial].
- **Limitations:** Requires a well-defined knot vector [G].
- **When to use:** Evaluating B-spline basis functions for interpolation [G].
- **When not to use:** When the knot vector is not available [G].

## Background
The algorithm was devised by Carl R. de Boor and is also known as the Cox-de Boor algorithm [S2, unofficial]. It is a generalization of de Casteljau's algorithm for Bezier curves [S2, unofficial]. The origin of the formulation is in physics, specifically in barycentric combinations and affine maps [S2, unofficial].

## Sources
[S1] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)
[S2] PDF Real-Time Volumetric Rendering of Fire in a Production System ..., https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)
[S3] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)
