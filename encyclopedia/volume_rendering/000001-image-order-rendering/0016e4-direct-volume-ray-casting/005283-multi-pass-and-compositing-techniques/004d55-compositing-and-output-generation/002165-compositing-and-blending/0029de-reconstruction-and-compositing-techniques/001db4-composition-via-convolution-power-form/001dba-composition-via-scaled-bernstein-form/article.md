# Composition via Scaled Bernstein Form
## Overview
Composition via Scaled Bernstein Form (SB) evaluates the composition of a trivariate polynomial field with a ray parameterization, transforming a 3D function into a univariate function along a ray [S1]. It solves the problem of efficient numerical evaluation in direct volume ray casting by leveraging the scaled Bernstein basis [S1]. Unlike [Composition via Convolution (Power Form)](1591-composition-via-convolution-power-form.md), which uses power bases and convolution operators, SB maintains a uniform data representation throughout the pipeline, offering better numerical stability and avoiding the need for basis conversion when root finding is required [S1].
## How it works
**Inputs and Outputs:**
- Input: Trivariate polynomial coefficients $\tilde{b}_{ijk}$ for $i,j,k \in [0, d]$; ray direction components $u_x, u_y, u_z$; ray origin components $q_x, q_y, q_z$; polynomial degree $d$ [S1].
- Output: Univariate polynomial coefficients $\tilde{\mathbf{f}}$ representing the field values along the ray [S1].

**Data Structures:**
- Coefficients $\tilde{b}_{ijk}$: Stored as a 3D array of size $(d+1) \times (d+1) \times (d+1)$ [S1].
- Ray components: Scalars $u_e, q_e$ for $e \in \{x, y, z\}$, where $q_e = 1 - u_e$ [S1].
- Intermediate terms: Precomputed powers of $u_e$ and $q_e$ for each axis and exponent [S1].

**Numbered Steps:**
1. Precompute powers of $u_e$ and $q_e$ for $e \in \{x, y, z\}$ and exponents $0 \dots d$ [S1].
2. For each $i$ from $0$ to $d$:
   a. For each $j$ from $0$ to $d$:
      i. Compute the inner sum over $k$: $S_{ij} = \sum_{k=0}^d \tilde{b}_{ijk} \tilde{q}_z^{d-k} \tilde{u}_z^k$ using the precomputed powers [S1].
      ii. Multiply $S_{ij}$ by the $y$-axis basis terms $\tilde{q}_y^{d-j} \tilde{u}_y^j$ [S1].
   b. Multiply the result from step 2.a.ii by the $x$-axis basis terms $\tilde{q}_x^{d-i} \tilde{u}_x^i$ [S1].
3. Accumulate the results from step 2.b over all $i$ and $j$ to obtain $\tilde{\mathbf{f}}$ [S1].

**Formulas:**
The scaled Bernstein form uses basis functions defined by ray components $u_e$ and $q_e = 1 - u_e$ [S1]. The composed polynomial $\tilde{\mathbf{f}}$ is given by [S1]:
$$ \tilde{\mathbf{f}} = \sum_{i,j,k=0}^d \tilde{b}_{ijk} \cdot \tilde{q}_x^{d-i} \tilde{u}_x^i \cdot \tilde{q}_y^{d-j} \tilde{u}_y^j \cdot \tilde{q}_z^{d-k} \tilde{u}_z^k $$
This factors to reduce operations [S1]:
$$ \tilde{\mathbf{f}} = \sum_{i=0}^d \tilde{q}_x^{d-i} \tilde{u}_x^i \left( \sum_{j=0}^d \tilde{q}_y^{d-j} \tilde{u}_y^j \left( \sum_{k=0}^d \tilde{b}_{ijk} \tilde{q}_z^{d-k} \tilde{u}_z^k \right) \right) $$
For a single dimension, the composed coefficient sequence $\tilde{\mathbf{c}}$ can be computed recursively (Horner-like) [S1]:
$$ \tilde{\mathbf{c}} = \sum_{k=0}^d \tilde{b}_k \tilde{q}^{d-k} \tilde{u}^k = \tilde{b}_d \tilde{u}^d + \tilde{q} * (\tilde{b}_{d-1} \tilde{u}^{d-1} + \dots + \tilde{q} * (\tilde{b}_1 \tilde{u} + \tilde{b}_0 \tilde{q})) $$
The `*` operator denotes standard multiplication of basis terms. Precomputing and reusing $\tilde{q}_e^{d-k} \tilde{u}_e^k$ for $k=0 \dots d$ further reduces operations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_scaled_bernstein(b, u, q, d):
    # b: 3D array of coefficients b[i][j][k]
    # u, q: arrays of ray components for x, y, z (length 3)
    # Precompute powers for each axis
    u_pow = [[u[e]**k for k in range(d + 1)] for e in range(3)]
    q_pow = [[q[e]**k for k in range(d + 1)] for e in range(3)]

    f = 0.0
    for i in range(d + 1):
        for j in range(d + 1):
            # Inner sum over k
            c = 0.0
            for k in range(d + 1):
                c += b[i][j][k] * q_pow[2][d - k] * u_pow[2][k]
            # Multiply by y-basis terms
            term_y = c * q_pow[1][d - j] * u_pow[1][j]
            # Accumulate with x-basis terms
            f += term_y * q_pow[0][d - i] * u_pow[0][i]
    return f
```

**Parameters:**
- Degree $d$: Typically small (e.g., 3–5) for trivariate polynomials in volume rendering [G].
- Ray components: $u_e, q_e$ derived from ray direction and origin [G].

**Edge Cases and Pitfalls:**
- Numerical stability: The scaled Bernstein form offers better stability than power form, especially for high degrees [S1].
- Register usage: Naive implementation requires many registers; optimized versions (SB1, SB2) reduce register pressure by reusing memory for intermediate coefficients [S1].
- Precision: Ensure floating-point precision is maintained during nested multiplications to avoid accumulation errors [G].
- Boundary conditions: When $u_e$ or $q_e$ approach $0$ or $1$, power precomputation remains stable, but guard against underflow in extreme precision environments [G].
## Operating characteristics
- **Time Complexity:** Significantly lower than naive evaluation. Operation counts for $d=3$ (from [S1]): SB0 (no precomputation): 741 muls, 483 adds. SB1 (precomputed x innermost): 687 muls, 490 adds. SB2 (precomputed x innermost, variant): 720 muls, 558 adds [S1].
- **Memory Complexity:** Register usage is reduced compared to naive approach. SB0 uses 72 regs, SB1 uses 60 regs, SB2 uses 66 regs [S1].
- **Performance:** Relative execution times (normalized to slowest) for $d=3$: SB0: 26e-3, SB1: 23e-3, SB2: 22e-3 [S1].
- **Accuracy:** Mean Squared Error (MSE) scaled by $10^{-12}$: SB0: 5.15, SB1: 4.78, SB2: 4.78 [S1].
- **Strengths:** Uniform data representation, better numerical stability, avoids basis changes for root finding, fits well in GPU register space [S1].
- **Limitations:** More complex implementation than power form [G]. Precomputation adds memory overhead [G].
- **When to use:** When numerical stability is critical, or when root finding is needed later in the pipeline [S1]. When GPU register pressure is a bottleneck [S1].
- **When not to use:** If simplicity is preferred and stability is not a concern [G]. If memory bandwidth is the primary bottleneck and precomputation overhead is too high [G].
## Background
The scaled Bernstein form was proposed in [SR03] (cited in [S1]) as an alternative to the power form for polynomial evaluation in rendering [S1]. The method was highlighted in [S1] for its ability to reduce register usage and improve parallelism on GPUs by fitting the computation into limited register space [S1].
## Sources
[S1] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
