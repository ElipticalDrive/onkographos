# Endpoint-Interpolating B-spline MRA

Also called: B-spline MRA with multiple knots at endpoints, B-spline boundary handling via multiple knots, Multiple Knots Boundary Construction, Multiple knots method

## Overview
Endpoint-Interpolating B-spline MRA constructs a multi-resolution analysis on the bounded interval $L^2[0, 1]$ by introducing multiple knots at the endpoints of the knot sequence [S2, unofficial]. It solves the problem of artificial discontinuities and basis function count inflation that arise when naively truncating the signal or using zero-padding [S1, unofficial][S2, unofficial]. It is one of several boundary extension strategies, alongside zero-padding, periodization, and repetition, distinguished by enforcing continuity through knot multiplicity at the endpoints [S1, unofficial].

## How it works
**Inputs:**
- B-spline order $j$ (e.g., $j=4$ for cubic) [S2, unofficial].
- Resolution level $m$ (integer, typically $m \le 0$) [S1, unofficial].
- A scalar field $f(x)$ defined on $[0, 1]$ [S2, unofficial].

**Outputs:**
- Approximation coefficients for subspace $V_m$ [S2, unofficial].
- Detail coefficients for subspace $W_m$ [S2, unofficial].
- The basis functions spanning $V_m$ and $W_m$ [S2, unofficial].

**Data Structures:**
- **Knot Sequence ($t_m^j$):** A sorted list of $2^m + 2j$ knots on $[0, 1]$ [S2, unofficial].
  - Indices $-j+1$ to $0$: value $0$.
  - Indices $1$ to $2^m-1$: value $k \cdot 2^{-m}$ [S2, unofficial].
  - Indices $2^m$ to $2^m+j-1$: value $1$.
- **Index Sets:**
  - Left Boundary (LB) scaling indices: $S_m^{LB}(\phi^{[j]}) = \{p \in \mathbf{Z} \mid -j + 1 \leq p \leq -1\}$ [S1, unofficial].
  - Inner (I) scaling indices: $S_m^I(\phi^{[j]}) = \{p \in \mathbf{Z} \mid 0 \leq p \leq 2^{-m} - j\}$ [S1, unofficial].
  - Right Boundary (RB) scaling indices: $S_m^{RB}(\phi^{[j]}) = \{p \in \mathbf{Z} \mid 2^{-m} - j + 1 \leq p \leq 2^{-m} - 1\}$ [S1, unofficial].
  - Wavelet indices are derived similarly based on support constraints [S1, unofficial].

**Steps:**

1.  **Determine Minimum Resolution ($m_0$):**
    Choose $m_0$ such that $j < 2^{-m_0}$ for scaling functions and $(2j - 1) < 2^{-m_0}$ for wavelets to guarantee disjoint supports at small $m$ [S1, unofficial].

2.  **Construct the Knot Sequence:**
    Define the knot sequence $t_m^j$ on $[0, 1]$ with multiple knots at the endpoints [S2, unofficial]:
    $$
    t_m^{-j+1} = \dots = t_m^0 = 0
    $$
    $$
    t_m^k = k \cdot 2^{-m}, \quad k = 1, \dots, 2^m - 1
    $$
    $$
    t_m^{2^m} = \dots = t_m^{2^m+j-1} = 1
    $$

3.  **Define Scaling Functions ($V_m$):**
    The approximation subspace $V_m$ is spanned by B-splines $B_{mp}^j(x) = N^j(2^m x - p)$ for $p=0, \dots, 2^m-j$, where $N^j$ is the cardinal B-spline of order $j$ [S2, unofficial]. The index $p$ ranges over the union of LB, I, and RB sets defined above [S2, unofficial].
    - For $p \in S_m^{LB}$, the basis function contains a multiple knot at $0$ [S2, unofficial].
    - For $p \in S_m^{RB}$, the basis function contains a multiple knot at $1$ [S2, unofficial].
    - For $p \in S_m^I$, the basis function is a standard translated cardinal B-spline [S2, unofficial].

4.  **Generate Right Boundary (RB) Functions:**
    Compute LB and I functions directly. Generate RB functions using symmetry and reindexing of the corresponding LB functions [S1, unofficial]. This reduces computational effort by leveraging the symmetry of the B-spline basis [S1, unofficial].

5.  **Define Wavelet Functions ($W_m$):**
    The detail subspace $W_m$ is the orthogonal complement of $V_{m-1}$ in $V_m$ [S2, unofficial]. The wavelets $\psi_{mp}^{[j]}$ are constrained to be orthogonal to the scaling functions in $V_m$ [S2, unofficial]. The support of a wavelet is $\text{supp}\left(\psi_{mp}^{[j]}\right) = [2^m p, 2^m(2j-1+p)]$ [S1, unofficial]. Wavelets are classified into LB, I, and RB sets based on their support intersection with $[0, 1]$ [S1, unofficial]. Special boundary wavelets and scaling functions have to be introduced to deal with the interval [S1, unofficial].

6.  **Compute Coefficients:**
    Project the input signal $f(x)$ onto the basis functions. (Coefficient projection algorithm is not detailed in the sources.) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_knot_sequence(m, j):
    knots = [0.0] * j
    for k in range(1, 2**m):
        knots.append(k * (2.0 ** -m))
    knots.extend([1.0] * j)
    return knots

def get_index_sets(m, j):
    lb_indices = list(range(-j + 1, 0))
    i_indices = list(range(0, int(2**(-m) - j) + 1))
    rb_indices = list(range(int(2**(-m) - j) + 1, int(2**(-m))))
    return lb_indices, i_indices, rb_indices

def generate_basis_functions(m, j, lb_indices, i_indices, rb_indices):
    basis = []
    for p in i_indices:
        basis.append({'type': 'inner', 'index': p, 'order': j})
    for p in lb_indices:
        basis.append({'type': 'lb', 'index': p, 'order': j})
    for p in rb_indices:
        basis.append({'type': 'rb', 'index': p, 'order': j})
    return basis

def endpoint_interpolating_mra(f, m, j):
    knots = compute_knot_sequence(m, j)
    lb, i, rb = get_index_sets(m, j)
    basis = generate_basis_functions(m, j, lb, i, rb)
    # Coefficient projection onto basis functions is not detailed in the sources.
    return basis, knots
```

**Edge Cases and Pitfalls:**
- **Precision:** The use of multiple knots reduces continuity at the boundaries. Ensure numerical integration handles the reduced smoothness correctly [G].
- **Boundary Discontinuities:** Unlike periodization, this method does not assume periodicity [S1, unofficial]. It assumes the function values at the boundaries are handled by the multiple knots, which enforce specific derivative constraints (interpolating behavior at endpoints for certain orders) [S2, unofficial].
- **Support Overlap:** If $m$ is not chosen small enough relative to $j$, the supports of boundary functions may overlap in unintended ways, violating the MRA structure [S1, unofficial].

## Subtopics

### [Boundary Conditions for Wavelet Transform on Intervals](23726-boundary-conditions-for-wavelet-transform-on-intervals.md)
This method applies wavelet transforms, originally formulated for the infinite real line $\mathbb{R}$, to finite datasets confined to the interval $[0, 1]$. It solves the problem of artificial discontinuities and basis function count inflation that arise when naively truncating the signal. It distinguishes itself from sibling methods by offering specific extension strategies—Spatial Windowing, Reflection, Repetition, and Multiple Knots—each imposing different continuity and symmetry constraints on the extended function $\tilde{f}(x)$.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Avoids artificial discontinuities associated with zero-padding [S2, unofficial]. Provides a strict local support basis suitable for efficient computation [S2, unofficial]. Symmetry allows for efficient generation of right boundary functions from left boundary functions [S1, unofficial].
- **Limitations:** Requires careful selection of $m_0$ to ensure valid basis construction [S1, unofficial].
- **When to use:** When boundary artifacts are critical and the signal does not exhibit periodic behavior [S1, unofficial].
- **When not to use:** If periodic boundary conditions are appropriate for the data, periodization is simpler [S1, unofficial].

## Background
- **Origin:** Endpoint-interpolating B-spline wavelets intrinsically defined on the bounded interval $L^2[0, 1]$ were first introduced by Chui and Quak [S2, unofficial].
- **Development:** Efficient decomposition and reconstruction algorithms based on these bases were proposed by [30] (cited in [S2, unofficial]).
- **Usage:** Not given in the sources.

## Sources
[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)
[S2] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
