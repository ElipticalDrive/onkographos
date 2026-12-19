# Real Spherical Harmonic Basis Functions

Also called: Condon-Shortley Phase SH, SH Basis Functions

## Overview
Real Spherical Harmonic (SH) basis functions provide a real-valued orthogonal basis for representing directional functions on the unit sphere $S^2$, avoiding the complex arithmetic required by the standard complex SH basis [G]. They are constructed by combining complex basis functions with positive and negative orders into cosine and sine terms, typically incorporating the Condon-Shortley phase factor $(-1)^m$ [S1].

## How it works
**Inputs:** Direction vector $\omega = (x, y, z)$ in Cartesian coordinates, normalized such that $r = \sqrt{x^2 + y^2 + z^2} = 1$ (or general $r$ for homogeneous variants) [G]. Maximum degree $L$ [G].

**Outputs:** A vector of basis values $Y_{lm}(\omega)$ for $l \in \{0, \dots, L\}$ and $m \in \{-l, \dots, l\}$ [G].

**Data Structures:**
The basis functions are indexed by degree $l$ and order $m$ [G]. They are stored in a 1D array using the linear index mapping:
$$ i = l^2 + l + m $$
This ensures contiguous storage for each degree $l$ [G]. The total number of coefficients for maximum degree $L$ is $n = (L + 1)^2$ [G].

**Formulas:**
The real basis function $Y_{lm}(\theta, \phi)$ is defined as [G]:
$$
Y_{lm}(\theta, \phi) =
\begin{cases}
\sqrt{2} K_{lm} (-1)^m \cos(m\phi) P_l^m(\cos(\theta)), & \text{if } m > 0 \\
K_{l0} P_l^0(\cos(\theta)), & \text{if } m = 0 \\
\sqrt{2} K_{lm} (-1)^m \sin(-m\phi) P_l^{-m}(\cos(\theta)), & \text{if } m < 0
\end{cases}
$$
where $K_{lm} = \sqrt{\frac{2l + 1}{4\pi} \frac{(l - m)!}{(l + m)!}}$ [G]. The factor $(-1)^m$ is the Condon-Shortley phase, explicitly included in the Cartesian forms provided by [S1].

**Explicit Cartesian Forms (Degrees 0–3):**
Using $r = \sqrt{x^2 + y^2 + z^2}$, the basis functions for $l=0$ to $3$ are [S1]:

**Degree 0 ($l=0$):**
$$ Y_{0,0} = \frac{1}{2} \sqrt{\frac{1}{\pi}} $$

**Degree 1 ($l=1$):**
$$ Y_{1,-1} = -\sqrt{\frac{3}{4\pi}} \frac{y}{r} $$
$$ Y_{1,0} = \sqrt{\frac{3}{4\pi}} \frac{z}{r} $$
$$ Y_{1,1} = -\sqrt{\frac{3}{4\pi}} \frac{x}{r} $$

**Degree 2 ($l=2$):**
$$ Y_{2,-2} = \frac{1}{2} \sqrt{\frac{15}{\pi}} \frac{xy}{r^2} $$
$$ Y_{2,-1} = -\frac{1}{2} \sqrt{\frac{15}{\pi}} \left(-\frac{yz}{r^2}\right) $$
$$ Y_{2,0} = \frac{1}{4} \sqrt{\frac{5}{\pi}} \frac{3z^2 - r^2}{r^2} $$
$$ Y_{2,1} = -\frac{1}{2} \sqrt{\frac{15}{\pi}} \left(-\frac{xz}{r^2}\right) $$
$$ Y_{2,2} = \frac{1}{4} \sqrt{\frac{15}{\pi}} \frac{x^2 - y^2}{r^2} $$

**Degree 3 ($l=3$):**
$$ Y_{3,-3} = -\frac{1}{4} \sqrt{\frac{35}{2\pi}} \frac{y(3x^2 - y^2)}{r^3} $$
$$ Y_{3,-2} = \frac{1}{2} \sqrt{\frac{105}{\pi}} \frac{xyz}{r^3} $$
$$ Y_{3,-1} = -\frac{1}{4} \sqrt{\frac{21}{2\pi}} \frac{y(5z^2 - r^2)}{r^3} $$
$$ Y_{3,0} = \frac{1}{4} \sqrt{\frac{7}{\pi}} \frac{z(5z^2 - 3r^2)}{r^3} $$
$$ Y_{3,1} = -\frac{1}{4} \sqrt{\frac{21}{2\pi}} \frac{x(5z^2 - r^2)}{r^3} $$
$$ Y_{3,2} = \frac{1}{4} \sqrt{\frac{105}{\pi}} \frac{z(x^2 - y^2)}{r^3} $$
$$ Y_{3,3} = -\frac{1}{4} \sqrt{\frac{35}{2\pi}} \frac{x(x^2 - 3y^2)}{r^3} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def associated_legendre(l, m, x):
    """Computes P_l^m(x) using the standard recurrence relation."""
    if m < 0:
        return ((-1)**m * math.factorial(l - m) / math.factorial(l + m)) * associated_legendre(l, -m, x)
    if m > l:
        return 0.0
    if l == 0 and m == 0:
        return 1.0
    if l == 1 and m == 0:
        return x
    if l == 1 and m == 1:
        return -math.sqrt(max(0.0, 1.0 - x * x))
    
    plmm = 1.0
    if m > 0:
        somx2 = math.sqrt(max(0.0, 1.0 - x * x))
        fact = 1.0
        for i in range(1, m + 1):
            plmm *= -fact * somx2
            fact += 2.0
    
    if l == m:
        return plmm
    
    plpm = x * (2 * m + 1) * plmm
    if l == m + 1:
        return plpm
    
    for n in range(m + 2, l + 1):
        plppm = (x * (2 * n - 1) * plpm - (n + m - 1) * plmm) / (n - m)
        plmm = plpm
        plpm = plppm
    return plpm

def real_sh_basis(x, y, z, max_degree):
    """
    Evaluates real spherical harmonic basis functions for degrees 0 to max_degree.
    Returns a list of basis values in linear index order (i = l^2 + l + m).
    """
    r = math.sqrt(x * x + y * y + z * z)
    if r < 1e-8:
        r = 1e-8
        
    basis = []
    cos_theta = z / r
    phi = math.atan2(y, x)
    
    for l in range(max_degree + 1):
        for m in range(-l, l + 1):
            val = 0.0
            K_lm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m))
            
            if m > 0:
                val = math.sqrt(2) * K_lm * ((-1) ** m) * math.cos(m * phi) * associated_legendre(l, m, cos_theta)
            elif m == 0:
                val = K_lm * associated_legendre(l, 0, cos_theta)
            else:
                val = math.sqrt(2) * K_lm * ((-1) ** m) * math.sin(-m * phi) * associated_legendre(l, -m, cos_theta)
            
            basis.append(val)
            
    return basis
```

**Edge Cases and Pitfalls:**
*   **Origin:** At $r=0$, division by $r^l$ causes undefined behavior. Guard against $r < \epsilon$ [G].
*   **Precision:** For higher degrees, direct evaluation of trigonometric functions and powers can suffer from precision loss [G]. Cartesian forms are preferred for stability on the unit sphere [S2].
*   **Condon-Shortley Phase:** Ensure consistency with the rest of the SH pipeline regarding the inclusion of $(-1)^m$ [S1].

## Subtopics

### Homogeneous SH Basis Construction
A method to convert SH basis functions into homogeneous polynomials in Cartesian coordinates $(x, y, z)$ to avoid numerical inaccuracies associated with monomial bases like $x^4$ [S2]. It involves identifying monomials for desired SH bands (e.g., 0, 2, 4) and homogenizing monomials of degree $d < k$ (where $k$ is the target even degree) by multiplying them by $(x^2 + y^2 + z^2)^{(k-d)/2}$ [S2]. This preserves values on the unit sphere while making the polynomial homogeneous of degree $k$ [S2]. The resulting basis functions are combined into a single vector-valued function $\mathbf{Y}(x, y, z) \in \mathbb{R}^N$ [S2]. Odd and even bands cannot be mixed in this homogeneous construction [S2].

## Operating characteristics
*   **Time Complexity:** Evaluation of degree $L$ basis functions is $O(L^2)$ [G].
*   **Memory Complexity:** Storage for coefficients is $O(L^2)$ [G].
*   **Strengths:** Real-valued arithmetic simplifies implementation. Cartesian forms offer numerical stability on the unit sphere [S2].
*   **Limitations:** Ringing artifacts occur near sharp directional changes, limiting practical degree to $L \approx 3-5$ in many rendering contexts [G]. Higher degrees become impractical due to memory and computational cost [G].
*   **When to Use:** When directional data is smooth and compact representation is needed [G]. Avoid for highly directional, sharp features unless higher degrees are feasible and ringing is mitigated [G].

## Background
Real spherical harmonics are derived from the complex spherical harmonics by taking linear combinations of $Y_l^m$ and $Y_l^{-m}$ to form real-valued functions [G]. The Condon-Shortley phase factor $(-1)^m$ is a conventional sign change included in some definitions [S1]. The explicit Cartesian forms for low degrees are commonly referenced in graphics standards like glTF extensions [S1].

## Sources
[S1] KHR_gaussian_splatting, https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting, fetched 2026-10-30
[S2] Ray Tracing Spherical Harmonics Glyphs, https://doi.org/10.2312/vmv.20231223, fetched 2026-11-02
