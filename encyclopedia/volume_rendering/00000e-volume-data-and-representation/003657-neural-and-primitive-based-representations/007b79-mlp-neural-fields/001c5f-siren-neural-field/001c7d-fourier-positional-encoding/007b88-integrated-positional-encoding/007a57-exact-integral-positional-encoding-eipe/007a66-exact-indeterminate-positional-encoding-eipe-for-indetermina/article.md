# Exact Indeterminate Positional Encoding (EIPE) for Indeterminate Cases

Also called: EIPE limit calculation, L'Hopital's rule for EIPE

## Overview
Exact Indeterminate Positional Encoding (EIPE) for Indeterminate Cases provides a robust method to compute valid values for the EIPE variance parameter $\sigma_{x,\tau}$ and mean parameter $\xi_{x,\tau}$ when two or more triangle vertices share the same coordinate [S1]. This resolves the mathematical indetermination that occurs in the standard EIPE formula (Eq. 29 of [S1]) when the denominator approaches zero due to coincident vertices [S1]. It sets itself apart from the parent method by handling degenerate geometric configurations where the general closed-form solution fails, ensuring numerical stability without resorting to approximations [S1].

## How it works
**Inputs and Outputs:**
- **Input:** The coordinates of the three vertices of a triangular face $\tau$ along a single axis (e.g., $x$), denoted as $x_{\tau,0}, x_{\tau,1}, x_{\tau,2}$, and the frequency level $l$ [S1].
- **Output:** The limit values for the variance parameter $\sigma_{x,\tau}$ and the mean parameter $\xi_{x,\tau}$ [S1].

**Data Structures:**
The method operates on scalar values representing vertex coordinates along a single axis [S1]. No complex data structures are required beyond these scalar values and the integer frequency level $l$ [G].

**Method Steps:**
The standard EIPE formulas involve division by terms that become zero when vertices coincide [S1]. To handle these cases, L'Hopital's rule is applied to find the limit as the coincident coordinates approach each other [S1]. The implementation must check for equality between vertex coordinates and apply the corresponding limit formula [S1]. Floating-point comparisons should use a small epsilon tolerance in practice, though the theoretical derivation assumes exact equality [G].

1. **Check for Coincident Vertices:** Determine which pairs of vertices share the same coordinate value [S1].
2. **Apply Limit Formulas:** Based on the coincident vertices, select the appropriate closed-form limit expression for $\sigma_{x,\tau}$ and $\xi_{x,\tau}$ [S1].

**Formulas:**
Let $l$ be the frequency level [S1]. The following limits are derived for the $x$-axis coordinates $x_{\tau,0}, x_{\tau,1}, x_{\tau,2}$ [S1].

**Case 1: $x_{\tau,0} = x_{\tau,1}$**
$$ \sigma_{x,\tau} = \frac{2^l(x_{\tau,2} - x_{\tau,1}) \sin(2^l x_{\tau,1}) - \cos(2^l x_{\tau,1}) + \cos(2^l x_{\tau,2})}{2^{2l}(x_{\tau,2} - x_{\tau,1})^2} $$
$$ \xi_{x,\tau} = \frac{2^l(x_{\tau,2} - x_{\tau,1}) \cos(2^l x_{\tau,1}) + \sin(2^l x_{\tau,1}) - \sin(2^l x_{\tau,2})}{2^{2l}(x_{\tau,2} - x_{\tau,1})^2} $$

**Case 2: $x_{\tau,0} = x_{\tau,2}$**
$$ \sigma_{x,\tau} = \frac{-2^l(x_{\tau,2} - x_{\tau,1}) \sin(2^l x_{\tau,2}) + \cos(2^l x_{\tau,1}) - \cos(2^l x_{\tau,2})}{2^{2l}(x_{\tau,2} - x_{\tau,1})^2} $$
$$ \xi_{x,\tau} = \frac{-2^l(x_{\tau,2} - x_{\tau,1}) \cos(2^l x_{\tau,2}) - \sin(2^l x_{\tau,1}) + \sin(2^l x_{\tau,2})}{2^{2l}(x_{\tau,2} - x_{\tau,1})^2} $$

**Case 3: $x_{\tau,1} = x_{\tau,2}$**
$$ \sigma_{x,\tau} = \frac{-2^l(x_{\tau,2} - x_{\tau,0}) \sin(2^l x_{\tau,1}) + \cos(2^l x_{\tau,0}) - \cos(2^l x_{\tau,2})}{2^{2l}(x_{\tau,2} - x_{\tau,0})^2} $$
$$ \xi_{x,\tau} = \frac{-2^l(x_{\tau,2} - x_{\tau,0}) \cos(2^l x_{\tau,2}) - \sin(2^l x_{\tau,0}) + \sin(2^l x_{\tau,2})}{2^{2l}(x_{\tau,2} - x_{\tau,0})^2} $$

**Case 4: All three coordinates are equal ($x_{\tau,0} = x_{\tau,1} = x_{\tau,2}$)**
$$ \sigma_{x,\tau} = -\frac{1}{2} \cos(2^l x_{\tau,0}) $$
$$ \xi_{x,\tau} = \frac{1}{2} \sin(2^l x_{\tau,0}) $$

**Pseudocode:**
The following Python-like pseudocode implements the limit calculation for a single axis [S1]. It assumes the parent EIPE method provides the standard formulas for non-degenerate cases [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_eipe_limit(x0, x1, x2, l):
    """
    Computes the limit values for sigma and xi when vertices coincide.
    
    Args:
        x0, x1, x2: Coordinates of the three vertices of the triangle face.
        l: Frequency level (integer).
        
    Returns:
        sigma: The limit value for the variance parameter.
        xi: The limit value for the mean parameter.
    """
    eps = 1e-9
    
    # Case 4: All three coordinates are equal
    if abs(x0 - x1) < eps and abs(x1 - x2) < eps:
        term = 2**l * x0
        sigma = -0.5 * math.cos(term)
        xi = 0.5 * math.sin(term)
        return sigma, xi

    # Case 1: x0 == x1
    if abs(x0 - x1) < eps:
        diff = x2 - x1
        if abs(diff) < eps:
            term = 2**l * x0
            sigma = -0.5 * math.cos(term)
            xi = 0.5 * math.sin(term)
            return sigma, xi
        denom = (2**(2*l)) * (diff**2)
        term1 = 2**l * x1
        term2 = 2**l * x2
        sigma_num = (2**l * diff * math.sin(term1) - math.cos(term1) + math.cos(term2))
        xi_num = (2**l * diff * math.cos(term1) + math.sin(term1) - math.sin(term2))
        return sigma_num / denom, xi_num / denom

    # Case 2: x0 == x2
    if abs(x0 - x2) < eps:
        diff = x2 - x1
        if abs(diff) < eps:
            term = 2**l * x0
            sigma = -0.5 * math.cos(term)
            xi = 0.5 * math.sin(term)
            return sigma, xi
        denom = (2**(2*l)) * (diff**2)
        term1 = 2**l * x1
        term2 = 2**l * x2
        sigma_num = (-2**l * diff * math.sin(term2) + math.cos(term1) - math.cos(term2))
        xi_num = (-2**l * diff * math.cos(term2) - math.sin(term1) + math.sin(term2))
        return sigma_num / denom, xi_num / denom

    # Case 3: x1 == x2
    if abs(x1 - x2) < eps:
        diff = x2 - x0
        if abs(diff) < eps:
            term = 2**l * x0
            sigma = -0.5 * math.cos(term)
            xi = 0.5 * math.sin(term)
            return sigma, xi
        denom = (2**(2*l)) * (diff**2)
        term1 = 2**l * x1
        term0 = 2**l * x0
        term2 = 2**l * x2
        sigma_num = (-2**l * diff * math.sin(term1) + math.cos(term0) - math.cos(term2))
        xi_num = (-2**l * diff * math.cos(term2) - math.sin(term0) + math.sin(term2))
        return sigma_num / denom, xi_num / denom

    raise ValueError("No coincident vertices detected. Use standard EIPE formula.")
```

**Parameters:**
- $l$: Frequency level, typically an integer $\ge 0$ [S1].
- $x_{\tau,i}$: Vertex coordinates [S1].

**Edge Cases and Pitfalls:**
- **Indetermination:** The standard EIPE formula (Eq. 29 in [S1]) results in division by zero when $x_{\tau,i} = x_{\tau,j}$ for $i \neq j$ [S1]. This method resolves that indetermination [S1].
- **Triple Equality:** When all three vertices share the same coordinate, the limit is derived by applying L'Hopital's rule twice [S1].
- **Numerical Stability:** While the formulas are closed-form, division by $(x_{\tau,i} - x_{\tau,j})^2$ can still suffer from precision issues if the difference is very small but not exactly zero [G].
- **Symmetry:** Similar expressions apply for $y$ and $z$ coordinates [S1].

## Operating characteristics
- **Time Complexity:** $O(1)$ per triangle face, involving a fixed number of arithmetic operations and trigonometric evaluations [G].
- **Memory Complexity:** $O(1)$, requiring only storage for the vertex coordinates and intermediate values [G].
- **Strengths:** Provides exact analytical limits, avoiding numerical instability from near-zero denominators in the general EIPE formula [S1].
- **Limitations:** Only applicable to degenerate cases (coincident vertices) [S1].
- **When to use:** When rendering with neural fields using EIPE and the geometry contains degenerate triangles or vertices with identical coordinates along an axis [S1].

## Background
This method extends the Exact Integral Positional Encoding (EIPE) framework to handle degenerate geometric configurations [S1]. It addresses a specific mathematical limitation of the EIPE formulation when applied to triangular faces with coincident vertices, ensuring the method remains robust for all geometric configurations [S1].

## Sources
[S1] Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields, http://arxiv.org/abs/2211.12285v2, fetched 2026-10-27
