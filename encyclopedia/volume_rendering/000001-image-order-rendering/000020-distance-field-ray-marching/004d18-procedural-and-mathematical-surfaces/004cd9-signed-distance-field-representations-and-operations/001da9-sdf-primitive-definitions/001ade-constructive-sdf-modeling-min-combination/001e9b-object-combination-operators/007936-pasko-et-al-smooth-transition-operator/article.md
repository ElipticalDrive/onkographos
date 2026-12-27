# Pasko et al. smooth transition operator
Also called: Pasko operator, Pasko smooth union

## Overview
The Pasko et al. smooth transition operator is a binary Constructive Solid Geometry (CSG) union operator for real functions (unbounded primitives) that produces smooth transitions between surfaces [S1]. It solves the problem of $C^1$ discontinuities introduced by standard min/max operators (like Ricci’s) when blending potential fields, ensuring the resulting field remains smooth [S1]. Unlike operators based on R-functions or displacement functions with a local area of influence, which allow specifying the exact location of the blend, the Pasko operator's level of control on the transition itself remains globally equivalent to other advanced operators [S1].

## How it works
The operator computes a combined scalar distance value from two input signed distance fields (SDFs) $f_1$ and $f_2$ and three scalar parameters $a_0, a_1, a_2$ [S1].

**Inputs:**
- $f_1$: Signed distance from query point to primitive 1.
- $f_2$: Signed distance from query point to primitive 2.
- $a_0, a_1, a_2$: Transition control parameters [S1].

**Output:**
- $G(f_1, f_2)$: The combined signed distance value [S1].

**Formula:**
The operator is defined as a two-dimensional potential function $G(X, Y)$ composed with the 3D potential fields $f_1$ and $f_2$ [S1]:

$$
G(f_1, f_2) = \left( f_1 + f_2 + \sqrt{f_1^2 + f_2^2} \right) + \frac{a_0}{1 + \left( \frac{f_1}{a_1} \right)^2 + \left( \frac{f_2}{a_2} \right)^2}
$$

**Parameters:**
- $a_0, a_1, a_2$: These parameters control the form of the transitions that do not have boundaries [S1]. Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def pasko_smooth_union(f1: float, f2: float, a0: float, a1: float, a2: float) -> float:
    """
    Computes the Pasko et al. smooth transition union of two SDFs.
    
    Args:
        f1: Signed distance to first primitive.
        f2: Signed distance to second primitive.
        a0: Transition magnitude parameter.
        a1: Scaling parameter for f1 in the denominator.
        a2: Scaling parameter for f2 in the denominator.
        
    Returns:
        Combined signed distance value.
    """
    term1 = f1 + f2 + math.sqrt(f1 * f1 + f2 * f2)
    denom = 1.0 + (f1 / a1) ** 2 + (f2 / a2) ** 2
    term2 = a0 / denom
    return term1 + term2
```

**Edge Cases and Pitfalls:**
- **Unbounded Primitives:** This operator is designed for real functions (unbounded primitives) [S1].
- **Lipschitz Continuity:** As with all operators in this family, gradient mismatches or parallel close surfaces may violate Lipschitz continuity and cause ray marching artifacts; see [Object Combination Operators](1801-object-combination-operators.md) for details. [G]

## Subtopics

### Wyvill et al. super-elliptic blend operator
A binary union/intersection operator for 'Soft Objects' (bounded primitives) that provides smooth transitions, extending Ricci's min/max operators which introduce $C^1$ discontinuities [S1]. It is defined by the formula $G(f_1, f_2) = (f_1^n + f_2^n)^{1/n}$, where $n$ is a parameter controlling the blend shape [S1]. Wyvill et al. applied this operator to bounded primitives, whereas the Pasko operator extends CSG blending to unbounded real functions [S1].

## Operating characteristics
- **Complexity:** Not given in the sources.
- **Memory:** Not given in the sources.
- **Strengths:** Provides smooth $C^1$ continuous transitions for unbounded primitives, avoiding the discontinuities of simple min/max operators [S1].
- **Limitations:** The level of control on the transition is global, unlike R-function operators that allow local blend location specification [S1]. The parameters $a_0, a_1, a_2$ lack standardized tuning guidelines in the sources [S1].

## Background
The operator was introduced by Pasko et al. [S1]. It is part of the broader field of implicit modeling using two-dimensional potential fields to define CSG operators for real functions [S1]. It builds on earlier work by Wyvill et al., who used Ricci’s super-elliptic operator for bounded "Soft Objects", by extending the approach to unbounded primitives [S1].

## Sources
[S1] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
