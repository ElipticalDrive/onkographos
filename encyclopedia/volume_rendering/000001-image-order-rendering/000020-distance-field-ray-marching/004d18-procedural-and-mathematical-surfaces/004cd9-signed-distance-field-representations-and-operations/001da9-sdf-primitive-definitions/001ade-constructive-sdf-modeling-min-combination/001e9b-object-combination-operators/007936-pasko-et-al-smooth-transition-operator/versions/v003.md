# Pasko et al. smooth transition operator
Also called: Pasko operator, Pasko smooth union

## Overview
The Pasko et al. smooth transition operator is a binary Constructive Solid Geometry (CSG) union operator for real functions (unbounded primitives) that produces smooth transitions between potential fields [S1]. It solves the problem of $C^1$ discontinuities introduced by standard Ricci min/max operators when blending bounded primitives, ensuring the resulting potential field remains smooth [S1]. While R-function operators allow specifying the blend location, the level of control on the transition itself remains globally equivalent to other advanced operators [S1].

## How it works
The operator defines a two-dimensional potential function $G(X, Y)$ composed with two three-dimensional potential fields $f_1$ and $f_2$ [S1].

**Inputs:**
- Two scalar potential fields $f_1(\mathbf{p})$ and $f_2(\mathbf{p})$ at point $\mathbf{p}$ [S1].
- Three scalar parameters $a_0, a_1, a_2$ controlling the transition shape [S1].

**Output:**
- A combined scalar potential value $G(f_1, f_2)$ [S1].

**Formula:**
The combined potential is calculated as:
$$ G(f_1, f_2) = \left( f_1 + f_2 + \sqrt{f_1^2 + f_2^2} \right) + \frac{a_0}{1 + \left( \frac{f_1}{a_1} \right)^2 + \left( \frac{f_2}{a_2} \right)^2} $$

**Symbol Definitions:**
- $f_1, f_2$: The input potential field values. For distance fields, these are typically signed distances [G]. The convention used in the source defines volume objects by $f(p) \geq 0$ [S1].
- $a_0$: Controls the magnitude or depth of the transition blend [S1].
- $a_1, a_2$: Scale parameters for $f_1$ and $f_2$ respectively, controlling the width and shape of the transition region [S1].
- $\sqrt{\cdot}$: Euclidean square root.

**Parameters:**
- $a_0, a_1, a_2$: These parameters control the form of the transitions which do not have boundaries [S1]. Typical values are not specified in the sources; they must be tuned to the scale of the primitives to avoid geometric distortion [G].

**Edge Cases and Pitfalls:**
- If $a_1$ or $a_2$ are zero, division by zero occurs. They must be non-zero [G].
- The operator assumes the potential fields are defined over all Euclidean space $\mathbb{E}^3$ [S1].
- This method builds on [Object Combination Operators](1801-object-combination-operators.md) for shared constraints regarding the Lipschitz condition, gradient orthogonality, and angle sensitivity.

## Subtopics

### Wyvill et al. super-elliptic blend operator
A binary union/intersection operator for 'Soft Objects' (bounded primitives) that provides smooth transitions, extending Ricci's min/max operators which introduce $C^1$ discontinuities [S1]. It uses the formula $G(f_1, f_2) = (f_1^n + f_2^n)^{1/n}$, where $n$ controls the blend shape [S1]. Unlike the Pasko operator which uses a rational function blend, this uses a power mean blend [S1]. It is suitable for bounded primitives where a simpler power-law interpolation is desired [S1].

## Operating characteristics
Not given in the sources. Sensitivity to input gradient angles and Lipschitz condition violations are covered in the parent article [Object Combination Operators](1801-object-combination-operators.md). The level of control on the transition is global, meaning the blend shape is consistent across the entire interaction region, unlike local displacement operators [S1].

## Background
The operator was introduced by Pasko et al. [S1]. It is part of the family of two-dimensional potential fields used for advanced implicit modeling [S1]. It extends the application of binary CSG operators with smooth transitions to real functions (unbounded primitives), addressing the smoothness issues of earlier Ricci-based methods for bounded objects [S1].

## Sources
[S1] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
