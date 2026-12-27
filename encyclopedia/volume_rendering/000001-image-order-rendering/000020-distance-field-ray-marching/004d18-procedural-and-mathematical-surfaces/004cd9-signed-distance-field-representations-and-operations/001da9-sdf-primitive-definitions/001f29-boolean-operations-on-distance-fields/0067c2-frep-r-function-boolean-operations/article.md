# FRep R-function Boolean Operations

Also called: Function Representation Boolean Operations, R-function logic

## Overview
FRep R-function Boolean Operations perform set-theoretic unions, intersections, and subtractions on implicit surfaces defined by scalar fields $f_1$ and $f_2$ using R-functions [S1]. Unlike standard SDF operations which use simple min/max operators, this method allows for configurable continuity classes (specifically $\alpha=1$ and $\alpha=0$) to control the smoothness of the resulting surface at boundaries [S1].

## How it works

### Inputs and Outputs
*   **Inputs**: Two scalar fields $f_1(\mathbf{x})$ and $f_2(\mathbf{x})$ defining the initial objects, and a continuity parameter $\alpha \in \{0, 1\}$ [S1].
*   **Outputs**: A resulting scalar field $f_3(\mathbf{x})$ representing the union, intersection, or subtraction of the input objects [S1].

### Data Structures
The method operates on scalar fields evaluated at 3D coordinates $\mathbf{x} = (x, y, z)$ [S1]. It relies on procedural function-based models that do not require explicit mesh or voxel grid definitions [S1].

### Formulas and Parameters
The core operations are defined by R-function signs $\lor_\alpha$, $\land_\alpha$, and $\setminus_\alpha$ [S1].

**Class $\alpha=1$ (C1 discontinuous where $f_1 = f_2$):**
These correspond to the standard min/max SDF operations [S1].
*   Union: $f_1 \lor_1 f_2 = \max(f_1, f_2)$
*   Intersection: $f_1 \land_1 f_2 = \min(f_1, f_2)$
*   Subtraction: $f_1 \setminus_1 f_2 = \min(f_1, -f_2)$

**Class $\alpha=0$ (C1 discontinuous only where $f_1 = f_2 = 0$):**
These provide smoother transitions but require square root calculations [S1].
*   Union: $f_1 \lor_0 f_2 = \sqrt{f_1^2 + f_2^2 + \sqrt{f_1^4 + f_2^4}}$
*   Intersection: $f_1 \land_0 f_2 = \sqrt{f_1^2 + f_2^2 - \sqrt{f_1^4 + f_2^4}}$
*   Subtraction: $f_1 \setminus_0 f_2 = \sqrt{f_1^2 + f_2^2} - \sqrt{f_1^4 + f_2^4}$

**Blending Operations:**
To produce smooth transitions instead of sharp edges, a displacement term is added to the standard R-functions [S1]. The blending intersection is defined as:
$$f_1 \land_b f_2 = (f_1 \land_\alpha f_2) + a_0 \left( \left(\frac{f_1}{a_1}\right)^2 + \left(\frac{f_2}{a_2}\right)^2 \right)$$
Parameters $a_0, a_1, a_2$ control the blend shape [S1]. Specifically, $a_0 < 0$ corresponds to a blend with removed material (chamfer) [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def r_function_union(f1, f2, alpha):
    if alpha == 1:
        return max(f1, f2)
    elif alpha == 0:
        sum_sq = f1**2 + f2**2
        sum_quart = f1**4 + f2**4
        return math.sqrt(sum_sq + math.sqrt(sum_quart))
    else:
        raise ValueError("Alpha must be 0 or 1")

def r_function_intersection(f1, f2, alpha):
    if alpha == 1:
        return min(f1, f2)
    elif alpha == 0:
        sum_sq = f1**2 + f2**2
        sum_quart = f1**4 + f2**4
        return math.sqrt(sum_sq - math.sqrt(sum_quart))
    else:
        raise ValueError("Alpha must be 0 or 1")

def r_function_subtraction(f1, f2, alpha):
    if alpha == 1:
        return min(f1, -f2)
    elif alpha == 0:
        sum_sq = f1**2 + f2**2
        sum_quart = f1**4 + f2**4
        return math.sqrt(sum_sq) - math.sqrt(sum_quart)
    else:
        raise ValueError("Alpha must be 0 or 1")

def r_function_blending_intersection(f1, f2, alpha, a0, a1, a2):
    base_intersection = r_function_intersection(f1, f2, alpha)
    blend_term = a0 * ((f1 / a1)**2 + (f2 / a2)**2)
    return base_intersection + blend_term
```

### Edge Cases and Pitfalls
*   **Continuity Discontinuities**: The $\alpha=1$ class functions are C1 discontinuous at all points where $f_1 = f_2$ [S1]. The $\alpha=0$ class has C1 discontinuity only at points where both arguments are equal to zero [S1].
*   **Precision**: The $\alpha=0$ formulas involve nested square roots. Care must be taken to ensure the argument of the inner square root ($f_1^4 + f_2^4$) is non-negative (always true for real numbers) and the outer square root argument is non-negative [G]. For intersection, $f_1^2 + f_2^2 \ge \sqrt{f_1^4 + f_2^4}$ holds for all real $f_1, f_2$, ensuring the result is real [G].

## Subtopics

### [Implicit Free-Form Curves via Line Composition](24154-implicit-free-form-curves-via-line-composition.md)
This method represents polygons and open curves as real-valued scalar fields by decomposing the geometry into a binary composition tree. Leaves are linear potential functions representing line segments, and internal nodes are R-function Boolean operators (union or intersection) that combine these primitives. It solves the problem of unwanted internal zeroes and irregular field variations found in standard implicit modeling, ensuring that extremities are perfectly controlled as half-lines. It is distinguished from standard R-function unions by its specific use of linear potential functions that define iso-potential lines at unit distance, providing a regular base for field variations.

### Infinite Regular Lattice Construction
A method to model infinite regular 3D lattices by defining parallel slabs using periodic trigonometric functions, intersecting them to form rods, and uniting the rods [S1].
*   **Slab Functions**:
    $$s_x(x,y,z) = \sin(q_x x + p_x) - l_x$$
    $$s_y(x,y,z) = \sin(q_y y + p_y) - l_y$$
    $$s_z(x,y,z) = \sin(q_z z + p_z) - l_z$$
    Parameters: $q$ defines frequency/distance between slabs, $p$ defines phase/position, $l$ is threshold ($-1 < l < 1$) defining slab thickness [S1].
*   **Rod Functions** (intersection of orthogonal slabs):
    $$r_x = s_y \land_\alpha s_z$$
    $$r_y = s_x \land_\alpha s_z$$
    $$r_z = s_x \land_\alpha s_y$$
    With optional offset $d$: $r_x = s_y \land_\alpha s_z + d_x$ [S1].
*   **Lattice Function** (union of rods):
    $$g(x,y,z) = r_x \lor_\alpha r_y \lor_\alpha r_z$$
    Explicitly: $g = (s_y \land_\alpha s_z) \lor_\alpha (s_x \land_\alpha s_z) \lor_\alpha (s_x \land_\alpha s_y)$ [S1].
*   **Parameters**: Offset parameters $d_x, d_y, d_z$. If $d_x = d_y = d_z$, rods have circular cross-sections; otherwise, they have elliptical cross-sections [S1].
*   **Pitfall**: For the regular lattice using $\alpha=0$, the function is C1 continuous in the entire domain except at surface edges resulting from intersection and union operations [S1].

### Microstructure-External Shape Combination
A method to combine an infinite microstructure lattice with a given external object shape by creating a thin shell and intersecting the lattice with the object [S1].
*   **Internal Offset**: $F_o(x,y,z) = F(x,y,z) - l_o$, where $l_o > 0$ is the offset threshold [S1].
*   **Object Shell**: $F_s(x,y,z) = F \setminus_\alpha F_o$ [S1].
*   **Truncated Lattice**: $F_g = g \land_\alpha F$, where $g$ is the infinite lattice function and $F$ is the external shape function [S1].
*   **Final Scaffold**: $F_m(x,y,z) = F_s \lor_\alpha F_g = (F \setminus_\alpha F_o) \lor_\alpha (g \land_\alpha F)$ [S1].
*   **Parameter**: Offset threshold $l_o$ must be positive ($l_o > 0$) to define the internal offset for the thin shell [S1].

### Blending Operations
A method to produce smooth transitions between surfaces instead of sharp edges by adding a displacement term to standard R-functions [S1].
*   **Blending Intersection**: $f_1 \land_b f_2 = (f_1 \land_\alpha f_2) + a_0 \left( \left(\frac{f_1}{a_1}\right)^2 + \left(\frac{f_2}{a_2}\right)^2 \right)$ [S1].
*   **Parameters**: $a_0, a_1, a_2$ control blend shape; $a_0 < 0$ corresponds to a blend with removed material (chamfer) [S1].

## Operating characteristics
*   **Time Complexity**: Evaluation is $O(1)$ per point for $\alpha=1$ using min/max [G]. Evaluation is $O(1)$ per point for $\alpha=0$ but requires additional square root operations [G]. Blending operations add arithmetic overhead for the displacement term calculation [S1].
*   **Memory Complexity**: The method uses procedural function-based models, requiring $O(1)$ auxiliary memory for evaluation [S1].
*   **Measured Performance**: Not given in the sources.
*   **Scaling**: The method scales well with resolution as it is procedural. However, the complexity of the field definition (e.g., nested R-functions for lattices) increases the number of arithmetic operations per sample [S1].
*   **Strengths**: Compact representation, arbitrary parameterization, ability to model infinite structures, and configurable continuity [S1].
*   **Limitations**: C1 discontinuities at boundaries for $\alpha=1$ and specific points for $\alpha=0$. The $\alpha=0$ formulas are computationally more expensive due to square roots [S1].
*   **When to use**: When modeling procedural microstructures, infinite lattices, or when specific continuity properties are required beyond standard SDF min/max operations [S1].
*   **When not to use**: When standard SDF operations are sufficient and performance is critical, or when C0 continuity is the only requirement and $\alpha=1$ is preferred for simplicity [S1].

## Background
The method originates from the Function Representation (FRep) framework, which uses procedural function-based models to overcome drawbacks of BRep and voxel-based models [S1]. The method builds on the FRep framework and set-theoretic operations defined by R-functions [S1]. Shapiro demonstrated modeling periodic structures using trigonometric functions combined with these operations [S1]. Implicit surfaces have been applied to model the internal structure of biological cells, including thousands of irregularly shaped components on the micro-level [S1]. The paper details constructions for infinite regular lattices using trigonometric functions, blending operations, and combinations with external shapes [S1].

## Sources

[S1] Procedural function-based modelling of volumetric microstructures, https://doi.org/10.1016/j.gmod.2011.03.001, fetched 2026-10-26
