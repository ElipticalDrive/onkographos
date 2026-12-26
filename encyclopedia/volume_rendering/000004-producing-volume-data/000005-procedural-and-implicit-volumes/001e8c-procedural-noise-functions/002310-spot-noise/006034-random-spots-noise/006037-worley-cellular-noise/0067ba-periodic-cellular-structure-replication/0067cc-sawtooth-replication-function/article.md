# Sawtooth Replication Function
Also called: FRep Cellular Structure Replication
## Overview
The Sawtooth Replication Function is a basic periodic replication function used to generate cellular structures from a unit cell defined by a continuous real function [S1]. It is a core component of the [Periodic Cellular Structure Replication](19927-periodic-cellular-structure-replication.md) method [S1]. Due to its nature, the resulting cellular model exhibits geometric discontinuity on cell faces if the unit cell lacks connectivity, and can be $C^0$-discontinuous even with geometric connectivity; full unit cell connectivity is required to obtain a $C^0$-continuous function [S1].
## How it works
**Inputs and Outputs:**
- Input: A real-valued coordinate $t$ [S1].
- Output: A real-valued periodic coordinate $g(t)$ [S1].

**Data Structures:**
- Not given in the sources [S1].

**Steps:**
1. Compute the shifted normalized position: $u = \frac{t}{a} + \frac{1}{2}$ [S1].
2. Compute the integer part: $k = \text{floor}(u)$ [S1].
3. Compute the offset: $d = t - k$ [S1].
4. Compute the output: $g(t) = \frac{1}{2} + \frac{d}{a}$ [S1].

**Formula:**
The replication function $g(t)$ is defined as:
$$g(t) = \frac{1}{2} + \frac{1}{a} \left( t - \text{floor}\left(\frac{t}{a} + \frac{1}{2}\right) \right)$$
where $\text{floor}(x)$ returns the greatest integer less than or equal to $x$ [S1].

**Parameters:**
- $a$: The period of the sawtooth wave [S1].

**Edge Cases and Pitfalls:**
- The resulting cellular model has geometric discontinuity on the faces of the cells if the unit cell has no connectivity property [S1].
- Even if the unit cell has geometric connectivity, the resulting function can be $C^0$-discontinuous on the faces of each cell [S1].
- Full unit cell connectivity is required to obtain $C^0$-continuous functions [S1].
- The use of `floor` can introduce precision issues near boundaries where $t/a + 1/2$ is an integer; standard floating-point arithmetic should be used, but care must be taken with boundary conditions in high-precision rendering [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sawtooth_replication(t: float, a: float) -> float:
    """
    Computes the sawtooth replication function value.
    
    Args:
        t: Input coordinate.
        a: Period of the sawtooth wave.
        
    Returns:
        The replicated coordinate value.
    """
    shifted = t / a + 0.5
    k = math.floor(shifted)
    offset = t - k
    result = 0.5 + offset / a
    return result
```
## Subtopics

### [Triangle Wave Replication Function](20002-triangle-wave-replication-function.md)
The Triangle Wave Replication Function is a mathematical tool used to create $C^1$-continuous cellular structures. It sets itself apart from the Sawtooth Replication Function by ensuring smooth first-derivative continuity, provided the unit cell geometry is symmetric with respect to planes parallel to the cell faces and passing through their centers. It is chosen when higher continuity is required compared to the basic sawtooth function. The formula is not given in the sources.

### Full Connectivity
Full connectivity is a criterion ensuring the defining function is continuous across the entire cellular structure by requiring function values to be identical at opposite faces [S1]. To verify full connectivity, check if $f(x_{min}, y, z) = f(x_{max}, y, z)$ for all $y, z \in I$, $f(x, y_{min}, z) = f(x, y_{max}, z)$ for all $x, z \in I$, and $f(x, y, z_{min}) = f(x, y, z_{max})$ for all $x, y \in I$ [S1]. This ensures $C^0$-continuity of the resulting cellular structure [S1]. Geometric connectivity is a related but weaker criterion that only requires boundary curves at opposite faces to be congruent (i.e., $f(x_{min}, y, z) = 0 \iff f(x_{max}, y, z) = 0$) [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Strengths:** Provides a basis for generating periodic cellular structures [S1].
- **Limitations:** Results in geometric discontinuity on cell faces if the unit cell lacks connectivity, and can be $C^0$-discontinuous even with geometric connectivity [S1].
- **When to use:** When generating basic cellular structures where $C^0$ continuity is acceptable or when full connectivity is present [S1].
- **When not to use:** When $C^1$ continuity is required or when the unit cell lacks connectivity [S1].
## Background
The Sawtooth Replication Function is described in the context of procedural function-based modelling of volumetric microstructures [S1]. It is part of a family of replication functions used to create cellular structures by applying periodic replication to a unit cell [S1].
## Sources
[S1] Procedural function-based modelling of volumetric microstructures, https://doi.org/10.1016/j.gmod.2011.03.001, fetched 2026-10-26
