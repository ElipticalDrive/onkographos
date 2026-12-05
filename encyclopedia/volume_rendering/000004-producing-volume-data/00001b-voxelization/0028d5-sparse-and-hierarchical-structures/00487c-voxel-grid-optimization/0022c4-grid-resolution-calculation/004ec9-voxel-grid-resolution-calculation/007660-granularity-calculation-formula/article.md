# Granularity Calculation Formula

Also called: Adaptive granularity calculation, Screen cell size calculation

## Overview
A method to calculate the optimal screen cell size ($g$) for parallel volume rendering by approximating the 3D volume projection as an $n \times n$ square and dividing it into $g \times g$ pixel cells to achieve a target total number of screen cells ($C$) [S1, unofficial]. It differs from static partitioning by dynamically recalculating the workload distribution based on the current camera view and volume projection [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** $n$, the side length of the square approximation of the projection area in pixels; $C$, the target total number of screen cells [S1, unofficial].
*   **Output:** $g$, the side length of each screen cell in pixels [S1, unofficial].

**Data Structures:**
The method operates exclusively on scalar values and requires no complex data structures [S1, unofficial].

**Steps:**
1.  Approximate the projection area of the 3D volume on the screen as a square of size $n \times n$ pixels [S1, unofficial].
2.  Determine the best-case number of screen cells required to cover the $n \times n$ area using $g \times g$ cells, which is $\lceil n/g \rceil^2$ [S1, unofficial].
3.  Determine the worst-case number of screen cells, calculated as $\lceil n/g \rceil^2 + 2\lceil n/g \rceil + 4$ [S1, unofficial].
4.  Calculate the average of the best-case and worst-case cell counts and equate it to the fixed total screen cell number $C$ [S1, unofficial].
5.  Solve the resulting second-order equation for $g$ [S1, unofficial].

**Formulas:**
The relationship between $n$, $g$, and $C$ is defined by the second-order equation [S1, unofficial]:
$$ (2 - C)g^2 + (4n - 8)(n + 2g) - 4n^2 + 4 = 0 $$
Expanding and simplifying the source equation yields the standard quadratic form [S1, unofficial]:
$$ (2 - C)g^2 + (8n - 16)g + (4 - 8n) = 0 $$
The source provides a direct solution formula, but the text contains garbled symbols and ambiguous variable substitutions ($n = \sqrt{A}$ and $C = A$) [S1, unofficial]. Implementers should use the expanded quadratic form for reliability [G].

**Parameters:**
*   $C$: The target total number of screen cells. Typical value: 400 [S1, unofficial].
*   $n$: The side length of the square approximation of the projection area in pixels [S1, unofficial].
*   $g$: The side length of each screen cell in pixels, calculated as the output of the formula [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The formula is an approximation that assumes a square projection area, whereas actual projection areas are usually non-square and complex regions [S1, unofficial].
*   Division by zero occurs if $C = 2$ in the denominator of the source's direct formula [S1, unofficial].
*   The source's example values imply a corrected coefficient set, but the implementation strictly follows the stated equation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_granularity(n, C):
    """
    Calculate the optimal screen cell size g.
    
    Args:
        n (float): Side length of the square approximation of the projection area in pixels.
        C (float): Target total number of screen cells.
        
    Returns:
        float: The side length of each screen cell in pixels.
    """
    # Coefficients for quadratic equation a*g^2 + b*g + c = 0
    # Derived from expanding the source equation: (2-C)g^2 + (8n-16)g + (4-8n) = 0
    a = 2.0 - C
    b = 8.0 * n - 16.0
    c = 4.0 - 8.0 * n
    
    # Handle edge case where a is 0 (C=2)
    if abs(a) < 1e-9:
        # Linear equation: b*g + c = 0
        if abs(b) < 1e-9:
            return 0.0
        return -c / b
    
    # Quadratic formula: g = (-b + sqrt(b^2 - 4ac)) / (2a)
    discriminant = b**2 - 4.0 * a * c
    
    if discriminant < 0:
        return 0.0
        
    sqrt_disc = math.sqrt(discriminant)
    
    # Two roots; select the positive one for physical size
    g1 = (-b + sqrt_disc) / (2.0 * a)
    g2 = (-b - sqrt_disc) / (2.0 * a)
    
    if g1 > 0:
        return g1
    elif g2 > 0:
        return g2
    else:
        return 0.0
```

## Subtopics

### [View Dependent Preprocessing](23471-view-dependent-preprocessing.md)
View Dependent Preprocessing is a parallel volume rendering optimization technique that dynamically partitions the screen and volume data to balance computational load across processors for each visualization instance. It differs from static partitioning by recalculating workload distribution based on the current camera view. Choose it when dynamic load balancing is required for interactive rendering.

## Operating characteristics
*   **Time Complexity:** $O(1)$ for the calculation of $g$ given $n$ and $C$ [S1, unofficial].
*   **Memory Complexity:** $O(1)$ [S1, unofficial].
*   **Measured Performance:** For a screen size of 400x400, target $C=400$, the calculated $g$ is 15, resulting in actual cells $C'=401$ with error 0.25 [S1, unofficial]. For a screen size of 800x800, target $C=400$, the calculated $g$ is 31, resulting in actual cells $C'=375$ with error 6.25 [S1, unofficial]. For a screen size of 1200x1200, target $C=400$, the calculated $g$ is 46, resulting in actual cells $C'=388$ with error 3.00 [S1, unofficial].
*   **Scaling:** Linear increase in $g$ with increasing screen size [S1, unofficial].
*   **Strengths:** Produces good results despite being an approximation [S1, unofficial].
*   **Limitations:** Assumes a square projection area, whereas actual projection areas are usually non-square and complex regions [S1, unofficial].
*   **When to use:** When dynamic partitioning of the screen is required for parallel volume rendering and a target number of screen cells is desired [S1, unofficial].
*   **When not to use:** When high precision in cell count is required or when the projection area is significantly non-square [S1, unofficial].

## Background
The method is described in Appendix A of a source related to hypergraph-partitioning based remapping models for image-space parallel volume rendering [S1, unofficial]. The source references Par.sytec GmbH, Germany, Embedded Parix (EPX) version 1.9.2 User's Guide and Programmers Reference Manual, 1996 [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
