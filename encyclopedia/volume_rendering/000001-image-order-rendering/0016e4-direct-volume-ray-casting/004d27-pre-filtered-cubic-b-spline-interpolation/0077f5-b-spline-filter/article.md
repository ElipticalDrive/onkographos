# B-Spline Filter
Also called: Two-parameter cubic filter family with B=1, C=0
## Overview
The B-spline filter is a member of the two-parameter cubic filter family defined by parameters $B=1$ and $C=0$ [S1]. Among cubic filters, it provides the heaviest smoothing and exhibits low postaliasing, making waves shallower as frequency increases [S1].
## How it works
**Inputs and Outputs:**
- Input: Distance $x$ from the sample point to the query location.
- Output: Filter weight $w(x)$.
**Data Structures:**
Not given in the sources.
**Formula:**
The general two-parameter cubic filter $h_{B,C}(x)$ is defined piecewise [S1]:

$$
h_{B,C}(x) = \begin{cases} 
(12 - 9B - 6C)|x|^3 + (-18 + 12B + 6C)|x|^2 + (6 - 2B) & \text{if } |x| < 1, \\
(-B - 6C)|x|^3 + (6B + 30C)|x|^2 + (-12B - 48C)|x| + (8B + 24C) & \text{if } 1 \leq |x| < 2, \\
0 & \text{otherwise.}
\end{cases}
$$

Substituting $B=1$ and $C=0$ yields the specific B-spline filter [S1]:

$$
h_{\text{B-spline}}(x) = \begin{cases} 
4 - 6|x|^2 + 3|x|^3 & \text{if } |x| < 1, \\
8 - 12|x| + 6|x|^2 - |x|^3 & \text{if } 1 \leq |x| < 2, \\
0 & \text{otherwise.}
\end{cases}
$$

**Parameters:**
- $B = 1$
- $C = 0$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def b_spline_filter(x):
    abs_x = abs(x)
    if abs_x < 1.0:
        return 4.0 - 6.0 * (abs_x ** 2) + 3.0 * (abs_x ** 3)
    elif abs_x < 2.0:
        return 8.0 - 12.0 * abs_x + 6.0 * (abs_x ** 2) - (abs_x ** 3)
    else:
        return 0.0
```

**Edge Cases and Pitfalls:**
- The filter has compact support of size 2; samples with $|x| \ge 2$ contribute zero weight [S1].
## Subtopics

### Catmull-Rom Spline Filter
The Catmull-Rom spline filter is a variant of the two-parameter cubic filter family with parameters $B=0$ and $C=0.5$ [S1]. It produces significantly less smoothing than the B-spline filter but exhibits poor postaliasing properties, manifesting as scalloped crests in the rendered image [S1].

## Operating characteristics
Among cubic filters, the B-spline smoothes the signal most heavily and has low postaliasing, making waves shallower with increasing frequency [S1].
## Background
The B-spline filter is part of the two-parameter cubic filter family evaluated in the context of volume rendering reconstruction filters [S1]. It was analyzed in "An Evaluation of Reconstruction Filters for Volume Rendering" [S1]. The family includes well-known splines such as the B-spline ($B=1, C=0$) and Catmull-Rom spline ($B=0, C=0.5$) [S1].
## Sources
[S1] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
