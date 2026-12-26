# DeGS Span Parsing

Also called: Analytic ellipse span extraction, Span Parsing stage

## Overview
DeGS Span Parsing is a preprocessing stage in the DeGS architecture that extracts valid row spans from projected 2D Gaussians using analytic ellipse properties, avoiding per-fragment alpha evaluation and coarse bounding box probing [S1, unofficial]. It solves the problem of workload irregularity in hardware-accelerated 3D Gaussian Splatting by decoupling the determination of valid rendering regions from the blending execution [S1, unofficial]. It sets itself apart from its parent [2D Gaussian Alpha Computation (Batched)](4273-2d-gaussian-alpha-computation-batched.md) by determining span boundaries without evaluating alpha at every pixel, and from its sibling [Explicit Intersection Alpha Compositing](4814-explicit-intersection-alpha-compositing.md) by relying on analytic continuity rather than explicit geometric intersection checks [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The intrinsic Gaussian geometry parameters $(A, B, C, Q_{\text{th}})$ and the screen-space center $(\mu_x, \mu_y)$ for each projected 2D Gaussian [S1, unofficial].
*   **Output:** For each Gaussian and each intersecting scanline $y$, the span start $x_0$, span end $x_1$, and span length $L$ [S1, unofficial].

**Data Structures:**
The method precomputes a set of structural parameters for each Gaussian [S1, unofficial]. These are stored as compact reusable descriptors passed to the rendering pipeline [S1, unofficial]. The parameters are:
*   $m$: Slope coefficient [S1, unofficial].
*   $C'$: Transformed vertical covariance term [S1, unofficial].
*   $r_x$: Base horizontal radius [S1, unofficial].
*   $\text{inv}_{-r_y^2}$: Inverse vertical scaling factor [S1, unofficial].

**Steps:**

1.  **Precompute Structural Parameters:**
    Extract the structural parameters from the intrinsic Gaussian geometry $(A, B, C, Q_{\text{th}})$ using the following formulas [S1, unofficial]:
    $$m = -\frac{B}{A}$$
    $$C' = C - \frac{B^2}{A}$$
    $$r_x = \sqrt{\frac{Q_{\text{th}}}{A}}$$
    $$\text{inv}_{-r_y^2} = \frac{C'}{Q_{\text{th}}}$$
    These parameters are mathematically equivalent to the original covariance parameters but are optimized for direct scanline boundary solving [S1, unofficial].

2.  **Determine Span Center:**
    For a given scanline offset $dy = y - \mu_y$, calculate the center of the valid row span $x_c(y)$ [S1, unofficial]:
    $$x_c(y) = \mu_x + m \cdot dy$$

3.  **Calculate Span Half-Width:**
    Calculate the half-width $w(dy)$ of the valid span using the transformed parameters [S1, unofficial]:
    $$w(dy) = r_x \cdot \sqrt{1 - dy^2 \cdot \text{inv}_{-r_y^2}}$$

4.  **Determine Span Boundaries:**
    Determine the span boundaries $x_0, x_1$ and length $L$ using a small margin $\delta$ to estimate error based on $\frac{dw}{dy}$ [S1, unofficial]:
    $$x_0 = \lfloor x_c - w \rfloor - \delta$$
    $$x_1 = \lceil x_c + w \rceil + \delta$$
    $$L = x_1 - x_0 + 1$$
    The margin $\delta$ accounts for discretization errors and the rate of change of the width [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_span_parameters(A, B, C, Q_th, mu_x, mu_y):
    """Precompute structural parameters for a single 2D Gaussian."""
    m = -B / A
    C_prime = C - (B ** 2) / A
    r_x = (Q_th / A) ** 0.5
    inv_neg_r_y_sq = C_prime / Q_th
    return m, C_prime, r_x, inv_neg_r_y_sq

def get_span_bounds(m, C_prime, r_x, inv_neg_r_y_sq, mu_x, mu_y, y, delta):
    """Calculate span boundaries for a specific scanline y."""
    dy = y - mu_y
    inside_sqrt = 1 - (dy ** 2) * inv_neg_r_y_sq
    if inside_sqrt < 0:
        return None, None, 0
    x_c = mu_x + m * dy
    w = r_x * math.sqrt(inside_sqrt)
    x0 = math.floor(x_c - w) - delta
    x1 = math.ceil(x_c + w) + delta
    L = x1 - x0 + 1
    return x0, x1, L
```

**Parameters:**
*   $\delta$: A small margin added to the span boundaries to account for discretization error and the derivative of the width $\frac{dw}{dy}$ [S1, unofficial]. Not given in the sources.
*   $Q_{\text{th}}$: The threshold value for the quadratic form defining the Gaussian support [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-intersection:** If $dy^2 \cdot \text{inv}_{-r_y^2} > 1$, the Gaussian does not intersect the scanline [S1, unofficial].
*   **Precision:** The calculation of $C'$ involves subtracting two potentially large numbers ($C$ and $B^2/A$), which may lead to precision loss [G].
*   **Division by Zero:** If $A=0$, the Gaussian is degenerate (e.g., a line or point with no horizontal extent) [G].

## Subtopics

### [DeGS Task Reorganization](24327-degs-task-reorganization.md)
DeGS Task Reorganization is a preprocessing stage that reschedules and packs dependence-constrained span tasks into conflict-free rendering packets, converting length-variable dependent spans into regularized packets for blending. It solves the problem of workload irregularity in hardware-accelerated 3D Gaussian Splatting, where unequal waiting windows across rows and idle processing elements (PEs) due to early termination degrade scalability. It sets itself apart from sibling methods like Neo and GSAcc by repacking dependent work into conflict-free packets for issue, rather than merely reordering lists or overlapping stages.

## Operating characteristics
*   **Time Complexity:** The span parsing stage performs lightweight computation per Gaussian per intersecting scanline, avoiding per-fragment alpha evaluation [S1, unofficial].
*   **Memory Complexity:** The method requires storing the precomputed structural parameters $(m, C', r_x, \text{inv}_{-r_y^2})$ for each Gaussian [S1, unofficial].
*   **Strengths:** It directly recovers the length of each valid interval using analytic continuity, avoiding the cost of evaluating alpha at every pixel inside the bounding box [S1, unofficial]. This helps improve architectural scalability by decoupling workload parsing from blending execution [S1, unofficial].
*   **Limitations:** The extra cost of span solving must be offset by the reduction in blending work [S1, unofficial].
*   **When to use:** The method is applied to improve architectural scalability by decoupling workload parsing from blending execution [S1, unofficial].

## Background
DeGS (Decoupled Gaussian Splatting) was introduced in the paper "DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization" [S1, unofficial]. The method is part of a three-stage decoupled dataflow: Span Parsing, Task Reorganization, and Blending Execution [S1, unofficial]. The Span Parsing stage specifically addresses the inefficiency of conventional coupled dataflows where hardware must evaluate alpha for all candidates in a bounding box [S1, unofficial].

## Sources
[S1] DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization, https://arxiv.org/abs/2608.02099, fetched 2026-10-29 (unofficial)
