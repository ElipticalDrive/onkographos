# Span Parsing
## Overview
Span Parsing is a preprocessing technique in Gaussian Splatting rasterization that resolves exact Gaussian row spans using lightweight row-level computation, reducing pixel-wise evaluation to a closed-form reconstruction to avoid serializing blending [S1, unofficial]. It differs from sibling methods like RoofGS Dual-Pixel Incremental Evaluation by decoupling the irregular, arithmetic-heavy span boundary solving from the regular, memory-bound pixel blending tasks, thereby enabling efficient hardware parallelism [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** Gaussian covariance parameters $(A, B, C, Q_{\text{th}})$, center $(\mu_x, \mu_y)$, and scanline index $y$ [S1, unofficial].
*   **Output:** A Span Vector $(G_{ID}, y, x_0, L, g_0, d_0)$ for each valid row span, where $G_{ID}$ is the Gaussian identifier, $y$ is the scanline index, $x_0$ is the start position, $L$ is the length, and $(g_0, d_0)$ are initial state parameters for reconstruction [S1, unofficial].
**Data Structures:**
*   **Span Vector:** Packed fields $(G_{ID}, y, x_0, L, g_0, d_0)$ [S1, unofficial].
*   **Span Buffer:** Stores Span Vectors to decouple scanline enumeration from span solving [S1, unofficial].
**Precomputed Parameters:**
To optimize for direct scanline boundary solving, the original covariance parameters $(A, B, C, Q_{\text{th}})$ are transformed into $(m, C', r_x, \text{inv}_{-r_y^2})$ [S1, unofficial]:
$$
m = -\frac{B}{A}, \quad C' = C - \frac{B^2}{A} \quad (10)
$$
$$
r_x = \sqrt{\frac{Q_{\text{th}}}{A}}, \quad \text{inv}_{-r_y^2} = \frac{C'}{Q_{\text{th}}} \quad (11)
$$
These are precomputed during a memory-dominated preprocessing stage [S1, unofficial].
**Numbered Steps:**
1.  **Compute Span Center:** For a given scanline offset $dy = y - \mu_y$, calculate the center of the valid row span:
    $$
    x_c(y) = \mu_x + m \cdot dy \quad (12)
    $$
2.  **Compute Half-Width:** Calculate the half-width $w(dy)$ of the valid span using the support condition $A(x - x_c)^2 + C' dy^2 \leq Q_{\text{th}}$ [S1, unofficial]:
    $$
    w(dy) = r_x \cdot \sqrt{1 - dy^2 \cdot \text{inv}_{-r_y^2}} \quad (14)
    $$
    The non-linear term $\sqrt{1-x}$ is evaluated using a specialized Look-Up Table (LUT) for $x \in [0, 1]$ to avoid general floating-point square-root units [S1, unofficial].
3.  **Determine Span Boundaries:** Calculate the starting position $x_0$ and end position $x_1$, then the length $L$, using an error estimation term $\delta$ based on the derivative $\frac{dw}{dy}$ [S1, unofficial]:
    $$
    x_0 = [x_c - w] - \delta, \quad x_1 = [x_c + w] + \delta
    $$
    $$
    L = x_1 - x_0 + 1 \quad (15)
    $$
4.  **Compute Initial State Parameters:** Determine $g_0$ and $d_0$ required for the closed-form reconstruction, where $g_0$ is the quadratic value at $x_0$ and $d_0$ is the first-order forward difference at $x_0$ [S1, unofficial].
5.  **Pack Span Vector:** Create the Span Vector $(G_{ID}, y, x_0, L, g_0, d_0)$ and store it in the Span Buffer [S1, unofficial].
**Closed-Form Reconstruction:**
During blending, the quadratic value $q_n$ for a pixel at local offset $n$ within the span is reconstructed without loop-carried dependencies [S1, unofficial]:
$$
q_n = g_0 + n \cdot d_0 + A \cdot n(n - 1) \quad (19)
$$
This avoids the serializing recurrence $g_{n+1} = g_n + d_n, d_{n+1} = d_n + 2A$ [S1, unofficial].
**Parameters:**
*   $\delta$: Error estimation term expanding span boundaries, estimated based on $\frac{dw}{dy}$ [S1, unofficial].
*   $A, B, C, Q_{\text{th}}$: Precomputed covariance parameters [S1, unofficial].
**Edge Cases and Pitfalls:**
*   **Hardware Scaling:** The Span Unit contains critical arithmetic and should not scale with peak row counts; decoupling via the Span Buffer is necessary to prevent hardware bloat [S1, unofficial].
*   **Serialization:** Using pixel-wise recurrence (DDA) reintroduces serialization; the closed form is mandatory for parallel blending [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def span_parse(gaussian, y):
    # Precomputed parameters (from A, B, C, Q_th)
    m = -gaussian.B / gaussian.A
    C_prime = gaussian.C - (gaussian.B ** 2) / gaussian.A
    r_x = math.sqrt(gaussian.Q_th / gaussian.A)
    inv_neg_r_y_sq = C_prime / gaussian.Q_th
    
    dy = y - gaussian.mu_y
    x_c = gaussian.mu_x + m * dy
    w = r_x * math.sqrt(1.0 - dy**2 * inv_neg_r_y_sq)
    
    delta = compute_delta(dw_dy) # Error estimation based on dw/dy
    x_0 = math.floor(x_c - w) - delta
    x_1 = math.floor(x_c + w) + delta
    L = x_1 - x_0 + 1
    
    # Compute initial state parameters
    g_0 = quadratic_value(x_0, y)
    d_0 = quadratic_value(x_0 + 1, y) - g_0
    
    return SpanVector(gaussian.ID, y, x_0, L, g_0, d_0)
```
## Operating characteristics
*   **Complexity:** Reduces pixel-wise evaluation complexity by replacing iterative DDA with $O(1)$ closed-form reconstruction per pixel [S1, unofficial].
*   **Hardware:** Requires a specialized LUT for $\sqrt{1-x}$ in the Span Unit; decouples lightweight Gaussian Scanline Unit (GSU) from the arithmetic-heavy Span Unit [S1, unofficial].
*   **Strengths:** Eliminates loop-carried dependencies in blending; compactly encodes valid spans, reducing backend workload [S1, unofficial].
*   **Limitations:** Requires additional preprocessing stage and Span Buffer management [S1, unofficial].
## Background
Span Parsing is part of the DeGS (Decoupled Workload Parsing and Reorganization) architecture, introduced to scale 3D Gaussian Splatting rendering by decoupling irregular span solving from regular pixel blending [S1, unofficial].
## Sources
[S1] DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization, https://arxiv.org/abs/2608.02099, fetched 2026-10-29 (unofficial)
