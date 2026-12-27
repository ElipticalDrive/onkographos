# Stability-constrained Integration Step
Also called: Stability Condition
## Overview
The Stability-constrained Integration Step is a condition for setting the integration step length small enough to ensure numerical stability when updating ray positions in a tensor field [S1]. It prevents large changes in any given time step by bounding the step size using local eigenvalue magnitudes and grid line lengths [S1].
## How it works
The method calculates a conservative upper bound for the time step $\Delta\tau$ based on the local properties of the tensor field and the spatial discretization [S1].
**Inputs and Outputs:**
*   **Inputs:** $P$ (current point), $T(P)$ (tensor field value), $G(P)$ (neighboring grid line length), $s(\lambda)$ (scaling factor) [S1].
*   **Outputs:** $\Delta\tau_{max}$ (maximum stable time step) [S1].
**Data Structures:**
*   Not given in the sources.
**Steps:**
1.  Evaluate the tensor field at the current point $P$ to obtain $T(P)$ [S1].
2.  Compute the magnitude of the eigenvalues of $T(P)$, denoted $|e(P)|$ [S1].
3.  Determine $G(P)$, the length of any neighboring grid line at $P$ [S1].
4.  Apply the stability constraint: $s(\lambda)\Delta\tau < \frac{1}{2} \min_P \frac{G(P)}{|e(P)|}$ [S1].
5.  Solve for $\Delta\tau$ to find the maximum allowable step size [S1].
**Parameters:**
*   $s(\lambda)$: A scaling factor related to ray flexibility; no specific value is given, but large values require smaller time steps [S1].
*   $\Delta\tau$: The integration time step [S1].
**Pitfalls and Edge Cases:**
*   **Large Ray Flexibility:** If $s(\lambda)$ is very large, $\Delta\tau$ must be very small to maintain stability [S1]. Implicit methods can address this when large ray flexibility is necessary for complicated data sets [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stability_constrained_step(T, G, s_lambda):
    # Compute eigenvalues of T using standard linear algebra routines [G]
    eigenvalues = standard_eigen_decomposition(T) # Sources do not specify the solver [G]
    e_P = max(abs(e) for e in eigenvalues)
    if e_P == 0 or s_lambda == 0:
        return float('inf') # Guard against division by zero [G]
    return (0.5 * G) / (s_lambda * e_P)
```
## Subtopics

### Implicit Integration Methods
An alternative approach for handling large $s(\lambda)$ where explicit step constraints become prohibitive [S1]. It is chosen when large ray flexibility is necessary for complicated data sets [S1]. [Implicit Methods](21525-implicit-integration-methods.md)

## Operating characteristics
Not given in the sources.
## Background
The method was introduced in the context of visualizing light interaction with tensor fields to ensure the updating rule for ray positions remains stable [S1].
## Sources
[S1] Interaction of Light and Tensor Fields, https://doi.org/10.2312/vissym/vissym03/157-166, fetched 2026-10-26
