# Predictive Newton Termination

Also called: iso_newton mode 2

## Overview
Predictive Newton Termination is a Newton iteration mode that terminates a vertex step if the predicted next error is below a tenth of the tolerance, without confirming with an evaluation [S1, unofficial]. It differs from standard Newton refinement [Newton Refinement](1346-newton-refinement.md) by skipping the final verification evaluation when the heuristic prediction is sufficiently small [S1, unofficial].

## How it works
**Inputs:**
- Current vertex position $x_k$.
- Function value $f(x_k)$ and gradient magnitude $|f'(x_k)|$ from the last evaluation [S1, unofficial].
- Step size $s$ (distance moved in the current Newton iteration) [S1, unofficial].
- Convergence tolerance $\tau$ [S1, unofficial].

**Outputs:**
- Refined vertex position $x_{final}$ [S1, unofficial].
- Boolean flag indicating termination type: `1` (converged via evaluation) or `2` (converged via prediction) [S1, unofficial].
- Normal vector (taken from the last evaluation if predicted) [S1, unofficial].

**Data Structures:**
- Vertex state includes a `vdone` flag: `0` (active), `1` (converged), `2` (predicted) [S1, unofficial].
- Vertices are processed in groups of 64 [S1, unofficial].

**Steps:**
1. Compute the Newton step $s = -f(x_k) / f'(x_k)$ (scalar case) or its vector equivalent [G].
2. Update position: $x_{k+1} = x_k + s$ [G].
3. Predict the error for the next step using the formula for exponentially decaying fields: $E_{pred} = \frac{|f'(x_k)|}{2 |f(x_k)|} s^2$ [S1, unofficial].
4. Check termination condition:
   - If $E_{pred} < \tau / 10$: terminate the vertex, set `vdone` to `2`, and use the normal from the evaluation at $x_k$ [S1, unofficial]. Do not evaluate $f(x_{k+1})$.
   - Else: evaluate $f(x_{k+1})$ and $|f'(x_{k+1})|$ [G]. If $|f(x_{k+1})| < \tau$, set `vdone` to `1` [S1, unofficial]. Otherwise, continue to the next iteration [G].

**Pitfalls:**
- **Group Processing Bug:** In GPU implementations, evaluators originally skipped a group of 64 vertices when the bitwise AND of their `vdone` flags was set [S1, unofficial]. Since `1` (converged) AND `2` (predicted) equals `0`, a mix of converged and predicted vertices would clear the AND flag, causing the entire group to continue running unnecessarily after convergence [S1, unofficial]. The fix is to treat any nonzero flag as a termination signal for that vertex [S1, unofficial].
- **Normal Accuracy:** Because the final evaluation is skipped upon prediction, the normal used for shading is from the previous step, which may introduce slight inaccuracies [S1, unofficial].
- **Field Assumption:** The error formula is derived for exponentially decaying fields [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def predictive_newton_termination(x_k, f_k, grad_k, s, tolerance):
    # Step 1 & 2: Position update (step s is already computed from previous iteration) [G]
    x_new = x_k + s
    
    # Step 3: Predict error using values from the last evaluation (x_k)
    # Formula for exponentially decaying fields: |f'| / (2 |f|) * s^2 [S1, unofficial]
    pred_error = (abs(grad_k) / (2.0 * abs(f_k))) * (s ** 2)
    
    # Step 4: Check termination condition
    if pred_error < tolerance / 10.0:
        # Predicted convergence: skip evaluation, use previous normal [S1, unofficial]
        return x_new, 2  # Flag 2 = predicted
    else:
        # Evaluate at new position to confirm [G]
        # f_new, grad_new = evaluate_field(x_new)
        if abs(f_new) < tolerance:
            return x_new, 1  # Flag 1 = converged [S1, unofficial]
        else:
            return x_new, 0  # Flag 0 = continue, pass f_new, grad_new to next iteration [G]
```

## Subtopics

### Guaranteed Interval-Based Refinement Test
A method using interval arithmetic and Krawczyk's formulation to guarantee the existence and uniqueness of a solution within an interval $\mathbf{X}$, or to prune intervals that cannot contain a solution [S2]. It prunes interval $\mathbf{X}$ if $\emptyset \notin \mathbf{F}(\mathbf{X})$ OR $\mathbf{K}(\mathbf{X}) \cap \mathbf{X} = \emptyset$ [S2]. If $\mathbf{K}(\mathbf{X}) \subseteq \mathbf{X}$ AND $\|I - \mathbf{M}^+ \mathbf{F}'(\mathbf{X})\| < 1$, it switches to ordinary 2D Newton iteration, guaranteeing convergence to a unique solution [S2]. Otherwise, it recursively subdivides the triangle [S2]. The Krawczyk operator is defined as $\mathbf{K}(\mathbf{X}) = m_0 - \mathbf{M}^+ f(m_0) + [I - \mathbf{M}^+ \mathbf{F}'(\mathbf{X})](\mathbf{X} - m_0)$, where $m_0$ is the midpoint of $\mathbf{X}$, $\mathbf{M}$ is the midpoint of the interval Jacobian, and $\mathbf{M}^+$ is its pseudoinverse [S2]. It is chosen when rigorous guarantees are needed, unlike Predictive Newton Termination which is a heuristic optimization [S2].

### Newton-Raphson Surface Projection
An iterative optimization method to find the point on the implicit surface closest to a given point $p$ by solving $f_p(x) = 0$, where $f_p(x) = F(p + x F'(p))$ [S3, unofficial]. The update rule is $p^{k+1} = p^k - F(p^k) / F'(p^k) * F'(p^k) / |F'(p^k)|^2$ [S3, unofficial]. It uses a fixed maximum number of iterations for efficiency [S3, unofficial]. It fails at "quasi-critical" points (near critical points where the derivative is small or zero), causing divergence; these points are left unprojected and tracked for topological splitting events [S3, unofficial]. It works well for fields with continuous, nonzero derivatives, requiring very few steps, but diverges for quasi-critical points [S3, unofficial].

## Operating characteristics
- **Performance:** On the amide/mol dataset at $h=0.2$ and $0.12$, Predictive Newton Termination reduces evaluations per vertex from 2.0-2.6 to 1.3-2.0 [S1, unofficial].
- **Accuracy:** The largest vertex residual is $1.4 \times 10^{-4} h$ with a tolerance of $10^{-4} h$ [S1, unofficial]. Metrics otherwise remain unchanged [S1, unofficial].
- **Complexity:** Reduces the average number of function evaluations per vertex, improving runtime for the refinement phase [S1, unofficial].
- **Limitations:** Relies on the assumption of exponentially decaying fields for the error formula [S1, unofficial]. The normal vector may be slightly less accurate due to skipping the final evaluation [S1, unofficial].

## Background
Predictive Newton Termination was introduced in the context of optimized GPU isosurface extraction, specifically in the `md_gto_iso_gpu` implementation [S1, unofficial]. It is part of the `iso_newton` mode 2 [S1, unofficial].

## Sources
[S1] md_gto_iso_gpu: optimized GPU isosurface extraction (non-blocking jobs, flood, one measured path), https://github.com/scanberg/mdlib/pull/15, fetched 2026-10-28 (unofficial)
[S2] Single Scattering in Refractive Media with Triangle Mesh Boundaries, https://doi.org/10.1145/1531326.1531398, fetched 2026-10-26
[S3] Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes, https://inria.hal.science/inria-00132537, fetched 2026-10-26 (unofficial)
