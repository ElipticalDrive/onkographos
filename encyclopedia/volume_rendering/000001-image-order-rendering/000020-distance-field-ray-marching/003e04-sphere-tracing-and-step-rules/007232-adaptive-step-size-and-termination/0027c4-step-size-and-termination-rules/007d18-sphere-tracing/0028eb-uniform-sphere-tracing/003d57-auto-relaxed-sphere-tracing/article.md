# Auto-Relaxed Sphere Tracing

Also called: Automatic Step Size Relaxation in Sphere Tracing, Relaxed sphere trace with adaptive step size

## Overview
Auto-Relaxed Sphere Tracing is an adaptive ray marching algorithm that accelerates convergence by automatically scaling step sizes based on data from previous distance function evaluations, using a scalar hyperparameter analogous to a learning rate [S2, unofficial]. It distinguishes itself from concurrent sphere tracing variants by generating significantly fewer invalid, over-relaxed step sizes, thereby reducing the need for robustness-preserving fallback steps while maintaining performance parity or superiority depending on iteration limits [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $o$, ray direction $d$ (normalized), Signed Distance Function evaluator $SDF(p)$, maximum step count $stepcount$, initial step size $stepsize$, minimum step increment constant $TRACE\_STEPINCR$, and step size reduction factor $STEP\_SIZE\_REDUCTION$ (typically 0.87) [S1, unofficial].
*   **Output:** A 2D vector $vec2(hit\_t, miss\_t)$ representing the hit distance and the final ray position if no hit is found within $stepcount$ iterations [S1, unofficial].

**Data Structures:**
The algorithm maintains scalar state variables for the current ray position $t$, current distance $ft$, previous distance $pft$, previous step $dt$, and minimum step $msp$ [S1, unofficial]. No complex data structures are required beyond these scalars [G].

**Algorithm Steps:**
1.  **Initialization:**
    *   Set current ray distance $t = 0$.
    *   Evaluate current SDF: $ft = SDF(o)$.
    *   Initialize previous SDF $pft = 0$.
    *   Initialize previous step $dt = 0$.
    *   Initialize minimum step $msp = stepsize$ [S1, unofficial].

2.  **Iteration Loop:**
    For $i$ from 0 to $stepcount - 1$:
    *   **Increment Minimum Step:** Increase the minimum step increment:
        $$msp \leftarrow msp + TRACE\_STEPINCR$$ [S1, unofficial].
    *   **Calculate Tentative Step:** Compute the adaptive step size $dt$ using the auto-relaxation formula:
        $$dt = ft \times \left(1 - STEP\_SIZE\_REDUCTION \times \frac{pft - ft - dt}{pft - ft + dt}\right) + msp$$ [S1, unofficial].
        *Note: If the denominator $(pft - ft + dt)$ is zero or near-zero, a fallback or clamping strategy is required to prevent division by zero [G].*
    *   **Evaluate Next SDF:** Calculate the distance at the tentative new position:
        $$nft = SDF(o + (t + dt) \cdot d)$$ [S1, unofficial].
    *   **Step Validation:**
        *   **Accept Step:** If $dt < ft + nft + msp \times 1.3$:
            *   Update previous SDF: $pft \leftarrow ft$.
            *   Update current SDF: $ft \leftarrow nft$.
            *   Advance ray: $t \leftarrow t + dt$ [S1, unofficial].
        *   **Reject Step:** Otherwise:
            *   Force minimum progress to ensure forward movement: $t \leftarrow t + ft + msp$.
            *   Re-evaluate SDF at the new position: $ft = SDF(o + t \cdot d)$ [S1, unofficial].
            *   The variable $dt$ retains the rejected tentative step value for the next iteration's formula calculation [S1, unofficial].
    *   **Termination Check:**
        *   If $ft < 0$ (surface hit):
            *   Return $vec2(t - msp, t)$ [S1, unofficial].

3.  **Final Return:**
    *   If the loop completes without hitting the surface:
        *   Return $vec2(t - stepsize, t)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def auto_relaxed_sphere_trace(ray_origin, ray_dir, sdf, stepcount, stepsize, trace_stepincr, step_size_reduction=0.87):
    t = 0.0
    ft = sdf(ray_origin)
    pft = 0.0
    dt = 0.0
    msp = stepsize

    for i in range(stepcount):
        # Increment minimum step
        msp += trace_stepincr

        # Calculate tentative step
        denominator = pft - ft + dt
        if abs(denominator) < 1e-9:
            dt = ft + msp  # Fallback to minimum progress if denominator is zero [G]
        else:
            dt = ft * (1 - step_size_reduction * ((pft - ft - dt) / denominator)) + msp

        # Guard against negative or zero step sizes [G]
        if dt < msp:
            dt = msp

        # Evaluate next SDF
        nft = sdf(ray_origin + (t + dt) * ray_dir)

        # Step validation
        if dt < ft + nft + msp * 1.3:
            # Accept step
            pft = ft
            ft = nft
            t += dt
        else:
            # Reject step, force minimum progress
            t += ft + msp
            ft = sdf(ray_origin + t * ray_dir)
            # dt retains the rejected value for the next iteration's formula [S1, unofficial]

        # Check for surface hit
        if ft < 0:
            return (t - msp, t)

    return (t - stepsize, t)
```

**Parameters:**
*   $STEP\_SIZE\_REDUCTION$: 0.87 [S1, unofficial].
*   $TRACE\_STEPINCR$: Not given in the sources.
*   $stepsize$: Not given in the sources.
*   $stepcount$: Not given in the sources.

**Edge Cases and Pitfalls:**
*   Division by zero in the step formula denominator $(pft - ft + dt)$ requires a fallback or clamping strategy [G].
*   The method can generate invalid, over-relaxed step sizes, though significantly fewer than concurrent variants [S2, unofficial].
*   Numerical overflow may occur if $t$ grows excessively; a maximum distance limit or step clamp is recommended [G].

## Subtopics

### Sphere Tracing-based Triggering for SDF
A triggering strategy for Signed Distance Functions (SDF) that uses the Eikonal equation property ($|\nabla_x F| = 1$) to accelerate finding the zero-level set point $x$ [S3]. It updates the point using the rule $x_{t+1} = x_t - \eta F(x_t) \nabla_{x_t} F$, where $\eta \le 1$ is the step size [S3]. This method accelerates standard SGD when far from the surface and provides damping to prevent penetration when close [S3]. It is distinct from Auto-Relaxed Sphere Tracing as it relies on gradient information ($\nabla F$) rather than just distance history, and is used for triggering/initialization rather than full ray marching [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of iterations $stepcount$. Each iteration involves one or two SDF evaluations and constant-time arithmetic [G].
*   **Memory Complexity:** $O(1)$, requiring only a few scalar variables [G].
*   **Performance:** Empirically outperforms or performs up to par with the most efficient concurrent sphere tracing variants, depending on iteration count limits [S2, unofficial].
*   **Strengths:** Generates significantly fewer invalid, over-relaxed step sizes compared to concurrent variants, reducing the overhead of robustness-preserving fallback steps [S2, unofficial]. The scalar hyperparameter has a smaller effect on performance than step-scale hyperparameters in other methods [S2, unofficial].
*   **Limitations:** Requires careful handling of edge cases in the step calculation formula (e.g., division by zero) [G]. Performance is sensitive to the choice of $STEP\_SIZE\_REDUCTION$ and $TRACE\_STEPINCR$ [S1, unofficial].
*   **When to use:** When rendering procedural or discrete SDFs and iteration limits are a constraint, and robustness against over-relaxation is desired [S2, unofficial].
*   **When not to use:** When the initial point is far from the surface, gradient-based methods are less effective, making this distance-history method preferable [S3].

## Background
The method was proposed by Róbert Bán and Gábor Valasek in May 2023 in the paper "Automatic Step Size Relaxation in Sphere Tracing" [S2, unofficial]. It builds upon the concept of sphere tracing [S3] and aims to improve upon conventional supersampling and other adaptive step size methods by introducing a learning-rate-like hyperparameter [S2, unofficial].

## Sources
[S1] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
[S2] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S3] Learning and Meshing From Deep Implicit Surface Networks Using an Efficient Implementation of Analytic Marching, https://doi.org/10.1109/tpami.2021.3135007, fetched 2026-10-26
