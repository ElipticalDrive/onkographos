# Node-Local Support Guard

Also called: Guard, Parallel Support Guard, node-local guard

## Overview
The Node-Local Support Guard is a defense mechanism for distributed 3D Gaussian Splatting (3DGS) renderers that clamps stored 3D Gaussian parameters into precomputed per-field coordinate boxes to prevent catastrophic corruption from single-bit upsets (SBUs) [S1, unofficial]. It ensures that no primitive's projected scale exceeds the largest trained scale, making frame-covering corruption impossible [S1, unofficial]. Unlike error-correcting codes (ECC) which operate on memory words, the guard operates on the semantic range of parameters, catching errors that survive or bypass ECC, including those introduced after correction in registers or caches [S1, unofficial].

## How it works
The method consists of a one-time precomputation phase after training and a per-frame parallel clamping phase applied independently on each node before rendering [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   $\theta$: The set of stored 3D Gaussian parameters for $N$ primitives, where each primitive $i$ has parameters $\theta_i$ organized into fields $f$ and components $c$ [S1, unofficial].
    *   $S_p$: The subset of primitives assigned to node $p$ [S1, unofficial].
    *   $M$: The scrub interval, defined as the number of frames between guard re-applications [S1, unofficial].
*   **Outputs:**
    *   Clamped parameters $\theta'$ ready for rendering [S1, unofficial].
    *   A clamp count $C_p$ for health monitoring [S1, unofficial].

### Data Structures
*   **Support Box ($B_f$):** For each field $f$, a pair of bounds $(\ell_{f,c}, h_{f,c})$ for each component $c$ [S1, unofficial].
    *   $\ell_{f,c} = \min_i \theta_{i,f,c}$
    *   $h_{f,c} = \max_i \theta_{i,f,c}$
    *   These bounds are computed once over all $N$ primitives after training [S1, unofficial].
*   **Clamp Counter:** A local integer $clamp_{sp}$ initialized to 0 for each node $p$ per frame [S1, unofficial].

### Parameters
*   $\lambda$: The bit flip rate per stored bit per frame [S1, unofficial].
*   $b$: The total number of stored bits, which scales with the number of primitives $N$ ($b = \Theta(N)$) [S1, unofficial].
*   $M$: The scrub interval. Derived from Corollary 2, the maximum interval to keep the expected dose below the catastrophic threshold $\tau$ is $M \le \Theta(N \alpha^{-1} \tau / \lambda)$ [S1, unofficial].
*   **Selective Clamp Variant:** Clamps only the scale and opacity fields to prevent catastrophic upsets [S1, unofficial].

### Algorithm Steps
1.  **Precompute Support Box (One-time, post-training):**
    For each field $f$ and component $c$, compute the minimum and maximum values across all $N$ primitives:
    $$ \ell_{f,c} \leftarrow \min_i \theta_{i,f,c} $$
    $$ h_{f,c} \leftarrow \max_i \theta_{i,f,c} $$
    [S1, unofficial]

2.  **Per-Frame Guard Application (Node $p$):**
    For each frame, on node $p$ holding primitive subset $S_p$:
    a. Initialize local clamp counter: $clamp_{sp} \leftarrow 0$ [S1, unofficial].
    b. Iterate over each primitive $i \in S_p$ in parallel [S1, unofficial].
    c. For each field $f$ and component $c$:
        i. Check if the value is out of bounds or non-finite:
           If $\theta_{i,f,c} \notin [\ell_{f,c}, h_{f,c}]$ or $\theta_{i,f,c}$ is non-finite:
           - Clamp the value: $\theta_{i,f,c} \leftarrow \text{clamp}(\theta_{i,f,c}, \ell_{f,c}, h_{f,c})$ [S1, unofficial].
           - Increment counter: $clamp_{sp} \leftarrow clamp_{sp} + 1$ [S1, unofficial].
    d. Render the subset $S_p$ to the node's tile [S1, unofficial].
    e. Composite tiles across nodes [S1, unofficial].
    f. Check if the total clamp count across all nodes exceeds a health threshold [S1, unofficial].
    g. If the threshold is exceeded, raise a host parity/scrub alert to signal silent-data-corruption rather than masking the degrading device [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Precomputation (One-time, after training)
# Input: theta (list of N primitives, each a dict of fields f -> components c -> value)
# Output: bounds (dict mapping (f, c) to (min_val, max_val))
def precompute_support_box(theta, fields, components):
    bounds = {}
    for f in fields:
        for c in components:
            values = [theta[i][f][c] for i in range(len(theta))]
            bounds[(f, c)] = (min(values), max(values))
    return bounds

# Per-Frame Execution (Node p)
# Input: theta_p (list of primitives owned by node p), bounds, fields, components, health_threshold
# Output: clamped_theta_p, clamp_count
def node_local_support_guard(theta_p, bounds, fields, components, health_threshold):
    clamp_count = 0
    # Parallel execution over primitives and components [G]
    for i in range(len(theta_p)):
        for f in fields:
            for c in components:
                val = theta_p[i][f][c]
                min_val, max_val = bounds[(f, c)]
                # Skips inert higher-order spherical-harmonic coefficients (14 of 59 components) [S1, unofficial]
                if not (min_val <= val <= max_val) or not math.isfinite(val):
                    # Clamp to the trained support box
                    theta_p[i][f][c] = max(min_val, min(max_val, val))
                    clamp_count += 1
    # Render the subset to the node's tile and composite tiles across nodes
    # tile = render_primitives(theta_p)
    # composite_tiles(tile)
    # Health check: surface errors rather than silently masking them
    # if clamp_count > health_threshold:
    #     raise_alert("Silent Data Corruption Detected")
    return theta_p, clamp_count
```

### Edge Cases and Pitfalls
*   **Residual Error:** The guard does not bound the worst-case in-support residual error, only out-of-range flips [S1, unofficial]. The residual error is bounded by the in-box spread and is measured to be perceptually negligible [S1, unofficial].
*   **Aggressive Optimization:** If optimization grows very large primitives, the support box widens, admitting a larger guarded footprint and weakening primitive-locality assumptions [S1, unofficial].
*   **Inert Components:** The guard skips inert higher-order spherical-harmonic coefficients, touching only a quarter of the parameter memory (14 of 59 components per primitive) [S1, unofficial].

## Subtopics

### Selective Clamp
A mitigation technique that clamps only the scale and opacity fields to prevent catastrophic upsets, relying on the fact that these fields carry almost all catastrophic mass [S1, unofficial]. It is cheaper than the full support guard, with a cost of 1× memory and <0.1 ms/frame [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Per node, $O(N/P)$ per frame, where $N$ is total primitives and $P$ is number of nodes [S1, unofficial].
*   **Steady-State Overhead:** $O(N/(P M))$, amortized over the scrub interval $M$ [S1, unofficial].
*   **Measured Performance:** At 66 million primitives, a full per-frame pass costs up to 9.66 ms (18.3% of render time), but deployed as a periodic scrub the steady-state cost is <0.1 ms/frame (76 µs) [S1, unofficial]. The guard sustains 5 megapixels per second and an effective parameter-read bandwidth of 763 GB/s at that scale [S1, unofficial].
*   **Memory Overhead:** 1× memory, as the bounds are negligible compared to primitive data [S1, unofficial].
*   **Strengths:** Eliminates the catastrophic failure mode (frame-covering corruption) that requires only one flip, adds no synchronization point or cross-node traffic, and complements ECC by operating on semantic ranges rather than memory words [S1, unofficial].
*   **Limitations:** Does not correct in-box errors, and effectiveness depends on the tightness of the trained support box [S1, unofficial].
*   **When to Use:** In distributed 3DGS rendering environments susceptible to single-bit upsets (e.g., high-altitude or space applications) where ECC is insufficient or too costly [S1, unofficial].

## Background
The Node-Local Support Guard was introduced in the context of analyzing single-event upsets in 3D Gaussian Splatting rendering [S1, unofficial]. It addresses the finding that while most single-bit upsets in 3DGS are localized, a few critical bits can cause frame-covering corruption [S1, unofficial]. The method was developed to provide a low-overhead, semantic-range defense that complements hardware ECC and serves as both a corrector and a detector for silent-data-corruption [S1, unofficial].

## Sources
[S1] Single-Event Upsets in 3D Gaussian Splatting Rendering: Bit-Level Criticality, Spatial Extent, and a Parallel Support Guard, https://doi.org/10.48550/arxiv.2606.21791, fetched 2026-10-26 (unofficial)
