# Irradiance Caching
## Overview
Irradiance caching is a technique to compute an expensive quantity (fluence rate $G$) exactly at a sparse set of points and interpolate the value everywhere else, reducing the number of exact evaluations required [S1, unofficial]. It sets itself apart from its siblings by caching the scalar irradiance value itself rather than radiance or light paths, relying on the assumption that the quantity is smooth almost everywhere, varying sharply only near strong sources or across shadow edges [S1, unofficial].

## How it works
**Inputs and outputs:**
*   **Input:** A set of receiver points (e.g., cell centres) where the quantity $G$ is needed [S1, unofficial].
*   **Output:** The value of $G$ at all receiver points, derived from exact evaluations at a subset and interpolation elsewhere [S1, unofficial].

**Data structures:**
*   **Cache Record:** Stores the exact value of $G$, the position of the receiver, a validity radius $r$, a visibility mask, and optionally the spatial gradient $\nabla G$ [S1, unofficial].

**Steps:**
1.  **Exact Evaluation:** For a subset of receivers (typically cell centres), compute the quantity $G$ exactly using a gather operation [S1, unofficial].
2.  **Gradient Computation (Optional):** If using Irradiance Gradients, compute the spatial gradient $\nabla G$ from the gather itself by forward-mode differentiation with respect to the receiver position [S1, unofficial].
3.  **Validity Radius Calculation:** Determine the validity radius $r$ for each cached record. This radius is set by an error estimate, specifically the harmonic mean distance to the surfaces seen [S1, unofficial]. The radius must come from a bound or measured local variation, not a fixed spacing [S1, unofficial].
4.  **Interpolation:** For remaining receivers, find the nearest cached records with matching visibility masks. Interpolate the value using the cached exact values. If gradients are cached, use first-order interpolation [S1, unofficial].
5.  **Visibility Check:** Ensure that the validity test uses the visibility mask so that a record serves only points in tiles with the same certificate. Records must not be shared across a change in the visibility mask to avoid smearing shadows [S1, unofficial].

**Formulas:**
*   Validity radius: $r = \left( \frac{1}{N} \sum_{i=1}^N \frac{1}{d_i} \right)^{-1}$, where $d_i$ is the distance to the $i$-th visible surface [S1, unofficial].
*   Zero-order interpolation: $G(\mathbf{x}) = G(\mathbf{p}_c)$ for $\|\mathbf{x} - \mathbf{p}_c\| \le r$.
*   First-order interpolation (Irradiance Gradients): $G(\mathbf{x}) = G(\mathbf{p}_c) + \nabla G(\mathbf{p}_c) \cdot (\mathbf{x} - \mathbf{p}_c)$ [S1, unofficial].

**Parameters:**
*   **Validity Radius:** Determined by the harmonic mean distance to the surfaces seen [S1, unofficial].
*   **Error Estimate:** Must be derived from a bound or measured local variation [S1, unofficial].

**Pitfalls:**
*   **Shadow Smearing:** Interpolating across a shadow edge smears the shadow. Records must not be shared across a change in the visibility mask. The validity test must use the visibility mask (e.g., via conservative shaft certificates) so a record serves only points in tiles with the same certificate [S1, unofficial].
*   **Fixed Spacing:** Using a fixed spacing for the validity radius is incorrect; it must be error-driven [S1, unofficial].
*   **Mesh Refinement:** Mesh refinement is not a substitute for this error-driven radius [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def irradiance_caching(receivers, visibility_masks, use_gradients=False):
    cache = []
    for p in receivers:
        # Step 1: Exact evaluation at subset of receivers
        G_exact = exact_gather(p)
        # Step 2: Gradient computation (if using Irradiance Gradients)
        grad = compute_forward_gradient(p) if use_gradients else None
        # Step 3: Validity radius calculation
        r = harmonic_mean_distance_to_surfaces(p, visibility_masks[p])
        cache.append({'pos': p, 'G': G_exact, 'grad': grad, 'r': r, 'mask': visibility_masks[p]})

    results = {}
    for p in receivers:
        # Step 4 & 5: Interpolation with visibility mask check
        neighbors = [c for c in cache if c['mask'] == visibility_masks[p] and distance(p, c['pos']) <= c['r']]
        if neighbors:
            results[p] = interpolate_value(p, neighbors)
        else:
            results[p] = exact_gather(p)
    return results

def exact_gather(p):
    # Computes fluence rate G exactly at receiver p [S1, unofficial]
    pass # Exact gather implementation depends on the specific radiation solver [G]

def compute_forward_gradient(p):
    # Computes spatial gradient of G via forward-mode differentiation w.r.t receiver position [S1, unofficial]
    eps = 1e-5
    dx = exact_gather((p[0]+eps, p[1])) - exact_gather(p)
    dy = exact_gather((p[0], p[1]+eps)) - exact_gather(p)
    return (dx/eps, dy/eps)

def harmonic_mean_distance_to_surfaces(p, mask):
    # Returns harmonic mean distance to surfaces seen, used as validity radius [S1, unofficial]
    distances = get_visible_surface_distances(p, mask)
    if not distances: return 0.0
    return len(distances) / sum(1.0/d for d in distances)

def get_visible_surface_distances(p, mask):
    # Returns distances to surfaces consistent with the visibility mask [G]
    return [10.0, 20.0] # Example distances [G]

def interpolate_value(p, neighbors):
    # Zero-order or first-order interpolation using cached values and gradients [S1, unofficial]
    if not neighbors: return 0.0
    best = min(neighbors, key=lambda c: distance(p, c['pos']))
    if best['grad'] is not None:
        dx, dy = p[0]-best['pos'][0], p[1]-best['pos'][1]
        return best['G'] + best['grad'][0]*dx + best['grad'][1]*dy
    return best['G']

def distance(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2)**0.5
```

## Subtopics

### Irradiance Gradients
Irradiance Gradients is an extension of irradiance caching that caches the spatial gradient of the quantity in addition to the value, allowing first-order interpolation [S1, unofficial]. It widens each record's valid radius because first-order interpolation is more accurate than zero-order (constant) interpolation [S1, unofficial]. The spatial gradient of $G$ is available from the gather itself by forward-mode differentiation with respect to the receiver position, at a small multiple of the value's cost [S1, unofficial]. Introduced by Ward & Heckbert in 1992 [S1, unofficial].

### [Fiber Radiance Caching](23863-fiber-radiance-caching.md)
Fiber Radiance Caching is a technique for accelerating the computation of multiple scattering in hair assemblies by reusing previously computed scattered radiance values. Unlike traditional irradiance caching which interpolates across surfaces, this method interpolates along individual fibers because hair consists of discrete strands where surface interpolation is not applicable. It reduces the number of expensive photon map lookups required per pixel, achieving performance improvements of 1–2 orders of magnitude over Monte Carlo path tracing while maintaining accuracy comparable to ground-truth path tracing. See [Fiber Radiance Caching](23863-fiber-radiance-caching.md).

## Operating characteristics
*   **Time Complexity:** Reduces the number of exact evaluations required, which is the dominant cost [S1, unofficial]. The cost of interpolation is negligible compared to the gather operation [G].
*   **Memory Complexity:** Depends on the number of cached records [G]. Each record stores the value, position, radius, and optionally the gradient [S1, unofficial].
*   **Strengths:** Significant performance improvement for smooth quantities [S1, unofficial]. Composes well with emitter clustering [S1, unofficial].
*   **Limitations:** Interpolation across shadow edges causes artifacts [S1, unofficial]. Requires careful error estimation for validity radius [S1, unofficial].
*   **When to use:** When the quantity to be computed is smooth almost everywhere, varying sharply only near strong sources or across shadow edges [S1, unofficial].
*   **When not to use:** When the quantity varies rapidly and unpredictably, or when shadow edges are critical and cannot be tolerated to be smeared [S1, unofficial].

## Background
Irradiance caching was introduced by Ward, Rubinstein & Clear in SIGGRAPH 1988 [S1, unofficial]. It is based on the assumption that volume material scatters light isotropically, allowing the lighting distribution inside the volume to be pre-computed and stored in an illumination cache [Parent].

## Sources
[S1] Radiation: compute the fluence rate exactly at a subset of receivers and interpolate the rest (irradiance caching), https://github.com/DeGrootResearchGroup/aquaflux/issues/567, fetched 2026-10-26 (unofficial)
