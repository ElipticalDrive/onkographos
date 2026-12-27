# Ray/Ellipsoid Intersection Discriminant via Lagrange Identity

Also called: Lagrange Identity Discriminant, Numerically Stable Ray-Ellipsoid Intersection

## Overview
This method computes the discriminant for ray-ellipsoid intersection in the splat's unit-sphere frame using the Lagrange identity to avoid catastrophic cancellation in `f32` when the ray origin is far from the splat relative to its size [S1, unofficial]. It replaces the standard quadratic discriminant ($b^2 - ac$) with an equivalent form ($a - |\mathbf{o} \times \mathbf{d}|^2$) that remains numerically stable for large distance-to-scale ratios [S1, unofficial].

## How it works
**Inputs:**
- `local_origin`: Ray origin in world space (vec3) [S1, unofficial].
- `local_dir`: Ray direction in world space (vec3) [S1, unofficial].
- `scale`: Ellipsoid scale components (vec3) [S1, unofficial].

**Outputs:**
- `discriminant`: A scalar value. If positive, the ray intersects the ellipsoid; if negative, it does not [G].

**Data Structures:**
- `o`: Ray origin in the unit-sphere frame (vec3) [S1, unofficial].
- `d`: Ray direction in the unit-sphere frame (vec3) [S1, unofficial].
- `cross`: Cross product of `o` and `d` (vec3) [S1, unofficial].
- `a`: Squared length of `d` (scalar) [S1, unofficial].

**Steps:**
1. Map the ray origin and direction into the splat's unit-sphere frame by dividing by the splat's scale components:
   $$o[i] = \frac{\text{local\_origin}[i]}{\text{scale}[i]}$$
   $$d[i] = \frac{\text{local\_dir}[i]}{\text{scale}[i]}$$
   for $i \in \{0, 1, 2\}$ [S1, unofficial].

2. Compute $a$ as the squared length of the direction vector:
   $$a = d[0]^2 + d[1]^2 + d[2]^2$$ [S1, unofficial].

3. Compute the cross product of $\mathbf{o}$ and $\mathbf{d}$:
   $$\text{cross}[0] = o[1]d[2] - o[2]d[1]$$
   $$\text{cross}[1] = o[2]d[0] - o[0]d[2]$$
   $$\text{cross}[2] = o[0]d[1] - o[1]d[0]$$ [S1, unofficial].

4. Compute the discriminant as $a$ minus the squared length of the cross product:
   $$\text{discriminant} = a - (\text{cross}[0]^2 + \text{cross}[1]^2 + \text{cross}[2]^2)$$ [S1, unofficial].

**Formula:**
The discriminant is given by:
$$\Delta = a - |\mathbf{o} \times \mathbf{d}|^2$$
where $a = |\mathbf{d}|^2$, $\mathbf{o}$ is the ray origin in the unit-sphere frame, $\mathbf{d}$ is the ray direction in the unit-sphere frame, and $\times$ denotes the cross product [S1, unofficial]. This equals $b^2 - ac$ for a unit sphere [S1, unofficial].

**Parameters:**
- Precision: The implementation uses `f32` for the final discriminant calculation to maintain consistency with the rest of the geometry code, as `f64` provides no measurable gain [S1, unofficial].

**Edge Cases and Pitfalls:**
- Catastrophic cancellation occurs in the standard $b^2 - ac$ discriminant when $|\mathbf{o}| \gg 1$ (small splats seen from far away), causing real hits to be rejected or returned at wrong distances (e.g., 40 cm off for a 5 mm splat at ~1.4 km) [S1, unofficial].
- In a random sweep of 8M rays with distance/scale ratios between $10^2$ and $10^7$, the old discriminant starts returning wrong hits around a ratio of ~$3 \times 10^2$; with the Lagrange identity this moves to ~$2 \times 10^5$ [S1, unofficial].
- Evaluating the Lagrange identity in `f64` gives no measurable gain compared to `f32`, with error rates within ~1% of each other [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_lagrange_discriminant(local_origin, local_dir, scale):
    # Step 1: Map to unit-sphere frame
    o = [local_origin[0] / scale[0], local_origin[1] / scale[1], local_origin[2] / scale[2]]
    d = [local_dir[0] / scale[0], local_dir[1] / scale[1], local_dir[2] / scale[2]]
    
    # Step 2: Compute a = |d|^2
    a = d[0]**2 + d[1]**2 + d[2]**2
    
    # Step 3: Compute cross product o x d
    cross = [
        o[1] * d[2] - o[2] * d[1],
        o[2] * d[0] - o[0] * d[2],
        o[0] * d[1] - o[1] * d[0]
    ]
    
    # Step 4: Compute discriminant = a - |cross|^2
    discriminant = a - (cross[0]**2 + cross[1]**2 + cross[2]**2)
    
    return discriminant
```

## Operating characteristics
- Measured Performance: In a random sweep of 8M rays, the Lagrange identity maintains accuracy up to distance/scale ratios of ~$2 \times 10^5$, compared to ~$3 \times 10^2$ for the standard discriminant [S1, unofficial].
- Strengths: Avoids catastrophic cancellation in `f32` for far-away rays, significantly improving accuracy for small splats viewed from large distances [S1, unofficial].
- Limitations: Residual errors may still occur due to `f32` center subtraction and rotation, but these are not significantly improved by using `f64` [S1, unofficial].

## Background
This method was introduced in a pull request to the `spark` repository to fix `f32` precision loss in ray/ellipsoid intersection [S1, unofficial]. It was found while building a faster picker, and tests showed it doubled the share of picks landing within 5 cm of the true surface (12% → 24%) on a multi-million-splat scan [S1, unofficial]. The fix was limited to the two discriminant lines and the test to keep changes minimal [S1, unofficial].

## Sources
[S1] Fix f32 precision loss in ray/ellipsoid intersection, https://github.com/sparkjsdev/spark/pull/469, fetched 2026-11-06 (unofficial)
