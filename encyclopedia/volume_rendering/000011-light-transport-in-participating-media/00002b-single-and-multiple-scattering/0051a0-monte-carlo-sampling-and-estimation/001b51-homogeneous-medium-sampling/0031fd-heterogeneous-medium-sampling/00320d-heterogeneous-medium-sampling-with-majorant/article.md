# Heterogeneous Medium Sampling with Majorant

Also called: HeterogeneousMedium

## Overview
Heterogeneous Medium Sampling with Majorant is a Monte Carlo technique for sampling light transport in participating media whose optical properties vary spatially, typically represented by a density grid [S1, unofficial]. It solves the traversal problem by using a precomputed majorant (an upper bound on the extinction coefficient) to perform null-collision sampling, allowing the tracer to skip regions of low density without evaluating the exact density at every step [S1, unofficial]. Unlike regular tracking which applies homogeneous techniques voxel-by-voxel, this method avoids the high cost of frequent boundary checks and supports linear interpolation of density [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A ray $r$ (origin $o$, direction $d$, max distance $t_{max}$), a sampler, and a heterogeneous medium defined by a density grid and a precomputed majorant $\sigma_{t, \text{max}}$ [S1, unofficial].
- Output: A medium interaction record (position, distance, scattering event) or a null interaction indicating the ray passed through without a real scattering event [G].

**Data Structures:**
- **Density Grid:** A 3D array storing optical properties at voxel locations [S1, unofficial].
- **Majorant:** A scalar value $\sigma_{t, \text{max}}$ such that $\sigma_t(x) \le \sigma_{t, \text{max}}$ for all $x$ in the medium volume [G].

**Steps:**
1. **Intersect:** Calculate the distance to the medium entry point $t_{entry}$ and exit point $t_{exit}$. If the ray does not intersect the medium, return no interaction [G].
2. **Sample Distance:** Generate a uniform random number $\xi \in [0, 1)$. Sample the distance to the next collision using the majorant: $t_{\text{null}} = -\ln(1 - \xi) / \sigma_{t, \text{max}}$ [G].
3. **Check Boundary:** If $t_{\text{null}} > t_{exit} - t_{current}$, the ray exits the medium. Set $t_{\text{null}} = t_{exit} - t_{current}$ and mark as boundary exit [G].
4. **Evaluate:** At the candidate position $p = o + (t_{current} + t_{\text{null}})d$, evaluate the actual extinction coefficient $\sigma_t(p)$ using the density grid [S1, unofficial].
5. **Accept/Reject:** Generate another random number $\xi' \in [0, 1)$. If $\xi' < \sigma_t(p) / \sigma_{t, \text{max}}$, accept as a real scattering event and return the interaction at $t_{current} + t_{\text{null}}$ [G]. Otherwise, it is a null collision.
6. **Advance:** Advance the ray by $t_{\text{null}}$, update $t_{current}$, and repeat from Step 2 [G].
7. **Exit:** If the ray exits the medium without a real collision, return a null interaction or boundary exit record [G].

**Parameters:**
- $\sigma_{t, \text{max}}$: The precomputed majorant value [S1, unofficial]. Must be $\ge \max(\sigma_t(x))$ over the medium volume [G].

**Edge Cases and Pitfalls:**
- **Precision:** Logarithms and exponentials in sampling can suffer from precision issues for very small or large extinction coefficients. Use stable implementations of $-\ln(1-\xi)$ [G].
- **Boundary Handling:** Rays may escape the medium bounding box despite originally hitting it due to floating-point inaccuracies. Clamp distances to $[0, t_{max}]$ and verify validity at each step [G].
- **Degenerate Input:** If $\sigma_{t, \text{max}} = 0$, the medium is transparent. Handle this as a special case to avoid division by zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class MediumInteraction:
    def __init__(self, position, distance, sigma_t):
        self.position = position
        self.distance = distance
        self.sigma_t = sigma_t

def sample_heterogeneous_medium_majorant(ray, medium, sampler):
    # 1. Intersect ray with medium bounding box
    t_entry, t_exit = medium.intersect_bbox(ray.o, ray.d)
    if t_entry is None or t_exit is None:
        return None
    t_exit = min(t_exit, ray.maxt)
    t_current = t_entry

    # 2. Loop until real collision or exit
    while t_current < t_exit:
        # 3. Sample null collision distance using majorant
        xi = sampler.next_1d()
        if xi == 0.0:
            xi = 1e-8
        t_null = -math.log(1.0 - xi) / medium.sigma_t_max

        # 4. Check if null collision is beyond medium exit
        if t_null > t_exit - t_current:
            return None

        # 5. Evaluate position and actual extinction
        t_sample = t_current + t_null
        p = ray.o + t_sample * ray.d
        sigma_t = medium.get_extinction_at(p)

        # 6. Accept/Reject
        xi_accept = sampler.next_1d()
        if sigma_t > 0.0 and xi_accept < sigma_t / medium.sigma_t_max:
            return MediumInteraction(p, t_sample, sigma_t)
        else:
            t_current = t_sample

    return None
```

## Subtopics

### Ratio Tracking
Ratio Tracking is a variant that samples a real scattering interaction by looping until a non-null interaction is found, using ratio tracking to skip null interactions more efficiently by maintaining a running weight [S2, unofficial]. It initializes a running ray, running distance $t=0$, an active mask, a weight spectrum of $1.0$, and a medium interaction record [S2, unofficial]. The loop continues while active: it samples the next interaction, updates the interaction record and accumulated distance, computes the majorant as the combined extinction coefficient, and calculates the acceptance ratio $r = \sigma_t / \sigma_{t, \text{max}}$ [S2, unofficial]. It updates the active mask by intersecting with validity checks and null scatter conditions, then advances the running ray origin and maxt by the sampled distance while accumulating the running distance [S2, unofficial]. The majorant parameter is the combined extinction coefficient used for ratio tracking [S2, unofficial]. A corner case pitfall is that a ray might escape despite originally hitting the medium bounding box, which is handled by checking `si_new.is_valid()` in `reach_medium` [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is used in volumetric path tracing for heterogeneous media [S1, unofficial]. The approach is detailed in the volpt project [S1, unofficial] and recursive control variates research [S2, unofficial].

## Sources
[S1] volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S2] recursive_control_variates, https://github.com/rgl-epfl/recursive_control_variates, fetched 2026-12-26 (unofficial)
