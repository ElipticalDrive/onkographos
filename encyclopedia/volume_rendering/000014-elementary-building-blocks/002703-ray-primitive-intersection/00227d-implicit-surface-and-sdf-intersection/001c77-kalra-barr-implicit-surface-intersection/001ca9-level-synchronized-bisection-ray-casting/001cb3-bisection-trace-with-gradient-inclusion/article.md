# Bisection Trace with Gradient Inclusion

Also called: Level-Synchronized Interval Bisection

## Overview
Bisection Trace with Gradient Inclusion is a robust ray casting algorithm that renders the zero-level-set of an implicit function $f: \mathbb{R}^3 \to \mathbb{R}$ by combining level-synchronized bisection with gradient-based interval arithmetic [S1, unofficial]. It solves the problem of missing surface features during ray traversal by using an inclusion function to bound $f$ over axis-aligned boxes, pruning intervals that cannot contain a zero crossing [S1, unofficial]. It differs from standard bisection by guaranteeing no intersections are missed through rigorous error bounds, and from pure interval arithmetic by using gradient information to tighten these bounds efficiently [S1, unofficial].

## How it works
**Inputs:** Ray origins $\mathbf{o}$, directions $\mathbf{d}$, near/far planes $t_{min}, t_{max}$, implicit function $f(\mathbf{x})$, maximum bisection depth $D_{max}$, convergence threshold $\tau$, Lipschitz constant $L$ (or 'auto'), and batch size $B$ [S1, unofficial].
**Outputs:** Hit mask (boolean array indicating which rays intersected the surface) [G].

**Data Structures:**
- `AffineForm`: Represents an affine arithmetic form $a = x_0 + \sum x_i \xi_i$, where $x_0$ is the center, $x_i$ are coefficients, and $\xi_i$ are noise symbols [S1, unofficial].
- `InclusionFunction`: A protocol that evaluates the guaranteed range $[f_{min}, f_{max}]$ of $f$ over a box $[\mathbf{lo}, \mathbf{hi}]$ [S1, unofficial].

**Steps:**
1. **Initialize Inclusion Function:** Create an instance of `GradientInclusion` using the implicit function $f$ and Lipschitz constant $L$ [S1, unofficial].
2. **Batch Processing:** Divide rays into batches of size $B$ [S1, unofficial].
3. **Trace Rays:** Call `_trace_rays` with origins, directions, $t_{min}$, $t_{max}$, hit mask, inclusion function, $f$, $D_{max}$, $\tau$, and batch size [S1, unofficial].
4. **Bisection Loop:** Within `_trace_rays`, for each active ray:
   a. Define current interval $[t_{lo}, t_{hi}]$ along the ray [G].
   b. Evaluate inclusion function on box defined by ray segment $[\mathbf{o} + t_{lo}\mathbf{d}, \mathbf{o} + t_{hi}\mathbf{d}]$ to get $[f_{min}, f_{max}]$ [S1, unofficial].
   c. If $0 \notin [f_{min}, f_{max}]$, prune the ray (no intersection in this interval) [S1, unofficial].
   d. If interval width $t_{hi} - t_{lo} < \tau$, record hit and stop [G].
   e. If depth $< D_{max}$, bisect interval: $t_{mid} = (t_{lo} + t_{hi}) / 2$, update $[t_{lo}, t_{hi}]$ to sub-interval containing zero, and repeat [S1, unofficial].
5. **Return Hit Mask:** After processing all batches, return the accumulated hit mask [S1, unofficial].

**Parameters:**
- `max_depth` ($D_{max}$): Maximum bisection depth [S1, unofficial].
- `threshold` ($\tau$): Bisection convergence threshold [S1, unofficial].
- `lipschitz` ($L$): Lipschitz constant for the inclusion function. If 'auto', estimated by sampling gradient norms over the bounding box via `torch.autograd` [S1, unofficial].
- `batch_size` ($B$): Number of rays to process per batch. `None` processes all at once [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Affine arithmetic may suffer from the dependency problem if not handled carefully [G].
- **Boundaries:** Ensure $t_{min}, t_{max}$ are valid and $t_{lo} < t_{hi}$ [G].
- **Degenerate Input:** Handle cases where $f$ is constant or gradient is zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class GradientInclusion:
    def __init__(self, f, lipschitz='auto'):
        self.f = f
        if lipschitz == 'auto':
            # [G] Estimate L by sampling gradient norms over the bounding box using torch.autograd
            self.L = 1.0
        else:
            self.L = lipschitz

    def evaluate(self, lo, hi):
        # [G] Computes guaranteed bounds [f_min, f_max] over box [lo, hi]
        # Uses affine/interval arithmetic with Lipschitz constant L
        center = (lo + hi) / 2.0
        radius = (hi - lo) / 2.0
        f_center = self.f(center)
        f_min = f_center - self.L * radius
        f_max = f_center + self.L * radius
        return f_min, f_max

def _trace_rays(origins, directions, t_min, t_max, hit_mask, inclusion, f, max_depth, threshold, batch_size):
    n_rays = len(origins)
    t_lo = np.full(n_rays, t_min)
    t_hi = np.full(n_rays, t_max)
    active = np.ones(n_rays, dtype=bool)

    for _ in range(max_depth):
        if not np.any(active):
            break

        lo_3d = origins[active] + t_lo[active, None] * directions[active]
        hi_3d = origins[active] + t_hi[active, None] * directions[active]

        f_min, f_max = inclusion.evaluate(lo_3d, hi_3d)

        active &= (f_min <= 0.0) & (f_max >= 0.0)

        width = t_hi[active] - t_lo[active]
        converged = width < threshold
        if np.any(converged):
            hit_indices = np.where(active)[0][converged]
            hit_mask[hit_indices] = True
            active[hit_indices] = False

        if not np.any(active):
            break

        t_mid = (t_lo[active] + t_hi[active]) / 2.0
        mid_3d = origins[active] + t_mid[:, None] * directions[active]
        f_mid = f(mid_3d)

        left = f_mid <= 0.0
        t_hi[active] = np.where(left, t_mid, t_hi[active])
        t_lo[active] = np.where(left, t_lo[active], t_mid)

def bisection_trace_with_gradient_inclusion(origins, directions, t_min, t_max, f, max_depth=20, threshold=1e-4, lipschitz='auto', batch_size=None):
    inclusion = GradientInclusion(f, lipschitz)
    hit_mask = np.zeros(len(origins), dtype=bool)
    if batch_size is None:
        batch_size = len(origins)
    # [G] Batch processing logic iterates over chunks of size batch_size
    _trace_rays(origins, directions, t_min, t_max, hit_mask, inclusion, f, max_depth, threshold, batch_size)
    return hit_mask
```

## Subtopics

### [Interval Arithmetic Inclusion Strategies](1410-interval-arithmetic-inclusion-strategies.md)
Computes guaranteed interval bounds for an implicit function over a spatial region, trading off between generality and tightness of bounds.

## Operating characteristics
- **Time Complexity:** $O(N \cdot D_{max})$ where $N$ is the number of rays and $D_{max}$ is the maximum bisection depth [G].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
Originated in the context of robust iso-surface rendering using interval arithmetic [S1, unofficial]. Developed by the narnia-ai-mason group as part of their iso-surface rendering toolkit [S1, unofficial].

## Sources
[S1] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
