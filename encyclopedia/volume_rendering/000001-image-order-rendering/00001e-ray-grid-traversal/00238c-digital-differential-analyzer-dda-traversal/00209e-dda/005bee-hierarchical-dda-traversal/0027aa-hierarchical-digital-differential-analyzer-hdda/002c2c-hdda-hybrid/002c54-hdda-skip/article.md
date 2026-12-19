# HDDA Skip

Also called: Hierarchical DDA (HDDA) Skip

## Overview
HDDA Skip is a ray traversal algorithm for sparse voxel grids (such as VDB) that uses Hierarchical DDA to skip empty regions in bulk steps, advancing ray time $t$ rather than sampling every voxel [S1, unofficial]. It builds on [HDDA Hybrid](5201-hdda-hybrid.md), which combines HDDA for empty tiles and DDA for occupied tiles; HDDA Skip focuses on occupancy-based skipping to bypass inactive regions efficiently [S1, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, normalized direction $\mathbf{d}$, grid bounds $t_{min}, t_{max}$, grid accessor `acc`, step size $s$, cone angle $\theta$, `first_pass` flag, and optional density/opacity functions $\sigma(\cdot)$ or $\alpha(\cdot)$ [S1, unofficial].
**Outputs:** List of sampled intervals $(t_{left}, t_{right})$, ray indices, and traversal count [S1, unofficial].

**Data Structures:**
- State variables: `ijk` (current voxel index), `dim` (current tile dimension), `tlast` (last sampled time), `n_trav` (traversal count), `samples` (output list) [S1, unofficial].
- `HDDAState`: Manages hierarchical stepping with methods `init`, `step`, `voxel`, `update`, `time`, and `next` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hdda_skip_traverse(ray, acc, first_pass=True):
    # 1. Initialize bounds
    t0 = ray.t0() + 1e-6
    t1 = ray.t1() - 1e-6
    if not ray.clip(acc.root().bbox()) or t0 > t1:
        return [], 0

    # 2. Initialize HDDA state
    ijk = floor(ray(t0))  # nanovdb::RoundDown
    dim = acc.getDim(ijk, ray)
    hdda = HDDAState()
    hdda.init(ray, t0, t1, dim)
    ddaIsValid = True
    tlast = t0
    n_trav = 0
    samples = []

    # 3. Outer loop
    while ddaIsValid:
        # Inner skip loop
        while ddaIsValid and not acc.isActive(ijk):
            ddaIsValid = hdda.step()
            if not ddaIsValid:
                break
            ijk = hdda.voxel()
            dim = acc.getDim(ijk, ray)
            hdda.update(ray, dim)

        # 4. Advance to occupied region
        if not ddaIsValid:
            break
        # advance_time advances tlast to the start of the occupied region [G]
        tlast = advance_time(tlast, ray.cone_angle, ray.step_size, hdda.time())

        # 5. Traverse occupied region
        # calc_dt calculates step size based on cone angle and step size [G]
        dt = calc_dt(tlast, ray.cone_angle, ray.step_size, 1e10)
        while tlast + dt / 2 < hdda.next():
            if not first_pass:
                samples.append((tlast, tlast + dt))
            n_trav += 1
            tlast += dt
            dt = calc_dt(tlast, ray.cone_angle, ray.step_size, 1e10)

        # 6. Step HDDA for next iteration
        ddaIsValid = hdda.step()
        ijk = hdda.voxel()
        dim = acc.getDim(ijk, ray)
        hdda.update(ray, dim)

    return samples, n_trav

class HDDAState:
    def init(self, ray, t0, t1, dim): pass
    def step(self): pass
    def voxel(self): pass
    def update(self, ray, dim): pass
    def time(self): pass
    def next(self): pass

def advance_time(tlast, cone_angle, step_size, hdda_time):
    # Standard cone/step advancement logic [G]
    return tlast

def calc_dt(tlast, cone_angle, step_size, max_dt):
    # Standard step calculation logic [G]
    return step_size
```

**Formulas:**
- $t_0 = \text{ray.t0()} + 10^{-6}$ [S1, unofficial]
- $t_1 = \text{ray.t1()} - 10^{-6}$ [S1, unofficial]
- $\mathbf{ijk} = \text{RoundDown}(\mathbf{o} + t_0 \mathbf{d})$ [S1, unofficial]
- $dt = \text{calc\_dt}(t_{last}, \theta, s, 10^{10})$ [S1, unofficial]

**Parameters:**
- `render_step_size`: Default $10^{-3}$ [S1, unofficial].
- `cone_angle`: Default $0.0$ [S1, unofficial].
- `early_stop_eps`: Default $10^{-4}$ [S1, unofficial].
- `alpha_thre`: Default $0.0$ [S1, unofficial].

**Edge Cases:**
- Ray bounds invalid ($t_0 > t_1$): Skip grid [S1, unofficial].
- Empty grid: HDDA becomes invalid immediately [S1, unofficial].
- Precision: Use $\epsilon = 10^{-6}$ to avoid boundary issues [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Efficiently skips large empty regions using HDDA; supports optional density/opacity functions for early termination [S1, unofficial].
- **Limitations:** Requires active voxel checks and may incur overhead from HDDA state updates and density evaluation [S1, unofficial].
- **When to Use:** Sparse grids with large inactive regions where occupancy-based skipping is beneficial [S1, unofficial].
- **When Not to Use:** Dense grids where HDDA overhead outweighs benefits, or when simple DDA suffices [G].

## Background
Originated in the `faster-occgrid` project by Yosshi999, HDDA Skip is an unofficial implementation leveraging Hierarchical DDA for efficient traversal of sparse voxel grids [S1, unofficial]. It focuses on occupancy-based skipping to bypass inactive regions efficiently [S1, unofficial].

## Sources
[S1] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
