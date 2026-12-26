# Restartable DDA for Voxel Traversal

Also called: DdaState, Voxel Marcher

## Overview
Restartable DDA is a variant of the Amanatides-Woo algorithm that maintains a persistent state structure (`DdaState`) allowing a ray traversal to be paused, modified (e.g., via refraction), and resumed without restarting from the original origin [S1, unofficial]. It sets itself apart from standard DDA implementations by decoupling the traversal logic from the ray's initial parameters, enabling multi-phase rendering where the ray direction changes mid-volume [S1, unofficial].

## How it works
The method consists of an initialization phase that computes boundary distances and a stepping phase that advances the ray through the voxel grid [S1, unofficial]. The state is designed to be reusable [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `origin`: Ray origin (`float3`) [S1, unofficial].
    *   `dir`: Ray direction (`float3`) [S1, unofficial].
    *   `G`: Grid dimensions and bounds (`GridDims`) [S1, unofficial].
    *   `tmin`, `tmax`: Optional traversal range limits (`float`) [S1, unofficial].
*   **Outputs**:
    *   `S`: The `DdaState` structure, fully initialized for stepping [S1, unofficial].
    *   `bool`: True if the ray intersects the grid and a valid starting voxel is found; false otherwise [S1, unofficial].

### Data Structures
The state is stored in two structures [S1, unofficial].

**`GridDims`**
*   `bmin`: `float3` (bounding box minimum) [S1, unofficial].
*   `bmax`: `float3` (bounding box maximum) [S1, unofficial].
*   `cell`: `float3` (voxel dimensions per axis) [S1, unofficial].
*   `dims`: `int3` (voxel count per axis) [S1, unofficial].

**`DdaState`**
*   `d`: `float3` (normalized direction components, clamped) [S1, unofficial].
*   `idx`: `int3` (current voxel indices) [S1, unofficial].
*   `stp`: `int3` (step direction per axis: 1 or -1) [S1, unofficial].
*   `t_max`: `float3` (distance to next voxel boundary per axis) [S1, unofficial].
*   `t_delta`: `float3` (distance to cross one voxel per axis) [S1, unofficial].
*   `t_cur`: `float` (current distance along ray) [S1, unofficial].
*   `axis`: `int` (current axis of traversal) [S1, unofficial].
*   `enter_axis`: `int` (axis of entry into the grid, -1 if not determined) [S1, unofficial].

### Algorithm Steps

#### 1. Initialization (`dda_init`)
1.  Set `tmin = 0.0`, `tmax = 1e30`, `enter_axis = -1` [S1, unofficial].
2.  For each axis `a` in 0..2:
    *   If `abs(dir[a]) < 1e-8`, set `dir[a] = 1e-8` if `dir[a] >= 0` else `-1e-8` [S1, unofficial].
    *   Calculate `t0 = (bmin[a] - origin[a]) / dir[a]` [S1, unofficial].
    *   Calculate `t1 = (bmax[a] - origin[a]) / dir[a]` [S1, unofficial].
    *   If `t0 > t1`, swap `t0` and `t1` [S1, unofficial].
    *   Update `tmin = max(tmin, t0)` [S1, unofficial].
    *   If `t0 > tmin`, set `enter_axis = a` [S1, unofficial].
    *   Update `tmax = min(tmax, t1)` [S1, unofficial].
3.  If `tmin > tmax`, return `false` (ray misses grid) [S1, unofficial].
4.  Calculate position: `pos = origin + dir * (tmin + 1e-4)` [S1, unofficial].
5.  For each axis `a` in 0..2:
    *   `idx[a] = clamp(floor((pos[a] - bmin[a]) / cell[a]), 0, dims[a] - 1)` [S1, unofficial].
    *   `stp[a] = dir[a] > 0.0 ? 1 : -1` [S1, unofficial].
    *   `next = bmin[a] + (idx[a] + (stp[a] > 0 ? 1 : 0)) * cell[a]` [S1, unofficial].
    *   `t_max[a] = (next - origin[a]) / dir[a]` [S1, unofficial].
    *   `t_delta[a] = cell[a] / abs(dir[a])` [S1, unofficial].
6.  Set `axis = enter_axis < 0 ? 1 : enter_axis` [S1, unofficial].
7.  Set `t_cur = tmin` [S1, unofficial].
8.  Return `true` [S1, unofficial].

#### 2. Stepping (`dda_step`)
1.  Determine axis with smallest `t_max`:
    *   `axis = (t_max.x < t_max.y) ? (t_max.x < t_max.z ? 0 : 2) : (t_max.y < t_max.z ? 1 : 2)` [S1, unofficial].
2.  Update `t_cur = t_max[axis]` [S1, unofficial].
3.  Increment `idx[axis]` by `stp[axis]` [S1, unofficial].
4.  If `idx[axis] < 0` or `idx[axis] >= dims[axis]`, return `false` (out of bounds) [S1, unofficial].
5.  Update `t_max[axis] += t_delta[axis]` [S1, unofficial].
6.  Return `true` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def clamp(val, lo, hi):
    return max(lo, min(hi, val))

def dda_init(origin, dir, G, tmin=0.0, tmax=1e30):
    enter_axis = -1
    d = [0.0, 0.0, 0.0]
    for a in range(3):
        if abs(dir[a]) < 1e-8:
            d[a] = 1e-8 if dir[a] >= 0 else -1e-8
        else:
            d[a] = dir[a]
    for a in range(3):
        t0 = (G.bmin[a] - origin[a]) / d[a]
        t1 = (G.bmax[a] - origin[a]) / d[a]
        if t0 > t1:
            t0, t1 = t1, t0
        tmin = max(tmin, t0)
        if t0 > tmin:
            enter_axis = a
        tmax = min(tmax, t1)
    if tmin > tmax:
        return False, None
    pos = [origin[a] + d[a] * (tmin + 1e-4) for a in range(3)]
    idx = [0, 0, 0]
    stp = [0, 0, 0]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    for a in range(3):
        idx[a] = clamp(math.floor((pos[a] - G.bmin[a]) / G.cell[a]), 0, G.dims[a] - 1)
        stp[a] = 1 if d[a] > 0.0 else -1
        next_val = G.bmin[a] + (idx[a] + (1 if stp[a] > 0 else 0)) * G.cell[a]
        t_max[a] = (next_val - origin[a]) / d[a]
        t_delta[a] = G.cell[a] / abs(d[a])
    axis = enter_axis if enter_axis >= 0 else 1
    t_cur = tmin
    state = {
        'd': d, 'idx': idx, 'stp': stp, 't_max': t_max,
        't_delta': t_delta, 't_cur': t_cur, 'axis': axis, 'enter_axis': enter_axis
    }
    return True, state

def dda_step(state, G):
    if state['t_max'][0] < state['t_max'][1]:
        axis = 0 if state['t_max'][0] < state['t_max'][2] else 2
    else:
        axis = 1 if state['t_max'][1] < state['t_max'][2] else 2
    state['axis'] = axis
    state['t_cur'] = state['t_max'][axis]
    state['idx'][axis] += state['stp'][axis]
    if state['idx'][axis] < 0 or state['idx'][axis] >= G.dims[axis]:
        return False
    state['t_max'][axis] += state['t_delta'][axis]
    return True
```

### Parameters and Edge Cases
*   **Epsilon**: A value of `1e-4` is added to `tmin` when calculating the initial position to ensure the ray starts strictly inside the first voxel, avoiding boundary precision issues [S1, unofficial].
*   **Direction Clamping**: Direction components near zero are clamped to `±1e-8` to prevent division by zero in `t_max` calculations [S1, unofficial].
*   **Degenerate Refraction**: If a refracted ray direction becomes degenerate (dot product with itself < `1e-6`), it falls back to the original direction [S1, unofficial].

## Subtopics

### [Voxel Water Refraction and Transmission](5216-voxel-water-refraction-and-transmission.md)
A three-phase rendering technique for water: Phase 1 marches from the camera to the first non-air/water/bubble cell to find the entry point; Phase 2 calculates surface reflection and refracts the ray into the water; Phase 3 marches the refracted ray through the water volume to find the exit point or background, applying Beer-Lambert attenuation. It sets itself apart from standard volume rendering by explicitly handling the air-water interface refraction and separating surface reflection from volumetric transmission. Choose it when rendering transparent volumes with distinct surface interfaces [G].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: Not given in the sources [S1, unofficial].
*   **Strengths**: Not given in the sources [S1, unofficial].
*   **Limitations**: Not given in the sources [S1, unofficial].
*   **When to use**: Not given in the sources [S1, unofficial].
*   **When not to use**: Not given in the sources [S1, unofficial].

## Background
The method is derived from the Amanatides-Woo algorithm, adapted for real-time graphics applications involving complex volume interactions [S1, unofficial].

## Sources
[S1] wlim33/vox-ocean, https://github.com/wlim33/vox-ocean, fetched 2026-10-27 (unofficial)
