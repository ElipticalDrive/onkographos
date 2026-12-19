# Resumable Ray Marching Iterator

Also called: OptiX7 Adaptive Ray Marching, Resumable Ray Marching

## Overview
The Resumable Ray Marching Iterator is a ray marching algorithm that traverses a volume using a 3D Digital Differential Analyzer (DDA) over macrocells, adapting the sampling step size based on an opacity upper bound estimate [S2, unofficial]. It extends [Adaptive Ray Marching with Macrocell DDA](1500-adaptive-ray-marching-with-macrocell-dda.md) by maintaining traversal state variables that allow the march to be paused and resumed, enabling CPU-GPU data streaming for large volumes [S1, unofficial][S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$, ray bounds $t_{\text{min}}$ and $t_{\text{max}}$, volume dimensions $\mathbf{dims}$, macrocell spacing reciprocals `macrocell_spacings_rcp`, base `step` size, and a `body(t)` callback for radiance/opacity accumulation [S1, unofficial][S2, unofficial]. A preprocessor flag `ADAPTIVE_SAMPLING` selects between adaptive macrocell traversal and fixed linear stepping [S2, unofficial].
**Outputs:** Accumulated radiance and opacity via `body(t)`, and a state payload (`SampleStreamingPayload`) containing the current traversal position for resumption [S1, unofficial].

### Data Structures
The traversal state is stored in `SampleStreamingPayload` [S1, unofficial].
**`SampleStreamingPayload` Layout:** `pixel_index`, `jitter`, `alpha`, and `color` [S1, unofficial]. If `ADAPTIVE_SAMPLING` is defined, it also stores `iter.cell` (current macrocell coordinates) and `iter.t_next` (next ray parameter) [S1, unofficial]. It always contains `iter.next_cell_begin`, a member variable tracking the offset from $t_{\text{min}}$ to the next cell boundary, used for resuming the march [S1, unofficial].
**`RadiancePayload` Layout:** `alpha` (float, init 0.f), `color` (vec3f, init 0.f), and `rng` (void pointer, init nullptr) [S2, unofficial].
**`ShadowPayload` Layout:** `alpha` (float, init 0.f) and `rng` (void pointer, init nullptr) [S2, unofficial].

### Algorithm Steps
1. **Initialization:** If `ADAPTIVE_SAMPLING` is defined, compute macrocell coordinates $\mathbf{m}_{\text{org}} = \mathbf{o} \cdot \text{macrocell\_spacings\_rcp}$ and $\mathbf{m}_{\text{dir}} = \mathbf{d} \cdot \text{macrocell\_spacings\_rcp}$, then initialize the DDA iterator with `DDAIter::init(m_org, m_dir, t_min, t_max, dims)` [S1, unofficial][S2, unofficial]. If not defined, initialize the linear step tracker with $t.x = \max(t_{\text{min}} + \text{next\_cell\_begin}, t_{\text{min}})$ and $t.y = \min(t.x + \text{step}, t_{\text{max}})$ [S1, unofficial].
2. **Adaptive Traversal Loop:** The iterator loops over macrocells using `DDAIter::next`. For each macrocell interval $[t_0, t_1]$, a lambda function executes:
   - Compute the opacity upper bound $r = \text{opacityUpperBound}(\text{self}, \text{cell})$ [S2, unofficial].
   - If $|r| \le \text{float\_epsilon}$, the macrocell is empty; return `true` to skip it and continue the DDA [S2, unofficial].
   - Estimate the adaptive step $ss = \text{adaptiveSamplingRate}(\text{step}, r)$ [S1, unofficial].
   - Normalize the step to fit an integer number of samples within $[t_0, t_1]$ using $N = \lfloor (t_1 - t_0) / ss \rfloor + 1$ and $\text{effective\_step} = (t_1 - t_0) / N$ [S2, unofficial].
   - Initialize $t = (t_0, \min(t_1, t_0 + ss))$ [S1, unofficial]. While $t.y > t.x$: set `next_cell_begin` = $t.y - t_{\text{min}}$, call `body(t)`, then update $t.x = t.y$ and $t.y = \min(t.x + ss, t_1)$ [S1, unofficial].
3. **Non-Adaptive Traversal Loop:** If `ADAPTIVE_SAMPLING` is not defined, iterate linearly from $t_{\text{min}}$ to $t_{\text{max}}$ with fixed `step` [S2, unofficial]. While $t.y > t.x$: set `next_cell_begin` = $t.y - t_{\text{min}}$, call `body(t)`, update $t.x = t.y$ and $t.y = \min(t.x + \text{step}, t_{\text{max}})$ [S1, unofficial]. After the loop, set `next_cell_begin` = `float_large` and return [S1, unofficial].
4. **Resumption Check:** Determine if the ray can be resumed later [S1, unofficial]. If `ADAPTIVE_SAMPLING`, return `DDAIter::resumable(m_dir, t_min, t_max, dims)` [S1, unofficial]. Otherwise, return $t_{\text{min}} + \text{next\_cell\_begin} < t_{\text{max}}$ [S1, unofficial]. If resumable, the state (`next_cell_begin`, and `iter.cell`/`iter.t_next` in adaptive mode) is saved to the payload for CPU-GPU data streaming [S1, unofficial][S2, unofficial].
5. **Shadow Ray Tracing:** For shadow rays, pack a pointer to the shadow payload into `u0` and `u1`, then call `optixTrace` with `OPTIX_RAY_FLAG_DISABLE_ANYHIT` and `SHADOW_RAY_TYPE` [S2, unofficial]. Return transmittance as $1.0 - \text{shadow.alpha}$ [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard constants and types
FLOAT_LARGE = float('inf')
FLOAT_EPSILON = 1e-6

def vec3(x, y, z): return (x, y, z)
def vec2(x, y): return (x, y)

def opacity_upper_bound(cell):
    # Volume density/opacity lookup [G]
    return 0.0

def adaptive_sampling_rate(base_step, r):
    # Step size estimation based on opacity [G]
    return base_step

def sample_size_scaler(raw_step, t0, t1):
    # Normalizes step to fit integer number of steps within [t0, t1]
    interval = t1 - t0
    n = math.floor(interval / raw_step) + 1
    return interval / n

class DDAIter:
    def __init__(self):
        self.current_cell = None
        self.current_t = None
        self.done = False

    def init(self, m_org, m_dir, t_min, t_max, dims):
        # Standard 3D DDA initialization [G]
        self.t_min = t_min
        self.t_max = t_max
        self.dims = dims
        self.current_cell = vec3(0, 0, 0)
        self.current_t = t_min
        self.done = False

    def next(self, cell_callback):
        if self.done:
            return False
        # Advance DDA to next macrocell [G]
        self.current_cell = vec3(self.current_cell[0], self.current_cell[1], self.current_cell[2] + 1)
        t0 = self.current_t
        t1 = t0 + 1.0
        self.current_t = t1
        if t1 > self.t_max:
            self.done = True
            return False
        return cell_callback(self.current_cell, t0, t1)

    def resumable(self, m_dir, t_min, t_max, dims):
        return not self.done

def resumable_ray_marching_iterator(o, d, t_min, t_max, dims, macrocell_spacings_rcp, step, body, adaptive_sampling):
    payload = {'pixel_index': 0, 'jitter': 0.0, 'alpha': 0.0, 'color': vec3(0.0, 0.0, 0.0)}
    next_cell_begin = 0.0

    if adaptive_sampling:
        m_org = vec3(o[0]*macrocell_spacings_rcp[0], o[1]*macrocell_spacings_rcp[1], o[2]*macrocell_spacings_rcp[2])
        m_dir = vec3(d[0]*macrocell_spacings_rcp[0], d[1]*macrocell_spacings_rcp[1], d[2]*macrocell_spacings_rcp[2])
        dda_iter = DDAIter()
        dda_iter.init(m_org, m_dir, t_min, t_max, dims)

        def process_cell(cell, t0, t1):
            nonlocal next_cell_begin
            r = opacity_upper_bound(cell)
            if abs(r) <= FLOAT_EPSILON:
                return True
            ss = adaptive_sampling_rate(step, r)
            ss = sample_size_scaler(ss, t0, t1)
            t_curr = vec2(t0, min(t1, t0 + ss))
            while t_curr[1] > t_curr[0]:
                next_cell_begin = t_curr[1] - t_min
                body(t_curr)
                t_curr = vec2(t_curr[1], min(t_curr[1] + ss, t1))
            return True

        while dda_iter.next(process_cell):
            pass

        is_resumable = dda_iter.resumable(m_dir, t_min, t_max, dims)
        payload['iter'] = {'cell': dda_iter.current_cell, 't_next': dda_iter.current_t, 'next_cell_begin': next_cell_begin}
    else:
        t_curr = vec2(max(t_min + next_cell_begin, t_min), min(t_min + next_cell_begin + step, t_max))
        while t_curr[1] > t_curr[0]:
            next_cell_begin = t_curr[1] - t_min
            body(t_curr)
            t_curr = vec2(t_curr[1], min(t_curr[1] + step, t_max))
        next_cell_begin = FLOAT_LARGE
        is_resumable = (t_min + next_cell_begin < t_max)
        payload['iter'] = {'next_cell_begin': next_cell_begin}

    return payload, is_resumable
```

### Edge Cases and Pitfalls
- **Precision Threshold:** The check `fabsf(r) <= float_epsilon` skips cells where opacity is near zero, requiring a stable epsilon value to avoid floating-point noise skipping valid regions or processing empty ones [S2, unofficial].
- **Resumption State:** The `next_cell_begin` variable must be correctly preserved and restored; if the ray is resumed, the initial $t$ calculation must use the saved offset to avoid re-processing segments [S1, unofficial].
- **Macrocell Boundaries:** The step size normalization ensures the last segment in a macrocell does not exceed $t_1$, preventing out-of-bounds access or double-counting at boundaries [S2, unofficial].
- **Compilation Flag:** If `ADAPTIVE_SAMPLING` is not defined, the macrocell DDA path is excluded, and accessing adaptive-specific members will cause compilation errors [S2, unofficial].

## Subtopics

### [Ray-Guided Streaming with Interrupt/Resume](2600-ray-guided-streaming-with-interrupt-resume.md)
Handles missing GPU memory data by stopping ray tracing, communicating to the CPU for loading, and resuming the algorithm at the last ray position, requiring multiple passes per frame. It is a rudimentary but effective approach that lets rays themselves indicate which precision is needed, avoiding explicit frustum or LOD culling by the CPU.

### [Woodcock Collision Estimation (Standard)](3331-woodcock-collision-estimation-standard.md)
A ray marching technique for volume rendering that uses Woodcock collision estimation (delta tracking) to skip empty space, avoiding the need for spatial acceleration structures for sampling but requiring a global maximum density estimate. It differs from sibling methods like [Adaptive Ray Marching with Voxel Skipping](3870-adaptive-ray-marching-with-voxel-skipping.md) by avoiding the need for spatial acceleration structures for sampling, instead relying on probabilistic step sizing based on a global maximum density estimate.

### [Adaptive Ray Marching with Voxel Skipping](3870-adaptive-ray-marching-with-voxel-skipping.md)
Adaptive Ray Marching with Voxel Skipping is a visibility culling technique for direct volume rendering that accelerates ray marching by dynamically adjusting the step size based on local density. It solves the problem of excessive sampling in large empty volumes by using a low-precision traversal algorithm for empty regions and switching to a high-precision algorithm when approaching data. It differs from standard empty-space skipping by dynamically adjusting precision based on proximity to data, rather than using a static skip distance or hierarchical structure like [Adaptive Ray Marching with Macrocell DDA](3869-adaptive-ray-marching-with-macrocell-dda.md).

### [Voxel Bricks](5794-voxel-bricks.md)
Voxel Bricks is a space-skipping acceleration structure for voxel ray marching that groups voxels into fixed-size $8 \times 8 \times 8$ blocks (bricks) and uses a sparse index (brickgrid) to reference only non-empty bricks. It solves the problem of excessive memory bandwidth and traversal overhead in dynamic voxel volumes by skipping entire empty regions without visiting individual voxels. Unlike [Adaptive Ray Marching with Voxel Skipping](3870-adaptive-ray-marching-with-voxel-skipping.md) which may use variable-sized blocks, Voxel Bricks relies on a strict two-level hierarchy of a sparse grid and fixed $8^3$ bricks, offering minimal structural overhead suitable for interactive worlds.

### [Block Predicate Filtering](9106-block-predicate-filtering.md)
Block Predicate Filtering is a culling technique that evaluates a user-defined predicate on each grid block using affine arithmetic to determine if the block's domain can possibly contain a zero of the scalar field, skipping blocks that cannot before scalar evaluation. Compared to naive block mask extraction, it filters blocks before scalar evaluation, reducing computation. It builds on [Resumable Ray Marching Iterator](1505-resumable-ray-marching-iterator.md) by providing a coarse-grained filtering mechanism that reduces the number of expensive scalar field evaluations required during ray marching [G].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of samples, but effectively reduced by empty space skipping [S2, unofficial]. In adaptive mode, the number of samples is proportional to the opacity variation within macrocells [S2, unofficial].
- **Memory Complexity:** $O(1)$ per ray for the iterator state, plus the memory for the volume data and acceleration structures (macrocells) [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of rays (pixels) and the complexity of the volume [S2, unofficial]. Adaptive sampling reduces samples in empty regions, improving performance for sparse volumes [S2, unofficial].
- **Strengths:** Reduces unnecessary computation in empty space [S2, unofficial].
- **Limitations:** Requires careful state management for resumption [S1, unofficial][S2, unofficial]. Overhead of DDA and macrocell traversal may be significant for very small volumes or dense volumes with little empty space [S1, unofficial][S2, unofficial].
- **When to use:** When rendering large volumes that exceed GPU memory capacity or when real-time performance requires dynamic data loading [S1, unofficial][S2, unofficial].
- **When not to use:** For small, fully resident volumes where the overhead of state management and resumption logic outweighs the benefits of streaming [G].

## Background
The Resumable Ray Marching Iterator is part of the Open Volume Renderer (OVR) project, developed by VIDILabs [S1, unofficial][S2, unofficial]. It is designed for integration with NVIDIA OptiX 7, leveraging its ray tracing capabilities for efficient traversal and shading [S2, unofficial]. The method addresses the limitations of traditional ray marching by introducing resumability, which is crucial for interactive and large-scale volume rendering applications [S1, unofficial][S2, unofficial].

## Sources
[S1] VIDILabs/instantvnr, https://github.com/VIDILabs/instantvnr, fetched 2026-10-26 (unofficial)
[S2] GitHub - VIDILabs/open-volume-renderer: Open source modular multi ..., https://github.com/VIDILabs/open-volume-renderer, fetched 2026-10-29 (unofficial)
