# Integrator


## Overview
The Integrator is the core loop of a path tracing algorithm that handles light transport in participating media, managing geometry intersections, volume scattering random walks, and Russian Roulette termination [S1, unofficial]. It builds on [Path Tracing with Volume Interaction](3320-path-tracing-with-volume-interaction.md) by maintaining a volume stack and executing random walks within homogeneous volumes, distinguishing it from pure surface path tracers and simpler volume renderers [S1, unofficial].

## How it works
**Inputs and Outputs:**
The integrator operates on a `PerRayData` structure passed by reference, which accumulates radiance, throughput, and state flags [S1, unofficial]. It relies on global `SystemData` for scene parameters [S1, unofficial]. The output is the updated `prd.radiance` and `prd.throughput` after the path terminates [S1, unofficial].

**Data Structures:**
* `PerRayData` (prd):
  * `radiance`: `float3`, accumulated radiance.
  * `pdf`: `float`, path PDF.
  * `throughput`: `float3`, path throughput.
  * `flags`: `uint`, bitfield (e.g., `FLAG_HIT`, `FLAG_VOLUME_SCATTERING`, `FLAG_VOLUME_SCATTERING_MISS`).
  * `sigma_t`: `float3`, extinction coefficient ($\sigma_a + \sigma_s$).
  * `walk`: `int`, count of random walk steps.
  * `eventType`: `enum`, e.g., `BSDF_EVENT_ABSORB`.
  * `idxStack`: `int`, index into the volume stack.
  * `stack`: Array of 4 entries. Each entry contains `ior` (`float3`), `sigma_a` (`float3`), `sigma_s` (`float3`), and `bias` (`float`) [S1, unofficial].
  * `seed`: `uint`, random number generator state.
  * `pos`, `wi`, `wo`, `distance`: Ray origin, incoming direction, outgoing direction, and ray length [S1, unofficial].
* `SystemData` (`sysData`):
  * `pathLengths`: `float2`. `x` is minimum depth for Russian Roulette; `y` is maximum path length [S1, unofficial].
  * `sceneEpsilon`: `float`, offset for self-intersection avoidance [S1, unofficial].
  * `walkLength`: `int`, maximum number of random walk steps in volume [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
FLAG_HIT = 1
FLAG_VOLUME_SCATTERING = 2
FLAG_VOLUME_SCATTERING_MISS = 4
BSDF_EVENT_ABSORB = "BSDF_EVENT_ABSORB"
RT_DEFAULT_MAX = 1e10

def safe_div(a, b):
    return tuple(a[i]/b[i] if b[i] != 0.0 else 0.0 for i in range(3))

def sample_density(albedo, throughput, sigma_t, u, pdf_out):
    weights = tuple(throughput[i]*albedo[i] for i in range(3))
    s = sum(weights)
    pdf_out[0] = weights[0]/s if s > 0.0 else 1.0/3.0
    pdf_out[1] = weights[1]/s if s > 0.0 else 1.0/3.0
    pdf_out[2] = weights[2]/s if s > 0.0 else 1.0/3.0
    if u < pdf_out[0]: return sigma_t[0]
    if u < pdf_out[0] + pdf_out[1]: return sigma_t[1]
    return sigma_t[2]

def is_not_null(v): return any(v)
def is_null(v): return all(v[i] == 0.0 for i in range(3))
def max_vec(v): return max(v)

def integrator(prd, sysData):
    # 1. Initialization
    prd.radiance = (0.0, 0.0, 0.0)
    prd.pdf = 0.0
    prd.throughput = (1.0, 1.0, 1.0)
    prd.flags = 0
    prd.sigma_t = (0.0, 0.0, 0.0)
    prd.walk = 0
    prd.eventType = BSDF_EVENT_ABSORB
    prd.idxStack = 0
    prd.stack[0].ior = (1.0, 1.0, 1.0)
    prd.stack[0].sigma_a = (0.0, 0.0, 0.0)
    prd.stack[0].sigma_s = (0.0, 0.0, 0.0)
    prd.stack[0].bias = 0.0

    # Pack prd pointer into uint2 payload for OptiX trace/traverse [S1, unofficial]
    payload = (id(prd) & 0xFFFFFFFF, id(prd) >> 32)

    depth = 0
    # 2. Main Loop
    while depth < sysData.pathLengths.y:
        # Self-intersection avoidance: apply epsilon only if previous ray hit geometry [S1, unofficial]
        epsilon = sysData.sceneEpsilon if (prd.flags & FLAG_HIT) else 0.0

        prd.wo = (-prd.wi[0], -prd.wi[1], -prd.wi[2])
        prd.distance = RT_DEFAULT_MAX
        prd.flags = 0

        # Volume Scattering Logic
        if prd.idxStack > 0:
            sigma_s = prd.stack[prd.idxStack].sigma_s
            if is_not_null(sigma_s):
                prd.flags |= FLAG_VOLUME_SCATTERING
                if prd.walk < sysData.walkLength:
                    albedo = safe_div(sigma_s, prd.sigma_t)
                    xi = rng2(prd.seed)
                    pdf_out = [0.0, 0.0, 0.0]
                    s = sample_density(albedo, prd.throughput, prd.sigma_t, xi[0], pdf_out)
                    # Prevent log(0) by sampling inverse range (0, 1] [S1, unofficial]
                    prd.distance = -math.log(1.0 - xi[1]) / s
                    prd.walk += 1
        # Trace Ray (optixTrace or optixTraverse) updates prd based on hit/miss [S1, unofficial]

        # Check for termination conditions [S1, unofficial]
        if prd.eventType == BSDF_EVENT_ABSORB or is_null(prd.throughput):
            break

        # Russian Roulette [S1, unofficial]
        if sysData.pathLengths.x <= depth:
            probability = max_vec(prd.throughput)
            if probability < rng(prd.seed):
                break
            prd.throughput = tuple(t / probability for t in prd.throughput)

        # Handle Volume Scattering Miss [S1, unofficial]
        if (prd.flags & FLAG_VOLUME_SCATTERING_MISS):
            sample_volume_scattering(rng2(prd.seed), prd.stack[prd.idxStack].bias, prd.wi)

        depth += 1
```

**Formulas:**
* **Albedo:** $\alpha = \frac{\sigma_s}{\sigma_t}$ [S1, unofficial].
* **Distance Sampling:** $d = -\frac{\ln(1 - \xi)}{s}$, where $\xi \in (0, 1]$ and $s$ is the sampled extinction coefficient component [S1, unofficial].
* **Russian Roulette Probability:** $P = \max(\text{throughput})$ [S1, unofficial].

**Parameters:**
* `sysData.pathLengths.y`: Maximum path length. Typical value: Not given in the sources.
* `sysData.sceneEpsilon`: Offset for self-intersection avoidance. Typical value: Not given in the sources.
* `sysData.walkLength`: Maximum number of random walk steps. Typical value: Not given in the sources.
* `sysData.pathLengths.x`: Minimum depth for Russian Roulette. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
* **Self-Intersection:** The `epsilon` offset is only applied if `FLAG_HIT` is set from the previous ray. Primary rays and volume scattering miss events do not offset `t_min` [S1, unofficial].
* **Homogeneous Volumes:** The current implementation only supports homogeneous volumes; $\sigma_s$ does not change along the random walk [S1, unofficial].
* **Log Zero:** `logf(0.0f)` is prevented by sampling the inverse range $(0.0f, 1.0f]$ for the distance calculation [S1, unofficial].
* **Null Throughput:** Paths with null throughput are terminated immediately [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The complexity is proportional to the path length and the number of volume scattering steps [S1, unofficial]. Memory usage is dominated by the `PerRayData` structure and the volume stack (fixed size of 4 entries) [S1, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
* **Strengths:** Integrates volume scattering seamlessly with surface interactions using a unified path tracing framework. Supports Russian Roulette for unbiased termination [S1, unofficial].
* **Limitations:** Currently limited to homogeneous volumes [S1, unofficial].

**When to Use:**
Use when rendering scenes with participating media alongside surface materials within an OptiX-based path tracer [S1, unofficial].

**When Not to Use:**
Avoid for heterogeneous volumes, as the implementation only supports homogeneous media [S1, unofficial].

## Background
The integrator is part of the OptiX Apps MDL renderer, developed by NVIDIA [S1, unofficial]. It leverages OptiX's hardware-accelerated ray tracing capabilities to handle complex light transport in participating media [S1, unofficial]. The implementation references the MDL (Material Definition Language) specification for material shading [S1, unofficial].

## Sources
[S1] OptiX_Apps/apps/MDL_renderer/shaders/raygeneration.cu, https://github.com/NVIDIA/OptiX_Apps/blob/master/apps/MDL_renderer/shaders/raygeneration.cu, fetched 2026-11-05 (unofficial)
