# Integrator

Also called: Path Tracing Integrator, MDL Renderer Integrator

## Overview
The Integrator is the core loop of a path tracing algorithm that handles light transport in participating media, managing geometry intersections, volume scattering random walks, and Russian Roulette termination [S1, unofficial]. It distinguishes itself from pure surface path tracers by maintaining a volume stack and executing random walks within homogeneous volumes, while distinguishing itself from simpler volume renderers by integrating these walks into a full path tracing framework with power heuristic light sampling and surface interactions [S1, unofficial].

## How it works
**Inputs and Outputs:**
The integrator operates on a `PerRayData` (prd) structure passed by pointer, which accumulates radiance, throughput, and state flags. It relies on global `SystemData` (`sysData`) for scene parameters. The output is the updated `prd.radiance` and `prd.throughput` after the path terminates.

**Data Structures:**
*   `PerRayData` (prd):
    *   `radiance`: `float3`, accumulated radiance.
    *   `throughput`: `float3`, path throughput.
    *   `flags`: `uint`, bitfield (e.g., `FLAG_HIT`, `FLAG_VOLUME_SCATTERING`).
    *   `sigma_t`: `float3`, extinction coefficient ($\sigma_a + \sigma_s$).
    *   `walk`: `int`, count of random walk steps.
    *   `eventType`: `enum`, e.g., `BSDF_EVENT_ABSORB`.
    *   `idxStack`: `int`, index into the volume stack.
    *   `stack`: Array of 4 entries. Each entry contains `ior` (`float3`), `sigma_a` (`float3`), `sigma_s` (`float3`), and `bias` (`float`).
    *   `seed`: Used for random number generation.
    *   `pos`, `wi`, `wo`, `distance`: Ray state variables.
*   `SystemData` (`sysData`):
    *   `pathLengths`: `float2`. `x` is minimum depth for Russian Roulette; `y` is maximum path length.
    *   `sceneEpsilon`: `float`, offset for self-intersection avoidance.
    *   `walkLength`: `int`, maximum number of random walk steps in volume.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrator(prd: PerRayData, sysData: SystemData):
    # 1. Initialization
    prd.radiance = float3(0.0, 0.0, 0.0)
    prd.pdf = 0.0
    prd.throughput = float3(1.0, 1.0, 1.0)
    prd.flags = 0
    prd.sigma_t = float3(0.0, 0.0, 0.0)
    prd.walk = 0
    prd.eventType = BSDF_EVENT_ABSORB
    prd.idxStack = 0
    
    # Initialize volume stack with vacuum
    prd.stack[0].ior = float3(1.0, 1.0, 1.0)
    prd.stack[0].sigma_a = float3(0.0, 0.0, 0.0)
    prd.stack[0].sigma_s = float3(0.0, 0.0, 0.0)
    prd.stack[0].bias = 0.0
    
    # Pack prd pointer into uint2 payload for OptiX trace/traverse
    payload = split_pointer(&prd)
    
    depth = 0
    
    # 2. Main Loop
    while depth < sysData.pathLengths.y:
        # Self-intersection avoidance: apply epsilon only if previous ray hit geometry
        epsilon = sysData.sceneEpsilon if (prd.flags & FLAG_HIT) else 0.0
        
        prd.wo = -prd.wi
        prd.distance = RT_DEFAULT_MAX
        prd.flags = 0
        
        # Volume Scattering Logic
        if prd.idxStack > 0:  # Inside a volume
            sigma_s = prd.stack[prd.idxStack].sigma_s
            
            if is_not_null(sigma_s):  # Volume has scattering
                prd.flags |= FLAG_VOLUME_SCATTERING
                
                if prd.walk < sysData.walkLength:
                    # Calculate albedo
                    albedo = safe_div(sigma_s, prd.sigma_t)
                    
                    # Sample density and distance
                    xi = rng2(prd.seed)
                    # sampleDensity returns sigma_t component based on throughput-weighted albedo
                    s = sample_density(albedo, prd.throughput, prd.sigma_t, xi.x, prd.pdfVolume)
                    
                    # Sample distance from exponential distribution
                    # Prevent log(0) by sampling inverse range (0, 1]
                    prd.distance = -log(1.0 - xi.y) / s
                    
                    prd.walk += 1
                else:
                    # Max walk steps reached, shoot ray to max distance to exit volume
                    pass
            else:
                # No scattering, treat as transparent or non-scattering medium
                pass
        else:
            # Not in volume, standard geometry ray
            pass

        # Trace Ray
        # Note: Implementation details for optixTrace/optixTraverse vary by OptiX version
        # and Shader Execution Reordering (SER) settings.
        # optixTrace(sysData.topObject, prd.pos, prd.wi, epsilon, prd.distance, 0.0f, ...)
        # or
        # optixTraverse(...)
        
        # Check for termination conditions
        if prd.eventType == BSDF_EVENT_ABSORB or is_null(prd.throughput):
            break
            
        # Russian Roulette
        if sysData.pathLengths.x <= depth:
            probability = max(prd.throughput)
            if probability < rng(prd.seed):
                break
            prd.throughput /= probability
            
        # Handle Volume Scattering Miss
        if (prd.flags & FLAG_VOLUME_SCATTERING_MISS):
            # Sample direction according to phase function
            sample_volume_scattering(rng2(prd.seed), prd.stack[prd.idxStack].bias, prd.wi)
            
        depth += 1
```

**Formulas:**
*   **Albedo:** $\alpha = \frac{\sigma_s}{\sigma_t}$ [S1, unofficial].
*   **Distance Sampling:** $d = -\frac{\ln(1 - \xi)}{s}$, where $\xi \in (0, 1]$ and $s$ is the sampled extinction coefficient component [S1, unofficial].
*   **Russian Roulette Probability:** $P = \max(\text{throughput})$ [S1, unofficial].

**Parameters:**
*   `sysData.pathLengths.y`: Maximum path length. Typical value: Not given in the sources.
*   `sysData.sceneEpsilon`: Offset for self-intersection avoidance. Typical value: Not given in the sources.
*   `sysData.walkLength`: Maximum number of random walk steps. Typical value: Not given in the sources.
*   `sysData.pathLengths.x`: Minimum depth for Russian Roulette. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Self-Intersection:** The `epsilon` offset is only applied if `FLAG_HIT` is set from the previous ray. Primary rays and volume scattering miss events do not offset `t_min` [S1, unofficial].
*   **Homogeneous Volumes:** The current implementation only supports homogeneous volumes; $\sigma_s$ does not change along the random walk [S1, unofficial].
*   **Log Zero:** `logf(0.0f)` is prevented by sampling the inverse range $(0.0f, 1.0f]$ for the distance calculation [S1, unofficial].
*   **Null Throughput:** Paths with null throughput are terminated immediately [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The complexity is proportional to the path length and the number of volume scattering steps. Memory usage is dominated by the `PerRayData` structure and the volume stack (fixed size of 4 entries) [S1, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Performance scales with the number of rays and the complexity of the scene geometry and volume distribution [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Integrates volume scattering seamlessly with surface interactions using a unified path tracing framework. Supports Russian Roulette for unbiased termination.
*   **Limitations:** Currently limited to homogeneous volumes. The random walk approach may be inefficient for highly heterogeneous media [S1, unofficial].

**When to Use:**
Use when rendering scenes with participating media (fog, smoke, etc.) alongside complex surface materials, particularly when using OptiX and MDL shaders [S1, unofficial].

**When Not to Use:**
Avoid for heterogeneous volumes or when performance is critical and homogeneous approximations are insufficient [S1, unofficial].

## Background
The integrator is part of the OptiX Apps MDL renderer, developed by NVIDIA. It leverages OptiX's hardware-accelerated ray tracing capabilities to handle complex light transport in participating media [S1, unofficial]. The implementation is based on the MDL (Material Definition Language) specification, allowing for physically based material shading [S1, unofficial].

## Sources
[S1] OptiX_Apps/apps/MDL_renderer/shaders/raygeneration.cu, https://github.com/NVIDIA/OptiX_Apps/blob/master/apps/MDL_renderer/shaders/raygeneration.cu, fetched 2026-11-05 (unofficial)
