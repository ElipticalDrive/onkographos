# Local Cloud Flow with FlowMap

Also called: FlowMap Cloud Movement, Noise Texture Flow Offset

## Overview
Local Cloud Flow with FlowMap simulates small-scale, coherent cloud movement (such as swirls and eddies) by advecting procedural noise textures using a pre-computed flow direction field [S1, unofficial]. It solves the problem of static, "boiling" noise patterns in volumetric clouds by introducing spatially varying motion [S1, unofficial]. It sets itself apart from [Global Cloud Flow](2270-global-cloud-flow.md) by using local spatial flow maps rather than global time-varying wind vectors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** World position $\mathbf{P}_{world}$, time $t$, FlowMap texture $\mathbf{F}$, Shape Noise texture $\mathcal{N}_{shape}$ [S1, unofficial].
*   **Output:** Modified noise value $n'$ for the current sample point [S1, unofficial].

**Data Structures:**
*   **FlowMap:** A 2D or 3D texture storing 3D vectors $(u, v, w)$ representing flow direction and magnitude; the $y$-component can control vertical scrolling of the noise [S1, unofficial].
*   **Shape Noise:** The primary procedural noise function determining the cloud's macro structure [S1, unofficial].

**Steps:**
1.  **Calculate UV Coordinates:** Derive 2D UV coordinates from the world space XZ components of the query point $\mathbf{P}_{world}$: $UV = (P_x, P_z)$ [S1, unofficial].
2.  **Sample Flow Direction:** Sample the FlowMap at $UV$ to obtain a 3D flow vector $\mathbf{v} = \mathbf{F}(UV)$ [S1, unofficial].
3.  **Compute Phase 1 Offset:** Calculate the noise sampling offset for the first phase using the fractional part of time: $\Delta_1 = \text{fract}(t) \mathbf{v}$ [S1, unofficial].
4.  **Compute Phase 2 Offset:** Calculate the noise sampling offset for the second phase, shifted by half a beat: $\Delta_2 = \text{fract}(t + 0.5) \mathbf{v}$ [S1, unofficial].
5.  **Sample Noise:** Evaluate the Shape Noise texture at two offset coordinates derived from the base position plus the computed flow offsets [S1, unofficial].
6.  **Interpolate:** Interpolate between the two noise samples to achieve a smooth flow effect [S1, unofficial].

**Parameters:**
*   Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
*   **Stretching:** Without the `fract(time)` technique, noise textures stretch severely over time due to varying flow directions and speeds [S1, unofficial].
*   **Performance:** Applying FlowMap to all noise textures is expensive; the method is typically applied only to Shape Noise, leaving detail and other noise textures unchanged [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fract(x):
    """Returns the fractional part of x."""
    return x - math.floor(x)

def lerp(a, b, t):
    """Linear interpolation between a and b."""
    return a + (b - a) * t

def local_cloud_flow(query_pos, time, flow_map, shape_noise):
    # 1. Calculate UV from world XZ components
    uv = (query_pos.x, query_pos.z)
    
    # 2. Sample FlowMap for 3D flow direction
    flow_vector = flow_map.sample(uv)
    
    # 3. Compute Phase 1 offset using fractional time to prevent stretching
    offset1 = fract(time) * flow_vector
    
    # 4. Compute Phase 2 offset shifted by half a beat
    offset2 = fract(time + 0.5) * flow_vector
    
    # 5. Sample Shape Noise at both offset coordinates
    noise_val1 = shape_noise.evaluate(query_pos + offset1)
    noise_val2 = shape_noise.evaluate(query_pos + offset2)
    
    # 6. Interpolate between samples for smooth flow
    # The source does not specify the exact interpolation weight [S1, unofficial]
    alpha = 0.5  # [G] Standard blend factor when not specified
    final_noise = lerp(noise_val1, noise_val2, alpha)
    
    return final_noise
```

## Subtopics

### [Global Cloud Flow](2270-global-cloud-flow.md)
Simulates large-scale cloud movement by advecting 3D texture coordinates along a wind flow field. Sets itself apart by using global time-varying vectors and backwards streamline integration for long-term coherence. Choose when pattern consistency across the entire volume is required.

### [Noise Texture Advection](10551-noise-texture-advection.md)
Advection along tensor eigenvectors on GPU using simple Euler integration. Sets itself apart by operating on static tensor data to generate flow-like structures. Choose for visualizing tensor fields rather than procedural cloud noise.

### [Wind-driven Particle Advection](21066-wind-driven-particle-advection.md)
Displaces discrete voxels through a static 3D wind vector field. Sets itself apart by explicitly tracking particle positions against a localized grid rather than advecting noise coordinates. Choose for particle-based volume representations.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Effectively doubles the cost for Shape Noise evaluation due to the two-sample interpolation requirement [S1, unofficial].
*   **Memory Complexity:** Requires storage for the FlowMap texture [S1, unofficial].
*   **Strengths:** Efficiently creates complex, swirling local motion without the computational overhead of solving differential equations for streamlines [S1, unofficial].
*   **Limitations:** The flow is local and relies on spatial flow maps rather than global coherence [S1, unofficial].
*   **When to use:** For simulating small-scale turbulence, swirls, and eddies in volumetric clouds where global wind consistency is less critical than local visual detail [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The technique is described in the context of implementing volumetric cloud effects in real-time rendering, specifically referencing implementations seen in games like *Red Dead Redemption 2* and general industry practices for volume cloud lighting and shading [S1, unofficial].

## Sources
[S1] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
