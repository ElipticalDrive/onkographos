# Reflection Probes

Also called: Localized Environment Maps

## Overview
Reflection probes solve the problem of computing environment-based reflections for surfaces by sampling precomputed or dynamically updated environment maps [S1, unofficial]. They trade spatial precision for increased angular resolution by distributing a sparse set of environment maps throughout the scene [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: surface position $\mathbf{p}$, surface normal $\mathbf{n}$, view direction $\mathbf{v}$, and a set of reflection probes [S1, unofficial].
- Output: reflected radiance $L_{\text{refl}}$ at $\mathbf{p}$ [G].

**Data Structures:**
- **Reflection Probe:**
  - `center`: 3D vector $\mathbf{c}$ [S1, unofficial].
  - `shape`: Bounding volume (e.g., sphere radius $r$) [S1, unofficial].
  - `environment_map`: Texture representing incoming radiance [S1, unofficial].

**Steps:**
1. **Probe Selection:** Select the nearest reflection probe to the shading point $\mathbf{p}$ [G].
2. **Direction Calculation:**
   - Compute the reflected view direction $\mathbf{r} = \mathbf{v} - 2(\mathbf{v} \cdot \mathbf{n})\mathbf{n}$ [G].
   - **Parallax Correction:** To fix the environment map in space for objects far from the probe center, treat $\mathbf{r}$ as a ray originating from $\mathbf{p}$ and intersect it with the probe's shape (e.g., a sphere representing the finite light source extent) to obtain intersection point $\mathbf{i}$ [S1, unofficial].
   - Calculate the look direction from the environment map center $\mathbf{c}$ to $\mathbf{i}$ [S1, unofficial].
3. **Sampling:** Sample the environment map at the calculated look direction to obtain incoming radiance $L_{\text{in}}$ [S1, unofficial].
4. **Shading:** Combine $L_{\text{in}}$ with material reflectance properties (e.g., Fresnel term, albedo) to compute final reflected radiance [G].

**Formulas:**
- Reflected view direction: $\mathbf{r} = \mathbf{v} - 2(\mathbf{v} \cdot \mathbf{n})\mathbf{n}$, where $\mathbf{v}$ is the view direction and $\mathbf{n}$ is the surface normal [G].
- Look direction: $\mathbf{d} = \frac{\mathbf{i} - \mathbf{c}}{\|\mathbf{i} - \mathbf{c}\|}$, where $\mathbf{i}$ is the ray-shape intersection point and $\mathbf{c}$ is the probe center [G].

**Parameters:**
- **Probe Distribution:** Environment maps are sparsely distributed throughout the scene, resulting in a loss of spatial precision of incident radiance in favor of increased angular resolution [S1, unofficial].
- **Update Rate:** Environment maps can be updated during runtime at any desired rate to become dynamic [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Distance Error:** If an object is far from the environment map's center, reflections deviate significantly from reality [S1, unofficial]. Parallax correction mitigates this by fixing the environment map in space [S1, unofficial].
- **Voxel Leakage:** In voxel-based implementations, polished reflectors may reveal the underlying voxel representation, though this rarely happens in practice [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/length, v[1]/length, v[2]/length)

def sample_environment_map(tex, dir):
    # Convert direction to spherical coordinates for environment map lookup [G]
    theta = math.atan2(dir[2], dir[0])
    phi = math.acos(dir[1])
    u = (theta + math.pi) / (2 * math.pi)
    v = phi / math.pi
    return tex[u][v] # Standard 2D texture access [G]

def sample_reflection_probe(p, n, v, probes, F, albedo, use_parallax=False):
    # Step 1: Probe Selection
    best_probe = None
    min_dist_sq = float('inf')
    for probe in probes:
        dx, dy, dz = p[0]-probe.center[0], p[1]-probe.center[1], p[2]-probe.center[2]
        dist_sq = dx**2 + dy**2 + dz**2
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            best_probe = probe

    # Step 2: Direction Calculation
    r = (v[0] - 2*dot(v, n)*n[0], v[1] - 2*dot(v, n)*n[1], v[2] - 2*dot(v, n)*n[2])

    if use_parallax and best_probe.shape == 'sphere':
        # Treat r as ray from p, intersect with probe sphere
        oc = (p[0]-best_probe.center[0], p[1]-best_probe.center[1], p[2]-best_probe.center[2])
        a = dot(r, r)
        b = 2.0 * dot(oc, r)
        c = dot(oc, oc) - best_probe.radius**2
        disc = b**2 - 4*a*c
        if disc >= 0:
            t = (-b - disc**0.5) / (2*a)
            i = (p[0]+r[0]*t, p[1]+r[1]*t, p[2]+r[2]*t)
            look_dir = normalize((i[0]-best_probe.center[0], i[1]-best_probe.center[1], i[2]-best_probe.center[2]))
        else:
            look_dir = r
    else:
        look_dir = r

    # Step 3: Sampling
    L_in = sample_environment_map(best_probe.environment_map, look_dir)

    # Step 4: Shading
    return (L_in[0]*F*albedo, L_in[1]*F*albedo, L_in[2]*F*albedo)
```

## Subtopics

### [Environment Map as Image-Based Lighting](17399-environment-map-as-image-based-lighting.md)
Environment Map as Image-Based Lighting (IBL) simulates illumination from the outer environment, such as sky and sunlight, which are difficult to model as solid objects [G]. It avoids the computational cost of modeling all surrounding objects and accumulating indirect lighting between them by treating the outer environment as an infinitely far sphere [G].

### Parallax Correction
Parallax correction addresses the deviation of reflections from reality when an object is far from the environment map's center [S1, unofficial]. It assumes incident lighting comes from a sphere with a finite size [S1, unofficial]. When accessing the environment map, the incoming radiance direction is treated as a ray originating from the surface location and intersected with the light sphere [S1, unofficial]. A direction is calculated from the environment map center to the intersection point; this becomes the look direction, fixing the environment map in space [S1, unofficial].

### Planar Reflections
Planar reflections are an alternative to localized environment maps that reuse the regular scene representation by rerendering it from a different perspective and storing the result in a texture for the final render pass [S1, unofficial]. This approach requires a separate render pass for each mirror surface, which becomes prohibitively costly, especially when dealing with recursive reflections [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Few values are required to evaluate radiance compared to precomputed approaches [S1, unofficial].
- **Limitations:** Loss of spatial precision due to sparse distribution; parallax errors for objects far from probe centers [S1, unofficial].
- **When to use:** Real-time applications where precomputed approaches are unusable due to high coefficient counts [S1, unofficial].
- **When not to use:** Scenes requiring accurate recursive reflections, as alternative methods become prohibitively costly [S1, unofficial].

## Background
Reflection probes, also known as localized environment maps, address the computational cost of precomputed approaches in real-time scenarios by using sparsely distributed environment maps [S1, unofficial]. Parallax correction was introduced by Brennan to mitigate parallax errors for objects far from the probe center [S1, unofficial].

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
