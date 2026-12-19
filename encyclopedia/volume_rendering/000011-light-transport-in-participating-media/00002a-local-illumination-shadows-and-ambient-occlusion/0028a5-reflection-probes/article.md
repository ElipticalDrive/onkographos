# Reflection Probes

Also called: Localized Environment Maps

## Overview
Reflection probes solve the problem of computing environment-based reflections for surfaces by sampling precomputed or dynamically updated environment maps [S1, unofficial]. They trade spatial precision for increased angular resolution by distributing a sparse set of environment maps throughout the scene [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Surface position $\mathbf{p}$, surface normal $\mathbf{n}$, view direction $\mathbf{v}$, and a set of reflection probes [S1, unofficial].
- Output: Reflected radiance $L_{refl}$ at $\mathbf{p}$ [G].

**Data Structures:**
- **Reflection Probe:**
  - `center`: 3D vector $\mathbf{c}$ (world space).
  - `shape`: Bounding volume (e.g., sphere radius $r$, or axis-aligned box).
  - `environment_map`: Texture or coefficient set representing incoming radiance.
- **Scene:** List of active reflection probes.

**Steps:**
1. **Probe Selection:** Identify the reflection probe whose center $\mathbf{c}$ is closest to the shading point $\mathbf{p}$, or the one whose bounding volume contains $\mathbf{p}$ [S1, unofficial].
2. **Direction Calculation:**
   - Compute the reflected view direction $\mathbf{r} = \mathbf{v} - 2(\mathbf{v} \cdot \mathbf{n})\mathbf{n}$ [G].
   - **Standard Access:** Sample the environment map using $\mathbf{r}$ as the direction relative to the probe's local orientation [S1, unofficial].
   - **Parallax Correction (Optional):** If high accuracy is required for objects far from the probe center:
     - Treat $\mathbf{r}$ as a ray originating from $\mathbf{p}$ [S1, unofficial].
     - Intersect this ray with the probe's shape (e.g., a sphere of finite size representing the light source extent) to obtain intersection point $\mathbf{i}$ [S1, unofficial].
     - Calculate the look direction $\mathbf{d} = \mathbf{i} - \mathbf{c}$ [S1, unofficial].
     - Normalize $\mathbf{d}$ and use it to sample the environment map. This fixes the environment map in space relative to the intersection, reducing parallax errors [S1, unofficial].
3. **Sampling:** Sample the environment map at the calculated direction to obtain the incoming radiance $L_{in}$ [S1, unofficial].
4. **Shading:** Combine $L_{in}$ with the material's reflectance properties (e.g., Fresnel term, albedo) to compute the final reflected radiance [G].

**Formulas:**
- Reflected view direction: $\mathbf{r} = \mathbf{v} - 2(\mathbf{v} \cdot \mathbf{n})\mathbf{n}$, where $\mathbf{v}$ is the view direction and $\mathbf{n}$ is the surface normal [G].
- Parallax look direction: $\mathbf{d} = \frac{\mathbf{i} - \mathbf{c}}{\|\mathbf{i} - \mathbf{c}\|}$, where $\mathbf{i}$ is the ray-sphere intersection point and $\mathbf{c}$ is the probe center [S1, unofficial].

**Parameters:**
- **Probe Sparsity:** The distance between probes determines the trade-off between spatial precision and angular resolution [S1, unofficial].
- **Update Rate:** Probes can be static or dynamic, updated at a rate determined by scene motion [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Distance Error:** If an object is far from the environment map's center, reflections deviate significantly from reality due to parallax errors [S1, unofficial]. Parallax correction mitigates this but adds computational cost [S1, unofficial].
- **Voxel Leakage:** In voxel-based implementations, polished reflectors may reveal the underlying voxel representation, though this rarely happens in practice [S1, unofficial].
- **Recursive Reflections:** Reflection probes do not naturally handle recursive reflections (reflections of reflections) unless the environment map itself contains precomputed reflections, which is complex [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/length, v[1]/length, v[2]/length)

def sample_reflection_probe(p, n, v, probes, F, albedo, use_parallax=False):
    # Step 1: Probe Selection
    best_probe = None
    min_dist = float('inf')
    for probe in probes:
        dx, dy, dz = p[0]-probe.center[0], p[1]-probe.center[1], p[2]-probe.center[2]
        dist = (dx**2 + dy**2 + dz**2)**0.5
        if dist < min_dist:
            min_dist = dist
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
    L_in = best_probe.environment_map.sample(look_dir)

    # Step 4: Shading
    return L_in * F * albedo
```

## Subtopics

### [Environment Map as Image-Based Lighting](17399-environment-map-as-image-based-lighting.md)
Environment Map as Image-Based Lighting (IBL) simulates illumination from the outer environment, such as sky and sunlight, which are difficult to model as solid objects. It avoids the computational cost of modeling all surrounding objects and accumulating indirect lighting between them by treating the outer environment as an infinitely far sphere.

### Parallax Correction
Parallax correction addresses the deviation of reflections from reality when an object is far from the environment map's center [S1, unofficial]. It assumes incident lighting comes from a sphere with a finite size [S1, unofficial]. When accessing the environment map, the incoming radiance direction is treated as a ray originating from the surface location and intersected with the light sphere [S1, unofficial]. A direction is calculated from the environment map center to the intersection point; this becomes the look direction, fixing the environment map in space [S1, unofficial].

### Planar Reflections
Planar reflections are an alternative to localized environment maps that reuse the regular scene representation by rerendering it from a different perspective and storing the result in a texture for the final render pass [S1, unofficial]. This approach requires a separate render pass for each mirror surface, which becomes prohibitively costly, especially when dealing with recursive reflections [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. Probe selection and sampling are generally efficient for real-time rendering [S1, unofficial].
- **Memory Complexity:** Not given in the sources. Scales with the number of probes and environment map resolution [S1, unofficial].
- **Strengths:** Efficient for real-time rendering; decouples reflection computation from scene complexity; easy to implement [S1, unofficial].
- **Limitations:** Loss of spatial precision due to sparse distribution; parallax errors for objects far from probe centers; does not handle dynamic scene changes well without frequent updates; no recursive reflections [S1, unofficial].
- **When to use:** Real-time applications with static or slowly moving environments; when performance is critical and high-fidelity global illumination is not required [S1, unofficial].
- **When not to use:** Scenes with highly dynamic geometry; scenes requiring accurate recursive reflections; scenes where objects move far between probe updates [S1, unofficial].

## Background
Reflection probes, also known as localized environment maps, address the computational cost of precomputed approaches in real-time scenarios by using sparsely distributed environment maps [S1, unofficial]. Parallax correction was introduced by Brennan to mitigate parallax errors for objects far from the probe center [S1, unofficial].

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
