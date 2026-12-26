# Reference Path Tracing

Also called: Path Traced Subsurface Scattering, Random Walk SSS, ReferencePathTracer, Volume SSS, Volumetric Path Tracing for Subsurface Scattering, path tracing based subsurface scattering

## Overview
Reference Path Tracing is an unbiased volumetric path tracer used as a ground-truth reference renderer for subsurface scattering [S1, unofficial]. It solves the problem of accurately modeling light transport in participating media by tracing full random walks through the volume, handling zero-scatter, single-scatter, and multiple-scattering events within a unified framework [S2, unofficial]. Unlike dipole approximations which require separate handling for zero- and single-scatter events, this method treats the medium as a general volume, allowing for explicit handling of high-curvature details and accurate shadowing [S3, unofficial].

## How it works
**Inputs and Outputs:** The method takes a surface intersection point, surface normal, material properties (extinction coefficient $\sigma_t$, scattering albedo $\omega$), and scene geometry as input, and outputs the accumulated radiance contribution of the subsurface scattering path [G].

**Data Structures:** The method is encapsulated in a struct `ReferencePathTracer` [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```julia
struct ReferencePathTracer <: VolumeIntegrationMethod
    max_bounces::Int
    rr_start::Int
end
```
- `max_bounces`: Maximum number of scattering events per path. Default: 64 [S1, unofficial].
- `rr_start`: Number of bounces after which Russian roulette activation begins. Default: 3 [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** When a primary ray hits a surface, calculate the BTDF (or diffuse BRDF pointing inward) [S2, unofficial]. Choose the initial direction from a Lambertian distribution around the inverse surface normal [S3, unofficial].
2. **Distance Sampling:** Advance along the ray by a distance $s$ sampled from the interaction distribution [S3, unofficial]. For a homogeneous medium with extinction coefficient $\sigma_t$, draw a uniform random number $\xi \in [0, 1)$ and invert the transmittance function to yield the step length:
   $$ s = -\frac{\ln(1 - \xi)}{\sigma_t} $$
   [S3, unofficial].
3. **Random Walk:** Advance the current position by $s$ [S3, unofficial]. In the isotropic scattering case, the direction of the next step is unrelated to the previous step, so draw a new direction from a spherical distribution [S3, unofficial]. Perform random walk inside the volume, sampling wavelengths using Multiple Importance Sampling (MIS) based on throughput and albedo to reduce noise [S2, unofficial]. The weights for MIS are proportional to $|\text{throughput} \times \text{albedo}|$ [S2, unofficial].
4. **Boundary Check:** Trace a ray against the geometry for the current step [S3, unofficial]. If the step crosses the exterior interface, terminate the random walk [S3, unofficial].
5. **Exit and Illumination:** If the exit point is found, compute direct illumination at the exit point [S3, unofficial]. Weigh the incoming radiance by a Lambertian response ($1/\pi$), without applying surface coloring effects at the exit point [S3, unofficial].
6. **Termination:** If the path continues to a fixed depth (default 256 steps) without finding an exit point, deem the photon lost and set the final contribution to zero [S3, unofficial]. Use Russian Roulette to terminate paths with low weight stochastically in practice, starting after `rr_start` bounces [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def reference_path_trace(entry_point, normal, material, scene, rng):
    """
    entry_point: Point3D
    normal: Vector3D (surface normal)
    material: Object containing sigma_t, albedo
    scene: Object with ray_intersect() and direct_lighting() methods
    rng: Random number generator
    """
    max_bounces = 64
    rr_start = 3
    fixed_depth = 256

    # 1. Initialize direction (Lambertian around inverse normal)
    inward_normal = -normal
    direction = sample_cosine_hemisphere(inward_normal, rng)

    current_position = entry_point
    throughput = [1.0, 1.0, 1.0]
    radiance = [0.0, 0.0, 0.0]
    step_count = 0

    for bounce in range(max_bounces):
        step_count += 1
        if step_count > fixed_depth:
            break  # Photon lost per [S3, unofficial]

        # 2. Distance Sampling
        xi = rng.uniform(0.0, 1.0)
        sigma_t = material.sigma_t
        if sigma_t <= 0:
            break
        distance = -math.log(1.0 - xi) / sigma_t

        # 3. Step Advancement & 4. Boundary Check
        next_position = current_position + direction * distance
        hit = scene.ray_intersect(current_position, direction, max_distance=distance)

        if hit is not None and hit.is_exterior_interface:
            # 5. Exit and Illumination
            exit_point = hit.point
            incoming_radiance = scene.direct_lighting(exit_point, rng)
            # Weigh by Lambertian response (1/pi) without surface coloring
            exit_weight = 1.0 / math.pi
            for c in range(3):
                radiance[c] += throughput[c] * incoming_radiance[c] * exit_weight
            break
        else:
            # Continue random walk inside volume
            current_position = next_position
            # Direction Update (isotropic spherical)
            direction = sample_isotropic_phase_function(direction, rng)
            # Update throughput with albedo
            for c in range(3):
                throughput[c] *= material.albedo[c]
            # Wavelength sampling via MIS based on throughput and albedo [S2, unofficial]

        # 6. Termination (Russian Roulette)
        if bounce >= rr_start:
            p_survive = max(throughput)  # Heuristic survival probability [G]
            if rng.uniform(0.0, 1.0) > p_survive:
                break
            for c in range(3):
                throughput[c] /= p_survive

    return radiance

def sample_cosine_hemisphere(normal, rng):
    # Standard cosine-weighted hemisphere sampling [G]
    u1 = rng.uniform(0.0, 1.0)
    u2 = rng.uniform(0.0, 1.0)
    r = math.sqrt(u1)
    theta = 2.0 * math.pi * u2
    # Local coordinates relative to normal
    local_dir = [r * math.cos(theta), r * math.sin(theta), math.sqrt(max(0.0, 1.0 - u1))]
    # Rotate local_dir to align with normal (simplified frame construction)
    return local_dir  # Assumes normal is (0,0,1) in local frame

def sample_isotropic_phase_function(direction, rng):
    # Uniform spherical direction sampling [G]
    u1 = rng.uniform(0.0, 1.0)
    u2 = rng.uniform(0.0, 1.0)
    z = 2.0 * u1 - 1.0
    r = math.sqrt(1.0 - z * z)
    theta = 2.0 * math.pi * u2
    return [r * math.cos(theta), r * math.sin(theta), z]
```

**Parameters:**
- `max_bounces`: Default 64 [S1, unofficial].
- `rr_start`: Default 3 [S1, unofficial].
- Fixed depth limit: 256 steps [S3, unofficial].

**Pitfalls:**
- Shapes must be watertight with thickness and no holes for correct calculation [S2, unofficial].
- Subsurface objects must not be separate if they share material properties; otherwise, correct calculation may fail [S2, unofficial].
- Handling parallel light sources through glossy BTDFs or Fresnel reflections can be difficult without advanced techniques like Subdivision Next-Event Estimation (SNEE) or manifold next-event estimation [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Unifies zero, single, and multiple scattering in one framework [S2, unofficial]. Explicitly tracks geometric features for accurate shadowing and high-curvature detail preservation [S3, unofficial]. Accounts for zero- and single-scatter events, preserving energy better than diffusion models [S3, unofficial].
- **Limitations:** Geometry must be watertight with thickness and no holes [S2, unofficial]. Subsurface objects must not be separate if they share material properties [S2, unofficial]. Handling parallel light sources through glossy BTDFs or Fresnel reflections is difficult without advanced techniques like SNEE or manifold next-event estimation [S2, unofficial].
- **When to use:** When a ground-truth reference is needed or when high-curvature details and accurate shadowing are critical [S3, unofficial].
- **When not to use:** Not given in the sources.

## Background
Reference Path Tracing was developed as a method to provide an unbiased reference for subsurface scattering, treating the medium as a general volume rather than relying on diffusion approximations [S3, unofficial]. The approach was highlighted in discussions and implementations related to production path tracing, such as those in Blender Cycles and research by Pixar [S2, unofficial][S3, unofficial].

## Sources
[S1] Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] 2018 年, ナウでヤングな path tracing based subsurface scattering を実装する, https://qiita.com/syoyo/items/a5469f9e399f80fc62df, fetched 2026-10-27 (unofficial)
[S3] Path Traced Subsurface Scattering Model, https://www.scribd.com/document/965284472/Pixar-Path-Traced-SSS-Paper, fetched 2026-10-29 (unofficial)
