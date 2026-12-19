# Next Event Estimation for Volumetric Path Tracing

Also called: NEE with transmittance, PathTracingNEE, Volumetric NEE, Volumetric Next Event Estimation with Index-Matching Surfaces, Volumetric Path Tracing 4, Volumetric Path Tracing with Next Event Estimation

## Overview
Next Event Estimation (NEE) for volumetric path tracing is an optimization that adds direct lighting estimation to multiple scattering volume path tracers by sampling points on light sources and tracing shadow rays through participating media and index-matching surfaces [S1, S3]. Unlike its parent method, which relies solely on phase function sampling for scattering directions, NEE explicitly connects path vertices to light sources to address the inefficiency of phase function sampling when light sources are relatively small [S1]. It differs from sibling methods like BSSRDF-based tracing by computing direct illumination via explicit shadow ray transmittance rather than approximating subsurface scattering profiles [S1, S3].

## How it works
**Inputs and Outputs:**
*   **Input:** Current path vertex position $\mathbf{p}$, incoming direction $\omega_o$, current medium properties, light sampler, scene geometry, and random sampler [S2, unofficial][S4].
*   **Output:** Direct lighting contribution $L_d$ at $\mathbf{p}$, or zero if the light is blocked [S1].

**Data Structures:**
*   `Ray`: Origin $\mathbf{o}$, direction $\mathbf{d}$, medium reference.
*   `Intersection`: Hit position $\mathbf{p}_{hit}$, distance $t$, material ID (opaque if $\ge 0$, index-matching if $< 0$), medium on the other side [S1, S3].
*   `MediumProperties`: Extinction coefficient $\sigma_t$, absorption $\sigma_a$, scattering $\sigma_s$.
*   `LightSample`: Point $\mathbf{p}'$, normal $\mathbf{n}_{p'}$, emission $L_e$, point PDF $p_{pos}$, light selection probability $p_{light}$ [S4].
*   `PhaseFunction`: Evaluation function $f_p(\omega_o, \omega_i)$ and PDF function $p(\omega_o, \omega_i)$ [S4].

**Parameters:**
*   `max_depth`: Maximum path depth (integer).
*   `bounces`: Current path depth (integer).
*   `ShadowEpsilon`: Small offset to prevent self-intersection (float, e.g., $10^{-4}$) [S4].

**Steps:**

1.  **Sample Light Source:**
    Initialize light sampling context. If at a surface, offset origin based on reflectivity/transmissivity flags [S4]. Sample a light source index $u$ and a point $\mathbf{p}'$ on the light using a light sampler [S4]. If no sample, return 0 [S4]. Compute light PDF $p_{light}$ [S4].

2.  **Initialize Shadow Ray State:**
    Create shadow ray from $\mathbf{p}$ to $\mathbf{p}'$ [S3]. Initialize transmittance accumulator $T_{light} = 1$, shadow medium reference to current medium, shadow bounce counter $n_{bounce} = 0$, and transmittance PDF factor $p_{trans\_dir} = 1$ [S1, S3].

3.  **Trace Shadow Ray Loop:**
    While the ray direction is non-zero:
    a.  **Intersect:** Cast shadow ray against scene [S4]. Determine distance to next event $t_{next}$ (distance to $\mathbf{p}'$ or intersection point) [S1, S3].
    b.  **Accumulate Transmittance:** If the segment is within a medium, update $T_{light}$ and $p_{trans\_dir}$ by multiplying by $\exp(-\sigma_t \cdot t_{next})$ [S1, S3].
    c.  **Check Visibility:**
        *   If no intersection: The light is visible. Break loop [S1].
        *   If intersection with opaque surface ($material\_id \ge 0$): The light is blocked. Return 0 [S3].
        *   If intersection with index-matching surface ($material\_id < 0$): The ray passes through. Increment $n_{bounce}$. Check depth limit: if $bounces + n_{bounce} \ge max\_depth$, return 0 [S1]. Update shadow medium to the medium on the other side of the surface [S1]. Move $\mathbf{p}$ forward to intersection point [S1]. Continue loop [S3].

4.  **Compute Contribution:**
    If $T_{light} > 0$:
    a.  Evaluate phase function $f_p(\omega_o, \omega_i)$ where $\omega_i$ is direction to light [S2, unofficial][S4].
    b.  Compute geometry term $G = \frac{|\omega_i \cdot \mathbf{n}_{p'}|}{\|\mathbf{p} - \mathbf{p}'\|^2}$ [S1, S3].
    c.  Calculate NEE PDF in area measure: $p_{nee} = p_{light} \cdot p_{pos} \cdot \frac{\|\mathbf{p} - \mathbf{p}'\|^2}{|\omega_i \cdot \mathbf{n}_{p'}|}$ [S2, unofficial]. Note: $p_{pos}$ is the PDF of sampling point $\mathbf{p}'$ on the light surface [S2, unofficial].
    d.  Calculate Phase Function PDF for MIS: $p_{phase} = p_{sample\_phase}(f_p, \omega_o, \omega_i) \cdot G \cdot p_{trans\_dir}$ [S1, S3].
    e.  Compute raw contribution: $L_{raw} = T_{light} \cdot f_p \cdot L_e(\mathbf{p}') \cdot G$ [S1, S3].
    f.  Apply Multiple Importance Sampling (MIS) weight using power heuristic: $w = \frac{p_{nee}^2}{p_{nee}^2 + p_{phase}^2}$ [S1, S3].
    g.  Return $w \cdot \frac{L_{raw}}{p_{nee}}$ [S1, S3].

5.  **Return:**
    If loop terminates without visibility (blocked), return 0 [S1, S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def next_event_estimation(p, current_medium, wo, phase_function, light_sampler, scene, max_depth, bounces, sampler):
    # 1. Sample Light Source
    u1 = sampler.get_1d()
    sampled_light = light_sampler.sample(u1)
    if sampled_light is None:
        return 0.0
    u2 = sampler.get_2d()
    ls = sampled_light.sample_point(u2)
    if ls is None or ls.pdf == 0.0:
        return 0.0
    p_prime = ls.point
    L_e = ls.emission
    p_light_sel = sampled_light.probability
    p_pos = ls.pdf

    # 2. Initialize Shadow Ray State
    T_light = 1.0
    shadow_medium = current_medium
    shadow_bounces = 0
    p_trans_dir = 1.0

    # 3. Trace Shadow Ray Loop
    while True:
        ray_dir = normalize(p_prime - p)
        isect = scene.intersect(p, ray_dir)

        dist_to_light = length(p_prime - p)
        next_t = isect.t if isect else dist_to_light

        # Accumulate transmittance
        if shadow_medium is not None:
            transmittance_segment = exp(-shadow_medium.sigma_t * next_t)
            T_light *= transmittance_segment
            p_trans_dir *= transmittance_segment

        # Check visibility
        if isect is None:
            break  # Light is visible

        # Check opaque surface
        if isect.material_id >= 0:
            return 0.0  # Blocked

        # Handle index-matching surface
        shadow_bounces += 1
        if max_depth != -1 and bounces + shadow_bounces >= max_depth:
            return 0.0  # Max depth reached

        shadow_medium = isect.medium if isect.medium is not None else shadow_medium
        p = p + ray_dir * next_t

    # 4. Compute Contribution
    if T_light == 0.0:
        return 0.0

    wi = normalize(p_prime - p)
    f_p = phase_function.eval(wo, wi)

    n_light = ls.normal
    dist_vec = p_prime - p
    dist_sq = dot(dist_vec, dist_vec)
    cos_theta = abs(dot(wi, n_light))
    if cos_theta == 0.0:
        return 0.0
    G = cos_theta / dist_sq

    # NEE PDF in area measure
    p_nee = p_light_sel * p_pos * dist_sq / cos_theta

    # Phase Function PDF for MIS (converted to area measure)
    pdf_phase_sa = phase_function.pdf(wo, wi)
    p_phase = pdf_phase_sa * G * p_trans_dir

    # Raw contribution
    contrib = T_light * f_p * L_e * G

    # MIS weight (power heuristic)
    w = (p_nee * p_nee) / (p_nee * p_nee + p_phase * p_phase)

    return w * contrib / p_nee
```

## Subtopics

### Next-Hit Event Estimation with Importance Sampling
A strategy for sampling the boundary term of the differential path integral using pre-processed importance grids to handle sparse, high-frequency integrands [S5, unofficial]. It performs photon mapping from lights and importon mapping from the sensor to assign importance values to grid cells, then uses this spatial information to sample the edge (1D manifold) and complete the light path (2D manifold direction) [S5, unofficial]. The integral is transformed to primary sample space $\int_{[0,1)^3} F(u_1, u_2) du_2 du_1$ [S5, unofficial]. Pitfall: Grid resolution becomes impractically high for complicated scenes [S5, unofficial].

### Multiple Vertex Next Event Estimation
Proposed by Weber et al., this method connects a point to the light source with sub-paths generated by perturbation of seed paths from a path tracer, rather than single segment connections [S6]. It is intended for multiple scattering in high-order scattering homogeneous participating media and reduces noise in highly anisotropic, optically dense media [S6]. Pitfall: Unsuitable for participating media with boundaries [S6].

## Operating characteristics
*   **Time Complexity:** Adds one shadow ray trace per scattering event [S1]. Shadow ray cost depends on scene complexity and number of index-matching surfaces traversed [S3].
*   **Memory Complexity:** Minimal overhead; requires storing shadow ray state and transmittance accumulators [G].
*   **Performance:** Reduces computational cost for small light sources compared to pure phase function sampling [S1]. Performance degrades if many index-matching surfaces are present due to increased shadow ray bounces and depth checks [S1, S3].
*   **Strengths:** Accurate direct lighting in participating media; handles index-matching surfaces correctly [S1, S3].
*   **Limitations:** High variance if light sources are not sampled efficiently; requires robust handling of index-matching surfaces [S1, S3]. For highly anisotropic media, standard NEE may require additional techniques like MVNEE to capture forward-scattering glow [S6].

## Background
Originated as an extension to volumetric path tracing to address the inefficiency of phase function sampling for small light sources [S1]. The method was formalized in UCSD CSE 272 homework assignments by Tzu-Mao Li, introducing the change of variable from spherical to area measure for NEE in volumes [S1, S3]. It builds on the multiple scattering volume path tracer with phase function sampling [1043] [S1].

## Sources
[S1] PDF Volumetric Path Tracing - University of California, San Diego, https://cseweb.ucsd.edu/~tzli/cse272/wi2023/homework2.pdf, fetched 2026-10-30
[S2] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S3] Volumetric Path Tracing, https://cseweb.ucsd.edu/~tzli/cse272/wi2022/homework2.pdf, fetched 2026-10-30
[S4] 14.2 Volume Scattering Integrators, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators, fetched 2026-10-29
[S5] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
[S6] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
