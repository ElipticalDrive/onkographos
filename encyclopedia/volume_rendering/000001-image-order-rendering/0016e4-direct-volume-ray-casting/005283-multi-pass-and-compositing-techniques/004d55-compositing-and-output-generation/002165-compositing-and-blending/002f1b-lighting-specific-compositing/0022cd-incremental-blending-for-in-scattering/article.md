# Incremental Blending for In-scattering
## Overview
Incremental Blending for In-scattering approximates light scattering in volume rendering by discretizing the scattering sphere into $J$ directions and accumulating the results via incremental blending [S1]. It computes the in-scattering contribution for each direction independently and blends them into a stored accumulator buffer [S1]. It adapts direct volume ray casting and compositing to handle in-scattering effects incrementally [S1].

## How it works
**Inputs:**
*   Volume dataset $V$.
*   Transfer function mapping density to color $c(s)$ and opacity $\alpha(s)$ [G].
*   Light source direction and intensity [G].
*   Number of scattering directions $J$ [S1].
*   Bias parameter $I_{bias} \in [0, 1]$ [S1].

**Outputs:**
*   Final in-scattering intensity buffer $I_{stored}$ [S1].

**Data Structures:**
*   $I_{stored}$: Accumulator buffer for in-scattering intensity. Initialized implicitly; for $j=1$, the blending formula yields $I_{blended} = I_{final}$, making prior initialization mathematically irrelevant [S1].
*   $I_{final}$: Temporary buffer storing the result of the current direction's integration [S1].
*   $g_k$: The emitted color term at sample $k$ [S1].

**Steps:**
1.  **Initialization:** Determine $J$ sampling directions by subdividing a tetrahedron, icosahedron, or octahedron [S1].
2.  **Direction Loop:** For each incremental update step $j$ from 1 to $J$:
    a.  **Ray Casting:** For each view ray, perform volume ray casting [S1]. At each sample point $s_k$ along the ray, compute the scattered intensity $I_s(s_k)$ for the current direction $j$ [G].
    b.  **Compute Emitted Term:** Calculate the emitted color term:
    $$g_k = (I_{bias} + (1 - I_{bias}) \cdot I_s(s_k)) \cdot c(s_k) \cdot \alpha(s_k)$$
    where $c(s_k)$ is the color from the transfer function, $\alpha(s_k)$ is the opacity, and $I_{bias}$ adjusts the minimum light level [S1].
    c.  **Integration:** Compute the intermediate intensity $I_{final}$ for the current direction by integrating $g_k$ along the ray using front-to-back compositing:
    $$I_{final} = \sum_{k=0}^n g_k \prod_{p=0}^{k-1} (1 - \alpha(s_p))$$
    where $n$ is the upper limit of the summation index in the Riemann sum discretization of the ray casting integral [S1].
    d.  **Incremental Blend:** Blend the newly computed $I_{final}$ with the previously stored intensity $I_{stored}$:
    $$I_{blended} = \frac{1}{j} \cdot I_{final} + \left(1 - \frac{1}{j}\right) \cdot I_{stored}$$
    where $I_{blended}$ is the new value to store [S1].
    e.  **Store:** Update $I_{stored} \leftarrow I_{blended}$ [S1].
3.  **Final Output:** After all $J$ directions are processed, $I_{stored}$ contains the approximated in-scattering contribution [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def incremental_blending_in_scattering(J, I_bias, volume_data):
    # Initialize stored intensity buffer to zero
    I_stored = [0.0] * volume_data.size
    # Directions determined by subdividing a tetrahedron, icosahedron, or octahedron [G]
    directions = generate_tessellated_directions(J)
    for j, dir in enumerate(directions, start=1):
        I_final = [0.0] * volume_data.size
        for ray in volume_data.rays:
            transmittance = 1.0
            for sample in ray.samples:
                # Compute scattered intensity I_s for current direction [G]
                I_s = compute_scattered_intensity(sample, dir)
                c, alpha = sample.color, sample.opacity
                # Compute emitted color term g_k
                g_k = (I_bias + (1.0 - I_bias) * I_s) * c * alpha
                # Front-to-back compositing for this direction
                I_final[ray.pixel] += transmittance * g_k
                transmittance *= (1.0 - alpha)
        # Incremental blend with previously stored intensity
        for idx in range(len(I_stored)):
            I_stored[idx] = (1.0 / j) * I_final[idx] + (1.0 - 1.0 / j) * I_stored[idx]
    return I_stored

def generate_tessellated_directions(J):
    # Subdivide a tetrahedron, icosahedron, or octahedron to level yielding J rays [G]
    return [normalize(vec3(x, y, z)) for x, y, z in tessellate_polyhedron(J)]

def compute_scattered_intensity(sample, dir):
    # Standard scattering model for direction [G]
    return max(0.0, dot(sample.normal, dir))
```

**Parameters:**
*   $J$: Number of scattering directions [S1].
*   $I_{bias}$: Minimum light level parameter in range $[0, 1]$; default behavior assumes a white light source [S1].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** The method requires storing intermediate volumes ($\alpha \cdot l_p$, $\alpha \cdot g$, $I_{final}$) for each voxel, which can be significant for large volumes (e.g., $512^3$) [S1]. The sources note that the resolution of the scattering volume (SVR) can be reduced to address this storage requirement [S1].
*   **Light Source Color:** The base equations assume a white light source; extension to colored light requires modifying the $I_s(s_k)$ calculation [S1].

## Subtopics

### [Incremental Lighting for In-Scattering](3401-incremental-lighting-for-in-scattering.md)
Incremental Lighting for In-Scattering is a method for approximating light scattering (translucency) in volume rendering by propagating and blurring indirect lighting components from slice to slice, considering only incoming light within a cone in the direction of the light source. It extends incremental blending by introducing indirect attenuation parameters and a dedicated light buffer for scattering propagation. It differs from full scattering models by ignoring back-scattering during the intensity transport phase, which simplifies the hardware implementation at the cost of accuracy in dense, deep regions of the volume.

### [Hardware Blending Recurrence Evaluation](5317-hardware-blending-recurrence-evaluation.md)
Hardware Blending Recurrence Evaluation is a technique for evaluating the multiple forward scattering recurrence $I_k = g_{k-1} + T_{k-1} I_{k-1}$ by mapping the mathematical operation to GPU hardware blending and pixel read-back operations. It computes the incident light on each particle in a participating medium by using the frame buffer as an accumulator. It differs from [Incremental Lighting for In-Scattering](3401-incremental-lighting-for-in-scattering.md) by explicitly reading back pixel values to resolve the recurrence dependency.

### Volume Ray Casting with In-scattering
Volume Ray Casting with In-scattering is a specific application of the incremental blending method where the in-scattering term $g_k$ is computed directly during the ray casting pass [S1]. The final eye color $I_{eye}$ is computed as:
$$I_{eye} = \sum_{k=0}^n g_k \prod_{p=0}^{k-1} (1 - \alpha(s_p))$$
where $g_k$ is the emitted color at sample $k$, $\alpha(s_p)$ is opacity, and $n$ is the upper limit of the summation index in the Riemann sum discretization [S1]. The term $g_k$ is defined as:
$$g_k = (I_{bias} + (1 - I_{bias}) \cdot I_s(s_k)) \cdot c(s_k) \cdot \alpha(s_k)$$
where $I_{bias}$ is the minimum light level, $I_s(s_k)$ is the scattered intensity, and $c(s_k)$ is the color from the transfer function [S1]. The bias parameter $I_{bias}$ is in the range $[0..1]$ and adjusts the minimum light level, with default behavior assuming a white light source [S1].

### Incremental Integration for Epipolar Rendering
Incremental Integration for Epipolar Rendering computes volumetric shadows and scattering by sweeping over view rays $\beta$ from the light away [S2]. It maintains an incremental function $b[\gamma]$ storing $\Gamma(\gamma)V(\gamma, \beta)$ [S2]. Initially $\beta=0$ and $b[\gamma]=\Gamma(\gamma)$ [S2]. When stepping to a new $\beta$, $b[\gamma]$ is set to 0 for all light rays $\gamma$ where $S[\gamma]=\beta$ (light rays terminating at the current view ray) [S2]. The integral is $B(\beta) \sum_{\gamma<D[\beta]} b[\gamma]$ [S2]. The intensity $I[\beta]$ is computed as:
$$I[\beta] = \sum_{\substack{\gamma < D[\beta] \\ S[\gamma] > \beta}} I(\gamma, \beta) V(\gamma, \beta) = \sum_{S[\gamma] > \beta} I(\gamma, \beta)$$
where $D[\beta]$ is the view ray length from the rectified depth map, $S[\gamma]$ is the blocker distance from the rectified shadow map, $I(\gamma, \beta)$ contains scattering terms excluding visibility, and $V(\gamma, \beta)$ is visibility (1 if $S[\gamma] > \beta$, 0 otherwise) [S2]. A pitfall of naive incremental summation is that it still requires iterating over all $\gamma$ for each $\beta$, resulting in $O(srd)$ complexity, same as brute force ray marching [S2].

## Operating characteristics
*   **Time Complexity:** The method requires $J$ passes over the volume, one per scattering direction [S1].
*   **Memory Complexity:** The method requires storage for intermediate volumes ($\alpha \cdot l_p$, $\alpha \cdot g$, $I_{final}$), which can be significant. For a $512^3$ volume, three additional $512^3$ volumes may be needed [S1]. The sources note that the resolution of the scattering volume (SVR) can be reduced to address this storage requirement [S1].
*   **Strengths:** It allows for the approximation of in-scattering in a single-pass pipeline without requiring complex global illumination algorithms [S1].
*   **Limitations:** The accuracy depends on the number of directions $J$ [S1]. Memory usage can be high for large volumes [S1].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method was introduced in "Interactive Global Light Propagation in Direct Volume Rendering using Local Piecewise Integration" [S1]. The approach was developed to address the computational cost of global illumination in volume rendering, providing a practical approximation for real-time applications [S1].

## Sources
[S1] Interactive Global Light Propagation in Direct Volume Rendering using Local Piecewise Integration, https://doi.org/10.2312/vg/vg-pbg08/105-112, fetched 2026-10-26
[S2] A hierarchical volumetric shadow algorithm for single scattering, https://doi.org/10.1145/1866158.1866200, fetched 2026-11-03
