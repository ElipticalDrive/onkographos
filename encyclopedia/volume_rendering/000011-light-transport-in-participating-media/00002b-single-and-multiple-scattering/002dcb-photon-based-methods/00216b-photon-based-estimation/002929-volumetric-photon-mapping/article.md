# Volumetric Photon Mapping

Also called: Photon Mapping in Participating Media

## Overview
Volumetric Photon Mapping (VPM) is a global illumination technique for participating media that simulates light transport by storing volumetric interactions as discrete photons and estimating density via kernel methods [S3]. It solves the problem of computing multiple scattering in complex volumes by separating direct illumination (single scattering) from indirect illumination (multiple scattering), where the latter is approximated by gathering nearby stored photon energy [S1]. Unlike surface-based photon mapping, VPM extends the photon tracing and density estimation pipeline into the volume, distinguishing it from its siblings by explicitly handling volumetric scattering events rather than just surface bounces [S1, S3].

## How it works
The method operates in two distinct phases: photon tracing (preprocessing) and radiance estimation (rendering) [G].

**Inputs and Outputs**
*   **Inputs:** Volume density field $\lambda_s(x)$, absorption coefficient $\lambda_a(x)$, phase function parameters (e.g., anisotropy $g$), light source positions and intensities, camera ray origin and direction [G].
*   **Outputs:** Final radiance $L(x_s, \omega_0)$ for each camera ray sample [G].

**Data Structures**
*   **Volume Texture (Photon Map):** Photons are stored in a 3D volume texture rather than a KD-tree to minimize storage space and accelerate gathering [S1]. Each stored photon entry contains:
    *   Position $(x, y, z)$
    *   Incidence direction (normalized vector) [S1]
    *   Power/Flux ($P$) [S1]
*   **Illumination Volumes:** Separate buffers may be used to store direct and indirect illumination components independently [S1].

**Numbered Steps**

1.  **Photon Emission:** Photons are emitted from light sources into the volume. To prevent wastage, photons are cast onto the volume’s boundary voxels [S1]. In GPU implementations, threads co-complete emission tasks using a shared counter to minimize idle time [S1].
2.  **Photon Tracing (Markov Random Walk):**
    *   Cast a ray from the light source.
    *   Check for intersection with scene geometry or volume boundaries [S7, unofficial].
    *   If inside the volume, divide the path into steps of constant size with jitter [S7, unofficial].
    *   For each step, determine interaction using the cumulative distribution function derived from the extinction coefficient [S7, unofficial].
    *   Upon interaction:
        *   Record the position, incidence direction, and incident energy (power) [S1].
        *   Determine fate (absorption or scattering) using Russian roulette. After three interactions, the ray has a 50% chance of termination [S7, unofficial].
        *   If scattered, sample a new direction using the phase function (e.g., Henyey-Greenstein) [S1][S7, unofficial].
        *   Store the photon interaction in the volume texture [S1].
3.  **Direct Illumination Calculation:**
    *   Calculate single-scattering radiance $L_{ss}$ independently. This is the reduced incident light undergoing its first scattering interaction [S1].
    *   Formula:
        $$ L_{ss}(x', \omega_0) = \int_{\Omega} s(x', \omega_i, \omega_0) L_i(x', \omega_i) d\omega_i $$
        where $\omega_i$ are directions on a local sphere at $x'$, $s$ is the material shading function, and $L_i$ is attenuated incident radiance [S1].
4.  **Indirect Illumination Estimation (Gathering):**
    *   During rendering, for a sample point $x'$ on the camera ray, estimate multiple-scattering radiance $L_{ms}$ by gathering contributions from stored photons [S1].
    *   The general estimator form (from parent article) is applied:
        $$ L_{ms}(x') \approx \frac{1}{V} \sum_{i=1}^{N} P_i K\left(\frac{\|x' - p_i\|}{r}\right) $$
    *   Specific implementation details vary:
        *   **Standard VPM:** Seek K-nearest neighbor photons within a spherical neighborhood [S1].
        *   **Screen-Space/Texture Method:** Use a novel screen-space density estimation method to accelerate computation, avoiding KD-tree searches [S1].
        *   **Beam Radiance Estimate (BRE):** Query all photons intersecting the camera ray line simultaneously using a 2D smoothing kernel perpendicular to the ray [S3].
5.  **Radiance Integration:**
    *   Combine direct and indirect components. The total scattered radiance is:
        $$ L_s(x', \omega_0) = L_{ss}(x', \omega_0) + L_{ms}(x', \omega_0) $$
    *   Compute the final radiance along the camera ray segment $[x_0, x_s]$ using ray casting (not ray marching, for efficiency in some implementations):
        $$ L(x_s, \omega_0) = L_0(x_0, \omega_0)T(x_0, x_s) + \int_{x_0}^{x_s} \left[ \lambda_a(x')L_e(x', \omega_0) + \lambda_s(x')L_s(x', \omega_0) \right] T(x', x_s) dx' $$
    *   For ultrasound rendering where emission is negligible ($L_e=0$):
        $$ L(x_s, \omega_0) = L_0(x_0, \omega_0)T(x_0, x_s) + \int_{x_0}^{x_s} \lambda_s(x')L_s(x', \omega_0)T(x', x_s) dx' $$
    *   Transmittance between samples $x_i$ and $x_j$ is:
        $$ T(x_i, x_j) = e^{-\int_{x_i}^{x_j} \tau_t dt} $$
        where $\tau_t$ is extinction [S1].

**Parameters**
*   **Anisotropy coefficient ($g$):** Controls scattering direction in the Henyey-Greenstein phase function $p(\theta) = \frac{1-g^2}{(1+g^2-2g\cos\theta)^{2/3}}$. $g \in [-1, 1]$ [S1].
*   **Exposure:** Luminance value assigned to each photon, influencing brightness. Typical tested values: 0.3 to 0.4 [S1].
*   **Number of Photons:** Controls realism vs. speed. Higher counts improve realism but reduce FPS. Large datasets require higher counts [S1].
*   **Samples:** Number of samples per ray. Fixed at 800 in tested datasets [S1].
*   **Search Radius ($r$):** Defines the kernel support volume for density estimation [G].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_interaction_distance(extinction_coeff):
    """Sample distance to next interaction using exponential CDF [G]."""
    return -math.log(1.0 - random.random()) / extinction_coeff

def heney_greenstein_phase(dir_in, g):
    """Sample scattering direction using Henyey-Greenstein phase function [S1]."""
    cos_theta = ((1 - g**2) / (1 - g + 2*g*random.random()))
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta**2))
    phi = 2.0 * math.pi * random.random()
    # Rotate dir_in by (sin_theta, phi) around an arbitrary perpendicular axis
    # Simplified for pseudocode: returns new direction vector
    return (sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta)

def russian_roulette(bounce, termination_prob=0.5):
    """Terminate ray based on bounce count [S7, unofficial]."""
    if bounce >= 2 and random.random() > termination_prob:
        return True
    return False

def kernel_gaussian(dist_sq, radius_sq):
    """Standard 3D Gaussian kernel for density estimation [G]."""
    if dist_sq >= radius_sq:
        return 0.0
    return math.exp(-dist_sq / radius_sq)

def trace_photons(light_sources, volume_extinction, volume_scattering, g, max_bounces=3):
    """Phase 1: Photon Tracing [S1][S7, unofficial]."""
    photon_map = []
    for light in light_sources:
        pos = light.origin
        direction = light.direction
        power = light.intensity
        
        for bounce in range(max_bounces):
            dist = sample_interaction_distance(volume_extinction)
            next_pos = (pos[0] + direction[0]*dist, 
                        pos[1] + direction[1]*dist, 
                        pos[2] + direction[2]*dist)
            
            # Store photon interaction [S1]
            photon_map.append({
                'pos': next_pos,
                'dir': direction,
                'power': power
            })
            
            # Russian roulette termination [S7, unofficial]
            if russian_roulette(bounce):
                break
                
            # Sample new direction [S1]
            new_dir = heney_greenstein_phase(direction, g)
            direction = new_dir
            
            # Attenuate power by scattering coefficient [G]
            power *= volume_scattering
            
            pos = next_pos
    return photon_map

def render_vpm(camera_ray, photon_map, exposure=0.4, collect_r=0.7):
    """Phase 2: Rendering with Screen-Space/Texture Gathering [S1]."""
    L_ss = 0.0 # Direct illumination calculated separately [S1]
    L_ms = 0.0
    radius_sq = collect_r * collect_r
    
    for sample_point in camera_ray.samples:
        # Gather nearby photons from volume texture [S1]
        for photon in photon_map:
            dx = sample_point[0] - photon['pos'][0]
            dy = sample_point[1] - photon['pos'][1]
            dz = sample_point[2] - photon['pos'][2]
            dist_sq = dx*dx + dy*dy + dz*dz
            
            if dist_sq < radius_sq:
                weight = kernel_gaussian(dist_sq, radius_sq)
                L_ms += photon['power'] * weight / exposure
                
    # Transmittance calculation [S1]
    T = math.exp(-camera_ray.extinction * camera_ray.length)
    L_total = (L_ss + L_ms) * T
    return L_total
```

**Pitfalls**
*   Speckle noise in ultrasound images degrades gradient-based normal calculation, making local illumination unreliable; VPM is less sensitive to this [S1].
*   Traditional KD-tree storage requires considerable space and makes gathering time-consuming; volume textures mitigate this but still demand significant VRAM [S1].
*   GPU thread scheduling overhead: creating a thread per photon causes idle time; co-completion via shared counters improves emission efficiency [S1].
*   Some unofficial implementations initialize the normal vector to zero, rendering normal-based weighting ineffective; weights are overwritten by power/num_vol instead [S5, unofficial].

## Subtopics

### [Beam Radiance Estimate](1283-beam-radiance-estimate.md)
The Beam Radiance Estimate (BRE) is a photon-based gathering technique that estimates accumulated in-scattered radiance along an entire camera ray in participating media, serving as the core query step for Volumetric Photon Mapping. Unlike conventional volumetric photon mapping, which estimates incident radiance at discrete points via spherical neighborhood queries, BRE queries all photons intersecting the ray line simultaneously and replaces Dirac delta and Heaviside functions with a 2D smoothing kernel perpendicular to the ray. This approach eliminates redundant photon gathering and noise associated with large step sizes in ray marching, concentrating computational effort only where photons intersect the viewing path.

### [Photon Emission and Storage](3880-photon-emission-and-storage.md)
Photon Emission and Storage is the preprocessing phase of Volumetric Photon Mapping that generates photon paths from light sources and records their interactions in spatial data structures. It solves the problem of approximating indirect illumination in participating media by storing photon energy in volume buffers (`vol_photons`) for volumetric scattering or direct visualization, in addition to surface storage. This implementation extends standard photon mapping by introducing a distinct "volume photon map" that stores photon interactions within the medium rather than on surfaces, distinguishing it from surface-based methods.

### [GPU Texture Photon Mapping](6658-gpu-texture-photon-mapping.md)
GPU Texture Photon Mapping is a photon-based estimation method that accelerates the photon gathering stage by storing photon collision information in GPU texture memory and utilizing hardware texture filtering to replace conventional KD-tree nearby-seeking. It is distinct from its siblings because it trades explicit spatial neighbor searching for the speed of texture interpolation, but it is limited to surface rendering and is not effective for volume rendering.

### [Progressive Photon Mapping](6672-progressive-photon-mapping.md)
Progressive Photon Mapping (PPM) is a volume rendering technique for participating media that produces unbiased renderings by iteratively refining radiance estimates through multiple passes. It distinguishes itself from standard photon mapping by continuously reducing both variance (noise) and bias (expected error) as the number of passes increases, allowing the solution of the full radiative transfer equation without simplifications like single-scattering assumptions.

### [Volumetric Photon Mapping with Radiance Transfer](6673-volumetric-photon-mapping-with-radiance-transfer.md)
Volumetric Photon Mapping with Radiance Transfer is a rendering technique that integrates volumetric photon mapping into a pre-designed radiance transfer procedure to achieve real-time, realistic volume rendering. It separates direct and indirect lighting computations and allows effective updates to the photon map when transfer functions change.

### Surface Photon Mapping
A method for estimating surface illumination by accumulating energy from photons stored on the same object surface, weighted by distance and surface normal alignment [S5, unofficial]. It initializes an energy accumulator and sets a search radius ($sqRadius = 0.7$) [S5, unofficial]. It iterates through photons for the object, calculating the distance from the query point $p$ to the photon position. If the distance is less than $sqRadius$, it calculates a weight as $\max(0.0, -\text{dot}(N, \text{photons}[id][i][1]))$, representing the cosine of the angle between the surface normal and photon direction [S5, unofficial]. This weight is multiplied by $(1.0 - \text{cur\_dist}) / \text{exposure}$ and added to the energy accumulator [S5, unofficial].

### Proposed Fetal Ultrasound Rendering Method
A rendering process for ultrasound data that renders direct and indirect lighting separately using a raycaster, with indirect illumination computed via VPM [S1]. Direct illumination is rendered separately [S1]. The rendering equation for ultrasound data (where emissions are not considered) is split into direct and indirect components: $L(x_{s},\omega _{0}) = L_{0}(x_{0},\omega _{0})T(x_{0},x_{s}) + \int _{x_{0}}^{x_{s}}\lambda _{s}(x^{\prime})L_{ss}(x^{\prime},\omega _{0})T(x^{\prime},x_{s})dx^{\'} + \int _{x_{0}}^{x_{s}}\lambda _{s}(x^{\prime})L_{ms}(x^{\prime},\omega _{0})T(x^{\prime},x_{s})dx^{\'}$ [S1]. A high dynamic range (HDR) technique is proposed to tackle the wide range of intensities resulting from varying lighting conditions [S1].

### Homogeneous RTE Approximation
For homogeneous media, the in-scattered radiance term in the RTE is approximated by summing contributions over discrete segments along the camera ray [S4]. The segment sample points are $x_0, ..., x_{s-1}$, where $x_0$ and $x_{s-1}$ are the first and last points within the medium, and $x_s$ is a surface point past the medium [S4].

### Reverse Photon Mapping
A modification to conventional photon mapping introduced by Havran et al. to speed up calculations at the last collection stage [S1].

### Hierarchical Photon Mapping
A method proposed by Spencer and Jones that increases illumination accuracy by passing photon energy layer-by-layer through a binary tree system [S1].

### Interactive Photon Map Update
A modification by Daniel et al. to produce interactive character for real-time realistic volume rendering, creating a data format for assessing scene areas affected by altering the transfer function to allow effective updates to the photon map [S1].

## Operating characteristics
*   **Time Complexity:** The photon tracing phase is $O(N_p \cdot B)$, where $N_p$ is the number of photons and $B$ is the average number of bounces [G]. The gathering phase depends on the spatial data structure: $O(N_p)$ for brute-force texture lookup or $O(\log N_p)$ for KD-tree/BVH searches [S1, S3].
*   **Memory Complexity:** Memory costly due to the requirement of a huge volumetric photon map, especially for large volumes [S3]. Storing photons in a volume texture reduces overhead compared to KD-trees but still requires significant VRAM for high-resolution volumes [S1].
*   **Measured Performance:** On an Intel E5 CPU with 8GB RAM and GPU acceleration, real-time performance (217-222 FPS) was achieved for fetal ultrasound datasets (resolutions ~200x200x200) with 800 samples and 17-26 photons [S1]. The method maintains real-time performance even when photon counts increase to ten million, provided GPU acceleration is used [S1].
*   **Strengths:** Simulates realistic global illumination effects (scattering) and provides more depth information than local illumination methods [S1]. Robust against speckle noise in ultrasound images, which degrades gradient-based normal calculations [S1].
*   **Limitations:** Requires GPU acceleration for real-time performance due to high photon counts [S1]. Insufficient photons on large volumes produce unrealistic results [S1]. Traditional KD-tree storage is time-consuming and space-intensive [S1].
*   **When to Use:** Real-time volume rendering of participating media where global illumination effects are critical, such as medical ultrasound [S1] or cloud rendering [S2].
*   **When Not to Use:** When memory is severely constrained and a huge volumetric photon map cannot be stored [S3].

## Background
Volumetric Photon Mapping was developed by Jensen and Christensen, who generalized the photon mapping algorithm from surface light travel to volume light transport [S3]. The method involves tracing light in the volume and storing each volumetric interaction as a photon, then gathering contributions during the rendering pass using density estimation with a 3D kernel [S3]. It is based on the common photon mapping algorithm developed by Jensen [S1]. Variations include the use of GPU textures for storage [S1], progressive updates for memory management [S3], and beam-based estimates for faster convergence [S3]. It is used in real-time volume rendering for 3D fetal ultrasound [S1] and interactive cloud rendering [S2].

## Sources
[S1] Real-time volume rendering for three-dimensional fetal ultrasound using volumetric photon mapping., https://doi.org/10.1186/s42492-024-00177-4, fetched 2026-10-26
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S3] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S4] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26
[S5] jacklv123/Volumetric-photon-mapping, https://github.com/jacklv123/Volumetric-photon-mapping, fetched 2026-10-27 (unofficial)
[S6] The Beam Radiance Estimate for Volumetric Photon Mapping, http://graphics.ucsd.edu/~henrik/papers/beam_radiance_estimate/, fetched 2026-10-30
[S7] CS348b Final Project - Rendering Underwater Scenes, http://www.graphics.stanford.edu/courses/cs348b-competition/cs348b-04/underwater/index.html, fetched 2026-10-30 (unofficial)
