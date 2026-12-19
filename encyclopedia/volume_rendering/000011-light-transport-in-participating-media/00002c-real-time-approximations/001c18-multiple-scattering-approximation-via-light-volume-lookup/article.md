# Multiple Scattering Approximation via Light Volume Lookup

Also called: Multiple Scattering Rendering, Rendering Algorithm with Light Volume Lookup, Two-Segment Path Approximation

## Overview
This method approximates the curved light path in participating media using two linear segments (camera to point, point to light) and uses a precomputed light volume pyramid to lookup blurred radiance, applying attenuation and phase function weights [S2, unofficial]. It solves the computational cost of integrating the full radiative transfer equation for multiple scattering by exploiting the observation that multiple scattering primarily causes spatial blurring and attenuation [S1][S2, unofficial]. Unlike [Spherical Harmonic Volumetric Visibility](1225-spherical-harmonic-volumetric-visibility.md) which compresses directional data, or [Voxel Cone Tracing](4558-voxel-cone-tracing.md) which traces cones, this method relies on a hierarchical lookup of precomputed light attenuation combined with an analytical blur width model [S1][S2, unofficial].

## How it works
**Inputs:** Density volume $\rho(x)$, absorption cross-section $C_{abs}$, scattering cross-section $C_{sca}$, light source positions and intensities, viewing ray parameters [S1][S2, unofficial].
**Outputs:** Accumulated multiple scattering radiance $L_{total}$ [S1][S2, unofficial].

**Data Structures:**
1.  **Density Volume:** 3D grid storing $\rho(x)$ [S1].
2.  **Light Volume Pyramid:** Hierarchical 3D texture (mipmap-like) storing attenuated light intensity $L_i$ for each light source [S1][S2, unofficial]. Level 0 stores full-resolution attenuated light; subsequent levels store downsampled and Gaussian-blurred versions [S2, unofficial].
3.  **Precomputed Light Path Data (Optional for Inhomogeneous Media):** Stores $\ell_2^2$ (square of scattering number for the light segment) to avoid runtime integration [S1].

**Parameters:**
*   $\alpha = \frac{1}{4}(1-g)$, where $g$ is the asymmetry factor [S2, unofficial].
*   $\sigma$: Standard deviation of Gaussian filter during pyramid construction, chosen to cover expected blur widths [S2, unofficial].
*   $N$: Precomputed normalization constant for the multiple scattering phase function [S2, unofficial].
*   $\langle \theta^2 \rangle$: Mean squared scattering angle [S2, unofficial].
*   $c$: Extinction coefficient [S1].

**Steps:**

1.  **Preprocessing (Light Volume Construction):**
    For each light source $S$:
    a.  Compute Attenuated Light Volume: For each voxel $x_i$, compute transmittance $T = \exp(-c \cdot \text{Distance}(x_i, x_{light}))$ and store $L_i = T \cdot \text{LightIntensity}(S)$ [S2, unofficial].
    b.  Build Volume Pyramid: Iterate levels $l$ from 1 to $\log_2(\text{size})$ [S2, unofficial]. Resample level $l-1$ to half size and apply Gaussian filter with width $\sigma$ [S2, unofficial].

2.  **Rendering (Per Sampling Point $\mathbf{x}_i$):**
    a.  Compute distances: $s_1 = \text{Distance}(\mathbf{x}_i, \mathbf{x}_{\text{camera}})$ and $s_2 = \text{Distance}(\mathbf{x}_i, \mathbf{x}_{\text{light}})$ [S2, unofficial].
    b.  Compute total path length: $S = s_1 + s_2$ [S2, unofficial].
    c.  Compute scattering number for camera segment: $d\ell = \text{Distance}(\mathbf{x}_i, \mathbf{x}_{i-1}) \cdot b$ and update $\ell_1 = \ell_1 + d\ell$ [S2, unofficial].
    d.  Compute scattering number $\ell_2$ for light segment (precomputed or looked up) [S2, unofficial].
    e.  Compute total scattering number: $\ell = \ell_1 + \ell_2$ [S2, unofficial].
    f.  Compute blur width:
        $$ w = \sqrt{\frac{\langle \theta^2 \rangle \ell S^2}{24(1 + \langle \theta^2 \rangle (a/b)\ell^2/12)}} $$
        where $\langle \theta^2 \rangle$ is the mean squared scattering angle [S2, unofficial].
    g.  Lookup radiance: $L = \text{Lookup}(\mathbf{x}_i, \text{LV}, w)$, retrieving precomputed attenuated radiance from the light volume pyramid at blurring level $w$ [S2, unofficial].
    h.  Compute scattering angle: $\theta = \arccos(\vec{\omega} \cdot \vec{\omega}')$ [S2, unofficial].
    i.  Compute multiply-scattered phase function: $P = P_{MS}(\theta, \ell)$ [S2, unofficial].
    j.  Compute path curvature weight: $C = \alpha \cdot \theta^2 / \ell$ [S2, unofficial].
    k.  Compute total weight: $\text{weight} = \exp(-(c/b)\ell) \cdot \exp(-C) \cdot P$ [S2, unofficial].
    l.  Add contribution: $L_{total} = L_{total} + L \cdot \text{weight}$ [S2, unofficial].

3.  **Next Sampling Point:**
    Project the blur width $w$ onto the viewing ray to determine the next sampling point, avoiding double-counting [S2, unofficial]. Step size increases progressively as blur width increases with distance [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multiple_scattering(light_volume_pyramid, density_volume, light_source, camera_pos, view_ray_dir, initial_step_size, theta_sq_mean, c, g, N, Cabs, Csca):
    alpha = 0.25 * (1.0 - g)
    L_total = 0.0
    l1 = 0.0
    prev_pos = camera_pos
    current_pos = camera_pos + initial_step_size * view_ray_dir

    while not is_outside_volume(current_pos):
        s1 = distance(current_pos, camera_pos)
        s2 = distance(current_pos, light_source.pos)
        S = s1 + s2

        dist_step = distance(current_pos, prev_pos)
        rho = density_volume.sample(current_pos)
        a = Cabs * rho
        b = Csca * rho

        l1 += dist_step * b
        l2 = light_volume_pyramid.get_scattering_number(current_pos, light_source)
        l = l1 + l2

        numerator = theta_sq_mean * l * S * S
        denominator = 24.0 * (1.0 + theta_sq_mean * (a / b) * l * l / 12.0)
        w = sqrt(numerator / denominator)

        L = light_volume_pyramid.lookup(current_pos, w)

        vec_to_cam = camera_pos - current_pos
        if length(vec_to_cam) < 1e-6:
            omega = view_ray_dir
        else:
            omega = normalize(vec_to_cam)
        omega_prime = normalize(light_source.pos - current_pos)

        theta = acos(dot(omega, omega_prime))
        phase_arg = theta / sqrt(l / (1.0 - exp(-l)))
        # Evaluate phase function P (e.g., Henyey-Greenstein) [G]
        P = N * phase_function(phase_arg)
        C = alpha * theta * theta / l
        weight = exp(-(c / b) * l) * exp(-C) * P

        L_total += L * weight

        prev_pos = current_pos
        current_pos = current_pos + w * view_ray_dir

    return L_total
```

**Pitfalls:**
*   For inhomogeneous media, the optical thickness varies spatially. Computing $\ell$ along the path during rendering is expensive, requiring precomputation of $\ell_2^2$ [S1].
*   Precomputing the light attenuation volume for each light source becomes expensive for a large number of light sources [S1].
*   The method considers only the overall statistics of the phase function, not its particular shape, leading to quantitative differences with Monte Carlo simulations [S1].
*   Moderate overlap between sampling points may occur. This can be controlled by increasing the step size if it presents a problem [S2, unofficial].

## Subtopics

### [Beam Spreading Width Model](1193-beam-spreading-width-model.md)
The Beam Spreading Width Model provides a closed-form analytical expression for the spatial width $w$ of a collimated light beam as it propagates through a participating medium, approximating the spatial blurring effects caused by multiple scattering. It is used to efficiently compute the spatial extent of the light beam for use in light volume lookups, avoiding the complexity of rigorous path integration frameworks. Unlike its sibling [Variation Along and Across Light Rays (SVD Approximation)](6391-variation-along-and-across-light-rays-svd-approximation.md) which models directional variations, this model assumes a Gaussian distribution of scattering paths and does not explicitly account for angular blur.

### [PSF-based Multiple Scattering Rendering](1297-psf-based-multiple-scattering-rendering.md)
PSF-based Multiple Scattering Rendering approximates light transport in participating media by modeling multiple scattering as a spatial convolution of incident illumination with a Point Spread Function (PSF). It solves the problem of expensive direct simulation of multiple scattering by exploiting the qualitative observation that multiple scattering causes blurring and attenuation of the incident radiance distribution. Unlike diffusion approximations which are limited to optically dense, homogeneous media with uniform angular distribution, this method handles spatially varying general materials and highly directional effects. It differs from its sibling [Beam Spreading Width Model](1193-beam-spreading-width-model.md) by explicitly deriving the PSF from path integration analysis to filter screen-space images, and from [In-Scattering Approximation](2215-in-scattering-approximation.md) by treating the entire light transport as a preprocessed convolution operation.

### [In-Scattering Approximation](2215-in-scattering-approximation.md)
In-Scattering Approximation is a real-time technique for estimating the contribution of multiple scattering in participating media, specifically treating the scattered portion of direct global light as an emittance source to capture short-range scattering effects. It solves the computational cost of integrating the full radiative transfer equation by approximating the in-scattering integral using either a discretized directional sum or a cheap analytical decay function. This method provides an immediate, low-cost approximation that brightens the inner parts of volumes like clouds while maintaining performance suitable for interactive frame rates, as direct lighting is significantly stronger than multiple scattering.

### [One-pass Spectral Rendering Integral](5265-one-pass-spectral-rendering-integral.md)
The One-pass Spectral Rendering Integral is a real-time approximation for light transport in participating media that generalizes the RGB color model to arbitrary spectral bands. It solves the problem of interactive rendering with spectral accuracy by simplifying the multiple scattering model: it removes global illumination elements, assigns a constant volumetric shadow ratio of 1, and factors the illumination term out of the integral. This allows for post-illumination with different light sources, enabling users to emphasize or merge structures by varying spectral light intensities. It builds on [Multiple Scattering Approximation via Light Volume Lookup](1188-multiple-scattering-approximation-via-light-volume-lookup.md) but operates in spectral space rather than RGB, distinguishing it from RGB-based Fourier series approaches like [Kaneda et al.](1297-psf-based-multiple-scattering-rendering.md).

### [Variation Along and Across Light Rays (SVD Approximation)](6391-variation-along-and-across-light-rays-svd-approximation.md)
This method approximates the view-independent part of the multiple scattering integrand, $I(\gamma, \beta)$, as a low-rank sum of outer products using Singular Value Decomposition (SVD). It enables efficient integration by decomposing the 2D integrand into functions constant along the light ray direction ($\gamma$) and the view ray direction ($\beta$). This allows the use of a partial sum tree to accumulate terms along $\gamma$ independently, reducing the computational complexity from per-pixel to per-slice processing. It builds on [Multiple Scattering Approximation via Light Volume Lookup](1188-multiple-scattering-approximation-via-light-volume-lookup.md) [G].

### [Asymmetric Lobe Approximation](8359-asymmetric-lobe-approximation.md)
Asymmetric Lobe Approximation is a method for accelerating multiple scattering calculations in participating media by replacing full spherical coordinate lobes with asymmetric lobes. It reduces the computational cost of evaluating full angular scattering distributions by focusing on the dominant multiple scattering component, which is less sensitive to angular precision than double scattering. It differs from sibling methods like [Beam Spreading Width Model](1193-beam-spreading-width-model.md) and [PSF-based Multiple Scattering Rendering](1297-psf-based-multiple-scattering-rendering.md) by explicitly simplifying the angular representation of the scattering lobe itself rather than just the spatial spread or point spread function.

### [MIP map filtering for multiple scattering](9075-mip-map-filtering-for-multiple-scattering.md)
This method efficiently approximates multiple-scattering light transport in non-homogeneous, analytically integrable participating media by applying Gaussian blurring via MIP maps. It solves the high computational cost of neighborhood filtering in screen-space rendering, enabling real-time performance on GPUs by reducing time complexity from $O(n^4)$ to $O(n^2 \log_2 n)$. Unlike naive gathering which iterates over a fixed neighborhood for every pixel, this approach leverages hierarchical image representations to accumulate contributions across scales.

### [Multiple Scattering Table Representation](15841-multiple-scattering-table-representation.md)
This method stores precomputed double and multiple scattering radiance in a regularly sampled 4D structure to serve as an intermediate representation for neural network-based light transport. It solves the problem of expensive per-sample neural network queries by allowing fast table lookups and accumulation.

### Hybrid Shadowing
A method to handle shadows cast by objects through a medium using a 2D shadow map for single scattering and ignoring objects in multiple scattering (relying on LightImage/LightVolume) [S3]. Objects are ignored during the generation of the light volume [S3]. In the single scattering pass, radiance is scaled by the result of a shadow map lookup [S3]. For multiple scattering, objects inside the medium are ignored, relying on LightImage and light volume which do not account for internal occlusion [S3]. For large objects embedded in the medium (e.g., a wall), split the media into several separate volumes so the object is outside each volume [S3]. Unlike setting light values very large for occluded voxels (which causes low-resolution artifacts), this method uses a 2D shadow map for high-quality single scattering shadows [S3].

### Collector Area Approximation for Multiple Scattering
Algorithm for interactive, multiple anisotropic light scattering computation in clouds, approximating light transport between an initial receiving point on a flat surface and any point inside the volume using collector area [S4]. Collector area is defined as the piece of the surface that receives a very large percentage of light from the source [S4]. The collector area is determined iteratively as a function of the rendered point [S4]. The method is implemented on the GPU using shaders with several orders of Mie scattering [S4].

### Light Volume Pyramid Preprocessing
A precomputation step that computes attenuated light for each light source and stores it in a hierarchical volume (pyramid) to allow efficient lookup of blurred radiance during rendering [S2, unofficial]. For each voxel $x_i$, compute transmittance $T = \exp(-c \cdot \text{Distance}(x_i, x_{light}))$ and store $L_i = T \cdot \text{LightIntensity}(S)$ in voxel $x_i$ [S2, unofficial]. Build the volume pyramid by iterating through levels $l$ from 1 to $\log_2(size)$ [S2, unofficial]. Resample level $l-1$ to half the size and apply a Gaussian filter with width $\sigma$ to the downsampled volume [S2, unofficial]. $\sigma$ is chosen based on optical properties to cover expected blur widths [S2, unofficial]. Creation of the light pyramid for a $128^3$ voxel volume takes under 10 seconds [S2, unofficial].

## Operating characteristics
**Time Complexity:** Rendering time is significantly faster than Monte Carlo methods [S1]. For a $800 \times 800$ resolution scene with 9 samples per pixel, the method took about 30 minutes on a 1 GHz Powerbook G4, compared to almost 12 hours for Monte Carlo [S1]. For a rising smoke image, it took approximately 10 minutes compared to 3 hours for Monte Carlo [S1]. Single scattering computation dominates rendering time for inhomogeneous media because it requires smaller step sizes to resolve fine features, while multiple scattering uses progressively larger step sizes [S1].

**Memory Complexity:** Storage requirements include 8 MB for the density volume grid ($128^3$ voxels), 32 MB for the light volume pyramid, and an additional 8 MB for precomputed light path data for inhomogeneous media [S1]. This is higher than Monte Carlo methods which required only 8 MB [S1].

**Strengths:** Captures qualitative features of multiple scattering (blurring, glow) efficiently [S1]. Handles inhomogeneous media with precomputed light volumes [S1]. Real-time potential with optimizations (e.g., MIP map filtering, hybrid shadowing) [S1][S3].

**Limitations:** Approximates curved paths with linear segments, leading to quantitative differences with Monte Carlo [S1]. Considers only overall statistics of the phase function, not its particular shape [S1]. Precomputing light attenuation for many light sources is expensive [S1]. Moderate overlap between sampling points may occur, controllable by increasing step size [S2, unofficial].

**When to use:** When real-time or near-real-time rendering of multiple scattering effects is needed, and qualitative accuracy is sufficient [S1][S2, unofficial]. Suitable for smoke, clouds, and fog [S1][S2, unofficial].

**When not to use:** When high quantitative accuracy is required, or when the scene has a very large number of dynamic light sources making precomputation prohibitive [S1][S2, unofficial].

## Background
Originated in the paper "Practical Rendering of Multiple Scattering Effects in Participating Media" by Premože et al. (2004) [S1][S2, unofficial]. The method was used to render rising smoke and inhomogeneous participating media in a Cornell box [S1]. It builds on the observation that multiple scattering causes spatial blurring, allowing the use of precomputed light volumes and analytical blur models to approximate the effect efficiently [S1][S2, unofficial].

## Sources
[S1] Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S2] Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
[S3] A lighting model for general participating media, https://doi.org/10.1145/1053427.1053446, fetched 2026-11-02
[S4] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
