# Homogeneous Medium Sampling

Also called: Homogeneous Volume Tracking, Tracking in Homogeneous Volumes

## Overview
Homogeneous Medium Sampling determines the distance to the next interaction (scattering or absorption) for a ray traversing a participating medium with constant optical properties [S1, S5, S6, unofficial]. It solves the problem of simulating light transport in uniform volumes by sampling the free-path length from the exponential distribution derived from Beer's law, allowing rays to bounce within the volume or exit to surface geometry [S1, unofficial][S3][S5, unofficial]. It differs from [Heterogeneous Medium Sampling](6654-heterogeneous-medium-sampling.md) by assuming spatially constant extinction coefficients, and from [Constant Distance Sampling](12250-constant-distance-sampling.md) by sampling interaction distances from the exact transmittance distribution rather than fixed intervals [S1, S5, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A ray $r$ with origin $o$, direction $\omega$ (normalized), and maximum distance $t_{max}$; the medium's absorption coefficient $\sigma_a$, scattering coefficient $\sigma_s$, and extinction coefficient $\sigma_t = \sigma_a + \sigma_s$; a random number generator or sampler providing uniform random values $\xi \sim U[0, 1]$ [S1, S5, unofficial][S7].
*   **Output:** A boolean indicating whether a medium interaction occurred; if true, a `MediumInteraction` structure containing the position, incoming direction, and phase function; a throughput weight (Spectrum) to update the path contribution [S7].

**Data Structures**
*   `MediumInteraction`: Contains position $p$, incoming direction $\omega_{in}$, pointer to the medium, and a phase function (e.g., Henyey-Greenstein) [S7].
*   `Spectrum`: Represents color channels (e.g., RGB). In spectral implementations, $\sigma_t$ and $\sigma_s$ are arrays of size $N$ (typically 3) [S7].

**Steps**
1.  **Compute Extinction:** Calculate the total extinction coefficient $\sigma_t = \sigma_a + \sigma_s$ [S5, S6, unofficial]. If spectral sampling is used, select a channel $c$ uniformly from $[0, N-1]$ [S7].
2.  **Sample Free Path:** Generate a uniform random number $\xi \in [0, 1]$ [S5, S6, unofficial]. Compute the sampled distance $d$ to the next interaction using the inverse cumulative distribution function (CDF) of the exponential distribution [S1, S5, unofficial]:
    $$ d = -\frac{\ln(1 - \xi)}{\sigma_t} $$
    For bounded segments (e.g., within a specific volume boundary $t_{max}$), the formula adjusts to:
    $$ t = -\frac{\ln(1 - \xi(1 - e^{-\sigma_t t_{max}}))}{\sigma_t} $$
    [S1, unofficial].
3.  **Check Boundary:** Compare the sampled distance $d$ (or parameter $t$ along the ray) with the distance to the nearest surface intersection $t_{hit}$ or the ray's maximum extent $t_{max}$ [S3][S5, unofficial].
    *   If $d \ge t_{hit}$ (or $t \ge t_{max}$), the ray exits the medium without interaction [S5, unofficial]. The probability of this event is $P(t \ge t_{hit}) = e^{-\sigma_t t_{hit}}$ [S3].
    *   If $d < t_{hit}$, a medium interaction occurs at $p = o + d \cdot \omega$ [S3][S5, unofficial].
4.  **Determine Interaction Type:** If an interaction occurs, decide between scattering and absorption using the single scattering albedo [S5, unofficial]:
    $$ p_{scatter} = \frac{\sigma_s}{\sigma_t} $$
    Generate another random number $\xi_{type} \in [0, 1]$ [S5, unofficial]. If $\xi_{type} < p_{scatter}$, the event is scattering; otherwise, it is absorption [S5, unofficial].
5.  **Handle Scattering:** If scattering:
    *   Sample a new outgoing direction $\omega_{out}$ using the medium's phase function (e.g., Henyey-Greenstein) [S5, S8, unofficial].
    *   Initialize the `MediumInteraction` with $p$, $-\omega$, and the phase function [S7].
    *   Compute the throughput weight. For spectral sampling, the PDF is the average over all channels:
        $$ \hat{p}_t(t) = \frac{1}{N} \sum_{i=1}^{N} \sigma_t^i e^{-\sigma_t^i t} $$
        The returned weight is:
        $$ \beta = \frac{T_r(t) \sigma_s}{\hat{p}_t(t)} $$
        where $T_r(t) = e^{-\sigma_t t}$ is the transmittance [S5, unofficial][S7].
6.  **Handle Absorption:** If absorption, terminate the ray path [S5, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class MediumInteraction:
    def __init__(self, position, incoming_direction, outgoing_direction):
        self.position = position
        self.incoming_direction = incoming_direction
        self.outgoing_direction = outgoing_direction

def sample_isotropic_phase(incoming_dir, sampler):
    # Standard isotropic phase function sampling [G]
    u1 = sampler.next_1d()
    u2 = sampler.next_1d()
    z = 2.0 * u1 - 1.0
    phi = 2.0 * math.pi * u2
    x = math.sqrt(1.0 - z * z) * math.cos(phi)
    y = math.sqrt(1.0 - z * z) * math.sin(phi)
    # Construct orthonormal basis with incoming_dir as Z-axis
    if abs(incoming_dir.z) < 0.9999:
        up = (0.0, 0.0, 1.0)
    else:
        up = (1.0, 0.0, 0.0)
    right = normalize(cross(incoming_dir, up))
    down = cross(right, incoming_dir)
    return normalize(right * x + down * y + incoming_dir * z)

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l)

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def sample_homogeneous_medium(ray_origin, ray_direction, ray_t_max, sigma_t, sigma_s, sampler):
    # 1. Sample bounded free path length using inverse CDF [S1, unofficial]
    u = sampler.next_1d()
    u = min(u, 1.0 - 1e-8)
    dist = -math.log(1.0 - u * (1.0 - math.exp(-sigma_t * ray_t_max))) / sigma_t

    # 2. Check boundary: if dist >= ray_t_max, ray exits without interaction [S3]
    if dist >= ray_t_max:
        # Surface hit: weight is transmittance / probability of no medium hit [S7]
        tr = math.exp(-sigma_t * ray_t_max)
        pdf_surface = tr
        return False, None, tr / pdf_surface

    # 3. Determine interaction type: scattering vs absorption [S5, unofficial]
    p_scatter = sigma_s / sigma_t
    u_type = sampler.next_1d()

    if u_type < p_scatter:
        # Scattering event
        pos = ray_origin + dist * ray_direction
        incoming_dir = tuple(-x for x in ray_direction)
        outgoing_dir = sample_isotropic_phase(incoming_dir, sampler)

        # Compute transmittance and PDF for the sampled distance [S1, unofficial]
        tr = math.exp(-sigma_t * dist)
        pdf_dist = (sigma_t * tr) / (1.0 - math.exp(-sigma_t * ray_t_max))

        # Throughput weight [S7]
        weight = (tr * sigma_s) / pdf_dist

        mi = MediumInteraction(pos, incoming_dir, outgoing_dir)
        return True, mi, weight
    else:
        # Absorption event: terminate ray [S5, unofficial]
        return False, None, 0.0
```

**Parameters**
*   $\sigma_a$: Absorption coefficient. Defines how much light is absorbed per unit distance [S5, unofficial].
*   $\sigma_s$: Scattering coefficient. Defines how much light is scattered per unit distance [S5, unofficial].
*   $g$: Henyey-Greenstein asymmetry parameter, ranging from -1 (backward) to 1 (forward), 0 is isotropic [S8, unofficial].

**Edge Cases and Pitfalls**
*   **Precision:** Ensure transmittance is positive to avoid negative colors and incorrect PDF scaling [S6, unofficial]. Use `max(1-u, epsilon)` to prevent `log(0)` [S4, unofficial].
*   **Boundary Handling:** If the sampled distance exceeds the ray's maximum extent, the algorithm must account for the surface interaction [S7]. The probability of hitting the surface is $e^{-\sigma_t t_{hit}}$ [S3].
*   **Anisotropy:** Highly anisotropic media ($g \approx 1$ or $g \approx -1$) require sampling high-frequency phase functions, leading to noisy results even with importance sampling [S2].
*   **Shadow Rays:** Shadow rays scattering in the medium are counted as blocked, providing an unbiased estimate of transmittance [S8, unofficial]. Ensure shadow rays are normalized before calculating self-hit offsets to prevent leakage artifacts [S8, unofficial].

## Subtopics

### [Free-path sampling](1844-free-path-sampling.md)
explicitly tracks stochastic flight distance through homogeneous media to handle volume interactions and surface hits within the same traversal logic. It differs from [Constant Distance Sampling](12250-constant-distance-sampling.md) by sampling from the exact transmittance distribution rather than fixed intervals, and from [Heterogeneous Medium Sampling](6654-heterogeneous-medium-sampling.md) by assuming uniform coefficients. Choose it when exact unbiased tracking in uniform volumes is required. [Free-path sampling](1844-free-path-sampling.md)

### [Majorant Iterator Ray Sampling](3075-majorant-iterator-ray-sampling.md)
handles variable density and null scattering using stack-allocated iterators, avoiding dynamic allocation overhead. It differs from generic free-path sampling by explicitly managing segment boundaries and transmittance accumulation across heterogeneous regions. Choose it when rendering complex scenes with mixed homogeneous and heterogeneous volumes without dynamic dispatch costs. [Majorant Iterator Ray Sampling](3075-majorant-iterator-ray-sampling.md)

### [Heterogeneous Medium Sampling](6654-heterogeneous-medium-sampling.md)
determines the distance to the next interaction in a participating medium where optical properties vary spatially, such as in a `GridDensityMedium`. It generalizes homogeneous sampling by integrating the spatially varying extinction coefficient $\sigma_t$ along the ray. Choose it when the medium density is not uniform, as regular tracking would be costly with many voxels. [Heterogeneous Medium Sampling](6654-heterogeneous-medium-sampling.md)

### [Constant Distance Sampling](12250-constant-distance-sampling.md)
advances light bundles in discrete steps of fixed length $\delta$, introducing deterministic bias for simplified traversal. It differs from [Free-path sampling](1844-free-path-sampling.md) by restricting scattering events to multiples of $\delta$, and from [Majorant Iterator Ray Sampling](3075-majorant-iterator-ray-sampling.md) by using a fixed step rather than a majorant-based rejection loop. Choose it when simplified storage and traversal logic outweigh the need for exact unbiased sampling. [Constant Distance Sampling](12250-constant-distance-sampling.md)

### [Homogeneous Emission + Absorption (Importance Sampling)](23693-homogeneous-emission-absorption-importance-sampling.md)
estimates radiance from emitting/absorbing media without scattering ($\sigma_s = 0$). It differs from [Free-path sampling](1844-free-path-sampling.md) by assuming no scattering events (single interaction only) and from [Constant Distance Sampling](12250-constant-distance-sampling.md) by using importance sampling with respect to the transmittance function. Choose it for dense media where variance reduction in emission/absorption line integrals is critical. [Homogeneous Emission + Absorption (Importance Sampling)](23693-homogeneous-emission-absorption-importance-sampling.md)

## Operating characteristics
*   **Time Complexity:** $O(1)$ per scattering event [G]. The cost is dominated by the phase function sampling and the number of scattering events, which can be high in dense media [S2].
*   **Memory Complexity:** $O(1)$, as no grid or acceleration structure is required for the medium itself [S5, unofficial].
*   **Performance:** Efficient for homogeneous volumes. However, for high-order scattering media, millions of scattering events may occur before a ray exits, leading to long render times [S2].
*   **Strengths:** Unbiased, simple to implement, exact for homogeneous media [S5, unofficial].
*   **Limitations:** Inefficient for highly scattering media due to the random walk length. Requires modification to handle spatially varying densities [G].

## Background
Homogeneous medium sampling formalizes the probabilistic tracking of light rays through uniform participating media within Monte Carlo path tracing [S3, S7]. It relies on Beer's law, which describes the exponential attenuation of light intensity as it travels through a medium [S5, unofficial]. The method serves as the core mechanism for sampling interaction points in uniform fog, smoke, or clouds, and is widely used in offline renderers and real-time engines for simulating atmospheric effects [S8, unofficial].

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S2] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S3] PDF Volumetric Path Tracing - University of California, San Diego, https://cseweb.ucsd.edu/~tzli/cse272/wi2023/homework2.pdf, fetched 2026-10-30
[S4] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S5] Volumetric Rendering using Path Tracing, https://zydak.github.io/Clouds/index.html, fetched 2026-10-27 (unofficial)
[S6] PDF Volumetric Path Tracing, https://jugoodma.github.io/docs/740-paper.pdf, fetched 2026-10-27 (unofficial)
[S7] Light Transport II: Volume Rendering / Sampling Volume Scattering, https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering.html, fetched 2026-10-28
[S8] Constant-density participating media (fog), https://github.com/adriendjn/mypbr/pull/4, fetched 2026-10-28 (unofficial)
