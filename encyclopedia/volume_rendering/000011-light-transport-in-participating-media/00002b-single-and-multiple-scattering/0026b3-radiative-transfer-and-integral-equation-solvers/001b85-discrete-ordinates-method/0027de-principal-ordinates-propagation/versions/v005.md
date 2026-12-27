# Principal-Ordinates Propagation


## Overview
Principal-Ordinates Propagation (POP) is a deterministic finite-element method for real-time simulation of anisotropic light transport in heterogeneous participating media [S1]. It solves the problem of false scattering and ray effects inherent in previous finite-element methods by dynamically decomposing illumination into directional and point sources and propagating them in independent discrete domains aligned with principal light directions [S1]. Unlike its sibling [Direction Bin Method for Multiple Scattering](1690-direction-bin-method-for-multiple-scattering.md) which bins directions, POP uses a simple unimodal basis implicitly aligned with the principal ordinate to represent propagated radiance, avoiding the computational cost of general bases like spherical harmonics [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene geometry, medium properties (spatially varying scattering coefficient $\sigma_s$, absorption coefficient $\sigma_a$), light sources (distant/parallel or point), observer position $c$, number of principal ordinates $N$, grid resolution $R$, and number of propagation iterations $M$ [S1].
*   **Outputs:** Accumulated radiance field $L_{acc}$ at the observer position [S1].

**Data Structures:**
The method uses propagation grids. Two grids are maintained: the current state $L_m$ and the accumulated result $L_{acc}$ [S1].
*   **Propagation Grid Cell:** Stores per-cell:
    *   Radiance magnitude $L$ (scalar) [S1].
    *   HG anisotropy parameter $a$ (scalar, range $[-1, 1]$) [S1].
    *   Medium properties $\sigma_s, \sigma_a$ (scalars) [S1].
    *   Location $x$ (vector) [S1].
*   **Grid Types:**
    *   For distant (parallel) light: Rectilinear grids aligned with the principal direction $d$ [S1].
    *   For point light sources: Spherical grids centered around the source [S1].
*   **Typical Parameters:** Grid resolution $R$ is typically $20^3$ or $50^3$ [S1]. Number of principal ordinates is typically 64 or 125 [S1]. Number of iterations $M$ is typically 10 or 30 [S1]. Typical scattering coefficient $\sigma_s$ values are $2.9, 3.6, 4.2 \text{ m}^{-1}$ [S1]. Typical absorption coefficient $\sigma_a$ values are $3.4, 3.35, 3.4 \text{ m}^{-1}$ [S1].

**Formulas:**
*   **Henyey-Greenstein (HG) Cumulative Distribution Function:**
    $$ F_{hg}(\mu, g) = \frac{1-g}{4\pi g} \left( \frac{1}{1 + g - 2g\mu} - \frac{1}{1+g} \right) $$
    where $\mu$ is the cosine of the angle between the direction and the principal axis, and $g \in [0, 1]$ is the phase function scattering anisotropy [S1].
*   **Solid Angle Parametrization:**
    The solid angle $\Omega_{src \to dst}$ subtended by the destination cell relative to the source cell is approximated by $(\theta_1, \theta_2, |\phi_1 - \phi_2|)$ based on mutual positions [S1]:
    $$ (\theta_1, \theta_2, |\phi_1 - \phi_2|) = \begin{cases} (0, \pi/4, 2\pi) & \text{if } dst \text{ is in front of } src \\ (\pi/4, 3\pi/4, 2) & \text{if } dst \text{ is next to } src \\ (3\pi/4, \pi, 2\pi) & \text{if } dst \text{ is behind } src \end{cases} $$
*   **Transmittance:**
    Computed using the Beer-Lambert-Bouguer law with averaged $\sigma_a$ and distance $t$ between cells [S1].
*   **Radiance Contribution:**
    The radiance contribution $\Delta L_{src \to dst}$ from a source cell $src$ to a destination cell $dst$ is:
    $$ \Delta L_{src \to dst} = L_{src} \cdot T_{src \to dst} \cdot |\phi_1 - \phi_2| \cdot \left( F_{hg}(\cos \theta_1, a_{src}) - F_{hg}(\cos \theta_2, a_{src}) \right) $$
    [S1]
*   **Anisotropy Update:**
    The change in anisotropy $\Delta a_{src \to dst}$ is:
    $$ \Delta a_{src \to dst} = a_{src} \cdot g \cdot \sigma_s \cdot t $$
    [S1]
*   **Accumulation:**
    The accumulated radiance at cell $i$ for iteration $m+1$ is:
    $$ L_{acc,i}^{m+1} = L_{acc,i}^m + L_{m+1}(x_i, c - x_i) $$
    where $c$ is the observer position [S1].

**Algorithm Steps:**
1.  **Determine Principal Ordinates:** Identify $N$ principal directions for light sources [S1]. For distant light, these are the light direction [S1]. For point lights, directions radiate from the source [S1].
2.  **Initialize Grids:**
    *   Create propagation grids (rectilinear for distant, spherical for point) aligned with principal directions [S1].
    *   For each cell $i$, compute initial transmittance $T_i$ from the light entry point to $x_i$ along the principal direction using ray marching [S1].
    *   Set initial radiance $L_i = L_{in}(d) \cdot T_i$ [S1].
    *   Set initial anisotropy $a_i = 1$ (equivalent to a Dirac function in direction $d$) [S1].
3.  **Propagation Loop:** Repeat $M$ times:
    *   Create a temporary grid $L_{m+1}$ and anisotropy grid $a_{m+1}$ initialized to zero [S1].
    *   For each cell $dst$ in the grid:
        *   Initialize $L_{dst} = 0$ and $a_{dst} = 0$ [S1].
        *   For each of the six neighbors $src$:
            *   Compute transmittance $T_{src \to dst}$ [S1].
            *   Compute solid angle parameters $(\theta_1, \theta_2, |\phi_1 - \phi_2|)$ based on relative position [S1].
            *   Compute radiance contribution:
                $$ \Delta L_{src \to dst} = L_{src} \cdot T_{src \to dst} \cdot |\phi_1 - \phi_2| \cdot (F_{hg}(\cos \theta_1, a_{src}) - F_{hg}(\cos \theta_2, a_{src})) $$
            *   Compute anisotropy change:
                $$ \Delta a_{src \to dst} = a_{src} \cdot g \cdot \sigma_s \cdot t $$
            *   Accumulate radiance: $L_{dst} \leftarrow L_{dst} + \Delta L_{src \to dst}$ [S1].
            *   Accumulate anisotropy-weighted contribution: $a_{dst} \leftarrow a_{dst} + \Delta L_{src \to dst} \cdot \Delta a_{src \to dst}$ [S1].
        *   If $L_{dst} > 0$, compute new anisotropy: $a_{dst} \leftarrow a_{dst} / L_{dst}$ [S1].
        *   Clamp $a_{dst}$ to $[-1, 1]$ [S1].
        *   Store $L_{dst}$ in $L_{m+1}$ and $a_{dst}$ in $a_{m+1}$ [S1].
    *   Swap $L_m$ with $L_{m+1}$ and $a_m$ with $a_{m+1}$ [S1].
    *   Update accumulated radiance: $L_{acc,i} \leftarrow L_{acc,i} + L_m(x_i, c - x_i)$ for all cells $i$ [S1].
4.  **Rendering:** Use ray marching to integrate incoming radiance from $L_{acc}$ at the observer position $c$ [S1].

**Pitfalls:**
*   **Anisotropy Averaging:** Combining multiple HG distributions with different anisotropy values cannot generally be represented by a single HG distribution [S1]. The method uses a weighted arithmetic average, which is an approximation that preserves principal direction anisotropy well but may introduce errors in complex scattering scenarios [S1].

## Subtopics

### [Isotropic Residuum Propagation](4122-isotropic-residuum-propagation.md)
A secondary optimization stage within POP that switches to cheaper isotropic propagation once radiance anisotropy falls below a threshold, accelerating light transport in optically thick media.

## Operating characteristics
*   **Time Complexity:** Depends on the number of principal ordinates $N$, grid resolution $R$, and iterations $M$ [S1]. Typical frame breakdown for a complex scene: 5 ms importance propagation, 2 ms determining ordinates, 2 ms grid initialization, 12 ms propagation, 2 ms residuum propagation, 4 ms grid merging and upsampling, 5 ms ray-marching [S1].
*   **Memory Complexity:** Proportional to the number of cells in the propagation grids [S1]. Typical grid resolutions are $20^3$ or $50^3$ [S1].
*   **Measured Performance:** Renders dense smoke with strong multiple anisotropic scattering at 25 Hz on an NVidia GeForce GTX 770 without precomputations [S1]. Clouds with $g=0.96$ render at 35 Hz using 64 ordinates and $20^3$ grid resolution for each cloud, with 15 propagation iterations [S1].
*   **Strengths:** Real-time performance on modern GPUs; handles heterogeneous media and arbitrary scattering anisotropy without precomputation; reduces false scattering and ray effects compared to previous finite-element methods [S1].
*   **Limitations:** Biased method; requires recomputation on every observer position change; anisotropy averaging is an approximation; performance scales with the number of principal ordinates and grid resolution [S1].
*   **When to Use:** Real-time rendering of participating media with strong anisotropic scattering, such as smoke, clouds, or milk, where visual plausibility is prioritized over strict physical accuracy [S1].
*   **When Not to Use:** Offline rendering requiring high physical accuracy; scenes with very low scattering anisotropy where simpler methods may suffice; scenarios with extremely large optical thickness where even isotropic propagation may be costly [S1].

## Background
Principal-Ordinates Propagation was introduced by Elek et al. at the Karlsruhe Institute of Technology in 2014 [S1]. It addresses the challenges of efficient light transport simulation in participating media, particularly in heterogeneous media with significant multiple anisotropic scattering [S1]. The method builds on the Discrete Ordinates Method but improves upon it by using a dynamic decomposition of illumination and a simple unimodal basis for radiance representation [S1].

## Sources
[S1] Principal-Ordinates Propagation for Real-Time Rendering ..., https://cg.ivd.kit.edu/publications/2015/principal-ordinates/ElekCAG2014.pdf, fetched 2026-10-29
