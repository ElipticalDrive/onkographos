# Instant Radiosity / Virtual Point Lights (VPLs)

Also called: IRT, Instant Radiosity, インスタント・グローバルイルミネーション

## Overview
Instant Radiosity (IRT), also known as Virtual Point Lights (VPLs), is a method for computing indirect illumination that approximates the global illumination solution by treating stored photons as discrete light sources [S1]. Unlike density estimation methods that smooth photon contributions over a neighborhood, IRT performs a gathering pass where each shading point explicitly queries the visibility and radiance of every VPL [S1]. This approach significantly reduces the sample count required for indirect illumination compared to density estimation but introduces singularity artifacts due to the point-source approximation [S1].

## How it works
The method consists of two distinct passes: a lighting pass to generate VPLs and a rendering pass to gather their contributions [S1].

### Inputs and Outputs
- **Inputs**: Scene geometry, light source definitions, and material properties (BRDF) [G].
- **Outputs**: Final image with indirect illumination [G].

### Data Structures
- **VPL List**: A list of virtual point lights. Each VPL stores:
  - Position $\mathbf{p}_v$ (3D vector) [G].
  - Radiant power or flux $\Phi_v$ (scalar) [G].
  - Emission direction (optional; often assumed isotropic or derived from the incident photon direction) [G].

### Steps
1. **Lighting Pass**: Shoot photons from light sources into the scene, similar to the first pass of photon mapping [S1]. Treat every photon as a virtual point light that emits light into the scene [S1].
2. **VPL Selection**: Select a subset of photons to become VPLs. The number of VPLs is much fewer than the number of photons because visibility computation is required for VPLs [S1].
3. **Rendering Pass**: For each shading point $\mathbf{x}$, gather contributions from the VPLs [S1]. For each VPL $v$:
   - Compute the vector $\mathbf{d}_v = \mathbf{p}_v - \mathbf{x}$ and distance $r_v = \|\mathbf{d}_v\|$ [G].
   - Perform a visibility test (shadow ray) from $\mathbf{x}$ to $\mathbf{p}_v$ to determine occlusion [S1].
   - If visible, compute the irradiance contribution $E_v$ and accumulate the reflected radiance using the surface BRDF $f_r$:
     $$ E_v = \frac{\Phi_v}{4 \pi r_v^2} \cos \theta_v $$
     $$ L_r(\mathbf{x}, \omega_o) = \sum_{v \in \text{visible}} f_r(\omega_v, \omega_o) E_v $$
     where $\Phi_v$ is the VPL power, $r_v$ is the distance to the VPL, $\theta_v$ is the angle between the surface normal and the direction to the VPL, $\omega_v$ is the direction from $\mathbf{x}$ to $\mathbf{p}_v$, and $\omega_o$ is the view direction [G]. The irradiance at any given surface point is approximated by the sum of the contributions from all power of each point light [S2, unofficial].

### Parameters
- **Number of VPLs**: Much fewer than the number of photons because visibility computation is required for VPLs [S1].

### Edge Cases and Pitfalls
- **Singularity Artifacts**: Tiny distances between VPLs and shading points cause irradiance spikes [S1]. These are removed by clamping or blurring, which introduces bias or missing energy [S1].
- **Shadow Leaks & Color Bleeding**: Incorrect visibility tests cause light to leak through thin geometry, creating unnatural color spreading [S3, unofficial].
- **Noise**: Sparse VPL distribution can cause holes or noise in indirect illumination, particularly in areas far from light sources [S3, unofficial].

## Operating characteristics
- **Time Complexity**: Dominated by the visibility computation for each VPL during the gathering pass [S1].
- **Memory Complexity**: Proportional to the number of stored photons, though only a subset is used as VPLs [S1].
- **Strengths**: Requires significantly fewer samples than density estimation methods for comparable indirect illumination quality on surfaces [S1]. Can be integrated into rasterization pipelines [S3, unofficial]. Historically useful for real-time global illumination approximations [S3, unofficial].
- **Limitations**: Susceptible to singularity artifacts and shadow leaks [S1][S3, unofficial]. Lacks full physical accuracy compared to path tracing [S3, unofficial]. Visibility computation is expensive, limiting the number of VPLs [S1].
- **When to Use**: Suitable for real-time applications where approximate indirect illumination is acceptable and full path tracing is too slow [S3, unofficial]. Not recommended for high-fidelity offline rendering where physical accuracy is critical [S3, unofficial].

## Background
Instant Radiosity (IRT) was proposed in the early 2000s by Johan Scherzer et al. to accelerate global illumination calculations in ray tracing, aiming to make them more suitable for real-time applications [S3, unofficial]. It was introduced as an alternative to density estimation in photon mapping, treating photons as virtual point lights that emit light into the scene [S1]. The method gained traction in game development research but has largely been superseded by more advanced hybrid ray-tracing techniques in modern rendering [S3, unofficial]. Extensions to participating media combine VPLs with lightcuts and diffusion dipoles to approximate subsurface scattering [S1].

## Sources
[S1] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S2] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S3] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
