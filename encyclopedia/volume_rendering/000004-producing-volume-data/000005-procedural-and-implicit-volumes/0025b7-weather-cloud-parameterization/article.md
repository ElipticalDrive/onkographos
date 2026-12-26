# Weather & Cloud Parameterization

Also called: atmospheric settings, cloud simulation parameters

## Overview
Weather & Cloud Parameterization defines the `Weather` struct containing physical and visual parameters for volumetric cloud rendering, controlling coverage, density, type, geometry, lighting, and noise interaction [S1, unofficial]. It solves the problem of centralizing parameter validation and atmospheric state definition before volume generation begins [S2, unofficial][S3, unofficial]. It differs from its siblings by providing the unified data structures and validation rules required to instantiate a cloud layer, rather than implementing the density calculation itself [Procedural Volume Cloud Modeling](2256-procedural-volume-cloud-modeling.md) or the light integration loop [Volumetric Cloud Raymarching](1248-volumetric-cloud-raymarching.md).

## Shared principles
The family relies on a unified `Weather` or `CloudConfig` structure that propagates global state to child methods. The core parameters include:
*   **Geometry**: `baseHeight` (cloud layer base altitude, default 1500.0 m) and `thickness` (vertical extent, default 2500.0 m) define the vertical slab [S1, unofficial].
*   **Coverage**: A float in $[0, 1]$ that shifts the weather map's coverage threshold, modulating the spatial density of clouds [S1, unofficial].
*   **Type**: A float in $[0, 1]$ interpolating between Stratus (0) and Cumulonimbus (1) [S1, unofficial].
*   **Lighting**: `sunAzimuth` (radians, default 0.9), `sunElevation` (default 0.4), `sunIntensity` (default 10.0), and `ambient` (default 1.0) define the illumination environment [S1, unofficial].
*   **Optics**: `extinction` (base extinction coefficient per metre at density 1, default 0.012) and `anisotropy` (forward Henyey-Greenstein lobe parameter $g$, default 0.6) control light attenuation and scattering [S1, unofficial].
*   **Motion**: `windX` and `windZ` define horizontal wind velocity components [S1, unofficial].
*   **Noise**: `erosion` (default 0.45) controls how much detail noise erodes cloud edges [S1, unofficial].

Validation constraints ensure stability: resolution must be exactly 64, 128, or 256 for volume masks [Cloud Configuration Parameters](6809-cloud-configuration-parameters.md), and strength parameters (shape, detail, disturbance) must remain within $[0, 2.0]$ to avoid degenerate geometry [Cloud Configuration Parameters](6809-cloud-configuration-parameters.md).

## Subtopics

### [Volumetric Cloud Raymarching](1248-volumetric-cloud-raymarching.md)
Implements the actual radiative transfer integration and noise sampling loop. It differs by focusing on the traversal, self-shadowing, and shading calculations rather than just density generation. Choose it when physically accurate light transport and dynamic shadowing are required.

### [Procedural Volume Cloud Modeling](2256-procedural-volume-cloud-modeling.md)
Constructs the volumetric density field by evaluating physical parameters at arbitrary coordinates using 3D noise and weather maps. It differs by focusing on the *generation* of the density field rather than the integration of light through it. Choose it when generating time-evolving cloud shapes without pre-baked geometry.

### [Atmospheric Height Gradient](4813-atmospheric-height-gradient.md)
Defines the vertical density profile for volumetric cloud layers based on cloud type, creating bell-shaped or plateau-shaped density distributions relative to atmosphere thickness. Choose it when isolating the vertical structural envelope for physically plausible vertical coverage.

### [Cloud Configuration Parameters](6809-cloud-configuration-parameters.md)
Defines the state required to instantiate a cloud layer, including its type, geometry, and optical properties. It differs by decoupling parameter definition from the integration loop. Choose it when centralizing parameter validation and atmospheric state definition before volume generation begins.

### [Procedural Cloud Modeling via Level Set and FBM](19771-procedural-cloud-modeling-via-level-set-and-fbm.md)
Provides an analytical form for calculating cloud density using a level set boundary defined by a hollow spherical primitive deformed by Fractal Brownian Motion (FBM). It builds on Weather & Cloud Parameterization for global physical and visual parameters. Choose it when an analytical, particle-free approach is needed for flight simulators.

### Physical Shading
A minor variant involving per-Gaussian shading calculation that combines scattering albedo, light source, multiple scattering octaves, self-shadowing transmittance, and the Henyey-Greenstein phase function [S3, unofficial]. The formula is $L = \boldsymbol{\omega} \boldsymbol{L}_{\text{light}} \sum_n w_n \boldsymbol{T}_{\text{light}}^{b^n} \boldsymbol{P}(\boldsymbol{v}_i, \boldsymbol{v}_o; g \boldsymbol{c}^n)$, where $\boldsymbol{\omega}$ is albedo, $\boldsymbol{L}_{\text{light}}$ is light intensity, $w_n$ are octave weights, $\boldsymbol{T}_{\text{light}}$ is transmittance, and $\boldsymbol{P}$ is the phase function [S3, unofficial].

### Cirrus Cloud Plane Rendering
A minor variant that renders thin, high ice clouds on a plane above the eye using large patches for coverage, stretched noise for strands, and coarser noise for hooks/tufts [S4, unofficial]. Key parameters include `CIRRUS_HEIGHT = 0.15`, `CIRRUS_SCALE = 14.0`, `CIRRUS_WIND = vec2(0.94, 0.34)`, `CIRRUS_DRIFT = 0.02`, and `CIRRUS_COVERAGE = 0.45` [S4, unofficial]. A pitfall is that too low a scale causes the whole visible sky to fall inside one noise cell [S4, unofficial].

### Weather-Driven Cloud Variation
A minor variant where cloud appearance is driven by a weather simulation progressing during gameplay, or overridden by custom textures for cutscenes [S5, unofficial]. It transitions cloud types based on coverage thresholds (e.g., cumulonimbus at 70% coverage with precipitation) and ensures horizon variety by transitioning to cumulus clouds at 15,000 meters with 50% coverage [S5, unofficial]. Used in Horizon Zero Dawn [S5, unofficial].

### Smoke Settings Configuration
A minor variant defining parameters for volumetric smoke rendering, including `cloudScale` (1.0), `densityMultiplier` (2.8), `noiseAmplitude` (2.8), `densityOffset` (13.23), `marchSteps` (100), `lightmarchSteps` (4), `stepSize` (0.1), `lightStepSize` (1.0), `scatterColor`, `brightness` (0.426), `transmitThreshold` (0.535), `inScatterMultiplier` (0.611), `outScatterMultiplier` (0.447), `forwardScattering` (0.686), `backwardScattering` (0.564), and `cloudSpeed` (0.2, 0, 0.1) [S6, unofficial].

## Background
The concept originates from real-time rendering techniques for volumetric clouds, particularly those detailed in the GDC/ARTR talks on Horizon Zero Dawn's cloud system [S5, unofficial]. The specific parameter structures and validation rules are derived from open-source implementations such as the Volumetric Cloud Renderer [S1, unofficial] and realtime-volumetric-cloudscapes [S2, unofficial], as well as specialized implementations for smoke [S6, unofficial] and differentiable Gaussian splatting volumes [S3, unofficial].

## Sources
[S1] harkawataryan/Volumetric-Cloud-Renderer, https://github.com/harkawataryan/Volumetric-Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S2] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S3] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
[S4] migaelstrydom/VoxelPhase, https://github.com/migaelstrydom/VoxelPhase, fetched 2026-10-28 (unofficial)
[S5] The Real-time Volumetric Cloudscapes of Horizon, https://advances.realtimerendering.com/s2015/The%20Real-time%20Volumetric%20Cloudscapes%20of%20Horizon%20-%20Zero%20Dawn%20-%20ARTR.pdf, fetched 2026-10-29 (unofficial)
[S6] Voltonik/VolumetricSmoke, https://github.com/Voltonik/VolumetricSmoke, fetched 2026-10-28 (unofficial)
