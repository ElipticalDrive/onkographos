# Procedural Cloud Modeling via Level Set and FBM

Also called: Analytical Cloud Structure Method, Pyroclastic Noise-based Cloud Modeling

## Overview
This method provides an analytical, particle-free approach to generating volumetric cloud structures for flight simulators, ensuring controllability and plausibility without voxelization [S1]. It differs from sibling methods by defining cloud density through a displaced level-set boundary of a hollow spherical primitive, modulated by fractal Brownian motion (FBM) turbulence, rather than raymarching pre-computed volumes or using simple height gradients [S1, 1248-volumetric-cloud-raymarching.md, 4813-atmospheric-height-gradient.md].

## How it works
**Inputs and Outputs**
*   **Inputs**: A spatial point $x \in \mathbb{R}^3$; cloud configuration parameters $A$ (base altitude), $T$ (thickness), $C$ (coverage), $P$ (spatial template), $\rho_0$ (base density), $F$ (flattening), $O$ (octaves), $L$ (lacunarity), $G$ (gain), $H$ (height amplitude).
*   **Outputs**: Density $\rho(x)$ at point $x$.

**Data Structures**
The method relies on scalar parameters and a noise function. No explicit voxel grids are required for the analytical evaluation, though high-resolution density maps may be generated for visualization [S1].

**Steps**
1.  **Define Level Set Bounds**: Determine the inner radius $R_{inner}$ and outer radius $R_{outer}$ of the cloud layer based on altitude $A$ and thickness $T$. The cloud exists only where the distance $|x|$ from the center satisfies:
    $$ R_{inner} \le |x| \le R_{outer} $$
    If this condition is not met, $\rho(x) = 0$ [S1].

2.  **Calculate FBM Turbulence**: Compute the turbulence value $fbm$ at position $x$ using Perlin noise $N(x)$:
    $$ fbm = N(x) \cdot G^O $$
    Where $N(x)$ is the Perlin noise function, $G$ is the gain, and $O$ is the number of octaves [S1]. Note: The source text contains a garbled formula for $fbm$ but explicitly states the relationship involving Perlin noise, gain, and octaves [S1].

3.  **Define Axis Surface**: Construct a virtual "axis" surface $c(x)$ at the mean radius of the layer:
    $$ c(x) = \frac{R_{inner} + R_{outer}}{2} \cdot \frac{x}{|x|} $$
    This defines the central spherical shell around which the cloud geometry is organized [S1].

4.  **Displace Position**: Calculate a virtual displaced point $p(x)$ by shifting the original position $x$ with the turbulence scaled by height amplitude $H$:
    $$ p(x) = x + fbm \cdot H $$
    This step introduces swirls and waves characteristic of turbulent clouds [S1].

5.  **Calculate Distance to Axis**: Determine the distance $d(x)$ from the original point $x$ to the axis surface $c(x)$:
    $$ d(x) = |p(x) - c(x)| $$
    This distance measures how far the displaced point deviates from the central layer [S1].

6.  **Calculate Deviation**: Compute the deviation $D(x)$ of the level set boundary, incorporating flattening $F$, lacunarity $L$, and gain $G$:
    $$ D(x) = d(x) \cdot (1 + fbm \cdot L + G) $$
    This formula modulates the effective thickness and shape of the cloud boundary based on local turbulence [S1].

7.  **Compute Density**: Calculate the final density $\rho(x)$:
    $$ \rho(x) = \rho_0 \cdot D(x) - d(x) $$
    This density is valid only when $d(x)$ is within the level set bounds $(0, +)$, creating spatial inhomogeneity [S1].

**Parameters**
*   $A$: Base altitude of the cloud layer [S1].
*   $T$: Thickness of the cloud layer [S1].
*   $C$: Coverage degree (sparsity) [S1].
*   $P$: Spatial template (average cloud size) [S1].
*   $\rho_0$: Base density, controlling color and contour clarity [S1].
*   $F$: Flattening of the base, primarily for cumulus clouds [S1].
*   $O$: Number of octaves for FBM [S1].
*   $L$: Lacunarity for FBM [S1].
*   $G$: Gain for FBM [S1].
*   $H$: Height amplitude, controlling sharpness of height differences and gaps [S1].

**Pitfalls**
*   High-resolution density maps may be computationally excessive; fractal transformations should be applied during visualization to add high-precision structural details [S1].
*   The source formulas for $fbm$ and $D(x)$ are partially garbled in the original text; the implementation above reconstructs the logical intent based on the described parameters and standard FBM definitions [S1].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per point evaluation, as it relies on analytical functions and noise evaluation.
*   **Memory Complexity**: $O(1)$ for analytical evaluation; $O(N)$ if pre-computed density maps are used [S1].
*   **Performance**: Suitable for real-time rendering in flight simulators [S1].
*   **Strengths**: Controllable, variable, and plausible without particle systems or voxelization [S1].
*   **Limitations**: Requires careful tuning of noise parameters to avoid degenerate geometry; high-resolution maps can be redundant [S1].

## Background
The method was proposed by V.V. Podlesny in 2013 for use in virtual reality systems of flight simulators [S1]. It is based on the idea of pyroclastic noise-based level set generation, adapted for cloud modeling [S1].

## Sources
[S1] A method for procedural modeling of clouds of various types for a flight simulator, https://doi.org/10.15622/sp.28.11, fetched 2026-10-26
