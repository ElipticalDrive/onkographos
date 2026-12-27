# Conditional and Temporal Positional Encoding


## Overview
This family extends [Fourier Positional Encoding](1267-fourier-positional-encoding.md) to handle dynamic scenes, conditional generation, and temporal dynamics by incorporating time indices, latent codes, or attribute-specific displacements into the frequency basis [G]. It solves the problem of representing non-static 3D data or data conditioned on external inputs (such as text or time) where static spatial encoding fails to capture temporal evolution or semantic variations [G]. It differs from its parent by introducing explicit dependencies on time, deformation, or latent variables, rather than mapping static coordinates to a fixed frequency space [G].

## Shared principles

## Subtopics

### [Coordinate-Time Encoding](5105-coordinate-time-encoding.md)
A continuous, single-scale positional encoding method that maps input coordinates into a higher-dimensional space. It provides a localized representation that can achieve more accurate results than frequency encodings in bounded domains at the cost of being single-scale. Use it when concatenating with spatiotemporal features to handle dynamic conditions in in vivo sequences.

### [Conditional NeRF with Sinusoidal Positional Encoding](16765-conditional-nerf-with-sinusoidal-positional-encoding.md)
A neural radiance field formulation that maps spatial position, view direction, and latent codes to volumetric density and view-dependent color. It is distinguished from standard NeRF by its explicit conditioning on latent vectors and its use of sinusoidal positional encoding for inputs, often coupled with a deformation network to handle global volume field manipulations. Use it for text-driven 3D scene generation or manipulation where global shape changes are required.

### [Sinusoidal Temporal Encoding](19135-sinusoidal-temporal-encoding.md)
A method to represent a scalar input timestamp $t$ with high precision by expanding it into a high-dimensional vector $\gamma(t)$ using sinusoidal functions, which is then processed by a shallow neural module (TimeMLP) to yield a high-level temporal feature $f_{time}$. It sets itself apart from naive concatenation or simple linear projections by providing a rich, multi-frequency basis for temporal dynamics. Use it for representing temporal dynamics in 4D scenes where high-precision time encoding is needed.

### Conditional Positional Encoding
A positional encoding technique that applies phase shifts based on time index to sampled features [S1]. Inspired by Fourier transformation phase information retention, it explicitly assigns phase shifts to different frequencies using the time index $t$ [S1]. It applies positional encoding to 6D attributes $(x, y, z, t, \theta, \phi)$ and to sampled features $(F_{den}, F_{tex})$ [S1]. For texture features, it calculates $\gamma(p_v) = \left( \sin\left(2\pi p_v + \frac{2\pi}{2^{L-1}} t\right), \cos\left(2\pi p_v + \frac{2\pi}{2^{L-1}} t\right) \right)$ where $p_v$ is the sampled feature vector, $L=5$ is the frequency order, and $t$ is the time index [S1]. It does not apply conditional positional encoding to density features ($F_{den}$) to maintain zero initialization for correct volume rendering [S1]. Applying CPE to density features breaks the zero initialization rule, causing learning collapse [S1].

### Hypermap (Per-attribute)
Predicts a lifted ambient code for each attribute based on the attribute value and encoded 3D coordinates [S2]. It conditions the output on positionally encoded view directions and uses a single sine component for positional encoding of $x$ [S2]. The input consists of the attribute value and encoded $x$ coordinates, and the output is a lifted $\alpha_a(x)$ ambient code of size $d$ [S2].

## Background
Conditional and temporal positional encodings emerged to address the limitations of static neural fields in representing dynamic scenes and conditional generation [G]. Conditional Positional Encoding was introduced to handle 4D novel view synthesis by incorporating time-based phase shifts [S1]. The Hypermap approach was proposed to enable controllable neural radiance fields by conditioning on attributes and positions [S2]. Coordinate-Time Encoding and Sinusoidal Temporal Encoding are specialized variants developed to handle specific temporal or bounded domain requirements in neural rendering pipelines [G].

## Sources
[S1] V4D: Voxel for 4D Novel View Synthesis, https://doi.org/10.1109/tvcg.2023.3312127, fetched 2026-10-26
[S2] CoNeRF: Controllable Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01807, fetched 2026-10-26
