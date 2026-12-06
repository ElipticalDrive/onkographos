# Quadri-Plane Radiance Fields

Also called: 4-Plane Representation, Quadri-Plane Model

## Overview
Quadri-Plane Radiance Fields represent a 3D scene using four multi-channel 2D feature planes coupled with a lightweight decoder MLP, designed to enable computationally efficient volumetric super-resolution by leveraging 2D image super-resolution techniques [S1, unofficial]. Unlike standard NeRF which uses a global MLP, this method decomposes the scene into localized 2D components, allowing for explicit control over spatial frequency representation via plane resolution [S1, unofficial]. It sets itself apart from sibling methods like [MultiPlaneNeRF](8875-multiplanenerf.md) by explicitly incorporating a view-direction plane to handle non-uniform lighting and reflections, which positional planes alone cannot capture [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point $p \in \mathbb{R}^3$ and a viewing direction defined by azimuth $\theta_p$ and elevation $\phi_p$ [S1, unofficial].
*   **Output:** Volume density $\sigma$ and RGB radiance values $\{r, g, b\}$ [S1, unofficial].

**Data Structures:**
The scene representation $P_s$ consists of four planes:
1.  Three positional planes: $P_{xy}, P_{xz}, P_{yz}$ [S1, unofficial].
2.  One view-direction plane: $P_{dir}$ [S1, unofficial].

**Layout:**
*   Each positional plane has dimensions $N \times N \times C$ [S1, unofficial].
*   The view-direction plane has dimensions $N_{dir} \times N_{dir} \times C$ [S1, unofficial].
*   Typical values: $N=200$, $N_{dir}=32$, $C=48$ [S1, unofficial].

**Decoders:**
Two fully-connected MLPs are used for density:
1.  **Coarse Decoder ($D_c$):** 128 channels, 4 layers [S1, unofficial].
2.  **Fine Decoder ($D_f$):** 128 channels, 4 layers [S1, unofficial].
Both take the average of positional feature vectors as input [S1, unofficial].
A third MLP with identical architecture (128 channels, 4 layers) computes radiance [S1, unofficial].

**Algorithm:**
1.  **Retrieve Positional Features:** For point $p$, project it onto each of the three positional planes ($P_{xy}, P_{xz}, P_{yz}$) to obtain 2D coordinates. Retrieve feature vectors $v_{p,xy}, v_{p,xz}, v_{p,yz}$ via bilinear interpolation [S1, unofficial].
2.  **Aggregate Positional Features:** Compute the positional feature vector $v_p$ as the average of the three retrieved vectors:
    $$ v_p = \frac{1}{3} (v_{p,xy} + v_{p,xz} + v_{p,yz}) $$
3.  **Retrieve View-Direction Features:** Determine the viewing direction $(\theta_p, \phi_p)$ for the ray passing through $p$. Project this direction onto $P_{dir}$ to obtain 2D coordinates $(\theta_p, \phi_p)$. Retrieve the complementary feature vector $v_{pdir}$ via bilinear interpolation [S1, unofficial].
4.  **Compute Density:** Feed $v_p$ into the coarse decoder $D_c$ and fine decoder $D_f$ [S1, unofficial]. The density $\sigma$ is computed from the outputs of these decoders [S1, unofficial].
5.  **Compute Radiance:** Concatenate all four feature vectors: $v_{concat} = [v_{p,xy}, v_{p,xz}, v_{p,yz}, v_{pdir}]$. Feed $v_{concat}$ into a radiance decoder MLP (identical structure to density decoders: 128 channels, 4 layers) to yield $\{r, g, b\}$ [S1, unofficial].

**Parameters:**
*   $N$: Plane resolution. Determines visual frequency representation. Too small prohibits high frequencies; too large causes artifacts due to insufficient information in low-resolution (LR) training images. Typical value for LR: $N=200$ (learned from 100px images) [S1, unofficial].
*   $N_{dir}$: View-direction plane resolution. Set smaller than positional planes ($N_{dir} < N$) because each pixel's information is relevant to only one point on $P_{dir}$ (same viewing direction for all points on a ray), whereas it is relevant to many points on positional planes. Typical value: $N_{dir}=32$ [S1, unofficial].
*   $C$: Channel count. Typical value: $C=48$ [S1, unofficial].

**Pitfalls:**
*   **View-direction dependency:** Without $P_{dir}$, reconstruction performance drops significantly, especially for shiny/reflective objects with non-uniform lighting. Using $P_{dir}$ improves PSNR (e.g., 29.6 dB vs 23.7 dB in experimental context) [S1, unofficial].
*   **Resolution mismatch:** Using planes that are too small prohibits the representation of high visual frequencies. Using planes that are too large results in visual artifacts when rendering novel views due to insufficient relevant information in the captured scene images [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quadri_plane_forward(p, theta_p, phi_p, planes, D_c, D_f, D_r):
    # 1. Retrieve positional features
    v_xy = bilinear_interpolate(planes['P_xy'], p.x, p.y)
    v_xz = bilinear_interpolate(planes['P_xz'], p.x, p.z)
    v_yz = bilinear_interpolate(planes['P_yz'], p.y, p.z)

    # 2. Aggregate positional features
    v_p = (v_xy + v_xz + v_yz) / 3.0

    # 3. Retrieve view-direction features
    v_dir = bilinear_interpolate(planes['P_dir'], theta_p, phi_p)

    # 4. Compute density
    sigma_c = D_c(v_p)
    sigma_f = D_f(v_p)

    # 5. Compute radiance
    v_concat = concatenate([v_xy, v_xz, v_yz, v_dir])
    rgb = D_r(v_concat)

    return sigma_c, sigma_f, rgb
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On an NVIDIA A100 GPU, training uses Adam optimizer with learning rates of 0.0005 for the decoder and feature planes, and 0.00005 for the super-resolution model $F$. 4096 rays are sampled per step [S1, unofficial].
*   **Strengths:** Allows computationally efficient volumetric super-resolution by leveraging 2D image SR techniques. Explicit control over spatial frequency via plane resolution $N$ [S1, unofficial].
*   **Limitations:** Requires careful tuning of plane resolution $N$ relative to training image resolution. Too large $N$ causes artifacts; too small $N$ limits frequency representation [S1, unofficial].
*   **When to use:** When volumetric super-resolution is desired or when dealing with scenes containing shiny/reflective objects requiring explicit view-direction modeling [S1, unofficial].
*   **When not to use:** When high-frequency details cannot be supported by the chosen plane resolution $N$ relative to the input image resolution [S1, unofficial].

## Background
Quadri-Plane Radiance Fields were proposed in "Neural Volume Super-Resolution" to take advantage of advances in 2D image super-resolution and allow computationally efficient volumetric super-resolution [S1, unofficial]. The method builds on the feature plane representation proposed by Chan et al. for human faces, extending it to general scenes with arbitrary geometric structures by using coarse and fine decoders [S1, unofficial]. It diverges from typical NeRF schemes by using explicit feature planes instead of a global MLP [S1, unofficial].

## Sources
[S1] Neural Volume Super-Resolution, https://doi.org/10.48550/arXiv.2212.04666, fetched 2026-10-30 (unofficial)
