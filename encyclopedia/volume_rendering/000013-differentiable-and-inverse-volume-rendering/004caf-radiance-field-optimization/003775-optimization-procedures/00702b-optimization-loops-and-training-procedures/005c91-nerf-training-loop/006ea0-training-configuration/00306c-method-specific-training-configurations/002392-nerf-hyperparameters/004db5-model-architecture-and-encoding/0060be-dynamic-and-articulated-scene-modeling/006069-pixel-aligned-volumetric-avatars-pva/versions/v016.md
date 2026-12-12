# Pixel-aligned Volumetric Avatars (PVA)
## Overview
Pixel-aligned Volumetric Avatars (PVA) estimates a volumetric 3D avatar from a small number of input images of a human head, enabling view synthesis for unseen identities and expressions [S1, unofficial]. It differs from global latent code approaches (like SRNs) and explicit mesh-based methods by using local, pixel-aligned features extracted directly from input images to condition a radiance field, thereby preserving high-frequency details and arbitrary topology without requiring 3D supervision [S1, unofficial].
## How it works
**Inputs:** Conditioning view(s) $v_i$ with dimensions $h \times w \times 3$ and camera parameters $\{K_i, [R|t]_i\}$ [S1, unofficial]. Target view parameters $\{K_j, [R|t]_j\}$ for rendering [S1, unofficial].
**Outputs:** Rendered image color for target pixels [S1, unofficial].
**Data Structures:** Feature maps $f^{(i)}$ output of $N_{feat}$, spatially aligned with input image $v_i$ [S1, unofficial]. Radiance Field Network $N$ is an MLP taking positional encoding and feature vector as input [S1, unofficial]. Not given in the sources.
**Steps:**
1. **Feature Extraction:** Pass the conditioning view $v_i$ through the encoder-decoder network to obtain pixel-aligned feature maps $f^{(i)}$ [S1, unofficial]:
   $$ f^{(i)} = N_{feat}(v_i) $$
2. **Ray Marching Setup:** For a target pixel $p$, compute the ray direction $d$ [S1, unofficial]. The camera-to-world projection matrix is $P^{-1} = [R_i | t_i]^{-1} K_i^{-1}$ (using the conditioning view's pose relative to the computed head pose) [S1, unofficial]:
   $$ d = \frac{P^{-1} p - r_0}{\|P^{-1} p - r_0\|} $$
   where $r_0$ is the ray origin [S1, unofficial].
3. **Sampling:** Uniformly sample $n_s$ points $t$ along the ray $r(t) = r_0 + td$ for $t \in [t_{near}, t_{far}]$ [S1, unofficial]. Set 3D points $X = r(t)$ [S1, unofficial].
4. **Feature Interpolation:** For each 3D point $X$, determine its corresponding pixel location $x$ in the conditioning view using perspective projection $\Pi(X)$ [S1, unofficial]. Extract the feature vector $f_X$ by bilinearly interpolating the feature map $f^{(i)}$ at location $x$ [S1, unofficial]:
   $$ f_X = F(f^{(i)}, x) $$
   where $F$ denotes bilinear interpolation [S1, unofficial].
5. **Radiance Field Query:** Pass the positional encoding of the 3D location, $\phi(X)$, and the extracted feature vector $f_X$ into the radiance field network $N$ to predict color $c$ and opacity $\sigma$ [S1, unofficial]:
   $$ \{c, \sigma\} = N(\phi(X), f_X) $$
6. **Volume Rendering:** Accumulate color and opacity along the ray using standard volume rendering integration (quadrature rule) to produce the final pixel color [S1, unofficial].
**Parameters:** $n_s$: Number of uniformly sampled points along the ray for volume rendering [S1, unofficial]. Not given in the sources.
**Pitfalls:** Global latent codes summarize image information and discard details, making them difficult to generalize to local changes like facial expressions and failing to recover high-frequency details [S1, unofficial]. PVA avoids this by using local pixel-aligned features [S1, unofficial]. Not given in the sources.
## Operating characteristics
Not given in the sources.
## Background
PVA was introduced to address the challenge of acquiring and rendering photo-realistic human heads for virtual telepresence applications, which typically require complex multi-view capture rigs [S1, unofficial]. It builds on insights from NeRF and PIFu, demonstrating a framework that handles multiple identities by relying on pixel-aligned features rather than global shape and appearance codes [S1, unofficial].
## Sources
[S1] PVA: Pixel-aligned Volumetric Avatars, https://doi.org/10.48550/arxiv.2101.02697, fetched 2026-10-30 (unofficial)
