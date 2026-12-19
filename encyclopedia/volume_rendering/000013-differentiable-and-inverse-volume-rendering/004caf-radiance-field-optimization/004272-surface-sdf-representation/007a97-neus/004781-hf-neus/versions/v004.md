# HF-NeuS

Also called: High-Frequency NeuS

## Overview
HF-NeuS is a surface reconstruction method that improves upon NeuS by decoupling the signed distance field (SDF) into a low-frequency base component and a high-frequency displacement component [S1]. This separation allows the model to capture fine geometric details that are often lost or blurred in standard NeuS implementations, which rely on a single SDF network to represent the entire geometry [S1]. It builds on [NeuS](6060-neus.md) by enhancing the geometric representation capacity without changing the fundamental volume rendering pipeline [G].

## How it works
HF-NeuS modifies the implicit geometry representation used in NeuS [G]. While NeuS uses a single neural network to predict the SDF value $f(x)$ for any point $x$, HF-NeuS predicts two values: a base SDF $f_b(x)$ and a displacement $\delta(x)$ [S1]. The final SDF is computed as $f(x) = f_b(x) + \delta(x)$ [S1].

**Inputs and Outputs:**
- **Input:** Multi-view images with known camera poses [S2].
- **Output:** A mesh representing the 3D surface and rendered images [S2].

**Data Structures:**
- **Base SDF Network:** A neural network (typically an MLP) taking 3D coordinates as input and outputting a scalar base SDF value [G].
- **Displacement Network:** A neural network taking 3D coordinates as input and outputting a scalar displacement value [G].
- **Color Network:** A neural network taking 3D coordinates and viewing direction as input, outputting RGB color (inherited from NeuS) [G].

**Algorithm Steps:**
1. **Ray Sampling:** For each pixel, cast a ray $r(s) = o + sv$ from the camera center $o$ in direction $v$ [S2]. Sample $N$ points along the ray within the bounding volume [S1][S3, unofficial].
2. **SDF Prediction:** For each sampled point $x_i$, query the Base SDF Network to get $f_b(x_i)$ and the Displacement Network to get $\delta(x_i)$ [S1]. Compute the final SDF: $f(x_i) = f_b(x_i) + \delta(x_i)$ [S1].
3. **Opacity Calculation:** Convert the SDF values to opacity $\alpha_i$ using the logistic cumulative density function $\Phi_s(f)$, identical to NeuS [S1][S3, unofficial]:
   $$ \Phi_s(f) = \frac{1}{1 + e^{-sf}} $$
   $$ \alpha_i = \max \left( \frac{\Phi_s(f(t_i)) - \Phi_s(f(t_{i+1}))}{\Phi_s(f(t_i))}, 0 \right) $$
   where $s$ is a learnable or fixed parameter controlling the sharpness of the surface [S3, unofficial].
4. **Color Rendering:** Query the Color Network for color $c_i$ at each point [G]. Compute the rendered color $\hat{C}$ using alpha blending:
   $$ \hat{C} = \sum_{i=1}^{N} T_i \alpha_i c_i $$
   where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance [S1][S3, unofficial].
5. **Loss Computation:** Minimize the total loss, which includes the rendering loss, Eikonal loss, and potentially other constraints [S1][S3, unofficial].
   $$ L = L_{render} + \lambda_{eik} L_{eik} + \dots $$
   where $L_{render} = \| C - \hat{C} \|^2$ and $L_{eik} = (\|\nabla_x f(x)\|^2 - 1)^2$ [S3, unofficial].

**Parameters:**
- $s$: The reciprocal of the standard deviation of the density function. Typical values are not explicitly given in the sources for HF-NeuS specifically, but NeuS uses a similar formulation [S3, unofficial].
- $\lambda_{eik}$: Weight for the Eikonal loss [G].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Neural Multi-view Image Reconstruction
A framework that decouples geometry (SDF) and appearance (light field) from calibrated multi-view images, using volume rendering to generate images and minimizing the difference between rendered and input images [S2]. It defines a ray $r(s) = o + sv$ for $s \ge 0$, where $o$ is the camera center and $v$ is the unit direction vector [S2]. It uniformly samples 500 points per iteration in the bounding volume $\Omega$ for the $L_{off}$ calculation [S2]. The total loss is $L = L_{color} + \alpha L_{eikonal} + \beta L_{mask} + \gamma L_{off}$ [S2]. The Eikonal loss is $L_{eikonal} = \frac{1}{|X|} \sum_{p \in X} (\|\nabla_x \Phi(p)\|^2 - 1)^2$ [S2]. The off-surface loss is $L_{off} = \frac{1}{|\Omega|} \sum_{x \in \Omega} \psi(\Phi(x), \beta_0)$, where $\beta_0$ is 100 [S2]. This variant is useful when explicit multi-view consistency and off-surface regularization are required [S2].

### NeuS SDF Alpha-Blending
A method proposing SDF-based alpha-blending for neural surface reconstruction, transforming SDF values into opacity using a logistic cumulative density function [S3, unofficial]. It trains by minimizing rendering loss $L_{render} = |C - \tilde{C}|^2$ and Eikonal loss $L_{eik} = (\|\nabla_x f\|^2 - 1)^2$ [S3, unofficial]. The opacity $\alpha_i$ is calculated as $\alpha_i = \max \left( \frac{\Phi_s (f (t_i)) - \Phi_s (f (t_{i+1}))}{\Phi_s (f (t_i))}, 0 \right)$, where $\Phi_s (f) = \frac{1}{1+e^{-sf}}$ is the logistic cumulative density function, $s$ is the reciprocal of the standard deviation of the density function, and $t_i, t_{i+1}$ are sampled points along the ray [S3, unofficial]. This variant provides accurate and consistent surface supervision, leading to high-fidelity meshes [S3, unofficial].

## Operating characteristics
HF-NeuS improves reconstruction quality over NeuS by capturing high-frequency details [S1]. The sources do not provide specific time or memory complexity metrics, measured performance numbers, or hardware details for HF-NeuS itself [S1]. The sources indicate that NeuS suffers from slow training convergence, and while HF-NeuS improves geometry, it does not explicitly claim to solve the convergence speed issue (which NeuS2 addresses) [S3, unofficial]. The addition of a displacement network increases the model size and computational cost per point query compared to the original NeuS [G].

## Background
HF-NeuS was introduced in June 2022 [S1]. It is an improvement on NeuS, which was designed to improve geometric reconstruction quality by using SDF-based volume rendering [S1]. HF-NeuS was developed concurrently with other variants like Geo-NeuS and SparseNeus [S1]. The method is based on the theoretical and experimental justifications for separating low-frequency and high-frequency details in SDF representations [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Multi-scale hash encoding based neural geometry representation, https://doi.org/10.1007/s41095-023-0340-x, fetched 2026-10-26
[S3] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
