# Normal-GS

Also called: Normal-Involved Gaussian Splatting

## Overview
Normal-GS is a rendering strategy for 3D Gaussian Splatting (3DGS) that integrates surface normals into both the forward and backward passes of the rendering pipeline to simultaneously enhance image quality and enable accurate surface normal estimation [S1]. It addresses the fundamental disconnect in standard 3DGS where normal vectors do not influence the alpha-blended color query [S1]. By re-parameterizing color into diffuse and specular components using Integrated Directional Illumination Vectors (IDIV) and Integrated Directional Encoding (IDE), it differs from methods that rely on a single global environment map [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of 3D Gaussians (position, covariance, opacity, base color), anchor points with local features, and camera parameters [S1].
*   **Outputs:** Rendered color image, rendered normal image, rendered depth image [S1].

**Data Structures**
*   **3D Gaussians:** Standard 3DGS attributes (position $\mathbf{x}$, covariance $\Sigma$, opacity $\alpha$, base color) [S1].
*   **Anchor Points:** A subset of Gaussians or dedicated points $\{v\}$, each associated with: Position $\mathbf{x}_v$, local feature vector $\mathbf{f}_v$, scaling factor $s_v$, and offsets $\mathcal{O}_v^k$ for $k$ nearby Gaussians [S1].
*   **Global MLP ($\theta_l$):** A multi-layer perceptron that decodes anchor features into IDIVs [S1].
*   **Specular MLP ($\theta$):** A network that decodes IDE features and normals into specular color [S1].

**Numbered Steps**
1.  **Define Surface Normals:** For each 3D Gaussian, if the ellipsoid is near-flat, define the surface normal $\mathbf{n}$ as the shortest axis of the Gaussian's covariance ellipsoid [S1].
2.  **Encode IDIVs:** Gather local features $\mathbf{f}_v$ from anchor points $v$ associated with the current Gaussian [S1]. Decode these features using the global MLP $\theta_l$ to generate the Integrated Directional Illumination Vector (IDIV) $\mathbf{l}$ for the Gaussian [S1]. Specifically, $K$ Gaussians sharing feature $\mathbf{f}_v$ receive IDIVs $\{\mathbf{l}_k^v\}$ via $\theta_l(\mathbf{f}_v)$ [S1].
3.  **Compute Diffuse Color ($L_D$):** Calculate the diffuse component using the dot product of the albedo $k_D$, the normal $\mathbf{n}$, and the IDIV $\mathbf{l}$ [S1]:
    $$ L_D = k_D \cdot (\mathbf{n} \cdot \mathbf{l}) $$
    The IDIV $\mathbf{l}$ represents the integral of incident lighting weighted by direction:
    $$ \mathbf{l} = \int_{\Omega^+} L_{in}(\omega_i) \omega_i d\omega_i $$
    where $\Omega^+$ is the upper hemisphere, $L_{in}$ is incident lighting, and $\omega_i$ is the incident light direction [S1].
4.  **Compute Specular Color ($L_S$):** Calculate the reflection direction $\omega_r$ based on the viewing direction $\omega_o$ (where $\omega_o = -\omega_{view}$) and the normal $\mathbf{n}$:
    $$ \omega_r = 2(\omega_o \cdot \mathbf{n})\mathbf{n} - \omega_o $$
    Apply Integrated Directional Encoding (IDE) $\phi_{IDE}$ to $\omega_r$ [S1]. Compute specular color using the specular MLP $\theta$:
    $$ L_S = \theta(\phi_{IDE}(\omega_r), \mathbf{n}, \mathbf{f}_v) $$
    where $\mathbf{f}_v$ is the local feature from the associated anchor point [S1].
5.  **Compute Final Color ($c$):** Sum the diffuse and specular components:
    $$ c = L_D + L_S $$
    Gather colors for all splats covering a pixel using the standard 3DGS alpha-blending pipeline [S1].
6.  **Render Normals and Depth:** Render the normal image $\mathbf{N}$ and depth image $\mathbf{D}$ by replacing the color term in the rasterization equation with the normal vector $\mathbf{n}$ and depth value, respectively [S1].
7.  **Compute Loss:** Calculate the total loss $\mathcal{L}$:
    $$ \mathcal{L} = \mathcal{L}_P + \lambda_{vol} \mathcal{L}_{vol} + \lambda_N \mathcal{L}_N $$
    where $\mathcal{L}_P$ is the photometric loss between rendered and ground truth colors [S1], $\mathcal{L}_{vol}$ is the volume regularization loss [S1], and $\mathcal{L}_N$ is the depth-normal consistency loss [S1].

**Formulas**
*   **Physical Rendering Equation:**
    $$ c(\omega_{view}) = L_{out}(\omega_o) = L_E(\omega_o) + \int_{\Omega^+} L_{in}(\omega_i)(\omega_i \cdot \mathbf{n})f_r(\omega_i, \omega_o) d\omega_i $$
    where $L_E$ is emitted radiance, $f_r$ is the BRDF, and $\omega_o = -\omega_{view}$ [S1].
*   **Diffuse Color:**
    $$ L_D = k_D \cdot \mathbf{n} \cdot \mathbf{l} $$
    where $k_D$ is albedo [S1].
*   **Depth-Normal Loss:**
    $$ \mathcal{L}_N = 1 - \mathbf{N}_D \cdot \mathbf{N} $$
    where $\mathbf{N}$ is the rendered normal image and $\mathbf{N}_D$ is the normal computed from depth image gradients via cross product [S1].

**Parameters**
*   $\lambda_{vol}$: Volume regularization loss weight. Typical value: 0.001 [S1].
*   $\lambda_N$: Depth-normal loss weight. Typical value: 0.01 [S1].
*   Training iterations: 30,000 [S1].
*   Loss activation: Depth-normal loss $\mathcal{L}_N$ is added only after 5,000 iterations [S1].

**Edge Cases and Pitfalls**
*   **Initial Instability:** Depth and normals are inaccurate at the start of training [S1]. Adding $\mathcal{L}_N$ immediately causes instability [S1]. It must be introduced after 5k iterations [S1].
*   **Normal Definition:** The shortest axis of a 3D Gaussian does not physically represent the true surface normal [S1]. The depth-normal loss is required to align the shortest axis with the real surface normal [S1].
*   **Global Assumption:** Unlike methods that optimize a single global environment map, Normal-GS uses IDIVs to capture local incident lighting, avoiding the invalid assumption of a global environment map in general real scenes [S1].

## Operating characteristics
*   **Time Complexity:** Rendering remains real-time as it follows the standard 3DGS tile-based rasterization pipeline [S1]. Training involves additional MLP evaluations for IDIV and specular decoding, but uses anchor-based sharing to reduce memory and computation overhead [S1].
*   **Memory Complexity:** Reduced compared to per-Gaussian IDIV storage by using locally shared anchor features $\mathbf{f}_v$ and a global MLP $\theta_l$ [S1].
*   **Measured Performance:** Tested on an NVIDIA RTX 3090 Ti GPU with 24 GB of memory using default hyperparameters [S1]. Preserves real-time rendering performance while achieving near state-of-the-art visual quality and accurate normals [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Simultaneously improves rendering quality and normal estimation accuracy. Captures local lighting variations without global environment map assumptions [S1].
*   **Limitations:** Requires careful tuning of loss weights and delayed activation of normal loss. Relies on the assumption that Gaussians near the surface are flat enough for their shortest axis to approximate normals [S1].
*   **When to use:** When accurate surface normals are required alongside high-fidelity rendering, and local lighting variations are significant [S1].
*   **When not to use:** If real-time training speed is critical and normal accuracy is not a priority, or if the scene lacks clear surface structures for normal regularization [S1].

## Background
Normal-GS was introduced in the paper "Normal-GS: 3D Gaussian Splatting with Normal-Involved Rendering" [S1]. It builds upon the 3D Gaussian Splatting framework and Scaffold-GS [S1]. It addresses limitations in previous normal-regularization methods that degraded rendering quality due to the disconnect between normals and the rendering pipeline [S1]. It draws inspiration from physically based rendering principles, shape-from-shading strategies, and Integrated Directional Encoding from Ref-NeRF [S1].

## Sources
[S1] Normal-GS: 3D Gaussian Splatting with Normal-Involved Rendering, https://doi.org/10.48550/arxiv.2410.20593, fetched 2026-10-26
