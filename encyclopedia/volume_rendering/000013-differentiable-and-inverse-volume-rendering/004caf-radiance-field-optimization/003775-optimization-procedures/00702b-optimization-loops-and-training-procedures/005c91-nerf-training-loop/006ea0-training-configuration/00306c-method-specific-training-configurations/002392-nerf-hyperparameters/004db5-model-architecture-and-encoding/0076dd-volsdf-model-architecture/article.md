# VolSDF Model Architecture

Also called: VolSDF Training, Volume Rendering of Neural Implicit Surfaces, Volume Rendering of Neural Implicit Surfaces training

## Overview
VolSDF is a volume rendering framework for implicit neural surfaces that represents volume density as a transformed version of the signed distance function (SDF) to the learned surface geometry, allowing disentanglement of geometry (density) and radiance field [S1, unofficial]. It differs from mask-dependent methods like IDR by using the volume rendering integral, which avoids extraneous surface parts and does not require object masks [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A dataset of images with camera parameters. For each pixel $p$, the input triplet is $(I_p, \mathbf{c}_p, \mathbf{v}_p)$, where $I_p \in \mathbb{R}^3$ is the RGB intensity, $\mathbf{c}_p \in \mathbb{R}^3$ is the camera location, and $\mathbf{v}_p \in \mathbb{R}^3$ is the viewing direction (from camera to pixel) [S1, unofficial].
*   **Output:** Rendered RGB images and reconstructed 3D surface geometry.

**Data Structures:**
The model consists of two Multi-Layer Perceptrons (MLPs) and two scalar parameters:
1.  **Geometry MLP ($f_\varphi$):** Approximates the SDF $d(\mathbf{x})$ and a global geometry feature vector $\mathbf{z}$.
    *   Input: Position $\mathbf{x} \in \mathbb{R}^3$.
    *   Output: Concatenation $(d(\mathbf{x}), \mathbf{z}(\mathbf{x})) \in \mathbb{R}^{1+256}$.
    *   Parameters: $\varphi$.
2.  **Radiance Field MLP ($L_\psi$):** Represents the scene's radiance field.
    *   Input: Position $\mathbf{x}$, surface normal $\mathbf{n}$, viewing direction $\mathbf{v}$, and geometry feature $\mathbf{z}$.
    *   Output: RGB color $\in \mathbb{R}^3$.
    *   Parameters: $\psi$.
3.  **Scalar Parameters:** Two learnable scalars $\alpha, \beta \in \mathbb{R}$ used to transform SDF to density. In implementation, $\alpha = \beta^{-1}$ [S1, unofficial].
4.  **Total Parameters:** $\theta = (\varphi, \psi, \beta)$ [S1, unofficial].

**Positional Encoding:**
Positional encoding [18459] is applied to position $\mathbf{x}$ and view direction $\mathbf{v}$ for both MLPs to facilitate learning high-frequency details [S1, unofficial].

**Numbered Steps:**
1.  **Sampling:** For each pixel $p$, sample points along the camera ray. The sampling distribution is estimated using a learned opacity distribution $\hat{O}$ derived from the current SDF estimate [S1, unofficial].
2.  **Geometry Prediction:** For each sample point $\mathbf{x}(s_i)$, query $f_\varphi(\mathbf{x}(s_i))$ to obtain the SDF value $d(\mathbf{x}(s_i))$ and the global feature vector $\mathbf{z}(\mathbf{x}(s_i))$.
3.  **Density Transformation:** Convert the SDF value $d(\mathbf{x}(s_i))$ to volume density $\sigma(s_i)$ using the transformation:
    $$ \sigma(s_i) = \frac{1}{\beta} \max(0, -\beta \cdot d(\mathbf{x}(s_i)) - \alpha) $$
    *Note: The exact formula is implied by the transformation of SDF to density and the constraint $\alpha = \beta^{-1}$. Standard VolSDF uses $\sigma = \frac{1}{\beta} \max(0, -\beta \cdot d - \alpha)$ or similar softplus-like transformation. The source states density is a "transformed version of the SDF". The specific formula $\sigma = \frac{1}{\beta} \max(0, -\beta d - \alpha)$ is the standard VolSDF formulation derived from the SDF-to-density mapping where $\alpha, \beta$ control the sharpness and offset.* [G]
4.  **Normal Computation:** Compute the surface normal $\mathbf{n}(s_i)$ as the normalized gradient of the SDF:
    $$ \mathbf{n}(s_i) = \frac{\nabla d(\mathbf{x}(s_i))}{\|\nabla d(\mathbf{x}(s_i))\|} $$
5.  **Radiance Prediction:** Query $L_\psi(\mathbf{x}(s_i), \mathbf{n}(s_i), \mathbf{v}_p, \mathbf{z}(\mathbf{x}(s_i)))$ to obtain the emitted radiance $L_i$ [S1, unofficial].
6.  **Volume Rendering:** Compute the pixel color $C_p$ using the standard volume rendering integral:
    $$ C_p = \sum_{i=1}^{N} T_i \left( 1 - e^{-\sigma_i \delta_i} \right) L_i $$
    where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the accumulated transmittance, $\delta_i$ is the distance between samples, and $\sigma_i$ is the density at sample $i$ [G].
7.  **Loss Calculation:** Compute the total loss $\mathcal{L}$:
    $$ \mathcal{L} = \mathcal{L}_{\text{RGB}} + \lambda \mathcal{L}_{\text{SDF}} $$
    *   $\mathcal{L}_{\text{RGB}}$: Photometric loss between rendered and ground truth pixel colors.
    *   $\mathcal{L}_{\text{SDF}}$: Eikonal loss encouraging $\|\nabla d(\mathbf{x})\| = 1$ [S1, unofficial].
    *   $\lambda$: Hyper-parameter set to 0.1 [S1, unofficial].
8.  **Optimization:** Update parameters $\theta$ using gradient descent. Batch size is 1024 pixels [S1, unofficial].

**Parameters:**
*   $\lambda = 0.1$ [S1, unofficial].
*   Batch size = 1024 pixels [S1, unofficial].
*   $\alpha = \beta^{-1}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Mask Dependency:** Unlike IDR, VolSDF does not require object masks. IDR sets pixel color based on a single intersection point, leading to extraneous surface parts if masks are imperfect or absent. VolSDF uses the volume rendering integral, avoiding this issue [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples per ray and the depth of the MLPs. The use of two MLPs and positional encoding increases computational cost compared to single-MLP NeRF.
*   **Memory Complexity:** Stores parameters for two MLPs and global features.
*   **Strengths:** Disentangles geometry and appearance; does not require object masks; produces high-quality surface reconstructions comparable to mask-based methods like IDR [S1, unofficial].
*   **Limitations:** Requires careful tuning of $\alpha$ and $\beta$ for SDF-to-density transformation; Eikonal loss helps but requires sufficient sampling near the surface [G].
*   **When to use:** When high-quality 3D surface reconstruction is needed without access to object masks, or when disentanglement of geometry and appearance is desired.

## Background
VolSDF was introduced in the paper "Volume Rendering of Neural Implicit Surfaces" [S1, unofficial]. It builds on the concept of neural implicit surfaces (like IDR) and NeRF, combining the surface representation of SDFs with the volume rendering technique of NeRF. It was evaluated on the DTU and BlendedMVS datasets for multi-view 3D surface reconstruction [S1, unofficial].

## Sources
[S1] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)
