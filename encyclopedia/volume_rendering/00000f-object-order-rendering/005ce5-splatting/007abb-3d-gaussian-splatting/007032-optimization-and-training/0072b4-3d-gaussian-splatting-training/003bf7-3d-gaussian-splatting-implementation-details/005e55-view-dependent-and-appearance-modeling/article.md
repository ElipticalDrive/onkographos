# View-Dependent and Appearance Modeling


## Overview
View-Dependent and Appearance Modeling replaces the static or simple spherical harmonic (SH) color attributes of 3D Gaussian primitives with functions that predict color based on the viewing direction, surface geometry, and material properties [G]. This solves the problem of inaccurate rendering of specular highlights, anisotropic reflections, and complex lighting interactions that standard 3D Gaussian Splatting (3DGS) fails to capture due to its Lambertian or low-order SH approximations [S1, unofficial][S2, unofficial]. It sets itself apart from standard 3DGS by explicitly modeling directional reflectance or using neural networks to predict view-dependent residuals [S1, unofficial][S2, unofficial].

## Shared principles
The core mechanism involves augmenting the standard 3D Gaussian primitive attributes (position $\mu$, covariance $\Sigma$, opacity $\alpha$) with appearance parameters that are evaluated as a function of the view direction $v$ or other geometric features [G].
1. **View-Dependent Color Function:** Instead of a fixed color $c$ or a standard SH expansion $c_{SH}(v)$, the color $c(v)$ is computed via a function $f(v, \dots)$ [G]. This function may be:
    * A parametric reflectance model (e.g., GGX microfacet) [S1, unofficial].
    * A neural network (MLP) predicting a residual or full color [S1, unofficial][S2, unofficial].
    * A higher-order or weighted SH expansion [S3].
2. **Rendering Integration:** The computed color $c(v)$ is used in the standard alpha-compositing equation during rasterization [G]:
    $$ C(o, r) = \sum_{j=1}^{J} c_j(v_j) \alpha_j E(G_j, o, r) \prod_{q=1}^{j-1} (1 - \alpha_q E(G_q, o, r)) $$
    where $c_j(v_j)$ is the view-dependent color of the $j$-th Gaussian, $v_j$ is the view direction for that primitive, and $E(G_j, o, r)$ is the spatial weight [G].
3. **Optimization:** The appearance parameters are optimized via gradient descent to minimize the difference between rendered images and ground truth [G].

## Subtopics

### [Anisotropic Reflective Spherical 3D Gaussian Splatting](17311-anisotropic-reflective-spherical-3d-gaussian-splatting.md)
Embeds Anisotropic Spherical Gaussians (ASG) within a Physically Based Rendering (PBR) pipeline, aligning them with GGX microfacet models to model environmental illumination and enable accurate mesh reconstruction via light-transport simulation. Unlike [Spec-Gaussian](17362-spec-gaussian.md), which uses ASG primarily for appearance fitting, ARS-GS strictly embeds ASG within a PBR framework to provide physical constraints during training. It solves the problem of vanishing gradients in highly reflective regions by introducing a shortcut connection mechanism that links spatial coordinates directly to ASG color attributes.

### [Spec-Gaussian](17362-spec-gaussian.md)
A view-dependent appearance modeling method for 3D Gaussian Splatting that utilizes anisotropic spherical Gaussians to approximate scene appearance and handle complex shading like specular and anisotropic components. It builds on the parent principle of replacing the static color attribute with a view-direction-dependent function [View-Dependent and Appearance Modeling](17617-view-dependent-and-appearance-modeling.md), distinguishing itself by explicitly modeling directional reflectance within the Gaussian's angular distribution rather than relying on standard spherical harmonics.

### [Gaussian Splatting in Style](19431-gaussian-splatting-in-style.md)
A method for stylizing complex 3D scenes by learning a mapping between 3D Gaussians and a queried style image, generating novel views conditioned on an input style image while preserving geometric consistency. It differs from sibling methods like [Anisotropic Reflective Spherical 3D Gaussian Splatting](17311-anisotropic-reflective-spherical-3d-gaussian-splatting.md) and [Spec-Gaussian](17362-spec-gaussian.md), which model physical view-dependent reflectance [G], by decoupling geometry from appearance via a neural color module that predicts stylized RGB values based on a latent style code. Unlike post-processing approaches such as [GS-Ada](17617-view-dependent-and-appearance-modeling.md) which apply 2D stylization to rendered views, GSS ensures 3D consistency by training the color prediction module against a 2D stylization guide.

### [HDR Gaussian Splatting](19777-hdr-gaussian-splatting.md)
A framework for 3D High Dynamic Range (HDR) imaging that renders novel HDR views and reconstructs Low Dynamic Range (LDR) images with user-controllable exposure time. It solves the problem of long training times and slow inference speeds associated with NeRF-based HDR novel view synthesis (NVS) methods. It sets itself apart by using a Dual Dynamic Range (DDR) Gaussian point cloud model that stores both HDR and LDR color attributes, employing spherical harmonics for HDR color fitting and a global MLP-based tone-mapper for LDR rendering, processed via two Parallel Differentiable Rasterization (PDR) pipelines.

### View-Dependent Gaussian Splatting (VDGS)
A method to produce more faithful view-dependent effects by modeling 3DGS to represent 3D shapes and predicting attributes like view-dependent color and opacity with a NeRF-like neural network instead of spherical harmonic coefficients [S1, unofficial]. On the MipNeRF 360 dataset, it achieves PSNR 27.66, SSIM 0.809, and LPIPS 0.223 [S1, unofficial].

### Neural Illumination Enhancement
A neural module applied only to non-Lambertian regions to model view-dependent highlights and handle non-Lambertian effects that vanilla 3DGS struggles with [S2, unofficial]. It complements the explicit 3DGS representation by predicting a view-dependent color residual using a lightweight Multilayer Perceptron (MLP) to handle non-Lambertian effects [S2, unofficial]. The MLP takes spatial position (encoded via HashGrid), reflection direction (encoded via SH), and material features (view direction, surface normals, Fresnel term, roughness) as input. The final image is $I = I_g + I_n$, where $I_g$ is the explicit Gaussian image and $I_n$ is the neural residual [S2, unofficial]. Unlike existing methods that struggle with non-Lambertian effects or cache only partial global illumination, NIE enables modeling of view-dependent highlights alongside global illumination caching [S2, unofficial].

### Revised Spherical Harmonics
An SH refinement that introduces a higher-order weighting scheme to dynamically adjust SH coefficients, emphasizing higher-frequency terms in detailed regions and suppressing noise in smooth areas [S3]. The color is computed as $C(x; d) = \sum_{l=0}^{L} \sum_{m=-l}^{l} w_{l,m} c_{l,m} Y_{l,m}(d)$, where $w_{l,m}$ is a learned weight [S3]. The SH-to-RGB calculation is transferred to a specialized SH module rather than being computed inside the rasterizer, cutting 10-15% of unnecessary computation [S3].

## Background
3D Gaussian Splatting (3DGS) originally used spherical harmonics (SH) to represent view-dependent color, which is efficient but limited in capturing high-frequency specularities and complex anisotropic reflections [S1, unofficial]. Subsequent research identified these limitations, leading to various methods for enhancing appearance modeling. View-Dependent Gaussian Splatting (VDGS) proposed using a NeRF-like network to predict attributes [S1, unofficial]. Neural Illumination Enhancement (NIE) added a neural residual for non-Lambertian regions [S2, unofficial]. HDR Gaussian Splatting addressed dynamic range issues [S1, unofficial]. Revised Spherical Harmonics optimized the SH representation itself [S3]. These methods are used in high-fidelity 3D reconstruction, virtual reality, and real-time rendering applications where visual fidelity of materials is critical [G].

## Sources

[S1] Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] Mesh2GS: White-Box 3DGS Construction via Plenoptic Sampling, https://doi.org/10.48550/arXiv.2606.21898, fetched 2026-10-30 (unofficial)
[S3] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
