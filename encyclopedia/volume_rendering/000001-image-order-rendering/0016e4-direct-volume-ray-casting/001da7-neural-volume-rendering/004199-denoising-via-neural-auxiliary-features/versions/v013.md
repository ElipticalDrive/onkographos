# Denoising via Neural Auxiliary Features

Also called: Neural denoising for path-traced volume rendering, Volumetric neural denoising

## Overview
Denoising via Neural Auxiliary Features addresses the high-variance noise inherent in low-sample path-traced volume rendering by learning a mapping from noisy radiance and auxiliary geometric features to clean images [S1, unofficial]. Unlike surface-only denoisers that rely on well-defined depth and normals, this family exploits spatial and volumetric correlations to reconstruct high-quality images from low-sample renderings (1–16 samples per pixel), trading unbiased Monte Carlo convergence for biased neural reconstruction [S1, unofficial]. It sets itself apart from sibling methods like [NeRF Volumetric Rendering (Coarse/Fine Sampling)](979-nerf-volumetric-rendering-coarse-fine-sampling.md) and [Iterative Ray Marching with Neural Volume Inference](1494-iterative-ray-marching-with-neural-volume-inference.md) by operating directly on the rendered image domain using auxiliary buffers to suppress noise, rather than optimizing the underlying volume representation or modifying the ray marching process.

## Shared principles
All methods in this family share the following core mechanism:

1.  **Auxiliary Feature Utilization**: The denoiser takes as input not only the noisy radiance image but also auxiliary features derived from the rendering process. In volumetric contexts, these features are critical because standard surface features (depth, normals) are often ill-defined or noisy within participating media [S1, unofficial]. Common auxiliary inputs include model-space position, world-space normal, gradient magnitude, optical thickness, and depths/positions from first surface-like interactions or scattering events [S1, unofficial].
2.  **Neural Reconstruction**: A neural network is trained to map the noisy input tensor (radiance + auxiliary features) to a clean output tensor [S1, unofficial]. The network learns to suppress noise while preserving high-frequency details such as specular highlights and anatomical structures [S1, unofficial].
3.  **Training Objective**: Methods are trained using supervised loss functions on paired noisy and ground-truth renderings to minimize reconstruction error [S1, unofficial].

## Subtopics

### [U-Net Based Denoising](12307-u-net-based-denoising.md)
Applies a U-Net architecture to map noisy inputs to clean outputs using an encoder-decoder structure with skip connections. It is chosen for its ability to directly learn the denoising mapping from auxiliary features.

### [Joint Loss for Sparse-View 3D Gaussian Splatting Denoising](13069-joint-loss-for-sparse-view-3d-gaussian-splatting-denoising.md)
Defines a composite objective function that balances low-frequency agreement with high-frequency fidelity. It sets itself apart by explicitly decoupling loss terms to address the trade-off between noise suppression and over-sharpening in sparse-view scenarios.

### [Spatiotemporal Kernel Prediction Network for VPT](13214-spatiotemporal-kernel-prediction-network-for-vpt.md)
Uses a dual-stream encoder and Multi-Head Spatiotemporal Kernel Prediction Layer to predict per-pixel temporal and spatial filter kernels. It sets itself apart by decoupling the encoding of low-noise auxiliary features (G-buffers) from high-noise radiance to reduce color bias.

### Dual autoencoder denoising
A dual autoencoder architecture that separates high-frequency direct lighting effects from low-frequency indirect lighting to denoise path-traced medical volumetric data [S1, unofficial]. It processes high-frequency direct lighting via primary features from first scatter events (model-space position, world-space normal, gradient magnitude, optical thickness) and handles low-frequency indirect lighting via secondary features from subsequent scatters [S1, unofficial]. The outputs are combined with a relativistic discriminator and a loss function that preserves specular detail to retain anatomical detail [S1, unofficial]. Trained on approximately 3000 frames of medical CT scans with 1024 spp ground truth, it achieves 30.50 dB PSNR and 0.915 SSIM on known scans with unknown transfer functions at 1 spp, outperforming OpenImageDenoise by approximately 6 dB PSNR [S1, unofficial]. However, it exhibits limited generalization beyond medical CT anatomy (PSNR dropped from 32.98 to 24.75 dB on unknown scans and transfer functions), requires approximately 131ms per frame (unsuitable for interactive visualization), and limits temporal reprojection to three frames to prevent noise accumulation artifacts [S1, unofficial].

### Neural bilateral grid denoising
A denoising method employing neural bilateral grids with volumetric auxiliary features for path-traced volume rendering [S1, unofficial]. It uses auxiliary features including depths, positions, and normals from the first surface-like interaction and the first scattering event [S1, unofficial]. The method matches 16 spp quality at 1 spp with a denoising time of 17ms for 1024×1024 resolution, achieving a PSNR of 30.52 and SSIM of 0.966 [S1, unofficial].

### Dual-input feature fusion denoising
A denoising method introducing dual-input feature fusion with radiance decomposition weighted by transmittance to separate low-noise SDF components from high-noise quotient components [S1, unofficial]. It performs radiance decomposition, separates components, and uses learned weight map blending for superior temporal stability [S1, unofficial]. It achieves real-time 4 spp denoising in approximately 20ms at 2560×1440 resolution [S1, unofficial].

### Certainty Mask Guidance for Denoising
Uses the certainty mask ($1 - M_{\bar{c}}$) derived from 3DGS uncertainty as guidance during the diffusion denoising process to improve view synthesis consistency [S2]. Using the raw uncertainty mask $M_{\bar{c}}$ as guidance causes significant inconsistency and worse performance compared to using the certainty mask [S2].

### AI-based Denoising
A technique using neural networks to denoise volume rendering, outperforming traditional spatiotemporal filters at low sample counts [S3, unofficial]. It requires training data specific to volume types [S3, unofficial].

## Background
The challenge of denoising path-traced volume rendering stems from the high variance associated with low sample counts (1–16 samples per pixel) required for interactive frame rates [S1, unofficial]. Existing surface-only denoisers fail on participating media because auxiliary features like depth and normals are ill-defined or unavailable throughout scattering volumes [S1, unofficial]. Hofmann et al. pioneered neural denoising for path-traced medical volumetric data by introducing a dual autoencoder architecture that separates direct and indirect lighting effects [S1, unofficial]. Subsequent work by Jabbireddy et al. introduced neural bilateral grids with volumetric auxiliary features, while Xu et al. proposed dual-input feature fusion with radiance decomposition [S1, unofficial]. Engel and Ropinski explored predicting per-voxel ambient occlusion volumes using 3D convolutional encoder-decoders [S1, unofficial]. More recently, methods have incorporated certainty masks from 3D Gaussian Splatting for diffusion-based denoising [S2] and AI-based approaches that outperform traditional filters [S3, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S2] FreeFix: Boosting 3D Gaussian Splatting via Fine-Tuning-Free Diffusion Models, https://doi.org/10.1109/3dv69130.2026.00109, fetched 2026-10-30
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
