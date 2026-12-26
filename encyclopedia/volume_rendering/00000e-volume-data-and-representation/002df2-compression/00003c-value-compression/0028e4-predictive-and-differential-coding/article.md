# Predictive and Differential Coding

Also called: Differential Pulse Code Modulation (DPCM), Linear Predictive Coding (LPC)

## Overview
Predictive and Differential Coding compresses volumetric data by exploiting statistical redundancy between adjacent samples, encoding the difference (residual) between the actual value and a predicted value rather than the absolute values [G]. Unlike transform-based siblings that decompose the volume into frequency subbands, this family operates directly on spatial or temporal neighborhoods to minimize the entropy of the resulting residuals [G]. It is distinguished from [Transform-based Block Coding](6882-transform-based-block-coding.md) by avoiding multi-stage linear transforms, relying instead on adaptive or fixed spatial/temporal prediction models [G].

## Shared principles
All methods in this family share the mechanism of estimating a sample's value $V_{pred}$ from previously processed neighbors or reference frames, computing a residual $R = V_{actual} - V_{pred}$, and encoding $R$ [G].

1. **Prediction:** The core operation generates $V_{pred}$ from a causal neighborhood (spatial) or a reference frame (temporal) [G].
2. **Residual Calculation:** The residual $R = V_{actual} - V_{pred}$ is computed [G].
3. **Entropy Coding:** The residuals are encoded using entropy coding (e.g., Huffman, Arithmetic, or Range coding) [G].
4. **Closed-Loop vs. Open-Loop:** In temporal or iterative contexts, a closed-loop structure is often required where the decoder uses its reconstructed value (not the original) as the predictor for the next step to prevent error accumulation [G].

## Subtopics

### [JPEG-LS](2887-jpeg-ls.md)
JPEG-LS is a predictive and differential coding method for image and volumetric data compression [G]. It builds on the parent family's mechanism of estimating a sample's value from causal neighbors, computing a residual, and encoding it [G]. Unlike transform-based siblings, it avoids multi-stage transforms, relying instead on adaptive prediction and context-based entropy coding [G].

### [Residual Coding for Volumetric Compression](6518-residual-coding-for-volumetric-compression.md)
Residual coding is a technique that improves the compression performance (reconstructed image quality) of volumetric codecs by encoding the difference between the original image and the direct reconstructed image from the volume without quantization or coding. It does not contribute to view synthesis quality and may deteriorate it. Unlike standard video codecs where residuals depend on the quantization level, here the residuals are derived from the unquantized volume reconstruction, making them similar across all bitrates.

### [Lorenz Predictor with Arithmetic Coding](8070-lorenz-predictor-with-arithmetic-coding.md)
The Lorenz Predictor with Arithmetic Coding is a lossless compression method for $n$-dimensional scalar fields that estimates the value of a sample from its $2^n - 1$ previously visited neighbors in a regular grid to generate residuals, which are then encoded using arithmetic coding. It is distinguished from anisotropic scanline predictors by being isotropic, exploiting data coherence in all dimensions, and is the simplest isotropic predictor capable of exactly reconstructing all polynomials of degree less than $n$.

### [RDLS-SS-DWT+Pred](11251-rdls-ss-dwt-pred.md)
RDLS-SS-DWT+Pred is a lossless volumetric compression method that constructs a hybrid transform by combining 3D-DWT with reversible denoising lifting steps (RDLS), step skipping (SS), and predictive coding. It solves the problem of high entropy in wavelet subbands by applying spatial prediction to the final subbands of the RDLS-SS-DWT transform. It sets itself apart from its parent [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) by integrating prediction specifically into the post-processing stage of a modified DWT, and from its sibling [SS-DWT+Pred](6518-ss-dwt-pred.md) by including the RDLS denoising stage, although sources note that RDLS offers negligible bitrate improvement over SS-DWT+Pred alone.

### [Spatial Predictive Coding](12623-spatial-predictive-coding.md)
Spatial Predictive Coding reduces information redundancy in voxel grids by exploiting statistical dependence between spatially adjacent samples, analogous to adjacent pixel correlation in images. It sets itself apart from sibling methods by constructing a reference graph to select the optimal neighbor via Sum of Absolute Differences (SAD) and by performing quantization *before* prediction to improve parallelism. Unlike methods that predict density, this approach targets feature grids (e.g., color) where storage costs are significantly higher.

### [Temporal Prediction](12644-temporal-prediction.md)
Temporal prediction compresses time-variant volumetric datasets by exploiting temporal coherence, assuming that voxel values or their representations remain similar between consecutive time steps. It differs from spatial prediction methods by operating on sequences of values at a single spatial location across time, or by comparing transform coefficients between frames, rather than relying on spatial neighborhood correlations within a single static volume.

### Directional Linear Predictive Coding
- **Definition:** Compresses hologram interference patterns losslessly by exploiting directional correlation using DPCM and linear prediction [S1, unofficial].
- **Steps:**
    1. Segment interference patterns into blocks [S1, unofficial].
    2. Scan the pixels in eight directions for each block [S1, unofficial].
    3. Calculate entropy in each direction [S1, unofficial].
    4. Determine the direction with minimum entropy [S1, unofficial].
    5. Encode the difference by DPCM in the determined direction [S1, unofficial].
    6. Calculate prediction coefficients for the determined direction [S1, unofficial].
    7. Use DPCM only to determine the prediction direction for the original pixel [S1, unofficial].
    8. Calculate the difference between the predicted and the original pixel [S1, unofficial].
- **Performance:** The first process (directional DPCM) achieved a compression rate of 26.7% [S1, unofficial].

### Functional Representation (Spherical Ellipsoids)
- **Definition:** An approach similar to inter-frame delta encoding but encoding data with a functional representation based on spherical ellipsoids [S2].

### Component-Dependent Encoding
- **Definition:** A scaling and shifting encoding applied to logarithmically encoded densities to better approximate the signal with fewer Fourier components, specifically addressing underestimation of variations [S3].
- **Steps:**
    1. Calculate $\sigma_{shift}$ based on the presence of zero-density values in the time sequence [S3].
    2. Apply $ecomp$ only during FPO construction for initialization; do not store $\sigma_{shift}$ or the inverse for rendering or fine-tuning [S3].
- **Formula:**
    - The scaling factor $s(K_\sigma)$ is defined as $0.5 \cdot (K_\sigma + 1) / T$ [S3].
    - The shift value $\sigma_{shift}$ is defined as the average density $\bar{\sigma}$ if any time step $t$ has $\sigma(t)=0$, otherwise $0$ [S3].
- **Pitfall:** If $\sigma_{shift}$ is applied to leaves with only positive $\sigma$ values, it can push densities below zero, causing holes in the reconstructed model [S3].

### Intelligent Frame Difference Detection
- **Steps:**
    1. An intelligent module identifies frame-by-frame differences produced in time for every image frame [S4].
    2. Changes in compression and storage are made taking into account only areas with activity in real time or areas with changes in consecutive images [S4].
- **Parameter:** Risk level: Low level of risk and loss for images is required because it involves human images and complex images [S4].

## Background
Predictive coding has long been a staple in image and video compression. In volume rendering, its application has expanded to handle the high redundancy in 3D scalar fields, holographic interference patterns, and time-varying datasets. Early work applied lossless linear predictive coding to hologram interference patterns by exploiting directional correlation [S1, unofficial]. Subsequent surveys noted the use of delta encoding and functional representations based on spherical ellipsoids for time-varying data [S2]. More recently, component-dependent encoding has been integrated into Fourier PlenOctree construction to improve approximation of time-variant densities [S3]. Additionally, intelligent frame difference detection has been proposed to optimize compression and storage by targeting areas with temporal activity in medical and complex imagery [S4].

## Sources
[S1] Holographic display method for volume data by volume rendering, https://www.researchgate.net/publication/330223296_Holographic_display_method_for_volume_data_by_volume_rendering, fetched 2026-10-27 (unofficial)
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] FPO++: efficient encoding and rendering of dynamic neural radiance fields by analyzing and enhancing Fourier PlenOctrees, https://doi.org/10.1007/s00371-024-03475-3, fetched 2026-10-26
[S4] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
