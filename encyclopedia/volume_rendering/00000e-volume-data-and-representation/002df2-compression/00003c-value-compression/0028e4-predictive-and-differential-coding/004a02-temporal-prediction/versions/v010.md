# Temporal Prediction


## Overview
Temporal prediction compresses time-variant volumetric datasets by exploiting temporal coherence, assuming that voxel values or their representations remain similar between consecutive time steps [S1]. It differs from spatial prediction methods by operating on sequences of values at a single spatial location across time, or by comparing transform coefficients between frames, rather than relying on spatial neighborhood correlations within a single static volume [S1].

## Shared principles
All methods in this family share the mechanism of estimating a sample's value $V_{pred}$ from previously processed neighbors or reference frames, computing a residual $R = V_{actual} - V_{pred}$, and encoding $R$ [G].

1. **Prediction:** The core operation generates $V_{pred}$ from a causal neighborhood (spatial) or a reference frame (temporal) [G].
2. **Residual Calculation:** The residual $R = V_{actual} - V_{pred}$ is computed [G].
3. **Entropy Coding:** The residuals are encoded using entropy coding (e.g., Huffman, Arithmetic, or Range coding) [G].
4. **Closed-Loop vs. Open-Loop:** In temporal or iterative contexts, a closed-loop structure is often required where the decoder uses its reconstructed value (not the original) as the predictor for the next step to prevent error accumulation [G].

## Subtopics

### [Delta Encoding](1096-delta-encoding.md)
Delta Encoding is a predictive compression method for time-varying volume data that exploits temporal coherence by assuming voxel values remain constant between time steps, storing only the difference (residual) between the current and previous values. It distinguishes itself from sibling methods like [MPEG-like Time-Variant Encoding](13596-mpeg-like-time-variant-encoding.md) by using a simple zero-order predictor (identity) rather than motion vectors or transform-domain residuals, making it computationally trivial to implement but strictly sequential in decoding.

### [Residual Updates in Transform Domain](5256-residual-updates-in-transform-domain.md)
Residual Updates in Transform Domain is a temporal prediction method for volume data that operates in the frequency domain rather than the spatial domain. It solves the problem of compressing time-variant volumes by encoding the difference between the current frame's transform coefficients and the previously reconstructed frame's coefficients. Unlike spatial prediction methods, it leverages the energy compaction properties of transforms (specifically DCT) to concentrate residual energy near regions of surface change, improving compressibility for subsequent entropy coding.

### [MPEG-like Time-Variant Encoding](13596-mpeg-like-time-variant-encoding.md)
A compression-based rendering method for time-variant volumetric datasets that applies lossy MPEG-like encoding principles to the data. It differs from spatial prediction methods by operating directly in the compression domain to achieve high compression ratios and fast rendering speeds, leveraging texture mapping hardware for on-the-fly decompression.

### [Difference encoding for time-variant volumes](13616-difference-encoding-for-time-variant-volumes.md)
Difference encoding for time-variant volumes reduces storage and rendering time by exploiting temporal coherence in time-varying volumetric datasets. It sets itself apart from spatial predictive methods by operating on sequences of values at a single spatial location across time steps, transforming the data to expose redundancy for compression.

### Inter-frame Delta Encoding with Haar Wavelets
This variant classifies each time step as either an intra-coded frame or a predictive frame [S1]. All frames are encoded using Haar wavelets, but predictive frames are additionally expressed as deltas with respect to previous frames before encoding [S1].

### Dynamic Rendering with Advection
This approach augments a sample prediction network to take the current time $\tau$ as input, outputting velocities $v_k \in \mathbb{R}^3$ [S2]. It advects sample points $x_k$ to the nearest keyframe time $\tau_i$ using a forward-Euler step: $x_k \leftarrow x_k + v_k(\tau_i - \tau)$ [S2]. This defines a backwards warp with a scene flow field $v_k$ to generate the volume at arbitrary times $\tau$ [S2]. The final color is rendered by summing over samples: $C(o, \vec{\omega}, \tau) = \sum_{k=1}^N w_k L_e(x_k, \vec{\omega}, \tau_i)$, where $w_k = \hat{T}(o, x_k, \tau_i) (1 - e^{-\sigma(x_k, \tau_i) \Delta x_k})$ and $\tau_i$ is the time step of the closest keyframe [S2].

## Background
Early approaches included packing three time steps into RGB channels and using standard vector quantization for 3D-RGB data [S1]. Other methods classified time steps as intra-coded or predictive frames, applying Haar wavelets and delta encoding [S1]. Delta encoding of block data with respect to previous time steps, followed by quantization and LZO compression, was also proposed [S1]. More recent work involves learning hierarchical vector quantization on delta-encoded data [S1] and using dynamic rendering with advection for 6-DoF video [S2].

## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] HyperReel: High-Fidelity 6-DoF Video with Ray-Conditioned Sampling, https://doi.org/10.1109/cvpr52729.2023.01594, fetched 2026-10-26
