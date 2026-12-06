# Data Compression and Storage Optimization


## Overview
This family addresses the high memory footprint and storage costs of 3D Gaussian Splatting scenes by reducing the size of per-Gaussian attributes and scene representations [S1, S2, unofficial]. Unlike sibling methods that focus on rendering acceleration (e.g., [Hardware and Computational Acceleration](16214-hardware-and-computational-acceleration.md)) or geometric simplification (e.g., [Local-GS](23282-local-gs.md)), these methods specifically target the data representation itself to minimize size while preserving visual fidelity [S1, S2, unofficial].

## Shared principles
All methods in this family share the rendering and acceleration principles defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md).

## Subtopics

### [ASCII-Based Data Compression](11820-ascii-based-data-compression.md)
Optimizes data transmission during training by encoding numerical values into ASCII strings, reducing payload size compared to binary packing [11820-ascii-based-data-compression.md]. It uses Base 95 (ASCII 32–126) for integers and Base 94 (with `~` separator) for floats, specifically optimizing color matrices by rounding to 1 decimal place [11820-ascii-based-data-compression.md].

### [Sensitivity-Aware Vector Clustering](12167-sensitivity-aware-vector-clustering.md)
Reduces storage by clustering spherical harmonic (SH) coefficients and shape parameters into codebooks using sensitivity-aware vector quantization [12167-sensitivity-aware-vector-clustering.md]. It calculates parameter sensitivity via energy gradients to prioritize preserving critical details, using weighted k-means and quantization-aware training to recover quality [12167-sensitivity-aware-vector-clustering.md].

### [Compact 3D Gaussian Representation (C3DGS)](12927-compact-3d-gaussian-representation-c3dgs.md)
Compresses scenes by replacing per-Gaussian attributes with a hash-based grid neural field for color and a geometric codebook for scale/rotation [12927-compact-3d-gaussian-representation-c3dgs.md]. It uses a learnable binary mask to prune redundant Gaussians based on volume metrics, exploiting spatial redundancy more aggressively than global scoring methods [12927-compact-3d-gaussian-representation-c3dgs.md].

### [Monte Carlo Specular Energy Aggregator](15439-monte-carlo-specular-energy-aggregator.md)
Compresses high-order SH (e.g., degree 3) into low-order (e.g., degree 1) by aggregating specular residual energy via Monte Carlo sampling [15439-monte-carlo-specular-energy-aggregator.md]. It maps aggregated energy latents to low-order coefficients using an MLP, refining details with an attribute-conditioned enhancement module, avoiding the ringing artifacts of naive high-order SH [15439-monte-carlo-specular-energy-aggregator.md].

### Sparse Adaptive Scalable Compact Gaussian Splatting
A compression method that utilizes vector clustering to encode color and geometric attributes into two codebooks, guided by sensitivity-aware k-means [S1, unofficial].

### 3DGS Quantization Compression
Reduces storage footprint by quantizing per-Gaussian attributes and using codebooks, achieving ~10x smaller sizes without significant quality loss [S2, unofficial]. It stores position and scales as FP16, opacity as INT8, and SH coefficients as INT8 or via codebooks [S2, unofficial].

## Background
The rapid adoption of 3D Gaussian Splatting highlighted the need for efficient scene storage and transmission [S1, S2, unofficial]. Early methods like LightGaussian focused on pruning and attribute quantization [S1, S2, unofficial]. Subsequent research introduced codebook-based approaches (CompGS, C3DGS) and sensitivity-aware clustering (SASCGS) to reduce storage overhead [S1, unofficial].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
