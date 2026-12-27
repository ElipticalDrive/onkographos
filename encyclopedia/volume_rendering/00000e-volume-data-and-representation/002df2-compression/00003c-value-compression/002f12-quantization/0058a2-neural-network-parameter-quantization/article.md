# Neural Network Parameter Quantization


## Overview
Neural Network Parameter Quantization compresses the weights, biases, and latent codes of neural networks used for volumetric data representation by mapping continuous floating-point values to discrete representations [S1]. It reduces the memory footprint and bandwidth requirements of high-precision neural volume models [G]. Unlike sibling methods that focus on vector quantization or attribute-specific subsampling, this family applies direct quantization to network parameters, often integrating the process into the training loop or using post-training clustering to maintain queryability [S1][S2, unofficial].

## Shared principles

## Subtopics

### [Differentiable Quantization for Neural Fields](10195-differentiable-quantization-for-neural-fields.md)
Differentiable quantization reduces the memory footprint of neural radiance fields by mapping continuous grid parameters to discrete byte-level values during the optimization phase, rather than applying quantization post-training. It solves the rendering quality degradation caused by the mismatch between the continuous optimized model and the discrete rendered model. Choose this when training neural fields from scratch and minimizing render-time memory is critical.

### [Neural Implicit Network Compression](10414-neural-implicit-network-compression.md)
Neural Implicit Network Compression (NeurComp) compresses scientific volumetric data by training a coordinate-based Multi-Layer Perceptron (MLP) with SIREN architectures and applying k-means weight quantization. It sets itself apart from siblings by specifically targeting scientific volumes using residual connections and k-means weight quantization, rather than general-purpose neural field quantization. Choose this for scientific volumes where interactive queryability is required and traditional lossy compressors are insufficient.

### [Global Quantization](15134-global-quantization.md)
Global quantization maintains a single shared parameter table for multiple independent small Multi-Layer Perceptrons (MLPs) during fine-tuning, rather than quantizing each network locally. It sets itself apart by leveraging structural redundancy across disjoint volumetric blocks to achieve higher compression ratios than local quantization approaches. Choose this when dealing with hierarchical or block-based neural representations with significant weight redundancy across blocks.

### [Exponent-based Quantization with Priority Promotion](16351-exponent-based-quantization-with-priority-promotion.md)
Exponent-based Quantization with Priority Promotion partitions floating-point numbers into buckets based on their exponent and sign, then reduces the number of buckets using priority promotion to limit indexing bits. It sets itself apart by applying quantization per exponent bucket rather than globally. Choose this when a non-differentiable, deterministic bucketing scheme followed by entropy coding is preferred for weight compression.

### [Latent Vector Quantization with MLP Decoder](16689-latent-vector-quantization-with-mlp-decoder.md)
Latent Vector Quantization with MLP Decoder encodes per-point attributes into a quantized latent vector using a Multi-Layer Perceptron (MLP) decoder. It sets itself apart by using a lightweight, fixed MLP decoder to avoid significant overhead in runtime GPU memory and training speed compared to complex learnable probability models or Gumbel annealing. Choose this for compressing 3D Gaussian attributes while minimizing runtime overhead.

### Fixed-Point Quantization of Rendering MLP
Quantization of the rendering MLP parameters using 13 bits [S1]. Choose this when a simple fixed-point linear quantization scheme is sufficient for compressing MLP weights without clustering or bucketing overhead [S1].

### PNG Parameter Compression (8-bit)
Compresses neural network parameters into a single 8-bit PNG image using min-max normalization and integer quantization [S2, unofficial]. Choose this when a standard image format is required for storage and compatibility, leveraging existing PNG decoders for parameter retrieval [S2, unofficial].

## Background
The method originates from efforts to compress Instant-NGP-based NeRFs, which demonstrated that rendering MLP parameters can be quantized to 13 bits without significant quality loss [S1]. Early approaches focused on post-training quantization, but recent work integrates quantization into the training process to maintain fidelity [S1]. The family is used to reduce memory consumption in neural radiance fields, SIRENs, and 3D Gaussian Splatting representations [S1][S2, unofficial].

## Sources
[S1] How Far can we Compress Instant-NGP-Based NeRF?, https://doi.org/10.1109/cvpr52733.2024.01921, fetched 2026-10-26
[S2] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
