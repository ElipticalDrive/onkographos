# Auto-Encoder (ANN) Compression for Voxel Maps

Also called: AE Compression, Neural Network Compression

## Overview
Auto-Encoder (ANN) compression for voxel maps uses a non-linear neural network to learn a compressed latent representation of voxel data, aiming to reduce storage and transmission costs while preserving structural integrity for downstream tasks like mapping or pose estimation [S1]. Unlike linear methods such as PCA, this approach models complex, non-linear correlations within the voxel space, though empirical results indicate it yields higher reconstruction error (MSE) than PCA for the same latent dimension, while offering superior performance in metric tasks like Absolute Trajectory Error (ATE) [S1].

## How it works
**Inputs and Outputs:**
- Input: A batch of voxel map blocks or descriptors (e.g., TSDF values or feature vectors) [S1].
- Output: A compressed latent code of dimension $d$ and, upon decoding, a reconstructed voxel block [S1].

**Data Structures:**
The network is a fully connected feed-forward autoencoder [S1]. The cited implementation uses a symmetric 5-layer architecture:
- Layer 1: Maps input dimension $N$ to 4096 nodes.
- Layer 2: Maps 4096 to 512 nodes.
- Layer 3 (Bottleneck): Maps 512 to $d$ nodes.
- Layer 4: Maps $d$ to 512 nodes.
- Layer 5: Maps 512 back to $N$ nodes.
Sigmoid activation functions are applied to all hidden layers [S1].

**Training Procedure:**
1. **Data Preparation:** The dataset is divided into 400 batches containing 500 samples each [S1].
2. **Split:** 300 batches are allocated for training, 50 for testing, and 50 for validation [S1].
3. **Optimization:** Batch gradient descent is used to minimize the reconstruction error between input voxel data and the decoded output [S1].
4. **Stopping Criterion:** Training halts when the change in reconstruction error on the validation set falls below a predefined threshold [S1].
5. **Implementation:** Matrix-vector and array computations are executed on the GPU using cuBLAS and Thrust libraries [S1].

**Reconstruction and Loss:**
The decoder network $D(z)$ maps a latent code $z$ to a reconstructed voxel block $\hat{x}$ [G]. The training minimizes the Mean Squared Error (MSE) loss:
$$ L = \frac{1}{M} \sum_{i=1}^{M} \|x_i - D(E(x_i))\|^2 $$
where $x_i$ is the input block, $E$ is the encoder, $D$ is the decoder, and $M$ is the batch size [G].

**Parameters:**
- **Latent Dimension ($d$):** Tested values include 32, 64, and 128 [S1].
- **Hidden Layer Sizes:** 4096 and 512 nodes [S1].
- **Activation:** Sigmoid [S1].

**Edge Cases and Pitfalls:**
- **Reconstruction Fidelity:** ANN encoders consistently produce higher MSE than PCA encoders for equivalent latent dimensions [S1].
- **Convergence:** The choice of stopping criterion is critical; validation error must be monitored to prevent overfitting [S1].

## Subtopics

### [Mask-based Color Compression Routing](19109-mask-based-color-compression-routing.md)
A module that deduces binary masks to determine whether Gaussian color attributes should be directly quantized or processed through an autoencoder, balancing size and fidelity while preserving structural integrity. It splits color attributes into two compression paths using a binary mask, routing one path through an autoencoder for redundancy elimination and the other through direct entropy-constrained compression. Unlike methods that degrade parameter values or alter the 3DGS structure, it preserves both values and structural integrity, enabling an optimization-free design.

## Operating characteristics
- **Time Complexity:** Training requires iterative gradient descent over batches [S1]. Inference (encoding/decoding) is dominated by matrix multiplications, optimized via GPU libraries (cuBLAS/Thrust) [S1].
- **Memory Complexity:** The model stores weights for the 5-layer network [S1]. The latent code size is $d$ per block [S1].
- **Measured Performance:** NN 128 achieved $45.66 \pm 4.25$ MSE, compared to PCA 128's $26.88 \pm 2.57$ [S1]. NN 128 achieved a mean ATE of $0.13 \pm 0.20$ m, which is better than PCA 128's $0.56 \pm 0.68$ m [S1].
- **Strengths:** Better performance in downstream metric tasks (ATE) despite higher reconstruction error; non-linear modeling capability [S1].
- **Limitations:** Higher reconstruction error (MSE) compared to linear PCA; complex training process; requires GPU for efficient implementation [S1].

## Background
This method was proposed in the context of compressed voxel-based mapping for robotics, specifically for dense TSDF space mapping [S1]. It was tested against Principal Component Analysis (PCA) compression to evaluate whether non-linear neural networks could capture the statistical structure of voxel data for autonomous navigation, though ANN encoders generally yielded worse reconstruction fidelity than PCA [S1].

## Sources
[S1] Compressed Voxel-Based Mapping Using Unsupervised Learning, https://doi.org/10.3390/robotics6030015, fetched 2026-10-26
