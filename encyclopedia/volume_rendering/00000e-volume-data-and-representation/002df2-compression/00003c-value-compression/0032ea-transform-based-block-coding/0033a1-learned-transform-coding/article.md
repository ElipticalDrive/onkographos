# Learned Transform Coding

Also called: Lossy Transform Coding, Neural Transform Coding

## Overview
Learned Transform Coding is a compression approach used when direct rate-distortion optimization is intractable for high-dimensional data [S1]. It transforms input data $x$ into a latent representation $z$ via an encoder $E$, recovers a lossy version $\hat{x}$ from a quantized latent $\hat{z}$ via a decoder $D$, and optimizes both transformations jointly with a learned probability model for the latent [S1]. It differs from standard transform coding by replacing fixed linear transforms (like DCT or Wavelets) with differentiable neural networks trained to minimize a specific rate-distortion objective, enabling non-linear feature extraction and adaptive entropy modeling [S1].

## How it works
**Inputs and Outputs:**
- Input: High-dimensional data block $x$ (e.g., a volume tile or image patch) [S1].
- Output: A variable-length bitstream representing the quantized latent codes [S1].

**Data Structures:**
Exact memory layouts and bit-packing are not given in the sources [S1]. The method relies on the following parameters and representations [S1]:
- Encoder parameters $\theta_e$: Weights of the neural network $E$ [S1].
- Decoder parameters $\theta_d$: Weights of the neural network $D$ [S1].
- Entropy model parameters $\phi$: Parameters defining the probability distribution $p_{\hat{z}}$ [S1].
- Latent representation $z$: Continuous output of the encoder [S1].
- Quantized latent $\hat{z}$: Discretized version of $z$ [S1].

**Steps:**
1. **Encode:** Compute the continuous latent representation $z$ by passing the input $x$ through the encoder network:
   $$ z = E(x; \theta_e) $$
2. **Quantize:** Discretize the latent representation to obtain $\hat{z}$:
   $$ \hat{z} = Q(z) $$
3. **Model:** Compute the bit rate $R$ based on the learned probability model $p_{\hat{z}}$ for the quantized latent $\hat{z}$:
   $$ R(\hat{z}; \phi) = -\log p_{\hat{z}}(\hat{z}; \phi) $$
   The probability model $p_{\hat{z}}$ is typically a neural network that predicts distribution parameters (e.g., Gaussian) for each element of $\hat{z}$ [S1].
4. **Decode:** Recover the approximate reconstruction $\hat{x}$ from the quantized latent:
   $$ \hat{x} = D(\hat{z}; \theta_d) $$
5. **Entropy Code:** Convert $\hat{z}$ into a variable-length bit string using entropy coding (e.g., arithmetic coding) based on the learned prior distribution $p_{\hat{z}}$ [S1].

**Optimization Objective:**
The parameters $\theta = \{\theta_e, \theta_d\}$ and $\phi$ are optimized jointly to minimize the rate-distortion cost:
$$ \arg \min_{\theta, \phi} D(x, \hat{x}; \theta) + \lambda R(\hat{z}; \phi) $$
where $D(x, \hat{x}; \theta)$ is a distortion metric (e.g., MSE, L1, or perceptual metrics like Wasserstein Distance), $R(\hat{z}; \phi)$ is the estimated bit rate, and $\lambda$ is the rate-distortion trade-off parameter [S1]. The total bit rate for a dataset of size $N$ is defined as:
$$ R(\hat{Z}) = -\frac{1}{N} \sum_{i=1}^N \log p_{\hat{z}}(\hat{z}_i; \phi) $$
[S1].

**Parameters:**
- $\lambda$: Rate-distortion trade-off parameter. Higher values yield better bit rates at the expense of increased distortion [S1].
- $p_{\hat{z}}$: Learned probability model (prior) for the quantized latent $\hat{z}$, with parameters $\phi$ [S1].

**Edge Cases and Pitfalls:**
- **Quantization Non-differentiability:** The quantization step $Q(z)$ is non-differentiable, requiring techniques like straight-through estimators or surrogate gradients for end-to-end training [S1].
- **Precision and Boundaries:** Standard floating-point precision is typically used for encoder/decoder weights, but quantization introduces discrete steps that can cause gradient vanishing if not handled with surrogate gradients [S1]. Boundary conditions for volume tiles are handled by processing each block independently, as the method operates on localized data blocks [G].

## Subtopics

### [Variational Autoencoder-based Compression](10442-variational-autoencoder-based-compression.md)
Variational Autoencoder-based Compression uses encoder-decoder pairs to learn compressed latent codes that reconstruct input volume data, imposing a probabilistic latent structure that enables sampling and interpolation. It differs from standard autoencoders by enforcing this probabilistic structure, and from deterministic learned transform coding by optimizing the latent distribution rather than just a point estimate, making it suitable for both lossy compression (where the latent code replaces the original grid) and feature learning. When to choose: When the application requires generative capabilities, uncertainty quantification, or smooth interpolation across latent space.

### [Feature Encoder and Decoder with Hyperprior](16607-feature-encoder-and-decoder-with-hyperprior.md)
This method compresses the feature planes of hybrid Neural Radiance Fields (NeRF) by mapping them into a latent space, quantizing them, and using a hyperprior to estimate probability distributions for entropy coding. It addresses the failure of directly applying standard neural image compression to NeRF feature planes, which yields poor rate-distortion performance. It sets itself apart from Variational Autoencoder-based Compression by explicitly incorporating a feature compensation module to recover high-frequency residuals lost during quantization, rather than relying solely on the latent reconstruction. When to choose: When compressing hybrid NeRF feature planes where standard neural compression fails to preserve high-frequency details.

### [LVAC (Learned Volumetric Attribute Compression)](24047-lvac-learned-volumetric-attribute-compression.md)
LVAC is a volumetric point cloud attribute compression framework that models attributes as samples of a vector-valued volumetric function, tiles space into hierarchical blocks, and represents each block using a coordinate-based neural network (CBN) conditioned on a latent vector. It sets itself apart from its siblings by jointly optimizing the latent vectors and CBN parameters end-to-end via backpropagation through a differentiable compression pipeline, whereas [Variational Autoencoder-based Compression](10442-variational-autoencoder-based-compression.md) typically relies on probabilistic latent spaces and [Feature Encoder and Decoder with Hyperprior](16607-feature-encoder-and-decoder-with-hyperprior.md) uses explicit hyperpriors for entropy modeling without the specific hierarchical block-based CBN conditioning. LVAC exceeds the rate-distortion performance of classic RAHT by 2–4 dB by introducing non-linear volumetric functions, whereas RAHT uses linear transforms. When to choose: When compressing volumetric point cloud attributes where non-linear modeling and hierarchical block conditioning provide superior rate-distortion trade-offs.

### Sliced-Wasserstein Autoencoder Compression
Replaces the linear regression predictor in SZ2.1 with a pre-trained Sliced-Wasserstein autoencoder (SWAE) in an error-bounded compression framework [S2, unofficial]. For each data block, it selects whichever predictor (autoencoder or Lorenzo) achieves lower l1 loss [S2, unofficial]. It applies linear-scale quantization followed by Huffman and Zstd encoding [S2, unofficial]. The SWAE is selected from eight autoencoder variants for its highest reconstruction PSNR [S2, unofficial]. On volumes up to $512^3$ (NYX cosmology), it achieved 100–800% higher compression ratios than SZ2.1 and ZFP at matched PSNR [S2, unofficial]. However, compression throughput is 12–68 MB/s, an order of magnitude below that of the unmodified SZ pipeline [S2, unofficial].

### Overfitted Image Codec with Common Randomness
A codec architecture overfitted to a single input image, using WD as distortion objective, where pseudo-random Gaussian noise is shared between encoding and decoding via synchronized random seeds [S3, unofficial]. It back-propagates a training loss composed of rate and distortion terms to overfit all components to the input image [S3, unofficial]. The layout consists of grid-based learnable image latents, a hyperprior network (models probability distribution for entropy coding), and a lightweight decoder (reconstructs RGB samples sample-by-sample) [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Training is computationally expensive due to the need to optimize neural networks for both reconstruction and entropy modeling [S1]. Inference throughput for autoencoder-based variants (e.g., AE-SZ) is 12–68 MB/s, an order of magnitude below traditional pipelines like SZ [S2, unofficial].
- **Memory Complexity:** Requires storing the neural network weights ($\theta_e, \theta_d, \phi$) in addition to the compressed bitstream [S1]. The bitstream size is determined by the entropy of the quantized latents [S1].
- **Measured Performance:** On NYX cosmology volumes up to $512^3$, AE-SZ achieved 100–800% higher compression ratios than SZ2.1 and ZFP at matched PSNR [S2, unofficial].
- **Scaling:** Performance scales with the complexity of the learned priors and the capacity of the encoder/decoder networks, but throughput remains bottlenecked by neural network inference compared to linear transforms [S2, unofficial].
- **Strengths:** Can achieve superior rate-distortion performance on complex, non-stationary data by learning data-specific priors and non-linear transforms [S1]. Supports perceptual optimization using metrics like Wasserstein Distance [S3, unofficial].
- **Limitations:** High training cost [S1]. Throughput is significantly lower than optimized linear/transform pipelines [S2, unofficial].
- **When to Use:** When direct rate-distortion optimization is intractable and data benefits from learned non-linear representations [S1].
- **When Not to Use:** When strict error bounds are required (some variants lack formal guarantees) or when computational resources for training are limited [S1][S2, unofficial].

## Background
Learned Transform Coding originates from the application of deep learning to image and video compression, where neural networks replace traditional linear transforms and hand-crafted entropy models [S1]. It emerged as a solution to the intractability of direct rate-distortion optimization for high-dimensional data [S1]. Key developments include the integration of autoencoders into error-bounded compression frameworks (e.g., AE-SZ) and the use of perceptual metrics like Wasserstein Distance for training overfitted codecs [S2, S3, unofficial].

## Sources
[S1] Deep Implicit Volume Compression, https://doi.org/10.1109/cvpr42600.2020.00137, fetched 2026-10-26
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S3] Seeing What Matters: Perceptual Wrapper with Common Randomness for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.11782, fetched 2026-10-29 (unofficial)
