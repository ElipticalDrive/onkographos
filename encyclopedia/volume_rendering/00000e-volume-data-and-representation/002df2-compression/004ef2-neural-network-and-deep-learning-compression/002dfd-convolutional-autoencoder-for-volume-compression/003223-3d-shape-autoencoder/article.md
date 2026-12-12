# 3D Shape Autoencoder

Also called: Shape prior autoencoder

## Overview
The 3D Shape Autoencoder is a convolutional autoencoder trained to learn a prior distribution of 3D shapes using 3D convolutions [S1, unofficial]. It solves the problem of reconstructing complex 3D geometry from limited input by mapping high-dimensional volumetric data into a compact latent space and back [S1, unofficial]. Unlike standard reconstruction networks that may lack structural consistency, this method explicitly learns a shape prior, enabling sharper results in novel-view synthesis and image relighting by recovering both pose and shape [S1, unofficial].

## How it works
The method consists of an encoder, a bottleneck, and a decoder, all utilizing 3D convolutions.

**Inputs and Outputs:**
*   **Input:** A 3D shape representation (e.g., a voxel grid or signed distance function volume) [S1, unofficial].
*   **Output:** A reconstructed 3D shape volume [S1, unofficial].

**Data Structures:**
1.  **Encoder:** A series of 4 convolutional layers [S1, unofficial].
    *   Layer 1: 64 channels, kernel $5 \times 5 \times 5$, stride 2 [S1, unofficial].
    *   Layer 2: 128 channels, kernel $5 \times 5 \times 5$, stride 2 [S1, unofficial].
    *   Layer 3: 256 channels, kernel $2 \times 2 \times 2$, stride 2 [S1, unofficial].
    *   Layer 4: 512 channels, kernel $2 \times 2 \times 2$, stride 2 [S1, unofficial].
2.  **Bottleneck:**
    *   Fully-connected layer mapping the flattened output of the last encoder layer to a 200-dimensional vector [S1, unofficial].
    *   Sigmoid activation applied to the 200-dimensional vector [S1, unofficial].
    *   Fully-connected layer mapping the 200-dimensional vector to a $(4 \times 4 \times 512)$-dimensional vector [S1, unofficial].
3.  **Decoder:**
    *   Reshape the $(4 \times 4 \times 512)$ vector into a tensor of size $4 \times 4 \times 512$ [S1, unofficial].
    *   Series of 5 transposed convolutional (up-convolution) layers [S1, unofficial].
        *   Layer 1: 256 channels, kernel $4 \times 4 \times 4$, stride 2 [S1, unofficial].
        *   Layer 2: 128 channels, kernel $4 \times 4 \times 4$, stride 2 [S1, unofficial].
        *   Layer 3: 64 channels, kernel $4 \times 4 \times 4$, stride 2 [S1, unofficial].
        *   Layer 4: 32 channels, kernel $4 \times 4 \times 4$, stride 2 [S1, unofficial].
        *   Layer 5: 1 channel, kernel $4 \times 4 \times 4$, stride 1 [S1, unofficial].

**Activation Functions:**
*   **ELU** is used for all layers except the last convolution layer in the encoder and the last convolution layer in the decoder [S1, unofficial].
*   **Sigmoid** is used for the last convolution layer in the encoder and the last convolution layer in the decoder [S1, unofficial].
*   **Sigmoid** is used after the 200-dimensional vector in the bottleneck [S1, unofficial].

**Algorithm:**
The training minimizes the reconstruction error between the input volume and the decoded output [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def elu(x):
    return x if x > 0 else math.exp(x) - 1

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def flatten(x):
    return [val for row in x for val in row]

def linear(x, out_size):
    return [sum(x[i] * w for i, w in enumerate(weights)) for weights in weight_matrix]

def reshape(x, shape):
    return x  # Conceptual reshape to tensor dimensions

def mse(y, t):
    return sum((y_i - t_i) ** 2 for y_i, t_i in zip(y, t)) / len(y)

def conv3d(x, channels, kernel_size, stride):
    # Standard 3D convolution operation
    pass

def conv3d_transpose(x, channels, kernel_size, stride):
    # Standard 3D transposed convolution operation
    pass

def train_3d_shape_autoencoder(input_volume, target_volume, optimizer):
    """
    Trains the 3D shape autoencoder.
    input_volume: Tensor of shape [Batch, D, H, W, C_in]
    target_volume: Tensor of shape [Batch, D, H, W, C_out]
    optimizer: Optimization algorithm
    """
    # Forward pass through Encoder
    # Layer 1: Conv(64, k=5, s=2) + ELU
    x = elu(conv3d(input_volume, channels=64, kernel_size=5, stride=2))
    # Layer 2: Conv(128, k=5, s=2) + ELU
    x = elu(conv3d(x, channels=128, kernel_size=5, stride=2))
    # Layer 3: Conv(256, k=2, s=2) + ELU
    x = elu(conv3d(x, channels=256, kernel_size=2, stride=2))
    # Layer 4: Conv(512, k=2, s=2) + Sigmoid (Last layer of encoder)
    x = sigmoid(conv3d(x, channels=512, kernel_size=2, stride=2))
    
    # Flatten and Bottleneck
    x_flat = flatten(x)
    # FC to 200 dims
    z = linear(x_flat, output_size=200)
    # Sigmoid activation
    z = sigmoid(z)
    # FC to 4*4*512 dims
    z_flat = linear(z, output_size=4 * 4 * 512)
    
    # Reshape to 4x4x512 tensor
    z_tensor = reshape(z_flat, shape=(4, 4, 512))
    
    # Forward pass through Decoder
    # Layer 1: ConvTranspose(256, k=4, s=2) + ELU
    x = elu(conv3d_transpose(z_tensor, channels=256, kernel_size=4, stride=2))
    # Layer 2: ConvTranspose(128, k=4, s=2) + ELU
    x = elu(conv3d_transpose(x, channels=128, kernel_size=4, stride=2))
    # Layer 3: ConvTranspose(64, k=4, s=2) + ELU
    x = elu(conv3d_transpose(x, channels=64, kernel_size=4, stride=2))
    # Layer 4: ConvTranspose(32, k=4, s=2) + ELU
    x = elu(conv3d_transpose(x, channels=32, kernel_size=4, stride=2))
    # Layer 5: ConvTranspose(1, k=4, s=1) + Sigmoid (Last layer of decoder)
    output = sigmoid(conv3d_transpose(x, channels=1, kernel_size=4, stride=1))
    
    # Compute Loss
    loss = mse(output, target_volume)
    
    # Backpropagate and optimize
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    return loss
```

**Parameters:**
*   **Latent Dimension:** 200 [S1, unofficial].
*   **Intermediate Tensor Size:** $4 \times 4 \times 512$ [S1, unofficial].
*   **Activation:** ELU for hidden layers, Sigmoid for output and bottleneck [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The use of Sigmoid at the output limits the range of the reconstructed values to $[0, 1]$, which may require normalization of the input data [S1, unofficial].
*   Further work is needed to improve the speed and performance of this method [S1, unofficial].

## Subtopics

### [Conditional Adversarial Autoencoder](14796-conditional-adversarial-autoencoder.md)
The Conditional Adversarial Autoencoder (CAE) is a reconstruction pipeline variant that adapts the $\pi$-GAN architecture by dropping the explicit latent code injection step. Instead of sampling or optimizing a latent vector, it trains only the reconstruction and conditional adversarial objectives directly. Unlike full GAN inversion pipelines that rely on a latent connection step, this approach attempts direct conditional generation but is noted to suffer from optimization difficulties that cause visible 3D inconsistencies despite decent reconstruction quality.

### [Latent Voxel Auto-Encoder](17589-latent-voxel-auto-encoder.md)
The Latent Voxel Auto-Encoder (LAE) is a hierarchical neural network that compresses 3D voxel grids into a structured latent space consisting of a global 1D vector, a coarse 3D tensor, and a fine 2D tensor. It solves the dimensionality bottleneck of training diffusion models on high-resolution 3D data by reducing the representation size while preserving semantic structure. Unlike standard auto-encoders that map directly to a single latent space, LAE separates global scene properties from local geometric details using 2D CNNs applied to concatenated vertical slices, enabling efficient generation in [Hierarchical Latent Diffusion Models](17598-hierarchical-latent-diffusion-models.md).

### SurroFlow
SurroFlow uses normalizing flows to learn an invertible transformation between a simple base distribution and the data distribution [S2, unofficial]. It trains a conditional normalizing flow in the latent space of a 3D convolutional autoencoder [S2, unofficial]. It supports bidirectional prediction: forward mapping from parameters to simulation outputs, and reverse mapping from observed data back to likely parameter values [S2, unofficial]. The constant-dimensionality constraint of normalizing flows limits SurroFlow to operating at lower resolution than the native simulation grid [S2, unofficial]. On MPAS-Ocean ($192 \times 96 \times 12$, 128 training members), it achieved 46.69 dB PSNR with a 48 MB model trained in 11.5 hours [S2, unofficial]. On Nyx at $128^3$ rather than $512^3$, PSNR drops to 30.93 dB, below VDL-Surrogate’s 33.66 dB [S2, unofficial]. Compared to VDL-Surrogate’s 45.82 dB at 0.63 GB and 139.8 hours, SurroFlow offers significantly faster training and smaller model size [S2, unofficial].

### 3Da-AE Training
3Da-AE Training extends the autoencoder by incorporating local and global triplane representations [S3, unofficial]. The input includes training data $X_{train}$, encoder $E_\phi$, decoder $D_\psi$, reconstruction network $R_\alpha$, number of steps $N$, and loss weights $\lambda_{ae}, \lambda_{Enc}, \lambda_{Dec}$ [S3, unofficial]. Random initialization includes $T_{mic}, W, T_{mac}$ [S3, unofficial]. For each batch $\{s, p, x_p\}$, it computes local and global triplane representations $T_{smic}, T_{smac}$, concatenates them to form $T_s = T_{smic} \oplus T_{smac}$ [S3, unofficial]. It encodes the target $x_p$ to $z_p = E_\phi(x_p)$ and decodes it to $\hat{x}_p = D_\psi(z_p)$ [S3, unofficial]. It also computes a reconstructed latent $\tilde{z}_p = R_\alpha(T_s, p)$ and decodes it to $\tilde{x}_p = D_\psi(\tilde{z}_p)$ [S3, unofficial]. The total loss is $L = \lambda_{ae}\|x_p - \hat{x}_p\|^2 + \lambda_{Enc}\|z_p - \tilde{z}_p\|^2 + \lambda_{Dec}\|x_p - \tilde{x}_p\|^2$ [S3, unofficial]. During a warmup stage, only the local triplanes, global triplanes, and scene-specific coefficients are optimized; the autoencoder is kept frozen to prevent random gradients from back-propagating into $E_\phi$ and $D_\psi$ [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The latent space is fixed at 200 dimensions, which is significantly smaller than the input volume, providing compression [S1, unofficial].
*   **Measured Performance:** Not given in the sources for the base 3D Shape Autoencoder. SurroFlow (a variant) achieved 46.69 dB PSNR on MPAS-Ocean with a 48 MB model [S2, unofficial].
*   **Strengths:** Learns a strong shape prior, enabling better novel-view synthesis and relighting compared to methods without a prior [S1, unofficial].
*   **Limitations:** The method is noted to need further work to improve speed and performance [S1, unofficial]. The use of 3D convolutions can be computationally expensive for high-resolution volumes.
*   **When to use:** When a strong geometric prior is needed for reconstruction from limited views or single images [S1, unofficial].
*   **When not:** When real-time inference on very high-resolution volumes is required without compression, or when the input data does not benefit from a global shape prior.

## Background
The 3D Shape Autoencoder was introduced in the context of differentiable rendering from 3D shapes, specifically in the work on RenderNet [S1, unofficial]. It was designed to learn a prior of 3D shapes to improve reconstruction quality, particularly for tasks like novel-view synthesis and relighting [S1, unofficial]. The method was compared against DC-IGN, showing improved recovery of pose and shape [S1, unofficial].

## Sources
[S1] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S3] Exploring 3D-aware Latent Spaces for Efficiently Learning Numerous Scenes, https://doi.org/10.48550/arXiv.2403.11678, fetched 2026-10-29 (unofficial)
