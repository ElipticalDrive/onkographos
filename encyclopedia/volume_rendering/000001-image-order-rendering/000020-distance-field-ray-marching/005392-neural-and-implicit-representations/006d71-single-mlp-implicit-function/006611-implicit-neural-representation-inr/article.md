# Implicit Neural Representation (INR)

Also called: Continuous volume representation, Hashgrid INR, Implicit Neural Representation (INR) for CT Template, MLP INR, MLP-based LAC estimation, Network Architecture for INR

## Overview
Implicit Neural Representation (INR) models a 3D volume as a continuous function $f_\theta: \mathbb{R}^3 \rightarrow \mathbb{R}$ parameterized by a neural network, typically a Multi-Layer Perceptron (MLP) [S1, S2]. It represents volumetric data (such as density or Linear Attenuation Coefficients) as a continuous function, learning from sampled coordinates derived from a voxel representation rather than storing discrete grid values [S1]. Unlike [Single MLP SDF](19626-single-mlp-sdf.md) which focuses on geometric surface extraction, INR is frequently applied to volumetric properties like density or Linear Attenuation Coefficients for volume rendering [S1, S2]. It builds on [Single MLP Implicit Function](21357-single-mlp-implicit-function.md) by specifying the training protocols and encoding strategies required to fit the function to projection data or point clouds [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D coordinate $\mathbf{v} = (x, y, z)$, typically normalized to the domain $[-1, 1]^3$ [S1, S2].
*   **Output:** A scalar value representing the physical property of the volume at that point, such as density $\sigma$, Linear Attenuation Coefficient (LAC), or Signed Distance Function (SDF) value [S1, S2].

**Data Structures:**
The core data structure is the MLP parameter set $\theta$, consisting of weight matrices $W_i$ and bias vectors $b_i$ for each layer $i$ [S2].
*   **Architecture:** A common configuration uses 4 fully connected layers with ReLU activations [S1]. The network computes:
    $$ f(\mathbf{p}) = W_n \circ f_{n-1} \circ \dots \circ f_0(\mathbf{p}) + b_n $$
    where $f_i(\mathbf{p}_i) = \phi(W_i \mathbf{p}_i + b_i)$ [S2].
*   **Encoding:** Input coordinates are transformed via an encoding function $\gamma(\mathbf{v})$ before entering the first layer [S1, S2].
    *   **Gaussian Random Fourier Features (GRFF):** Used for CT reconstruction and image-based tasks [S1, S2].
        $$ \gamma(\mathbf{v}) = [\cos(2\pi \kappa \mathbf{B} \mathbf{v}), \sin(2\pi \kappa \mathbf{B} \mathbf{v})] $$
        Where $\mathbf{B}$ is a vector randomly sampled from $\mathcal{N}(0, I)$, $\kappa$ is a bandwidth factor, and operations are element-wise [S1].
    *   **Hashgrid Encoding:** Used to speed up training and rendering times [S2].
    *   **Sine Activation:** Used for surface reconstruction (SIREN-style) [S2].

**Algorithm Steps:**
1.  **Coordinate Sampling:** Generate a grid of $(x, y, z)$ coordinates from a voxel representation $V \in \mathbb{R}^{\beta \times 3}$ with boundaries $[-1, 1]^3$ [S1].
2.  **Perturbation:** Perturb these coordinates randomly within their respective voxels to force the INR to learn a continuous representation rather than memorizing discrete grid values [S1].
3.  **Encoding:** Apply the chosen encoding function (e.g., GRFF) to the sampled coordinates $\mathbf{v}$ [S1, S2].
4.  **Network Evaluation:** Pass the encoded coordinates through the MLP to obtain the scalar field value $f(\mathbf{p})$ [S2].
5.  **Loss Computation:** Compute the loss between the network output and the target data (e.g., sinogram measurements for CT, or point cloud normals for SDF) [S1, S2].
6.  **Optimization:** Update parameters $\theta$ using gradient descent to minimize the loss [S1, S2].

**Parameters:**
*   **Voxel Grid Resolution ($\beta$):** The spatial resolution of the sampled grid during optimization. Typical value: $\beta = 80$, resulting in $80^3$ sampled coordinates [S1].
*   **Bandwidth Factor ($\kappa$):** Controls the sharpness of the output in GRFF. If $\kappa$ is too low, the INR cannot fit high-frequency content. If $\kappa$ is too high, it fits spurious features in the measured sinogram, resulting in poor reconstruction quality [S1].
*   **Activation Function ($\phi$):** ReLU is used with Fourier feature mapping for image-based reconstruction and CT. Sine ($\sin$) is used for surface reconstruction and SDFs [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_grff_encoding(v, B, kappa):
    """
    Generates Gaussian Random Fourier Features for input coordinates v.
    v: numpy array of shape (N, 3)
    B: numpy array of shape (3, D) where D is the feature dimension
    kappa: float, bandwidth factor
    Returns: numpy array of shape (N, 2*D)
    """
    projected = 2 * np.pi * kappa * (v @ B)
    return np.concatenate([np.cos(projected), np.sin(projected)], axis=-1)

def evaluate_inr(encoded_coords, weights, biases):
    """
    Evaluates the MLP given encoded coordinates.
    encoded_coords: numpy array of shape (N, input_dim)
    weights: list of numpy arrays, weights[i] shape (dim_in, dim_out)
    biases: list of numpy arrays, biases[i] shape (dim_out,)
    Returns: numpy array of shape (N, 1)
    """
    x = encoded_coords
    for i in range(len(weights)):
        z = x @ weights[i] + biases[i]
        if i < len(weights) - 1:
            x = np.maximum(0, z)
        else:
            x = z
    return x

def train_inr_step(target_values, coordinates, B, kappa, weights, biases, learning_rate):
    """
    Single optimization step for INR.
    """
    encoded = generate_grff_encoding(coordinates, B, kappa)
    predictions = evaluate_inr(encoded, weights, biases)
    loss = np.mean((predictions - target_values) ** 2)
    # Gradients are computed via automatic differentiation in practice [G]
    # weights = [w - learning_rate * grad_w for w, grad_w in zip(weights, grad_weights)]
    # biases = [b - learning_rate * grad_b for b, grad_b in zip(biases, grad_biases)]
    return loss
```

## Subtopics

### [VC-INR Meta-Training](19798-vc-inr-meta-training.md)
VC-INR Meta-Training is the pre-training phase for Variational Compression of Implicit Neural Representations (VC-INR), designed to learn a shared network parameterization and a latent modulation initialization that enables rapid adaptation to new data instances. It solves the problem of initializing an Implicit Neural Representation (INR) such that a small set of latent parameters can quickly adapt the shared weights to fit specific data (e.g., images or audio) with minimal storage overhead. Unlike standard INR training which optimizes weights for a single instance, this method uses meta-learning to optimize the initialization itself, allowing the model to generalize across a distribution of data types.

### [WIRE (Wavelet Implicit Neural Representations)](20126-wire-wavelet-implicit-neural-representations.md)
WIRE is an Implicit Neural Representation (INR) that uses a continuous complex Gabor wavelet as the activation nonlinearity in its Multi-Layer Perceptron (MLP) to achieve high accuracy, fast training, and robustness to noise by leveraging optimal space-frequency compactness. It differs from [SIREN](19545-implicit-neural-representation-inr.md) by adding a Gaussian window to provide spatial compactness, and from pure Gaussian activations by adding a complex exponential term to provide frequency compactness. This combination allows WIRE to decompose images as a linear combination of sparse images, providing high representational capacity for a given parameter count.

### [SPW (Semantic Priors in Weights)](20854-spw-semantic-priors-in-weights.md)
SPW is a reparameterization method that encodes semantic priors into the weights of an Implicit Neural Representation (INR) model to enhance its representational capacity without increasing inference cost. It differs from standard INR training by decoupling semantic feature extraction from the implicit function learning, using a pre-trained Semantic Neural Network (SNN) to generate a semantic vector that conditions a Weight Generation Network (WGN). Unlike [VC-INR Meta-Training](19798-vc-inr-meta-training.md) which learns task-specific meta-initializations, SPW injects specific semantic context into the weights for a given target signal. Unlike [WIRE (Wavelet Implicit Neural Representations)](20126-wire-wavelet-implicit-neural-representations.md) which modifies the activation function to improve high-frequency fitting, SPW modifies the weight initialization and structure based on semantic content.

### Inline Alignment / Pose Optimization
A technique where the full 3D orientation of the volume corresponding to each tilt image is directly optimized during the INR training process to correct for tilt axis errors and misalignment [S3, unofficial]. It is used in electron tomography to prevent streaking and high-frequency artifacts [S3, unofficial]. Deliberately misaligning the tilt stack can be used to benchmark the routine, optimizing the pose to retrieve the ground truth structure regardless of the degree of rotational misalignment [S3, unofficial]. Large degrees of misalignment increase the number of training epochs required to converge, so coarse preprocessing is recommended [S3, unofficial]. Uncorrected reconstruction degrades considerably even at small tilt-axis values, whereas corrected reconstruction maintains high SSIM [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is generally slower than traditional voxel-based methods due to iterative network evaluation, though hashgrid-based representations can accelerate training and rendering [S2].
*   **Memory Complexity:** Memory usage is determined by the MLP parameters and encoding matrices [S1, S2].
*   **Performance:** INRs can achieve high-quality reconstructions from sparse or limited views, outperforming traditional methods like SART in such scenarios [S1]. In electron tomography, INR with inline alignment achieves an average SSIM of 0.974 even with significant misalignment [S3, unofficial].
*   **Strengths:** Continuous representation enables arbitrary resolution rendering, and the method handles sparse or limited views effectively [S1, S2].
*   **Limitations:** Slow training convergence, sensitivity to hyperparameters like $\kappa$ (bandwidth), and potential for fitting spurious noise if not regularized [S1, S2]. Large misalignments in tomography require more epochs to converge [S3, unofficial].

## Background
Implicit Neural Representations were introduced as a way to represent geometric and volumetric data using neural networks [G]. The specific application to CT reconstruction from limited views using GRFF and parametric motion fields was detailed in [S1]. The use of INRs for SDFs and surface reconstruction with various activation functions (Sine, ReLU) and encodings (Fourier, Hashgrid) is covered in [S2]. The application to electron tomography with inline alignment optimization is described in [S3, unofficial].

## Sources
[S1] Dynamic CT Reconstruction from Limited Views with Implicit Neural Representations and Parametric Motion Fields, https://doi.org/10.1109/iccv48922.2021.00226, fetched 2026-10-26
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
[S3] Missing Wedge Inpainting and Joint Alignment in Electron Tomography through Implicit Neural Representations, https://arxiv.org/abs/2512.08113, fetched 2026-10-27 (unofficial)
