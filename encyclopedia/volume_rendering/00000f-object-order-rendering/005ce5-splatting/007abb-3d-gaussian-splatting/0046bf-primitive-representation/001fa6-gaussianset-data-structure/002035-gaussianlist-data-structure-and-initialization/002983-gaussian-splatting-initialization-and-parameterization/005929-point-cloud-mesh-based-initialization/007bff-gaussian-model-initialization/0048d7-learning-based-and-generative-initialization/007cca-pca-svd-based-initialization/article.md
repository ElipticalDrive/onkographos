# PCA/SVD-Based Initialization

Also called: EigenGS-inspired initializer

## Overview
PCA/SVD-Based Initialization is a learned method that maps the principal component coefficients of an input image to an initial set of Gaussian parameters via a small Multi-Layer Perceptron (MLP) [S1, unofficial]. It solves the problem of poor convergence and low final reconstruction quality associated with random initialization in Gaussian Splatting by providing a geometrically sensible starting point derived from dataset statistics [S1, unofficial]. Unlike sibling methods that use neural generative priors or volumetric gradients, this approach relies on linear dimensionality reduction of the input space to guide the initial state $\Theta_0$ [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A target image $I$ (flattened vector) and a pre-computed PCA basis for a specific dataset [S1, unofficial].
*   **Output:** A set of $N$ Gaussian primitives, each defined by 9 raw parameters (2D position, two scales, orientation, RGB color, opacity), transformed into valid physical parameters via optimizer-matched activations [S1, unofficial].

**Data Structures**
1.  **PCA Basis:** A matrix $V \in \mathbb{R}^{D \times K_{model}}$ containing the top $K_{model}$ eigenvectors of the dataset's flattened images, where $D$ is the image dimension (e.g., $96 \times 96 = 9216$ for STL-10) [S1, unofficial].
2.  **MLP Predictor:** A feedforward network with architecture $K_{model} \rightarrow 256 \rightarrow 512 \rightarrow 9N$ [S1, unofficial]. Hidden layers use ReLU activations [G]. The output layer is linear [G]. The output bias is initialized to produce a uniform grid layout of Gaussians covering the image plane, ensuring the first forward pass renders a sensible structure rather than noise [S1, unofficial].

**Numbered Steps**
1.  **Basis Construction:** Fit a PCA basis over a dataset of flattened images using thin Singular Value Decomposition (SVD) [S1, unofficial].
2.  **Component Selection:** Determine $K_{90}$, the smallest number of components reaching 90% cumulative explained variance, then cap to a fixed model dimension $K_{model}$ [S1, unofficial].
3.  **Encoding:** For a given input image $I$, flatten it to vector $\mathbf{i}$ [S1, unofficial]. Compute the coefficient vector $\mathbf{c} = V^T (\mathbf{i} - \boldsymbol{\mu})$, retaining only the top $K_{model}$ coefficients, where $\boldsymbol{\mu}$ is the dataset mean [S1, unofficial].
4.  **Prediction:** Pass $\mathbf{c}$ through the MLP to obtain raw parameters $\mathbf{p} \in \mathbb{R}^{9N}$ [S1, unofficial].
5.  **Parameterization:** Reshape $\mathbf{p}$ into $N$ groups of 9 values [S1, unofficial]. Apply the same activation functions used by the optimizer to ensure validity: sigmoid for opacity $\alpha$ and rotation, softplus for scales to ensure positivity, and linear for position and color [G].
6.  **Training (Offline):** Train the MLP by minimizing the Mean Squared Error (MSE) between the rendered image and the target image [S1, unofficial]. The only supervision signal is pixel reconstruction; no target Gaussian parameters are used [S1, unofficial]. Gradients flow through the differentiable rasterizer back to the MLP [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fit_pca_basis(images, k_model):
    """Fit PCA basis from a dataset of flattened images.
    images: np.ndarray of shape (num_samples, D)
    k_model: int, number of components to keep
    Returns: V (D, k_model), mean (D,)
    """
    mean = np.mean(images, axis=0)
    centered = images - mean
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    V = Vt[:k_model].T
    return V, mean

def encode_image(image_flat, V, mean):
    """Encode a single flattened image into PCA coefficients.
    image_flat: np.ndarray of shape (D,)
    Returns: coeffs (k_model,)
    """
    centered = image_flat - mean
    coeffs = V.T @ centered
    return coeffs

def predict_gaussians(coeffs, W0, b0, W1, b1, W2, b2):
    """Map PCA coefficients to raw Gaussian parameters via MLP.
    W0: (k_model, 256), b0: (256,)
    W1: (256, 512), b1: (512,)
    W2: (512, 9*N), b2: (9*N,)
    Returns: raw_params (9*N,)
    """
    h1 = np.maximum(0, coeffs @ W0 + b0)
    h2 = np.maximum(0, h1 @ W1 + b1)
    raw_params = h2 @ W2 + b2
    return raw_params

def parameterize(raw_params, n_gaussians):
    """Convert raw MLP output to valid Gaussian parameters.
    Layout: [x, y, scale_x, scale_y, rotation, alpha_raw, r_raw, g_raw, b_raw]
    Returns: dict of Gaussian parameters
    """
    params = raw_params.reshape(n_gaussians, 9)
    
    mu = params[:, :2]
    scales = np.log1p(np.exp(params[:, 2:4]))  # Standard softplus [G]
    rotation = 1 / (1 + np.exp(-params[:, 4:5]))  # Sigmoid [G]
    alpha = 1 / (1 + np.exp(-params[:, 5:6]))  # Sigmoid [G]
    color = params[:, 6:9]  # Linear [G]
    
    return {
        'mu': mu,
        'scales': scales,
        'rotation': rotation,
        'alpha': alpha,
        'color': color
    }
```

**Edge Cases and Pitfalls**
*   **Bias Initialization:** If the output bias is not carefully initialized, the first forward pass produces random noise, leading to poor gradient signals during the initial training phase [S1, unofficial].
*   **Dataset Specificity:** The PCA basis and MLP are trained on a specific domain; applying the model to a different image distribution requires retraining [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training is iterative over optimization steps; inference is a single MLP forward pass [G]. Not given in the sources.
*   **Memory Complexity:** Requires storing the PCA basis $O(D \cdot K_{model})$ and MLP weights $O(K_{model} \cdot 256 + 256 \cdot 512 + 512 \cdot 9N)$ [G]. Not given in the sources.
*   **Performance:** Achieved higher mean PSNR on all five tested datasets (MNIST, FashionMNIST, CIFAR10, Olivetti, STL-10) compared to random initialization [S1, unofficial]. Mean PSNR gains ranged from +1.31 dB (STL-10) to +11.36 dB (MNIST) [S1, unofficial].
*   **Convergence Speed:** Reached the random baseline's final PSNR 2.43×–10.40× earlier in the optimization schedule (iteration-based) [S1, unofficial].
*   **Strengths:** Significantly faster convergence and higher final quality than random initialization [S1, unofficial]. Simple to implement if a differentiable rasterizer is available [G].
*   **Limitations:** Requires a dataset of similar images to train the PCA basis and MLP; not a general-purpose initializer for arbitrary scenes without prior data [G].

## Background
This method is inspired by "EigenGS," which maps eigenimage representations into Gaussian representations [S1, unofficial]. It was adapted for 2D image reconstruction in a coursework-scale project [S1, unofficial]. The approach replaces random or heuristic placement with a data-driven prior derived from linear subspace analysis [S1, unofficial].

## Sources
[S1] mohammedawad99/2d-gaussian-splatting-pca-init, https://github.com/mohammedawad99/2d-gaussian-splatting-pca-init, fetched 2026-11-05 (unofficial)
