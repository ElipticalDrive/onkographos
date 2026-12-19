# Frequency-Modulated Position Encoding

Also called: FM-NeRF Encoding, Frequency-Modulated Point Cloud Rendering with Easy Editing

## Overview
Frequency-Modulated Position Encoding is a positional encoding scheme used in point-based radiance field optimization to map spatial coordinates and view directions to high-dimensional feature vectors [S1]. It provides a frequency-modulated basis that allows the network to capture fine-grained details [S1]. It sets itself apart from standard NeRF positional encoding by narrowing the encoding interval (using fractional powers of 2) to provide more fine-grained basis function support, and it is specifically designed for point cloud rasterization pipelines rather than volumetric ray marching [S1].

## How it works
The method encodes input positions and view directions using a sequence of sine and cosine functions with exponentially increasing frequencies [S1]. These encoded vectors are concatenated and passed through a Multi-Layer Perceptron (MLP) to predict color and opacity [S1].

### Inputs and Outputs
*   **Input:** A 3D spatial coordinate $\mathbf{p} \in \mathbb{R}^3$ or a 3D view direction $\mathbf{v} \in \mathbb{R}^3$ [S1].
*   **Output:** A feature vector $\gamma(\mathbf{p})$ or $\gamma(\mathbf{v})$ of dimension $2 \times L \times 3$, where $L$ is the number of frequency bands and the factor of 3 corresponds to the input dimensionality [S1].

### Data Structures
The AFNet MLP structure is defined as follows [S1]:
*   **Layers:** 5 layers [S1].
*   **Input Feature Dimension:** 120 [S1].
*   **Hidden Dimensions:** 256, 256, 256, 128 [S1].
*   **Output Dimension:** 11, comprising a 3-channel raw image and an 8-channel feature map [S1].

### Formulas
The position encoding $\gamma(\mathbf{p})$ is defined as [S1]:

$$
\gamma (\mathbf {p}) = \left (\sin \left (2^0 \pi \mathbf {p}\right ), \cos \left (2^0 \pi \mathbf {p}\right ), \sin \left (2^{0.5} \pi \mathbf {p}\right ), \cos \left (2^{0.5} \pi \mathbf {p}\right ), \dots, \sin \left (2^{L-1} \pi \mathbf {p}\right ), \cos \left (2^{L-1} \pi \mathbf {p}\right )\right )
$$

Where:
*   $\mathbf{p}$ is the input coordinate or view direction [S1].
*   $L$ is the number of frequency bands [S1].
*   The exponents follow the sequence $0, 0.5, 1.0, \dots, L-1$, meaning the base is $2$ and the exponent increases by $0.5$ per band [S1].
*   The trigonometric functions are applied element-wise to the vector $\mathbf{p}$ [S1].

The training loss function is defined as [S1]:

$$
\mathcal{L} = \mathcal{L}_{\text{RGB}} + \lambda_{\text{sparse}} \mathcal{L}_{\text{sparse}}
$$

Where:
*   $\mathcal{L}_{\text{RGB}} = ||\hat{C} - C_{gt}||_2^2$ is the L2 distance between predicted color $\hat{C}$ and ground truth color $C_{gt}$ [S1].
*   $\mathcal{L}_{\text{sparse}} = \frac{1}{N} \sum_{i=1}^N [\log(\alpha_i) + \log(1-\alpha_i)]$ is the sparse regularization loss, where $N$ is the number of points and $\alpha_i$ is the opacity of point $i$ [S1].
*   $\lambda_{\text{sparse}} = 5 \times 10^{-4}$ [S1].

For scenes without a background, an additional transparency loss is added, defined as the L2 distance between predicted transparency and ground truth transparency [S1].

### Parameters
*   **$L$ (Frequency Bands):** Set to $10$ for spatial coordinates and $2$ for view directions [S1].
*   **Learning Rate:** $5 \times 10^{-4}$ for the MLP parameters and $0.01$ for opacity parameters $\alpha$ [S1].
*   **Rasterization Radius:** Determined heuristically to cover gaps between points to prevent bleeding, but kept as small as possible to avoid inaccurate depth estimation and edge expansion [S1]. The effect of the radius is noted as not significant in ablation studies [S1].

### Pseudocode
The following Python-like pseudocode implements the position encoding and the MLP forward pass exactly as specified in the source.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def frequency_modulated_encoding(p, L):
    """
    Computes the frequency-modulated position encoding for input p.
    
    Args:
        p: numpy array of shape (..., 3) representing coordinates or directions.
        L: int, number of frequency bands.
        
    Returns:
        numpy array of shape (..., 2 * L * 3) representing the encoded features.
    """
    encoded_features = []
    # The formula specifies exponents 0, 0.5, ..., L-1.
    # This requires 2*L terms (sin/cos for each exponent).
    for k in range(2 * L):
        exponent = k * 0.5
        freq = (2.0 ** exponent) * math.pi
        
        # Apply element-wise to each component of p
        scaled_p = p * freq
        
        sin_vals = np.sin(scaled_p)
        cos_vals = np.cos(scaled_p)
        
        encoded_features.append(sin_vals)
        encoded_features.append(cos_vals)
        
    # Concatenate along the last axis
    return np.concatenate(encoded_features, axis=-1)

def afnet_forward(encoded_input, weights, biases):
    """
    Forward pass of the AFNet MLP.
    
    Args:
        encoded_input: numpy array of shape (..., 120)
        weights: list of 5 weight matrices W1..W5
        biases: list of 5 bias vectors b1..b5
        
    Returns:
        numpy array of shape (..., 11)
    """
    x = encoded_input
    
    # Layer 1: 120 -> 256
    x = np.maximum(0, x @ weights[0] + biases[0])
    
    # Layer 2: 256 -> 256
    x = np.maximum(0, x @ weights[1] + biases[1])
    
    # Layer 3: 256 -> 256
    x = np.maximum(0, x @ weights[2] + biases[2])
    
    # Layer 4: 256 -> 128
    x = np.maximum(0, x @ weights[3] + biases[3])
    
    # Layer 5: 128 -> 11 (Output)
    output = x @ weights[4] + biases[4]
    
    return output
```

### Edge Cases and Pitfalls
*   **Bleeding Problem:** If the rasterization radius is too small, points from occluded surfaces and the background can be seen through the front surface [S1].
*   **Edge Expansion:** If the rasterization radius is too large, it leads to inaccurate depth estimation and the edges of objects will expand [S1].
*   **Low Opacity Points:** Points with low opacity should be removed when training converges to clean up the point cloud [S1].

## Operating characteristics
*   **Training Time:** The model requires approximately 10 minutes to achieve realistic rendering and about 10 hours to almost converge [S1]. One epoch consumes approximately 12.8 seconds on the NeRF-Synthetic dataset [S1].
*   **Performance:** The method achieves higher PSNR/SSIM on NeRF-Synthetic and Tanks and Temples datasets compared to NeRF, CCNeRF, NPBG, NPBG++, and Huang et al. [S1]. It achieves comparable or better results on ScanNet and DTU datasets [S1].
*   **Scalability:** The method uses a U-Net for decoding, which has size limitations requiring resolution resizing (e.g., 1920x1056 for Tanks and Temples) [S1].
*   **Strengths:** Fast convergence for realistic rendering; easy editing capabilities via point cloud masking; handles frequency modulation for fine details [S1].
*   **Limitations:** Requires initial point clouds (e.g., from MVSNet); sensitive to point cloud quality requiring denoising/completion loops; rasterization radius tuning needed for visual quality [S1].

## Background
The method originates from the paper "Frequency-Modulated Point Cloud Rendering with Easy Editing" [S1]. It builds upon the position encoding form of NeRF but modifies the frequency bands to narrow the encoding interval [S1]. It is used in the context of point-based radiance field optimization, specifically for tasks involving point cloud rendering, editing, and scene composition [S1]. It is compared against methods like NPBG, NPBG++, and CCNeRF [S1].

## Sources
[S1] Frequency-Modulated Point Cloud Rendering with Easy Editing, https://doi.org/10.1109/cvpr52729.2023.00020, fetched 2026-10-29
