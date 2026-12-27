# Alternative Gaussian Positional Encoding

Also called: Concatenated PE for Gaussians

## Overview
Alternative Gaussian Positional Encoding is a feature representation method for mip-NeRF that replaces Integrated Positional Encoding (IPE) by applying standard positional encoding to the mean and covariance parameters of the conical frustum separately, then concatenating the results [S1]. It solves the same anti-aliasing problem as IPE but offers a different inductive bias regarding how spatial extent is encoded [S1]. It sets itself apart from IPE by being sensitive to hyperparameters and covariance parameterization, whereas IPE is hyperparameter-free and compact [S1].

## How it works
The method featurizes the multivariate Gaussian distribution defined by the mean $\mu$ and covariance matrix $\Sigma$ of a conical frustum [S1].

**Inputs:**
- Mean vector $\mu \in \mathbb{R}^3$ [S1].
- Covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (symmetric, positive semi-definite) [S1].
- Hyperparameter $L_{\mu}$: Number of frequency bands for the mean [S1].
- Hyperparameter $L_{\Sigma}$: Number of frequency bands for the covariance [S1].

**Outputs:**
- Feature vector $f \in \mathbb{R}^{3 L_{\mu} + 6 L_{\Sigma}}$ [S1].

**Data Structures:**
- Standard Sine/Cosine Positional Encoding function $\gamma(x, L)$, which maps a scalar $x$ to a vector of size $2L$ using frequencies $2^0, \dots, 2^{L-1}$ [G].

**Steps:**
1. Compute the positional encoding of the mean $\mu$ [S1]. This involves applying $\gamma$ to each component $\mu_x, \mu_y, \mu_z$ and concatenating the results [S1].
2. Extract the relevant elements from the covariance matrix $\Sigma$ [S1]. To preserve sign information and handle the structure, compute the element-wise signed square root of the absolute values of the upper triangular elements [S1]. Let $\text{vec}(\text{triu}(A))$ denote the vectorization of the upper triangular part of matrix $A$ [G]. Compute the transformed covariance vector $v_{\Sigma}$:
   $$ v_{\Sigma} = \text{vec}\left(\text{triu}\left(\text{sign}(\Sigma) \circ \sqrt{|\Sigma|}\right)\right) $$
   Where $\circ$ is the Hadamard (element-wise) product, $|\Sigma|$ is the element-wise absolute value, and $\text{sign}(\Sigma)$ preserves the sign of each element [S1]. This results in a 6-dimensional vector corresponding to $\Sigma_{00}, \Sigma_{01}, \Sigma_{02}, \Sigma_{11}, \Sigma_{12}, \Sigma_{22}$ [G].
3. Compute the positional encoding of the transformed covariance vector [S1].
   $$ f_{\Sigma} = \gamma(v_{\Sigma}, L_{\Sigma}) $$
4. Concatenate the two feature vectors [S1].
   $$ f = [f_{\mu}; f_{\Sigma}] $$

**Parameters:**
- Typical values from the source: $L_{\mu} = 12$, $L_{\Sigma} = 2$ [S1].

**Pitfalls:**
- **Correlation Insensitivity:** While this method explicitly encodes the off-diagonal elements of $\Sigma$ (correlation), experiments indicate that modeling this correlation does not improve accuracy, suggesting it is not a helpful cue for the network [S1].
- **Hyperparameter Sensitivity:** Unlike IPE, this method is sensitive to the choice of $L_{\mu}$, $L_{\Sigma}$, and the specific parameterization of $\Sigma$ (e.g., using signed square roots) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_bands):
    """Standard sine/cosine positional encoding [G]."""
    freqs = np.power(2.0, np.arange(num_bands))
    scaled = x[:, np.newaxis] * freqs[np.newaxis, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=-1).flatten()

def alternative_gaussian_pe(mu, Sigma, L_mu=12, L_Sigma=2):
    """Computes the Alternative Gaussian Positional Encoding [S1].
    
    mu: numpy array of shape (3,)
    Sigma: numpy array of shape (3, 3)
    L_mu: int, number of bands for mean
    L_Sigma: int, number of bands for covariance
    
    Returns: numpy array of concatenated features
    """
    # Step 1: Encode mean
    f_mu = positional_encoding(mu, L_mu)
    
    # Step 2: Transform Sigma
    # Extract upper triangular elements: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2)
    triu_elements = np.array([
        Sigma[0, 0], Sigma[0, 1], Sigma[0, 2],
        Sigma[1, 1], Sigma[1, 2],
        Sigma[2, 2]
    ])
    
    # Apply sign and sqrt of absolute value [S1]
    transformed_cov = np.sign(triu_elements) * np.sqrt(np.abs(triu_elements))
    
    # Step 3: Encode transformed covariance
    f_Sigma = positional_encoding(transformed_cov, L_Sigma)
    
    # Step 4: Concatenate
    return np.concatenate([f_mu, f_Sigma])
```

## Subtopics

### [Mip-NeRF Cone Sampling and Positional Encoding](24733-mip-nerf-cone-sampling-and-positional-encoding.md)
A volume rendering technique that models rays as cones rather than lines to account for pixel footprint size, using Gaussian approximations to compute positional encodings that integrate over the cone's cross-section. It differs from standard NeRF by replacing point-wise positional encoding with an integrated positional encoding that accounts for the spatial extent of the ray, thereby reducing aliasing artifacts in rendered images.

## Operating characteristics
- **Performance:** On the multiscale Blender dataset, IPE achieves 34.51 PSNR, 0.973 SSIM, 0.025 LPIPS, and 0.0113 Avg. The concatenated PE achieves 34.40 PSNR, 0.973 SSIM, 0.025 LPIPS, and 0.0114 Avg [S1]. On the single-scale Blender dataset, IPE achieves 33.09 PSNR, 0.961 SSIM, 0.043 LPIPS, and 0.0161 Avg. The concatenated PE achieves 33.09 PSNR, 0.961 SSIM, 0.042 LPIPS, and 0.0160 Avg [S1].
- **Complexity:** Computationally similar to IPE, involving standard positional encoding operations [S1].
- **Strengths:** Explicitly encodes covariance structure, potentially offering richer geometric cues if the network can utilize them [S1].
- **Limitations:** Sensitive to hyperparameters $L_{\mu}$ and $L_{\Sigma}$, and to the design of the covariance parameterization [S1]. It does not provide accuracy gains over IPE despite encoding correlation [S1].
- **When to use:** Primarily of historical or experimental interest; IPE is generally preferred due to being hyperparameter-free and more compact [S1].

## Background
This method was explored during the development of mip-NeRF as an alternative to Integrated Positional Encoding (IPE) for featurizing the mean and covariance of the multivariate Gaussians used to represent conical frustums [S1]. It was evaluated in Table 5 of the original paper, which compared it against IPE on Blender datasets [S1].

## Sources
[S1] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
