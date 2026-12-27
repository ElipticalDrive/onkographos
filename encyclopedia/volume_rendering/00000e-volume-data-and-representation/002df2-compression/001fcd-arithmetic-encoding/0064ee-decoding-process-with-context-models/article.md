# Decoding Process with Context Models

Also called: FCGS Decoding, GMM-based Decoding

## Overview
This method describes the decoding phase of a neural compression pipeline for 3D Gaussian Splatting attributes, specifically reconstructing quantized feature values $\hat{y}$ using a Gaussian Mixture Model (GMM) estimated from contextual information [S1, unofficial]. It solves the problem of efficiently recovering continuous-valued data from a binary bitstream by adapting probability distributions to local spatial and channel dependencies [S1, unofficial]. It is distinguished from sibling methods like [MLZC 3-D Encoding/2-D Decoding](2501-mlzc-3-d-encoding-2-d-decoding.md) by its specific use of inter-Gaussian, intra-Gaussian, and hyperprior contexts to parameterize a GMM for arithmetic decoding, rather than using fixed or simpler statistical models [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary bitstream containing encoded data; previously decoded Gaussian coordinates $\mu_g$, masks $m$, and hyperpriors $\hat{z}$ [S1, unofficial].
*   **Output:** Reconstructed feature values $\hat{y}_{i,[nc, nc+c)}$ for the current Gaussian $i$ and channel slice [S1, unofficial].

**Data Structures:**
*   $\mu_g$: 16-bit quantized Gaussian coordinates [S1, unofficial].
*   $m$: Binary masks [S1, unofficial].
*   $\hat{z}$: Hyperprior features with dimensions 16, 24, and 64 for geometry, color ($m=0$), and color ($m=1$) respectively [S1, unofficial].
*   $\hat{y}$: Reconstructed feature values [S1, unofficial].
*   GMM Parameters: Mean $\mu$, standard deviation $\sigma$, and mixture weight $\pi$ for each component [S1, unofficial].

**Parameters:**
*   $N_s$: Number of source Gaussians for context. Typical value: 4 [S1, unofficial].
*   $c$: Channel slice width [S1, unofficial].
*   $\epsilon_m$: Mask probability noise parameter. Typical value: 0.01 [S1, unofficial].
*   Grid resolutions: Vary by attribute (e.g., 70-90 for 3D geometry, 300-500 for 2D color) [S1, unofficial].
*   Splitting ratios: Uneven ratios of $\{1/6, 1/6, 1/3, 1/3\}$ for source selection [S1, unofficial].

**Steps:**
1.  **Decode Primitives:** Decode Gaussian coordinates $\mu_g$, masks $m$, and hyperpriors $\hat{z}$ from the bitstream. $\mu_g$ is decoded losslessly via GPCC, and $m$ is decoded using Arithmetic Encoding (AE) based on the frequency of 1s [S1, unofficial].
2.  **Context Extraction:** For the target Gaussian $i$ and channel range $[nc, nc+c)$:
    *   **Inter-Gaussian Context:** Extract features $\hat{y}_{i,[0, N_s-1]}$ from previously decoded Gaussians. Apply channel-sliced inter-Gaussian context models to obtain parameters $\mu_{s,i,nc}, \sigma_{s,i,nc}, \pi_{s,i,nc}$ [S1, unofficial].
    *   **Intra-Gaussian Context:** Extract features $\hat{y}_{i,[0, nc-c)}$ from the current Gaussian's previously decoded channels. Apply intra-Gaussian context models to obtain parameters $\mu_{c,i,nc}, \sigma_{c,i,nc}, \pi_{c,i,nc}$ [S1, unofficial].
    *   **Hyperprior Context:** Extract hyperprior features $\hat{z}_i$. Apply channel-sliced hyperprior models to obtain parameters $\mu_{h,i,nc}, \sigma_{h,i,nc}, \pi_{h,i,nc}$ [S1, unofficial].
3.  **GMM Construction:** Combine the three sets of parameters to form the GMM probability distribution for the current value [S1, unofficial].
4.  **Arithmetic Decoding:** Perform Arithmetic Decoding (AD) using the constructed GMM to recover the value $\hat{y}_{i,[nc, nc+c)}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decode_gaussian_attribute(bitstream, y_hat, z_hat, i, nc, c, N_s):
    # Step 1: Inter-Gaussian Context
    # Use previously decoded Gaussians y_hat[0:N_s] corresponding to ŷ_{i,[0, ns-1]}
    y_inter = y_hat[:N_s, :]
    # Context model network/lookup not specified in sources [S1, unofficial]
    mu_s, sigma_s, pi_s = _context_model_inter(y_inter, i, nc)
    
    # Step 2: Intra-Gaussian Context
    # Use previously decoded channels of the current Gaussian corresponding to ŷ_{i,[0, nc-c)}
    y_intra = y_hat[i, :nc-c]
    # Context model network/lookup not specified in sources [S1, unofficial]
    mu_c, sigma_c, pi_c = _context_model_intra(y_intra, i, nc)
    
    # Step 3: Hyperprior Context
    # Use hyperprior z_hat corresponding to ẑ_i
    z = z_hat[i]
    # Context model network/lookup not specified in sources [S1, unofficial]
    mu_h, sigma_h, pi_h = _context_model_hyper(z, i, nc)
    
    # Step 4: GMM Construction
    # Combine parameters from the three contexts into a single GMM density
    # Exact combination formula not specified in sources [S1, unofficial]
    gmm_pdf = _combine_gmm(mu_s, sigma_s, pi_s, mu_c, sigma_c, pi_c, mu_h, sigma_h, pi_h)
    
    # Step 5: Arithmetic Decoding
    # Decode the value using the obtained GMM
    y_value = _arithmetic_decode(bitstream, gmm_pdf)
    
    return y_value

def _context_model_inter(y_inter, i, nc):
    # Apply channel-sliced inter-Gaussian context model to y_inter for channel nc
    # Exact network/lookup implementation not specified in sources [S1, unofficial]
    return 0.0, 1.0, 1.0

def _context_model_intra(y_intra, i, nc):
    # Apply intra-Gaussian context model to y_intra for channel nc
    # Exact network/lookup implementation not specified in sources [S1, unofficial]
    return 0.0, 1.0, 1.0

def _context_model_hyper(z, i, nc):
    # Apply channel-sliced hyperprior model to z for channel nc
    # Exact network/lookup implementation not specified in sources [S1, unofficial]
    return 0.0, 1.0, 1.0

def _combine_gmm(mu_s, sigma_s, pi_s, mu_c, sigma_c, pi_c, mu_h, sigma_h, pi_h):
    # Combine parameters from the three contexts into a single GMM density
    # Exact combination formula not specified in sources [S1, unofficial]
    return lambda y: 1.0

def _arithmetic_decode(bitstream, gmm_pdf):
    # Perform standard arithmetic decoding using the GMM probability density
    # Implementation details are standard and not specific to this method [G]
    return 0.0
```

**Edge Cases and Pitfalls:**
*   **Precision:** $\mu_g$ is 16-bit quantized; ensure consistent quantization between encoder and decoder [S1, unofficial].
*   **Consistency:** A fixed random seed must be maintained during inference to guarantee consistency between encoding and decoding [S1, unofficial].
*   **Boundary Conditions:** The context models rely on previously decoded data, requiring sequential decoding order [G].

## Subtopics

### Context Modeler for Wavelet Compression
A subalgorithm for 3D wavelet-based compression of hyperspectral image data (ICER-3D) [S2, unofficial]. It provides probability-of-zero estimates for bits before encoding [S2, unofficial]. It classifies a bit of a DWT coefficient into one of 19 contexts based on previously encoded bits [S2, unofficial]. It uses a one-dimensional spectral context model relying on two neighbors in the spectral direction but no neighbors in the same spatial plane [S2, unofficial]. DWT coefficients are assigned to one of four categories (0-3) before context assignment [S2, unofficial]. Separate probability-of-zero statistics are gathered for each context class [S2, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Implemented using PyTorch on NVIDIA L40s GPU [S1, unofficial].
*   **Strengths:** Adapts probability distributions to local spatial and channel dependencies, improving compression efficiency over static models [S1, unofficial].
*   **Limitations:** Requires decoding of prior Gaussians and channels before the current value can be decoded, imposing a sequential dependency [S1, unofficial].

## Background
The FCGS decoding method originates from the "Fast Feedforward 3D Gaussian Splatting Compression" paper (2024) [S1, unofficial]. The concept of context modeling for wavelet compression is rooted in the ICER-3D hyperspectral image compression software (2010) [S2, unofficial].

## Sources
[S1] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 20100005261: ICER-3D Hyperspectral Image Compression Software, https://archive.org/details/NASA_NTRS_Archive_20100005261, fetched 2026-10-26 (unofficial)
