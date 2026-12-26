# Spatiotemporal Kernel Prediction Network for VPT

Also called: Dual-stream CNN denoiser, MSKPL denoiser

## Overview
A deep learning denoiser for Volume Path Tracing (VPT) image sequences that uses a dual-stream encoder to process G-buffers and radiance separately, and a Multi-Head Spatiotemporal Kernel Prediction Layer (MSKPL) to predict per-pixel temporal and spatial filter kernels for adaptive denoising [S1, unofficial]. It achieves real-time ray-tracing volume-rendering denoising by decoupling the encoding of low-noise, color-independent G-buffers from high-noise radiance, thereby reducing color bias and improving learning efficiency compared to unified encoders [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tuple $X = (\text{G-buffers}, \text{Radiance})$ [S1, unofficial].
    *   **G-buffers:** 4-channel tensor containing Texture, Illumination, Alpha, and World Position [S1, unofficial].
    *   **Radiance:** The noisy current frame radiance image $x_n$ [S1, unofficial].
    *   **Historical Data:** The denoised output from the previous frame $x_{n-1}'$ and its reprojection $x_{n-1}''$ [S1, unofficial].
*   **Output:** The denoised volume data $x_n''$ blended with the background [S1, unofficial].

**Data Structures:**
*   **Encoder Block:** Consists of two $3 \times 3$ dilated convolution layers, LeakyReLU activation layers, and max-pooling layers [S1, unofficial].
*   **Cascade Fusion Module (CFM):** Consists of convolutional layers, batch normalization layers, and pixel-wise convolutional layers to standardize feature distribution [S1, unofficial].
*   **Decoder Block:** Uses upsampling (unsample) and concatenation ($\oplus$) [S1, unofficial].
*   **Kernels:** Per-pixel temporal kernel $K_h$ and spatial kernel $K_c$ predicted by the network [S1, unofficial].

**Parameters:**
*   $L$: Number of blocks in encoder and decoder. Set to $L=3$ [S1, unofficial].
*   Opacity threshold for reprojection: $0.8$. If no sample meets this, the sample with maximum opacity is selected [S1, unofficial].

**Algorithm Steps:**

1.  **Training Optimization:**
    The network parameters $\hat{\theta}$ are found by minimizing the loss function over $N$ data pairs:
    $$ \hat{\theta} = \min_{\theta} \frac{1}{N} \sum_{i=1}^{N} l(X_i; \theta) $$
    where $l$ is the reconstruction loss [S1, unofficial].

2.  **Reprojection:**
    Compute the reprojection of the historical frame $n-1$ onto the current frame $n$ using the motion vector $v$ [S1, unofficial]. The reprojection $x_{n-1}''$ is determined by finding the nearest sample point along each viewing ray that satisfies the opacity threshold condition ($\alpha > 0.8$) [S1, unofficial].
    $$ x_{n-1}''(i,j) = x_{n-1}'(i+v_x, j+v_y) $$
    *(Note: The source formula $x_{n-1}'(i+v, j+v, j)$ contains a typo; $v$ represents the 2D motion vector $(v_x, v_y)$ [S1, unofficial].)*

3.  **Dual-Stream Encoding:**
    The G-buffers and Radiance are encoded in parallel streams [S1, unofficial]. Let $h_i$ be the output of the $i$-th layer in the G-buffer encoder $E_b$, and $x_i$ be the output of the $i$-th layer in the Radiance encoder $E_a$ [S1, unofficial].
    *   **G-buffer Stream ($E_b$):**
        $$ h_i = \text{LeakyReLU}(E_b(h_{i-1})) $$
    *   **Radiance Stream ($E_a$):**
        $$ x_i = \text{LeakyReLU}(x_{i-1}, \text{maxpool}(h_i)) $$
    The low-noise G-buffer features guide the high-noise radiance encoding [S1, unofficial].

4.  **Cascade Fusion:**
    Fuse the feature maps from the dual-stream encoder using the Cascade Fusion Module (CFM) to standardize distribution and integrate information [S1, unofficial].

5.  **Decoding:**
    Compute the output $d_i$ of the $i$-th decoder layer using the upsampled previous decoder output $d_{i-1}$ and the corresponding encoder output $x_{L-i}$:
    $$ d_i = D(\text{upsample}(d_{i-1}) \oplus x_{L-i}) $$
    where $L=3$ [S1, unofficial].

6.  **Kernel Prediction (MSKPL):**
    Input the reprojected historical features, current frame radiance, and G-buffers into the network $S$ to generate the temporal kernel $K_h$ and spatial kernel $K_c$:
    $$ K_h, K_c = S(x_{n-1}'', x_n, \text{gbuffers}) $$
    The output layer uses a Softmax activation function [S1, unofficial]. To prevent kernel polarization (values approaching 0 or 1), dropout regularization is applied after the Softmax layer [S1, unofficial].

7.  **Spatial-Temporal Filtering:**
    Apply the predicted kernels to the reprojected historical frame and the current frame [S1, unofficial]. The denoised pixel value $x_n'(i,j)$ is:
    $$ x_n'(i,j) = K_h(i,j) * x_{n-1}''(i,j) + K_c(i,j) * x_n(i,j) $$
    where $*$ denotes convolution [S1, unofficial].

8.  **Background Blending:**
    Blend the denoised volume data $x_n'$ with the background $B$ using the alpha map $A$:
    $$ x_n''(i,j) = A(i,j) \cdot x_n'(i,j) + (1 - A(i,j)) \cdot B(i,j) $$
    This step is performed last because volume data contains numerous semi-transparent structures [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Kernel Polarization:** Softmax activation can cause kernel values to approach 0 or 1, preventing effective weight learning [S1, unofficial].
*   **Rapid Motion/Illumination Changes:** When the camera moves rapidly, illumination changes abruptly, or transfer functions vary quickly, historical frames become unusable [S1, unofficial].
*   **Transparent Regions:** If a ray passes entirely through transparent regions, the historical frame failure rate increases [S1, unofficial].

## Subtopics

### [Weighted Recursive Least Squares (wRLS)](13229-weighted-recursive-least-squares-wrls.md)
A non-neural spatiotemporal denoising method for VPT that adapts Recursive Least Squares to handle heterogeneous noise. Unlike the kernel prediction network, wRLS uses a temporally stable feature from an exponentially weighted history buffer and assigns weights based on sample variance, reducing spike noise while maintaining temporal stability without requiring a neural network.

## Operating characteristics
*   **Time Complexity:** Real-time capable for AR/VR applications due to the decoupled encoding and efficient kernel prediction [S1, unofficial].
*   **Memory Complexity:** Requires storage for G-buffers (4 channels), radiance, historical frames, and network parameters [S1, unofficial].
*   **Strengths:** Reduces color bias by separating color-independent G-buffers from radiance; preserves high-frequency details; handles temporal stability via reprojection [S1, unofficial].
*   **Limitations:** Performance degrades during rapid camera motion, abrupt illumination changes, or fast transfer function variations where historical data is invalid [S1, unofficial]. Requires paired noisy/clean data for training [S1, unofficial].

## Background
Proposed by Xu et al. [S1, unofficial] to enable real-time cinematic rendering in AR/VR using Volume Path Tracing (VPT). The method builds on decoupling-based denoising techniques [S1, unofficial].

## Sources
[S1] Real-Time Volume-Rendering Image Denoising Based on Spatiotemporal Kernel Prediction Network, https://pmc.ncbi.nlm.nih.gov/articles/PMC12028196/, fetched 2026-10-26 (unofficial)
