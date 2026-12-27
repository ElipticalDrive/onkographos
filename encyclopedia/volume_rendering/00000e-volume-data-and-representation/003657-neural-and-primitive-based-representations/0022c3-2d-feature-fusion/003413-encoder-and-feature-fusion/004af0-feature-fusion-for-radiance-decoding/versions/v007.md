# Feature Fusion for Radiance Decoding

Also called: Lidar-Hash Feature Fusion MLP, Submap Fusion

## Overview
Feature Fusion for Radiance Decoding combines heterogeneous feature encodings, specifically Lidar-derived and hash grid encodings, to predict density and color in neural radiance fields [S2]. It reconstructs high-quality 3D scenes from multi-modal inputs by leveraging the structural precision of Lidar points alongside the spatial efficiency of hash grids [S2]. It sets itself apart from sibling methods like the [Feature Extraction Network](8151-feature-extraction-network.md) by explicitly concatenating distinct encoding modalities before MLP processing, and from the [ResNet Architecture](8378-resnet-architecture.md) by using a lightweight MLP pipeline rather than deep residual blocks for radiance prediction.

## How it works
The method samples points along rays, encodes their spatial position using multiple feature representations, fuses these features, and decodes them into radiometric properties [S2].

**Inputs and Outputs:**
*   **Input:** 3D spatial coordinate $x$, viewing direction $d$ [S2].
*   **Output:** Per-sample density $\alpha$, density embedding $h$, and color $c$ [S2].

**Data Structures:**
1.  **Lidar Encoding $\phi_L(x)$:** A feature vector derived from Lidar points, computed by aggregating features from $K$ neighboring Lidar points $p_i$ to the query location $x$ [S2].
    *   If the neighbor set $S_{x,K}$ is not empty:
        $$ \phi_L(x) = \frac{\sum_{i \in S_{x,K}} w_i f_{i,x}}{\sum_{i \in S_{x,K}} w_i} $$
    *   Otherwise: $\phi_L(x) = 0$ [S2].
    *   Weight $w_i = \frac{1}{\|p_i - x\|}$ [S2].
    *   $f_{i,x}$ represents the feature at neighbor $i$ relative to $x$ [S2].
2.  **Hash Encoding $\phi_h(x)$:** A multi-resolution hash grid encoding of the spatial coordinate $x$ [S2].
3.  **Spherical Harmonics (SH):** An encoding of the viewing direction $d$ [S2].

**Numbered Steps:**
1.  **Encode Position:** Compute the Lidar encoding $\phi_L(x)$ by interpolating from neighboring Lidar points using inverse distance weighting [S2].
2.  **Concatenate Features:** Concatenate the Lidar encoding and the hash encoding at the sampled location $x$: $\text{input}_{\alpha} = [\phi_L(x), \phi_h(x)]$ [S2].
3.  **Predict Density and Embedding:** Pass the concatenated vector through a Multi-Layer Perceptron $F_\alpha$ to predict the per-sample density $\alpha$ and a density embedding $h$: $\alpha, h = F_\alpha([\phi_L(x), \phi_h(x)])$ [S2].
4.  **Encode Direction:** Encode the viewing direction $d$ using Spherical Harmonics $SH(d)$ [S2].
5.  **Predict Color:** Concatenate the density embedding $h$ and the directional encoding $SH(d)$, then pass through a second MLP $F_c$ to predict the color $c$: $c = F_c([h, SH(d)])$ [S2].

**Parameters:**
*   **Neighborhood Size $K$:** Not given in the sources.
*   **Hash Grid Resolution:** Not given in the sources.
*   **MLP Architecture:** The specific layer sizes and activation functions for $F_\alpha$ and $F_c$ are not given in the sources [S2].

**Edge Cases and Pitfalls:**
*   **Empty Neighborhood:** If no Lidar points are within the search radius of $x$, $\phi_L(x)$ is set to zero, which may result in a loss of structural information in sparse regions [S2].
*   **Occlusion:** When projecting Lidar points for depth supervision, inter-point occlusion must be accounted for, as sparse Lidar data may not capture hidden surfaces [S2].

## Subtopics

### [Context-aware Radiance Field Decoder](13817-context-aware-radiance-field-decoder.md)
The Context-aware Radiance Field Decoder predicts volumetric color and density fields from low-resolution feature volumes. It reduces the computational cost of standard 3D convolutions by factorizing 3D spatial-depth operations into separable 2D and 1D convolutions, improving memory and parameter efficiency while maintaining performance. It differs from the [(2+1)D CNN Radiance Decoder](13823-2-1-d-cnn-radiance-decoder.md) and [Sky Modeling Architecture](19350-sky-modeling-architecture.md) by explicitly combining a 12-block (2+1)D CNN with a lightweight 8× upsampler for full-resolution output.

### [(2+1)D CNN Radiance Decoder](13823-2-1-d-cnn-radiance-decoder.md)
The (2+1)D CNN Radiance Decoder is a factorized convolutional neural network that predicts the radiance field from a target view frustum volume by applying 2D spatial convolutions followed by 1D depth convolutions. It solves the problem of efficiently modeling spatial and depth context in multi-view synthesis, balancing the high parameter count of full 3D CNNs and the limited context modeling of MLPs or Ray Transformers. It sets itself apart from its siblings by explicitly separating spatial and depth processing to reduce parameters by over 50% while maintaining or improving structural sharpness compared to full 3D convolutions.

### [Sky Modeling Architecture](19350-sky-modeling-architecture.md)
The Sky Modeling Architecture is an encoder-decoder neural network that compresses a Low Dynamic Range (LDR) sky panorama into a low-dimensional feature vector and decodes it into a High Dynamic Range (HDR) sky dome. It distinguishes itself from sibling methods like the Context-aware Radiance Field Decoder by explicitly predicting the sun's peak intensity and direction as part of the latent representation, enabling precise control and editing of the brightest light source. This explicit parameterization outperforms representations relying solely on latent vectors or explicit azimuths in terms of HDR reconstruction accuracy and peak direction estimation.

### Detector Network Input
The detector $F_\psi$ takes the rendered image $x$ and the classification output $F_{\psi c}(x)$ as input to guide pixel-wise information decoding [S3]. This variant is used in StegaNeRF to embed invisible information within neural radiance fields, where the classification output guides the decoding process [S3].

### Foreground-Background Fusion
A module combining foreground and background features to preserve details from the dense surface points and handle large scenes via the bounded domain [S4]. It consists of several layers of multi-layer perceptrons [S4].
*   **Step:** Concatenate the 128-dimensional foreground feature and 128-dimensional background feature, then pass through 4 MLP layers to get the color of the rendered point [S4].
*   **Formula:** Rendering loss is the L2 loss between rendered pixels $r_p$ and ground truth $r_g$: $L_R = ||r_p - r_g||^2$ [S4].
*   **Parameter:** Optimizer for second stage: Adam with initial learning rate $5 \times 10^{-4}$ [S4]. Second stage training duration: $2 \times 10^6$ iterations, approximately 20 hours on a single A100 GPU [S4].

### Vision-language map initialization encoder
An encoder network $E_{\phi vll}$ for vision-language features at each level $l$, embedding raw point features into a latent space and predicting latent grid features [S1, unofficial].
*   **Step:** Embed raw point features into a latent space using a six-layer, 512-channel MLP with BatchNorm and ReLU [S1, unofficial]. Distribute each point’s feature to its eight neighboring grid vertices using trilinear weights [S1, unofficial]. Aggregate features at each grid vertex by max pooling [S1, unofficial]. Process pooled features by a 256-channel FPT (Park et al. 2022) attention block, then a two-layer MLP (256→256→64) to predict latent grid features [S1, unofficial]. Predict raw point features by trilinearly interpolating predicted latent grid features in both levels, concatenating into a 128-dimensional vector, and passing through the pretrained decoder [S1, unofficial]. Train encoders for both levels jointly with loss weights: 0.25 for prediction based on coarse-level features, 1 for prediction based on both coarse- and fine-level features [S1, unofficial].
*   **Parameter:** Loss function: Cosine similarity loss (same as mapping, Section 4.1) [S1, unofficial]. Decoder state: Frozen during encoder training [S1, unofficial]. Optimizer: Adam [S1, unofficial]. Learning rate for vision-language encoder training: $10^{-3}$ [S1, unofficial]. Epochs for vision-language encoder training: 3000 [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths and Limitations:** The method leverages Lidar data to provide structural priors, which is beneficial for street scenes and large-scale environments where texture is sparse [S2]. However, the performance is dependent on the density and quality of the input Lidar data, as sparse Lidar points may yield limited benefits for reconstructing low-texture regions [S2].
*   **When to use it:** Suitable for neural radiance field reconstruction in large-scale outdoor scenes (e.g., street scenes) where Lidar data is available [S2].
*   **When not:** Not given in the sources.

## Background
The method originates from the LidaRF paper, which delves into the use of Lidar for Neural Radiance Fields on street scenes [S2]. It was developed to address the limitations of relying solely on visual features or point features, by integrating Lidar-derived encodings with hash grid encodings [S2]. Related feature fusion techniques under the same parent framework appear in other works, including StegaNeRF for embedding information [S3], PDF for large-scale scene representation [S4], and HIGS for joint geometric and semantic understanding [S1, unofficial].

## Sources
[S1] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
[S2] LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes, https://doi.org/10.1109/cvpr52733.2024.01850, fetched 2026-10-26
[S3] StegaNeRF: Embedding Invisible Information within Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.00047, fetched 2026-10-26
[S4] PDF: Point Diffusion Implicit Function for Large-scale Scene Neural Representation, https://doi.org/10.48550/arXiv.2311.01773, fetched 2026-10-29
