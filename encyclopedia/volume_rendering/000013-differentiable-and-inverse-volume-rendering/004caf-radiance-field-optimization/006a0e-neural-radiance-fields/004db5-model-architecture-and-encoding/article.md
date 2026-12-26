# Model Architecture and Encoding

Also called: Compact NeRF Architecture & Ray Casting, Mildenhall et al. (2021) NeRF, NeRF Model Architecture and Encoding, Wang et al. (2021) NeRF

## Overview
Model Architecture and Encoding defines the canonical neural network structure and input representation used to map 3D spatial coordinates and viewing directions to volume density and view-dependent radiance (color) in differentiable volume rendering [G]. It solves the problem of representing continuous, high-frequency scene appearance and geometry as a differentiable function that can be optimized via gradient descent [G]. What sets this family apart from sibling methods like [SUDS](14964-suds.md) or [Rip-NeRF](15532-rip-nerf.md) is the reliance on fully-connected multilayer perceptrons (MLPs) as the primary function approximator, combined with hierarchical positional encoding to overcome spectral bias [G].

## Shared principles
The canonical architecture consists of a dual-branch Multi-Layer Perceptron (MLP) and a hierarchical positional encoding scheme [G].

**Positional Encoding**
Input coordinates $\mathbf{x} \in \mathbb{R}^3$ and viewing directions $\mathbf{d} \in \mathbb{R}^3$ are mapped to higher dimensions using hierarchical positional encoding $\gamma$ [G]. The encoding is defined as:
$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^L \pi p), \cos(2^L \pi p)) $$
where $L$ is the maximum frequency [G]. For position, $L_x = 10$ yields 63 features ($3 \times (2^{10+1}-1)$) [G]. For direction, $L_d = 4$ yields 27 features ($3 \times (2^{4+1}-1)$) [G].

**MLP Layout**
The network is split into two branches that share the positional encoding of the 3D position $\mathbf{x}$ [S1].
1.  **Density Branch:** Takes the 63-dimensional positional encoding of $\mathbf{x}$ as input [S1]. It consists of four fully connected (FC) layers with 192 hidden units each, followed by ReLU activations, and a final output layer producing volume density $\sigma \in \mathbb{R}$ [S1].
    *   Layer 1: $63 \to 192$ + ReLU
    *   Layer 2: $192 \to 192$ + ReLU
    *   Layer 3: $192 \to 192$ + ReLU
    *   Layer 4: $192 \to 192$ + ReLU
    *   Output: $192 \to 1$ ($\sigma$)
2.  **View-Dependent Color Branch:**
    *   **Latent Feature Extraction:** Branch 2 takes the 192-unit feature from the fourth hidden layer and projects it to a 128-dimensional vector [S1].
    *   **Direction Encoding:** The viewing direction $\mathbf{d}$ is encoded using the hierarchical positional encoding with $L_d=4$, resulting in a 27-dimensional vector [S1].
    *   **Color Prediction:** The latent feature (128 units) and the encoded direction (27 units) are concatenated to form a 155-dimensional vector [S1]. This vector is passed through one FC layer with 64 hidden units and ReLU activation, followed by a final output layer producing RGB color $\mathbf{c} \in \mathbb{R}^3$ [S1].
        *   Layer 1: $155 \to 64$ + ReLU
        *   Output: $64 \to 3$ ($\mathbf{c}$)
The final output concatenates RGB and $\sigma$ (4 values) [S1].

**Ray Casting and Sampling**
Rays are parameterized as $r(\lambda) = o_{world} + \lambda d_{world}$ [S1]. Camera-space direction is computed as $d_{cam} = (\frac{i - c_x}{f_x}, \frac{j - c_y}{f_y}, 1)$, and world-space direction is $d_{world} = R d_{cam}$ [S1]. World-space origin is $o_{world} = t$ [S1]. Position samples $x$ are generated along the ray for $k=1,...,N$ [S1]. The standard configuration uses $N_{samples} = 128$ stratified samples per ray, sampled within the normalized device coordinates (NDC) range $[0, 1]$ [S1].

## Subtopics

### [MLP Network Architecture](18457-mlp-network-architecture.md)
Defines the neural network architectures used to map 3D spatial coordinates and viewing directions to volume density and view-dependent radiance (color) in differentiable volume rendering [G]. It addresses the spectral bias of deep learning models by using fully-connected multilayer perceptrons as the primary function approximator [G]. Choose this when a coordinate-based implicit representation is required for novel view synthesis [G].

### [Position Encoding and Embedding](18459-position-encoding-and-embedding.md)
Maps low-dimensional input coordinates to a high-dimensional feature space to help neural networks approximate high-frequency functions and recover scene details. It addresses the spectral bias of deep learning models, which naturally prefer low-frequency functions. Choose this when high-frequency geometric or appearance details must be recovered from sparse inputs.

### [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md)
Surface and SDF-based representations replace the standard volume density $\sigma$ of NeRF with a Signed Distance Function (SDF) or Unsigned Distance Function (UDF) to explicitly model scene geometry as a zero-level set. This approach enables high-fidelity surface reconstruction and mesh extraction, distinguishing itself from density-based methods that only implicitly represent geometry through opacity. Choose this when explicit surface boundaries and clean mesh extraction are prioritized over volumetric opacity.

### [Hierarchical and Sparse Grid Representations](23610-hierarchical-and-sparse-grid-representations.md)
Hierarchical and Sparse Grid Representations replace or augment coordinate-based MLPs with discretized 3D structures (voxels, octrees, or planes) to store scene features. This family decouples spatial storage from decoding, enabling efficient querying and explicit scene manipulation [G]. It is primarily used to handle large-scale scenes such as street-view data, buildings, and entire cities, distinguishing itself from coordinate-only MLPs by providing explicit spatial structures that can be sparsified or adapted to resolution [G].

### [Dynamic and Articulated Scene Modeling](18219-dynamic-and-articulated-scene-modeling.md)
Dynamic and Articulated Scene Modeling extends static neural radiance fields to represent scenes that change over time or consist of moving parts [G]. It solves the problem of novel view synthesis for non-static environments, such as humans performing actions or objects undergoing rigid/semi-rigid transformations, which static NeRF cannot capture [G]. It sets itself apart from static methods by introducing temporal or pose-dependent conditioning, and from explicit mesh-based methods by maintaining the differentiable volumetric rendering pipeline without requiring explicit surface parameterization [G].

### [View-Dependent Appearance and Lighting](18221-view-dependent-appearance-and-lighting.md)
This method family modifies the standard NeRF color prediction pipeline to handle view-dependent appearance and lighting conditions [G]. While canonical NeRFs bake illumination into view-dependent color predictions, this family enables inverse rendering, relighting, and robust novel view synthesis by either removing the view direction from color prediction to prevent spurious correlations or explicitly modeling view-dependent effects (specularity, reflections) through architectural changes [G]. It differs from sibling methods like [UrbanIR](16200-urbanir.md) and [REF2-NeRF](18221-view-dependent-appearance-and-lighting.md) by explicitly decoupling geometry, material, and lighting for physically-based rendering.

### [Compression and Model Efficiency](18217-compression-and-model-efficiency.md)
This family encompasses methods that reduce the memory footprint and computational cost of Neural Radiance Fields (NeRFs) by compressing the model parameters or the scene representation [G]. It sets itself apart from standard NeRFs by employing low-rank tensor decompositions, weight pruning, or structured factorization instead of dense weight matrices or high-dimensional feature grids [G]. Choose this when deployment on memory-constrained hardware or real-time inference is required.

### [Generative and GAN-Based Methods](18360-generative-and-gan-based-methods.md)
Generative and GAN-Based Methods synthesize novel 3D objects or scenes by training a Neural Radiance Field (NeRF) to be consistent with a pretrained 2D Generative Adversarial Network (GAN) or by directly optimizing a generative radiance field against a discriminator [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). Unlike standard NeRFs that reconstruct a specific static scene from input images, these methods generate new instances from a learned category distribution [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md) [G]. Choose this for 3D generation from text or single images without scene-specific optimization.

### [Training Configuration and Optimization](18409-training-configuration-and-optimization.md)
This family defines the specific hyperparameters, loss functions, and optimization schedules required to train Neural Radiance Field (NeRF) models [G]. It addresses the problem of converging the dual-branch MLP to accurately represent scene geometry and appearance from sparse or unconstrained input views [G]. It differs from sibling methods by focusing on the configuration of the training loop (e.g., learning rates, sampling strategies, loss weights) rather than architectural modifications or encoding schemes [G].

### [Panoptic and Semantic Scene Representations](20495-panoptic-and-semantic-scene-representations.md)
Panoptic and Semantic Scene Representations extend standard NeRFs by predicting semantic labels, instance identities, or part segmentations in addition to color and density, enabling high-level scene understanding. Unlike sibling methods that focus on geometry or appearance, these methods decompose the scene into semantic categories, moving objects, or articulated parts, allowing for tasks like 3D segmentation and object manipulation [G]. Choose this when scene understanding or interactive editing of specific object classes is required.

### NeRF-Liif
**Definition:** A baseline method that super-resolves LR images using a pretrained LIIF (Local Implicit Image Function) model, which requires LR-HR pairs for training and introduces external data priors [S2].
**Parameters:** Training data requirement: LR-HR pairs [S2].
**Pitfalls:** On synthetic Blender dataset, LIIF may produce false predictions due to domain mismatch with its external training set [S2]. On real-world LLFF dataset, LIIF tends to be oversmooth and may predict false color or geometry [S2].
**Metrics:**
*   Blender ×2 (100x100): PSNR 27.07, SSIM 0.919, LPIPS 0.067 [S2].
*   Blender ×4 (100x100): PSNR 25.36, SSIM 0.885, LPIPS 0.125 [S2].
*   Blender ×2 (200x200): PSNR 28.81, SSIM 0.934, LPIPS 0.058 [S2].
*   Blender ×4 (200x200): PSNR 27.34, SSIM 0.912, LPIPS 0.096 [S2].
*   LLFF ×2: PSNR 26.81, SSIM 0.823, LPIPS 0.145 [S2].
*   LLFF ×4: PSNR 24.76, SSIM 0.723, LPIPS 0.292 [S2].

### SGC Optimization Framework
**Formula:** $L = L_{rgb1} + \gamma_{sh} L_{rgb2} + \gamma_{sm} L_{normalSM} + \gamma_{bi} L_{bilateral}$, where $L_{rgb1}$ is standard rendering loss, $L_{rgb2}$ is physical shading loss [S3].
**Parameters:** Optimizer: Adam. Initial learning rate: $5 \times 10^{-4}$ [S3]. Batch size: 1024 sampled rays [S3]. Samples per ray: 128 sampled 3D points [S3].
**Comparison:** Unlike standard NeRF which may blur boundaries, this method addresses limitations in elevation and structural recovery by ensuring smoothness in flat areas and sharpness at building edges [S3].

### ViiNeuS Hybrid Architecture
**Parameters:** MLP Size: Both $F^h_\Theta$ and $F^c_\Theta$ use 2 layers with 64 hidden units [S4]. Positional Encoding: Hash encoding is used for positions, with default parameters from InstantNGP [S4]. Directional Encoding: Spherical harmonics are used to encode viewing directions [S4].
**Layout:** First MLP ($F^h_\Theta$): Input is positional embedding $emb_x(x)$ [S4]. Output is tuple $(\sigma, f(x), h)$, where $\sigma$ is density, $f(x)$ is SDF value, and $h$ is a latent vector [S4]. Second MLP ($F^c_\Theta$): Inputs are directional embedding $emb_d(d)$, latent vector $h$ from $F^h_\Theta$, and normal vector $-\vec{n}$ derived from SDF gradient [S4]. Output is color $c$ [S4].

### Generalized PlenOctree Fusion
**Definition:** A method to boost NeRF rendering by modifying the MLP outputs to Spherical Harmonic (SH) coefficients z and density σ, cached in PlenOctree leaves. It uses a generalized neural rendering network Ψ to infer implicit volumes without per-scene training [S5].
**Steps:** A generalized neural rendering network Ψ takes images of adjacent views of a target view as inputs and infers an implicit volume with regard to the target view [S5]. Directly query colors and densities of sample points corresponding to leaves in PlenOctree from this volume without per-scene training [S5].
**Pitfalls:** The colors and densities predicted by Ψ are specific to the target view direction. To obtain a view-independent PlenOctree, multiple target views must be sampled and fused [S5].

### Neural Field Classifier (NFC)
**Definition:** A framework that formulates neural field methods as classification tasks rather than regression tasks by encoding continuous regression targets into high-dimensional discrete encodings and optimizing a classification loss [S6, unofficial].
**Steps:** Encode the continuous color target value y into an 8-bit binary vector using BinaryEncod(y) [S6, unofficial]. Modify the final layer of the MLP to output 24 logits (3 channels × 8 bits) representing predicted probabilities ŷ for each bit [S6, unofficial].
**Parameters:** λ: Weight for the classification loss term. Typical range is [0.1, 100] [S6, unofficial]. ϵ: Constant for numerical stability to prevent gradient explosion. Default value is 0.001 [S6, unofficial].
**Pitfalls:** Predicted probability Ĉ may exceed 1 due to volume rendering, causing gradient explosion in BCE loss. This is handled by clamping Ĉ to 1 - ϵ [S6, unofficial]. If ground truth C is not in (0, 1), the gradient of the clamped BCE loss vanishes. This is handled by adding an MSE loss term to ensure updates [S6, unofficial].
**Comparison:** NFC uses classification loss (BCE) while NFR uses regression loss (MSE). NFC outperforms NFR with nearly free extra computational cost [S6, unofficial]. NFC uses binary encoding (8 bits per channel) instead of naive one-hot encoding (256 classes per channel) to reduce memory/computation and preserve ordinal information [S6, unofficial].

### RT-NeRF
**Definition:** A neural radiance field variant designed to effectively model a rigidly transformed object part [S7].
**Steps:** Converts a global 3D location into a local coordinate system using an explicit transformation [S7]. Uses the local 3D location to estimate density (implementation details referenced in main paper Eqs. 9 and 10) [S7]. Takes the 6D vector $se(3)$ representation $\xi$ of transformation $l$ as a network input to estimate RGB color $c$ [S7].
**Parameters:** Transformation representation: 6D vector $\xi$ from $se(3)$ group representing rigid transformation $l$ [S7].
**Comparison:** Differs from RP-NeRF by using explicit local coordinate transformation for density estimation instead of feeding global 3D location and $\xi$ directly to the network [S7]. Differs from RT-NeRF w/o $\xi$ by including the transformation $\xi$ as a network input for color estimation [S7].
**Usage:** Evaluated on a synthetic dataset of a rigidly transforming bulldozer rendered in Blender [S7].

### Hierarchical Volume Sampling with Coarse-Fine Feature Propagation
**Definition:** A strategy to retain ray representation from the coarse network by reusing the coarse ray token as the input fine ray token, avoiding the quadratic cost of scaling up to N_c + N_f samples in every transformer layer of the fine network [S8].
**Steps:** Use N_c stratified samples for the coarse network [S8]. Generate N_f = N_c samples for the fine network by sampling from the attention weights of the output coarse ray token at state R^C_L (after L layers attending to all coarse volume embeddings) [S8].
**Parameters:** N_c: Number of coarse samples. Typical value: 96 [S8]. N_f: Number of fine samples. Typical value: 96 [S8].
**Comparison:** Unlike mip-NeRF which discards coarse sample information entirely and uses only N_f samples for final computation, ABLE-NeRF retains coarse information to inform the fine network [S8].

### Nerflet Representation
**Definition:** A scene representation using N local 'nerflets', where each nerflet i has: 1) 9 pose parameters defining an influence function gi, 2) a tiny MLP fi generating density and radiance, 3) a single semantic logit vector si, and 4) an instance ID Insi [S9].
**Formula:** Influence function $g_i(x) = \eta \exp(-\frac{1}{2\tau} (x - \mu_i)^T \Sigma_i^{-1} (x - \mu_i))$, where $\mu_i$ is the center, $\Sigma_i$ is a 6-DOF covariance matrix determined by 3 Euler angles and 3 radii (reciprocal of variance), $\eta=5$ is a scaling hyper-parameter, and $\tau$ is a scheduled temperature hyper-parameter reduced after each epoch [S9].
**Parameters:** Pose parameters: 9 values per nerflet consisting of a 3D center $\mu_i$, 3 axis-aligned radii, and 3 rotation angles [S9]. $\eta$: Scaling hyper-parameter for the influence function, set to 5 for all experiments [S9]. $\tau$: Scheduled temperature hyper-parameter controlling falloff hardness, reduced after each training epoch to minimize overlap [S9].
**Comparison:** Uses a single semantic logit vector $s_i$ per nerflet instead of an MLP to encode semantics, reducing MLP capacity burden and providing inductive bias for 3D spatial consistency [S9].

### Adaptive Scale NeRF
**Definition:** An improvement on standard NeRF designed to increase accuracy and efficiency of 3D reconstruction by dynamically adjusting rendering accuracy according to scene complexity and detail requirements [S10].
**Steps:** Combine with adaptive scale function to adaptively adjust the contribution of each sample point in the NeRF rendering process [S10].
**Formula:** Adaptive scaling function: $S(FA(G,x(t)),G) = \text{sigmoid}(\beta \cdot D_{complex}(CT(FA(G,x(t)),G)))$, where $x(t)$ is 3D location, $FA$ is estimation function for local features, $G$ is global feature, $CT$ is co-feature merging function, $D_{complex}$ is deep neural network for complexity analysis, and $\beta$ is learnable scaling factor [S10].
**Parameters:** $\beta$: A learnable scaling factor that regulates the sensitivity of the scale-adaptive function, balancing detail preservation and computational efficiency [S10]. $D_{complex}$: A deep neural network used to analyze integrated local and global features, whose output determines the degree of scale tuning [S10].

### Pixel-Aligned Avatars
**Definition:** Leverages local conditioning in a volume rendering framework where features are aggregated over multiple views, and a MLP produces color and density fields [S11, unofficial].
**Steps:** Leverage local conditioning in a volume rendering framework [S11, unofficial]. Aggregate features over multiple views [S11, unofficial]. Use a MLP to produce color and density fields that are rendered as in NeRF [S11, unofficial].

### NeRF Baseline with DINO
**Steps:** Extend NeRF with an extra head to predict view-independent DINO feature in parallel with density [S12].

### MI-NeRF Multiplicative Interaction Module
**Definition:** A module that learns multiplicative interactions between facial expression vectors and identity codes to disentangle identity and expression information [S13, unofficial].
**Formula:** $M(\mathbf{e}, \mathbf{i}) = \mathbf{C} [(\mathbf{U}_1 \mathbf{e}) * (\mathbf{U}_2 \mathbf{i})] + \mathbf{W}_2 \mathbf{e} + \mathbf{W}_3 \mathbf{i}$, where $*$ is the Hadamard (element-wise) product, $\mathbf{e} \in \mathbb{R}^d$ is the expression vector, $\mathbf{i} \in \mathbb{R}^d$ is the identity vector, $\mathbf{U}_1 \in \mathbb{R}^{k \times d}$, $\mathbf{U}_2 \in \mathbb{R}^{k \times d}$, $\mathbf{C} \in \mathbb{R}^{d \times k}$, $\mathbf{W}_2 \in \mathbb{R}^{d \times d}$, $\mathbf{W}_3 \in \mathbb{R}^{d \times d}$ are learnable parameters, $d=79$, and $k=8$ [S13, unofficial].
**Parameters:** k: The rank of the low-rank matrices U1 and U2. Typical value: 8 [S13, unofficial]. d: The dimension of the expression and identity vectors. Typical value: 79 [S13, unofficial].
**Comparison:** Module M uses Hadamard product of projected vectors, whereas variant A7 uses a 3D tensor $W \in \mathbb{R}^{d \times d \times d}$ requiring $d^3$ parameters compared to M's $d^2$ [S13, unofficial].

### Orientation Loss Regularizer
**Definition:** A regularizer to encourage normal vectors of the density field to face toward the camera when visible, preventing geometry from appearing to face backwards [S14, unofficial].
**Formula:** $L_{orient} = \sum_i \text{stop grad}(w_i) \max(0, n_i \cdot v)^2$ [S14, unofficial].
**Parameters:** v is the direction of the ray (viewing direction) [S14, unofficial].
**Pitfalls:** A stop-gradient is placed on the rendering weights $w_i$ to prevent unintended local minima where the generated object shrinks or disappears [S14, unofficial].

### Feed-forward NeRF
**Definition:** An architecture presented by Yu et al. that conditions NeRF on image inputs using a fully convolutional method to learn a scene prior [S15].
**Steps:** Performs feed-forward view synthesis from a small number of viewpoints, even as few as one [S15].

### Tera-NeRF
**Definition:** A radiance field representation introduced by Kulhanek and Sattler that adjusts to 3D geometry priors given as a sparse point cloud [S15].

### Light Field Networks
**Steps:** Enhances rendering speeds by training the MLP itself [S16, unofficial].

### Hierarchical Encoding-Based Neural Representation
**Definition:** A two-stage neural representation designed to stylize sparse-view 3D scenes by disentangling content semantics and style textures. It avoids high-frequency artifacts common in few-shot NeRFs by first optimizing a low-frequency coarse geometry field, then using its intermediate features to guide a high-frequency fine stylization field [S17].
**Steps:** Stage 2 (Fine): Model the scene with multi-resolution dense feature grids. Use the intermediate implicit features $e_c$ from the coarse stage as additional input to an MLP decoder, which generates high-quality stylized appearance from the feature grids [S17].
**Parameters:** Input: A few input images of a 3D scene and a reference image defining the target artistic style [S17]. Output: Arbitrary novel views of the scene with multi-view consistency and the target style [S17].
**Comparison:** Unlike fine-tuning-based methods (e.g., FreeNeRF+ARF) that optimize a pre-trained photo-realistic radiance field, this method directly optimizes the hierarchical representation from sparse inputs, yielding more reasonable content identity and better style detail [S17].

## Background
The architecture details, including ray parameterization, sampling ranges, and MLP layout, are documented in [S1]. It established the dual-branch MLP structure with hierarchical positional encoding as the standard for implicit neural radiance fields [G]. The method is widely used in novel view synthesis, 3D reconstruction, and has become the foundational architecture for numerous extensions including dynamic scenes, large-scale environments, and generative models [G].

## Sources
[S1] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
[S2] NeRF-SR: High-Quality Neural Radiance Fields using Supersampling, https://arxiv.org/abs/2112.01759v3, fetched 2026-10-26
[S3] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
[S4] ViiNeuS: Volumetric Initialization for Implicit Neural Surface reconstruction of urban scenes with limited image overlap, https://hal.science/hal-05104965v1, fetched 2026-10-26
[S5] Fourier PlenOctrees for Dynamic Radiance Field Rendering in Real-time, https://doi.org/10.1109/cvpr52688.2022.01316, fetched 2026-10-26
[S6] Neural Field Classifiers via Target Encoding and Classification Loss, https://doi.org/10.48550/arxiv.2403.01058, fetched 2026-10-26 (unofficial)
[S7] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26
[S8] ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field, https://doi.org/10.1109/cvpr52729.2023.01589, fetched 2026-10-26
[S9] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
[S10] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
[S11] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S12] AssetField: Assets Mining and Reconfiguration in Ground Feature Plane Representation, https://doi.org/10.1109/iccv51070.2023.00301, fetched 2026-10-29
[S13] MI-NeRF: Learning a Single Face NeRF from Multiple Identities, https://arxiv.org/abs/2403.19920v2, fetched 2026-10-26 (unofficial)
[S14] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S15] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S16] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S17] Stylizing Sparse-View 3D Scenes with Hierarchical Neural Representation, https://doi.org/10.48550/arXiv.2404.05236, fetched 2026-10-29
