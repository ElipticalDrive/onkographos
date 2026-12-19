# LangSplat


## Overview
LangSplat enables real-time open-vocabulary semantic segmentation and language-guided manipulation in 3D Gaussian Splatting (3DGS) by distilling vision-language features directly into Gaussian primitives [S1, unofficial][S2]. Unlike methods that align primitives in image-embedding space to preserve richer latent semantics [S2], LangSplat learns a scene-specific latent space via an autoencoder to compress features, allowing efficient querying against text embeddings from models like CLIP [S1, unofficial][S2]. It builds on [Semantic and Language Embeddings](8130-semantic-and-language-embeddings.md) by introducing a compression mechanism that trades high-frequency geometric detail for memory efficiency and query speed [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 3D Gaussians $\mathcal{G}$ with canonical positions, colors, opacities, and covariances; a pre-trained vision-language model (e.g., CLIP) for text and image feature extraction; ground-truth 2D feature maps from training images [S2][G].
*   **Outputs:** A rendered 2D feature map $F(p)$ for any camera view; semantic segmentation masks derived from comparing $F(p)$ against text embeddings [S1, unofficial][S2].

**Data Structures:**
Each Gaussian $i$ stores a feature vector $\mathbf{f}_i$ [S1, unofficial]. In LangSplat, these features are compressed into a lower-dimensional latent space via a scene-specific autoencoder [S2].
*   **Gaussian Attributes:** Position $\mathbf{p}_i$, Rotation $\mathbf{q}_i$, Scale $\mathbf{s}_i$, Opacity $\alpha_i$, Color $\mathbf{c}_i$, and compressed feature vector $\mathbf{f}_i$ [S1, unofficial][S2].
*   **Autoencoder:** A neural network that maps high-dimensional CLIP features to a compressed representation and reconstructs them [S2].

**Steps:**
1.  **Feature Distillation:** For each training image, extract high-dimensional features using a CLIP ViT-L/16 image encoder [S3]. These features are compressed into a latent space using the autoencoder to initialize the feature vector $\mathbf{f}_i$ for each Gaussian [S2].
2.  **Optimization:** Optimize the Gaussian parameters (position, rotation, scale, opacity, color) and the autoencoder weights to minimize photometric loss and reconstruction loss of the latent features [S2]. The goal is to align the 3D latent field with natural language features [S2].
3.  **Rendering:** For a target camera view, rasterize the Gaussians. The rendered feature map $F(p)$ at pixel $p$ is computed by alpha-blending the feature vectors $\mathbf{f}_i$ [S1, unofficial]:
    $$
    F(p) = \sum_{i \in \mathcal{O}_p} \mathbf{f}_i \cdot \alpha_i \cdot \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$
    where $\mathcal{O}_p$ is the set of Gaussians sorted front-to-back covering pixel $p$ [G].
4.  **Semantic Querying:** To query for a text phrase (e.g., "windows"):
    *   Encode the text phrase into a text embedding $\mathbf{t}$ using the CLIP text encoder [S3].
    *   Compute similarity (e.g., inner product) between the rendered feature map $F(p)$ and $\mathbf{t}$ [S1, unofficial][S2].
    *   Apply softmax or thresholding to generate a semantic mask [S1, unofficial].

**Parameters:**
*   **Latent Dimension:** The size of the compressed latent space. Not given in the sources [S2].
*   **Optimizer:** Adam optimizer with learning rate $1e-3$ for main parameters and $1e-4$ for feature decoder network [S3].

**Edge Cases and Pitfalls:**
*   **Detail Loss:** The autoencoder compression causes a loss of high-frequency details, manifesting as blurring of facade textures or softening of sharp edges [S2].
*   **Modal Bias:** The language model-driven feature extraction exhibits modal bias, potentially affecting semantic query accuracy [S2].
*   **View-Dependent Tearing:** Feature projection processes can lead to tearing in view-dependent textures [S2].

## Subtopics

### LSeg Feature Processing
Preparation of ground-truth features uses a CLIP ViT-L/16 image encoder (size 360×480, dimension 512) and a ViT-L/16 text encoder [S3]. During inference, the rendered feature with shape (512, 360, 480) is reshaped to (360×480, 512) to obtain the image feature [S3]. A matrix multiplication is applied between the image feature and the text feature (shape C, 512, where C is the number of categories) to align pixel-level features with the text query [S3].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Reduced compared to storing full high-dimensional feature vectors due to the autoencoder compression [S2]. Highly suitable for resource-constrained applications [S2].
*   **Time:** Real-time semantic segmentation is enabled by the speed of the 3DGS rasterizer [S1, unofficial]. Querying is fast as it involves simple matrix operations between rendered features and text embeddings [S3].

**Measured Performance:**
*   Enables real-time open-vocabulary semantic segmentation [S1, unofficial].
*   Allows real-time selection and manipulation of regions using natural language queries (e.g., "windows") [S2].

**Strengths and Limitations:**
*   **Strengths:** Memory efficiency, real-time querying, open-vocabulary capabilities [S1, unofficial][S2].
*   **Limitations:** Loss of high-frequency geometric details (blurring, softening of edges) due to compression [S2]; modal bias in language model features [S2]; potential for tearing in view-dependent textures [S2].

**When to Use:**
*   Use when memory efficiency and real-time semantic querying are prioritized over photorealistic texture fidelity [S2].
*   Suitable for indoor settings or applications where semantic understanding is more critical than fine-grained texture details [S2].

**When Not to Use:**
*   Not suitable for large-scale UAV scenes or infrastructure inspection where photorealism and fine-grained detail are paramount [S2].

## Background
LangSplat was introduced to address the challenge of semantic understanding in 3D Gaussian Splatting [S2]. It pioneers the direction of distilling 2D vision-model features into a 3D representation, building on the speed of the 3DGS rasterizer [S1, unofficial]. The method learns a scene-specific latent space via an autoencoder to align with natural language features, allowing semantic querying of 3DGS [S2]. It is cited alongside Feature-3DGS as a pioneer in this direction [S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S3] Feature 3DGS: Supercharging 3D Gaussian Splatting to Enable Distilled Feature Fields, https://doi.org/10.1109/cvpr52733.2024.02048, fetched 2026-10-26
