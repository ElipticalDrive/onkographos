# SpotlessSplats
## Overview
SpotlessSplats is a robustness-enhancing method for Gaussian Avatar Reconstruction that detects and ignores transient distractors during casual captures [S1][S2, unofficial]. It improves reconstruction quality by identifying outliers in a richer, pre-trained feature space to distinguish them from the target subject [S1][S2, unofficial]. Unlike sibling methods that condition Gaussians on appearance embeddings like [GaussianShader](1470-gaussianshader.md) or train unsupervised transient Gaussians like SWAG, SpotlessSplats relies on outlier detection within a pre-trained feature space to filter noise [S1][S2, unofficial].
## How it works
**Inputs and Outputs:**
**Data Structures:**
**Steps:**
**Formulas:**
**Parameters:**
**Edge Cases and Pitfalls:**
## Subtopics

### Point Rasterization
Point Rasterization is a rasterization process where density points from space $P$ are projected using camera model $C$ to create images of dimensions $W \times H$ [S3]. Points passing the depth test are assigned to neural density features [S3]. The projection formula maps a world point $p_r$ to layer $l$ image space as $Q_s(p_r) = \frac{1}{2^l} C(R(p_r) + T)$, where $(R, T)$ is the rigid transformation from world to camera space [S3]. The real-valued projection $Q_s(p_r)$ is converted to integer pixel coordinates $q_r$ by rounding to the nearest integer: $q_r = \lfloor Q_s(p_r) \rceil$ [S3]. Pixels $q_r$ are encoded into neural density features $\tau$ through a $1 \times 1$ convolution kernel to capture local 3D scene context around $p_r$ [S3]. A neural renderer $\psi$ projects the neural density features $\tau$ onto the RGB image space $\hat{I}$ via $\hat{I} = \psi(P, C, \tau, \theta)$, where $\theta$ are learnable parameters [S3].

## Operating characteristics
**Time Complexity:**
**Memory Complexity:**
**Measured Performance:** Improves reconstruction quality in casual captures by ignoring transient distractors [S1][S2, unofficial].
**Strengths:** Enhances robustness against transient occluders and distractors in uncontrolled environments [S1][S2, unofficial].
**Limitations:** Requires a pre-trained feature space; effectiveness depends on the quality of this feature space [S1][S2, unofficial].
**When to Use:** When capturing casual videos with moving distractors [S1][S2, unofficial].
**When Not to Use:**
## Background
SpotlessSplats was introduced to enhance the robustness of 3D Gaussian Splatting-based avatar reconstruction [S1][S2, unofficial]. It builds on the idea of ignoring transient distractors, extending previous work like SWAG which uses unsupervised transient Gaussians [S1][S2, unofficial].
## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] DGNR: Density-Guided Neural Point Rendering of Large Driving Scenes, https://doi.org/10.1109/tase.2024.3410891, fetched 2026-10-27
