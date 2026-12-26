# HumanNeRF

Also called: HumanNeRF (Generalized)

## Overview
HumanNeRF is a generalizable neural radiance field method designed for high-fidelity free-view synthesis of dynamic humans from sparse multi-view inputs [S2]. It enables rendering of unseen subjects and camera settings without per-scene training by aggregating pixel-aligned features from source images and using a pose-embedded non-rigid deformation field [S2]. Unlike methods that rely solely on implicit texture representation or suffer from geometric discontinuity, HumanNeRF combines image-based rendering with NeRF-based volume rendering via a neural appearance blending scheme to preserve high-frequency details [S2].

## How it works
**Inputs and Outputs**
The method takes $K$ synchronized videos of a performer captured at different viewpoints (preferably 360°) with $T$ frames, denoted as $I = \{I_{k,t}\}$, as input [S2]. The output is synthesized free-viewpoint videos that generalize motion to an arbitrary person [S2].

**Data Structures and Networks**
The architecture comprises three main components, each implemented via specific neural networks [S2]:
1. **Feature Extractor Network $U$**: A U-Net that extracts 2D image feature maps [S2].
   * Input: Image $I^k \in \mathbb{R}^{H \times W \times 4}$ (RGB + mask) [S2].
   * Output: 2D feature map $f^k \in \mathbb{R}^{H \times W \times C}$ [S2].
   * Layers: 8 CRB2D (ConvBnReLU2D) layers with kernel $k=3$, stride $s=1$, dilation $d=1$ [S2].
   * Channel mappings: Down0: 4/32, Down1: 32/64, Down2: 64/128, Down3: 128/256, Up1: 256/256, Up2: 256/128, Up3: 128/64, Final: 64/32 [S2].
2. **Feature Blending Network $MLP_B$**: Estimates blending weights for multi-view feature aggregation [S2].
   * Input: Viewing direction $\vec{v}$, angle $\theta_q^k$, positional encoding $PE0$, and features $f$ [S2].
   * Layers: PE0: 6/54 ($\vec{v}$), 3/27 ($\theta$); LR0: $54 + 27 + 32 \times 6 \to 256$; LR1-4: 256/256; LR5: 256/128; LR6: 128/6 [S2].
3. **Deformation Network $MLP_d$**: Learns subtle non-rigid displacements on top of a parametric model [S2].
   * Input: $R_d \in \mathbb{R}^{24}$ (distances to 24 SMPL joints), $R_v \in \mathbb{R}^{72}$ (directions to 24 SMPL joints), $PE0$ (24/216), and blended feature $F_p$ [S2].
   * Layers: PE0: 24/216; LR0: $216 + 72 + 32 \to 256$; LR1-4: 256/256; LR5: 256/128; LR6: 128/3 [S2].
4. **Generalizable Dynamic Neural Radiance Field $\Phi$**: Regresses density and radiance in canonical space [S2].
   * Input: Position $x$, view direction $d$, positional encodings $PE0, PE1$, and blended feature $F$ [S2].
   * Layers: PE0: 3/63; LR0: 63/256; LR1-4: 256/256; LR5: $27 + 256 \to 256$; LR6: 256/256; Density $\sigma$: 256/1; PE1: 3/27; LR7: $256 + 27 + 32 \to 256$; LR8: 256/128; Color $c$: 128/3 [S2].
5. **Appearance Blending Network $MLP_A$**: Refines texture details by aggregating colors from neighboring views [S2].
   * Input: Two adjacent image features and occlusion maps $f_{r,0}^r, f_{l,0}^l$ [S2].
   * Layers: LR0: $(32+3)\times 2 \to 256$; LR1-5: 256/256; LR6: 256/128; Blending weights $W$: 128/3 [S2].

**Algorithm Steps**
1. **Feature Extraction**: For each input image $I^k$, extract the feature map $f^k$ using the U-Net network $U$ [S2].
2. **Aggregated Pixel Alignment Feature**: For a spatial point $p \in \mathbb{R}^3$, project it into view $k$ at $q^k \in \mathbb{R}^2$ and fetch the feature vector $f_q^k$ [S2]. Compute the aggregated feature $F_p$ as a weighted summation of image features [S2].
3. **Deformation**: Estimate the motion $\mathcal{M}$ using the SMPL parametric model [S2]. Compute the deformed point $p'$ in canonical space using the deformation network $MLP_d$ [S2].
4. **Radiance Field Query**: Query the neural radiance field $\Phi$ at $p'$ with viewing direction $d$ and feature $F_p$ to obtain volume density $\sigma$ and color $c$ [S2].
5. **Appearance Blending**: To refine high-frequency details, use the appearance blending network $MLP_A$ to compute blending weights $W$ from adjacent image features and occlusion maps, aggregating colors from neighboring views [S2].
6. **Fine-tuning (Optional)**: For a specific performer, fine-tune the model for 300 frames to improve rendering quality [S2].
7. **Rendering**: Render the final image using standard volume rendering integration of $\sigma$ and $c$ along the rays [G].

**Formulas**
* Feature extraction: $f^k = U(I^k)$ [S2].
* Aggregated feature: $F_p = \sum_{k=1}^{K} w_q^k f_q^k$, where $w_q^k = \text{MLP}_B(\vec{v}, \theta_q^k, f_q^k)$ [S2].
* Deformation: $p' = \mathcal{S}(p, \mathcal{M}, w^s) + \text{MLP}_d(R_d, R_v, F_p)$, where $\mathcal{S}$ is the skinning function and $w^s$ are skinning weights [S2].

**Parameters**
* SMPL skeleton joints: 24 joints used for computing distances ($R_d$) and directions ($R_v$) for the deformation network [S2].
* Fine-tuning duration: 300 frames for a specific performer using only an hour to generate improved results [S2].

**Edge Cases and Pitfalls**
* **Multi-person or human-object interactions**: The method uses a regressed parametric human model, limiting it to single-person setups and failing on multi-person or human-object interactions [S2].
* **Lighting variation artifacts**: No explicit lighting model; significant brightness or color changes between views cause severe artifacts [S2]. Switching nearest views during appearance blending causes jumping artifacts, especially with high brightness variance [S2].
* **Generalization limits**: Capability is limited because human dataset distributions only cover a small portion of human dynamics and appearances [S2].

## Operating characteristics
* **Efficiency**: HumanNeRF requires significantly less fine-tuning time than per-scene methods [S2]. On the 'batman' video (300 frames), HumanNeRF full fine-tuning takes 1.2 hours, compared to Neural Body (6.7h), Neural Volumes (8.4h), and ST-NeRF (9.5h) [S2].
* **Performance**: With six input views, HumanNeRF achieves PSNR 32.59, SSIM 0.9817, and LPIPS 0.0304 [S2].
* **Ablation Times**: Ablation training times on the 'batman' video (300 frames): without feature aggregation ($F$) is 22.44 min, without deformation network ($MLP_d$) is 25.88 min, without appearance blending ($MLP_A$) is 1.2 h, and full method is 1.2 h [S2].
* **Strengths**: Efficient generalization to unseen identities and poses; high-fidelity rendering from sparse inputs; avoids per-scene training for initial synthesis [S2].
* **Limitations**: Limited to single-person setups; sensitive to lighting variations; generalization is bounded by the distribution of training datasets [S2].

## Background
HumanNeRF was introduced by Zhang et al. [ZYZ∗ 21] as a method for efficiently generated human radiance fields from sparse inputs [S2][S1, unofficial]. It builds upon the generalizable neural rendering paradigm, analogous to how IBRNet assists NeRF by avoiding per-scene training [S2]. The method addresses the limitations of previous approaches that require dense multi-view inputs and costly training, which are infeasible for dynamic models [S2]. It was published in CVPR 2022 [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
