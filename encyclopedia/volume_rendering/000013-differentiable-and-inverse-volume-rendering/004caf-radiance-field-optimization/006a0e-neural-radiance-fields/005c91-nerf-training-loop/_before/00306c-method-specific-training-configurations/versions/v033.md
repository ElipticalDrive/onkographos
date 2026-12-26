# Method-Specific Training Configurations
## Overview
This family encompasses the specific hyperparameter settings, architectural constraints, and optimization procedures required to train Neural Radiance Field (NeRF) variants and related implicit representations [G]. While the parent family [Training Configuration](2332-training-configuration.md) defines the general loop, these methods diverge in their specific choices for learning rates, batch sizes, sampling strategies, and regularization terms to balance rendering fidelity, training speed, and convergence stability [S1, S3][S5][S6][S8, S9, unofficial].

## Shared principles
All methods in this family share the goal of minimizing photometric error via gradient-based optimization of a neural network (typically an MLP or hash grid) that maps 3D coordinates and viewing directions to volume density ($\sigma$) and color ($\mathbf{c}$) [G]. The core mechanism involves:
1. **Ray Sampling:** Generating rays from camera poses and sampling points along them [G].
2. **Network Query:** Evaluating the network at sampled points to get $\sigma$ and $\mathbf{c}$ [G].
3. **Volume Rendering:** Integrating $\sigma$ and $\mathbf{c}$ along the ray using differentiable volume rendering to produce a predicted pixel color $\hat{C}$ [G].
4. **Loss Minimization:** Computing a loss (e.g., L1, L2, perceptual) between $\hat{C}$ and ground truth $C_{gt}$, and updating parameters via an optimizer (typically Adam) [G].

Specific configurations vary in:
* **Sampling Strategy:** Uniform, hierarchical (coarse-to-fine), importance sampling, or oracle-guided [S1, S4][S8, unofficial].
* **Network Architecture:** Depth of MLPs, hidden units, use of positional encoding (IPE, SIREN), or hash grids [S1, S4, S6][S8, S10, unofficial].
* **Loss Functions:** Standard photometric loss, GAN losses, regularization terms (distortion, Eikonal, opacity), or specialized losses (Charbonnier, asinh) [S1, S3, S4, S5][S9, S10, unofficial].
* **Optimization Schedule:** Learning rate warmup, decay schedules, total iterations, and batch sizes [S1, S2, S3, S4, S6][S8, S10, unofficial].

## Subtopics

### [NeRF Hyperparameters](3065-nerf-hyperparameters.md)
Standard NeRF hyperparameters define the baseline configuration for training a Neural Radiance Field. It uses a coarse-to-fine sampling strategy with 64 coarse and 128 fine samples per ray, an 8-layer position MLP (256 units) and 4-layer direction MLP (128 units), and Adam optimizer with learning rate $5 \times 10^{-4}$ decaying to $5 \times 10^{-5}$ over 200k-300k iterations. It is the reference point for most other methods. Choose this for standard supervised NeRF training on synthetic or forward-facing datasets.

### [DONeRF](4461-donerf.md)
DONeRF replaces dense raymarching with a dual-network system: a **depth oracle network** and a **shading network**. The oracle predicts optimal sample locations using ground truth depth, allowing the shading network to render with only 2–16 samples per ray. This drastically reduces computational cost while maintaining quality. Choose this when real-time rendering or low sample counts are required, and ground truth depth is available.

### [AR-NeRF Training Configuration](12407-ar-nerf-training-configuration.md)
AR-NeRF is an unsupervised method for learning depth and defocus from natural images without explicit depth or camera labels. It combines NeRF with aperture rendering and a generative adversarial framework (pi-GAN) to handle the ill-posed nature of unsupervised learning. Choose this for synthesizing novel views with realistic depth-of-field blur from unposed natural images.

### [DP-based Configuration Selector](15955-dp-based-configuration-selector.md)
This method selects optimal NeRF configurations (geometry and texture knobs) for multiple segmented objects under a strict global memory constraint. It formulates the problem as a Multiple-Choice Knapsack (MCK) problem and solves it using dynamic programming to guarantee an optimal solution. Choose this when deploying NeRFs on devices with limited memory (e.g., mobile GPUs) and multiple objects need to be rendered simultaneously.

### [ActiveNeRF Training Configuration](16179-activenerf-training-configuration.md)
ActiveNeRF incorporates uncertainty estimation into a NeRF model and uses an active learning scheme to select new training samples based on information gain. It supplements the training set with newly captured samples to improve performance under limited budgets. Choose this when the input view budget is constrained and active sampling can significantly improve model upper bounds.

### [Meta-learning for Fast NeRF Reconstruction](18591-meta-learning-for-fast-nerf-reconstruction.md)
This method enables rapid reconstruction from a small number of input images by leveraging gradient-based meta-learning. It pre-trains the MLP scene representation on a distribution of scenes so that it can adapt to a novel scene in very few optimization steps. Choose this when fast reconstruction from few views is required, and a meta-training dataset is available.

### [Multi-scale and Mip-aware Representations](18780-multi-scale-and-mip-aware-representations.md)
This family addresses aliasing artifacts by explicitly modeling pixel spatial extent (footprints) to ensure anti-aliased rendering. It modifies the geometric representation or sampling strategy itself rather than just tuning optimizer hyperparameters. Choose this when high-frequency details are lost in discrete pixel sampling and anti-aliasing is critical.

### [NARF Training](18818-narf-training.md)
NARF Training optimizes a Neural Articulated Radiance Field to reconstruct articulated 3D objects from multi-view images. It incorporates forward kinematics into the input pipeline and uses a "Disentangled" architecture that soft-masks irrelevant parts, allowing a single MLP to handle multiple rigid bodies. Choose this for reconstructing articulated objects where kinematic poses are known.

#### Blender Dataset Simplified Configuration
For the Blender dataset, a simplified configuration is used for speed: one round of sampling, 128 samples for the proposal MLP, 32 samples for the NeRF MLP, a proposal MLP with 4 layers and 256 hidden units, a NeRF MLP with 8 layers and 256 (or 512) hidden units, axis-aligned IPE, MSE loss, and no distortion regularizer [S1].

#### LLFF Training Configuration
For the LLFF dataset, the distortion regularizer is not disabled, and Charbonnier loss is used instead of MSE [S1]. On LLFF with 256 hidden units, the model achieves PSNR 26.68, SSIM 0.847, LPIPS 0.150, Time 2.39 hrs, Params 0.84M [S1]. With 512 hidden units, it achieves PSNR 26.86, SSIM 0.858, LPIPS 0.128, Time 3.84 hrs, Params 3.23M [S1].

#### NeUDF Training Configuration
NeUDF uses the ADAM optimizer with a learning rate that warms up to $2 \times 10^{-4}$ in the first 5k iterations and decreases to $1 \times 10^{-5}$ by the end [S2]. The batch size is 512 random rays sampled from 8 randomly selected camera poses per iteration [S2]. Training lasts 400k iterations, taking 9 hours with mask and 11 hours without mask on a single Nvidia 3090 GPU [S2].

#### NeRF-SDP Training Configuration
NeRF-SDP uses the Adam optimizer with a learning rate of $1 \times 10^{-3}$ for the Res-UNet and $5 \times 10^{-4}$ for other parts [S3]. The batch size is 500. Total steps are 250,000: the first 170,000 steps optimize auxiliary and rendering losses, and the last 80,000 steps optimize only the rendering loss [S3]. Feature dimensions are 24 for 2D features and 8 for 3D features [S3]. Experiments are run on an Nvidia GeForce RTX 3090 [S3].

#### Neuralangelo Training Configuration
Neuralangelo assumes the ROI is inside a unit sphere and uses 500k total training iterations [S4]. It samples pixels randomly without tracking statistics [S4]. The learning rate is $1 \times 10^{-3}$ with a linear warmup of 5k iterations, decaying by a factor of 10 at 300k and 400k iterations [S4]. The optimizer is AdamW with weight decay $10^{-2}$ and $w_{iek} = 0.1$ [S4]. The SDF MLP has one layer, and the color MLP has four layers [S4]. Batch size is 1 for DTU and 16 for Tanks and Temples [S4].

#### GO-NeRF Training Configuration
GO-NeRF optimizes the generation model on a single Nvidia 3090 GPU for 20,000 iterations, with 30% of iterations trained with background augmentation [S5]. The scheduler values for $\lambda_S$ and $\lambda_O$ range from 30 to 300, and $\lambda_R$ is set to 500 [S5].

#### NeRF† Implementation Configuration
NeRF† is a variant of nerfacto using a standard MLP density field instead of HashMLPDensityField [S6]. For the Blender dataset, it uses $t_n=2.0, t_f=6.0$, disables camera optimizer, appearance embedding, distortion loss, and scene contraction, sets background to white, uses batch size 2048, and trains for 16.5k epochs [S6]. For LLFF, it disables camera optimizer, appearance embedding, and distortion loss, uses $\ell_\infty$ scene contraction, batch size 1024 (training) / 2048 (evaluation), and trains for 30k epochs [S6]. On Mip-NeRF 360, it achieves PSNR 24.20, SSIM 0.726, LPIPS 0.247 [S6]. Compared to nerfacto (HashMLPDensityField), nerfacto† achieves comparable PSNR/SSIM/LPIPS on Mip-NeRF 360 but is significantly slower [S6].

#### DVGO Reference Architecture
DVGO uses Re:NeRF for compression, runs on an NVIDIA A40 GPU, and uses PyTorch 1.12 [S7].

#### Nerfacto Training Configuration
Nerfacto uses the Adam optimizer with a learning rate schedule of $10^{-2} \to 10^{-4}$, trained for 30k iterations by default [S8, unofficial].

#### StyleNeRF Training Configuration
StyleNeRF uses a minibatch size of 64 and is trained on 8 Tesla V100 GPUs [S9, unofficial]. It is based on the official Pytorch implementation of StyleGAN2-ADA [S9, unofficial].

#### CoroNeRF Training Configuration
CoroNeRF uses a multiresolution hash grid with a $2^{20}$ hashmap, $\times 2$ features, and 20 levels (16→512) [S10, unofficial]. The decoder has 2 hidden layers of width 64 [S10, unofficial]. It uses the AdamW optimizer with learning rate $5 \times 10^{-4}$ and weight decay $10^{-5}$ [S10, unofficial]. Joint reconstructions use batches of 1024 rays for 60k steps; density-only uses 30k steps [S10, unofficial]. The loss is asinh loss with scales $s_c = [1.3 \times 10^{-2}, 4.5 \times 10^{-4}, 10^{-2}, 5.8 \times 10^{-2}]$ for Fe XIII 1075, Fe XIII 1080, Si IX 2585, Si IX 3935 respectively [S10, unofficial]. Ensemble seeds include 0xC0FFEE, 0xDECAF, 0xBADD1E, 0xD1CE, 0x8888, 0xB0BA, 0xFACADE, 0xCAFE, 0xF00D, 0xBADA55 [S10, unofficial]. Shot coefficients $\alpha_c = [10^{-2}, 5 \times 10^{-4}, 10^{-2}, 5 \times 10^{-2}]$ [S10, unofficial]. Noise multiplier $\eta \in \{0, 1, 9, 25\}$ and mismatch scale $a \in \{0.6, 0.8, 1, 1.2, 1.4\}$ [S10, unofficial].

## Background
The concept of training configurations for NeRF originated with the original NeRF paper, which established baseline hyperparameters for MLP architecture, sampling, and loss [G]. Subsequent works like mip-NeRF [S1] introduced anti-aliasing techniques. The model described in [S1] also introduced simplified configurations for specific datasets (Blender, LLFF) to improve training speed while maintaining accuracy. DONeRF [S4] introduced oracle-based sampling to reduce computational cost. Unsupervised methods like AR-NeRF [S1] and meta-learning approaches [S1] expanded the configuration space to handle unposed images and few-shot scenarios. Recent works like Neuralangelo [S4] and Nerfacto [S8, unofficial] have optimized configurations for speed and high-fidelity surface reconstruction, while specialized methods like CoroNeRF [S10, unofficial] adapt configurations for scientific imaging (solar tomography).

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] NeUDF: Leaning Neural Unsigned Distance Fields with Volume Rendering, https://doi.org/10.1109/cvpr52729.2023.00031, fetched 2026-10-26
[S3] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
[S4] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
[S5] GO-NeRF: Generating Objects in Neural Radiance Fields for Virtual Reality Content Creation, https://doi.org/10.1109/tvcg.2025.3549558, fetched 2026-10-29
[S6] Analyzing the Internals of Neural Radiance Fields, https://doi.org/10.1109/cvprw63382.2024.00288, fetched 2026-10-26
[S7] Two is Better than One: Achieving High-Quality 3D Scene Modeling with a NeRF Ensemble, https://doi.org/10.1007/978-3-031-43153-1_27, fetched 2026-10-26
[S8] NeRF — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-NeRF_SOTA_Updated.html, fetched 2026-10-29 (unofficial)
[S9] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S10] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
