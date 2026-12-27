# Method-Specific Training Configurations

Also called: NeRF-specific hyperparameters, variant training setups

## Overview
Method-Specific Training Configurations define the precise hyperparameter sets, architectural constraints, and optimization routines required to train specific Neural Radiance Field (NeRF) variants from input images [G]. This family solves the problem of translating generic differentiable rendering pipelines into stable, high-fidelity reconstructions by tuning the trade-off between reconstruction fidelity, training stability, and computational cost [G].

## Shared principles
The training of NeRF variants generally follows a gradient-based optimization loop where a neural network $\mathcal{M}_\theta$ maps 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ to volume density $\sigma$ and color $\mathbf{c}$ [G]. The core shared principles include:
1. **Ray Sampling:** Rays are generated from camera poses, and points are sampled along these rays [G]. Strategies vary from uniform or hierarchical sampling to depth-oracle guided sampling [DONeRF](4461-donerf.md).
2. **Volume Rendering:** Pixel colors are computed via differentiable volume rendering integration: $\hat{C} = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i$, where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ and $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ [G].
3. **Loss Minimization:** The network weights $\Theta$ are updated by minimizing a photometric loss (e.g., L1, L2, or Charbonnier) between rendered and ground truth images, often augmented with regularization terms (e.g., eikonal, distortion, or opacity losses) [S1].
4. **Optimization:** Adam or AdamW optimizers are standard, with learning rates typically decaying from $10^{-4}$ to $10^{-5}$ or lower over hundreds of thousands of iterations [S1][S8, unofficial].

## Subtopics

### [NeRF Hyperparameters](3065-nerf-hyperparameters.md)
Standard NeRF hyperparameters define the baseline configuration for training a Neural Radiance Field. It uses 8-layer MLPs with 256 hidden units, 64 coarse and 64-128 fine samples per ray, and a learning rate decaying from $5 \times 10^{-4}$ to $5 \times 10^{-5}$ over 200k-300k iterations. It is chosen for general-purpose reconstruction when no specific constraints (like speed or few-shot) apply.

### [DONeRF](4461-donerf.md)
DONeRF replaces standard hierarchical sampling with a dual-network approach: a depth oracle network predicts sample locations, and a shading network renders the image using only those few samples (2–16). It requires ground truth depth maps for training and is chosen when real-time rendering speed (20+ fps) is critical. Unlike standard NeRF, it learns a classification task over discretized depth ranges rather than a continuous density field.

### [AR-NeRF Training Configuration](12407-ar-nerf-training-configuration.md)
AR-NeRF is an unsupervised method that learns depth and defocus effects from natural images by integrating aperture rendering into a NeRF framework. It explicitly models camera aperture and focus distance as continuous control parameters. It is chosen for synthesizing novel views with realistic optical blur from unposed images, differing from active learning variants like ActiveNeRF which focus on viewpoint selection.

### [DP-based Configuration Selector](15955-dp-based-configuration-selector.md)
This method selects optimal NeRF configurations for multiple segmented objects under a strict global memory constraint $H$. It formulates the problem as a Multiple-Choice Knapsack (MCK) problem and uses dynamic programming to guarantee an optimal solution. It is chosen for multi-object scenes where memory is limited (e.g., mobile deployment), explicitly optimizing the trade-off between rendering quality and memory footprint.

### [ActiveNeRF Training Configuration](16179-activenerf-training-configuration.md)
ActiveNeRF integrates uncertainty estimation into NeRF to enable active learning, selecting new training viewpoints that maximize information gain. It models radiance as Gaussian distributions to quantify aleatoric uncertainty. It is chosen when input budgets are constrained and the goal is to actively acquire the most informative views, rather than just modeling transients or requiring multiple inferences.

### [Meta-learning for Fast NeRF Reconstruction](18591-meta-learning-for-fast-nerf-reconstruction.md)
This method enables rapid NeRF reconstruction from a small number of input images by leveraging gradient-based meta-learning. It pre-trains on a distribution of scenes so that scene-specific MLP weights can be adapted in just a few gradient descent steps. It is chosen for few-shot scenarios, drastically reducing the number of required views and optimization iterations compared to standard training.

### [Multi-scale and Mip-aware Representations](18780-multi-scale-and-mip-aware-representations.md)
This family addresses aliasing artifacts and detail loss in standard NeRF when rendering at resolutions exceeding training inputs. It distinguishes itself by explicitly modeling multi-scale frequency content or integrating supersampling into the volume rendering pipeline to guarantee anti-aliased, high-fidelity synthesis [G].

### [NARF Training](18818-narf-training.md)
NARF Training optimizes a Neural Articulated Radiance Field to reconstruct dynamic articulated objects from multi-view images. It incorporates forward kinematics into the ray sampling and network query steps, using a single shared network with a learned selector to avoid part-dependency issues. It is chosen for dynamic objects with known kinematic constraints.

### Blender Dataset Simplified Configuration
For the Blender dataset, a simplified configuration is used to prioritize speed: one round of sampling, 128 samples for the proposal MLP, and 32 samples for the NeRF MLP [S1]. The proposal MLP has 4 layers and 256 hidden units, while the NeRF MLP has 8 layers and 256 (or 512) hidden units [S1]. It uses axis-aligned IPE, MSE loss, and no distortion regularizer [S1].

### LLFF Training Configuration
For the LLFF dataset, the distortion regularizer is not disabled, and Charbonnier loss is used instead of MSE [S1]. On LLFF with 256 hidden units, the model achieves PSNR 26.68, SSIM 0.847, LPIPS 0.150, Time 2.39 hrs, Params 0.84M [S1]. With 512 hidden units, it achieves PSNR 26.86, SSIM 0.858, LPIPS 0.128, Time 3.84 hrs, Params 3.23M [S1]. While it does not outperform mip-NeRF in PSNR, it yields improved SSIM and LPIPS metrics and a significant speedup when the NeRF MLP is large [S1].

### NeUDF Training Configuration
NeUDF uses the ADAM optimizer with a learning rate that warms up to $2 \times 10^{-4}$ in the first 5k iterations and decreases to $1 \times 10^{-5}$ by the end [S2]. The batch size is 512 random rays sampled from 8 randomly selected camera poses per iteration [S2]. Training lasts 400k iterations, taking 9 hours with mask and 11 hours without mask on a single Nvidia 3090 GPU [S2].

### NeRF-SDP Training Configuration
NeRF-SDP uses the Adam optimizer with a learning rate of $1 \times 10^{-3}$ for the Res-UNet and $5 \times 10^{-4}$ for other parts [S3]. The batch size is 500 [S3]. Training runs for 250,000 steps on an Nvidia GeForce RTX 3090 [S3]. The first 170,000 steps optimize auxiliary and rendering losses, while the last 80,000 steps optimize only the rendering loss [S3]. Feature dimensions are 24 for 2D and 8 for 3D [S3].

### Neuralangelo Training Configuration
Neuralangelo samples pixels randomly without tracking statistics, using long training iterations (500k total) to reduce stochasticity [S4]. The ROI is assumed to be inside a unit sphere [S4]. Inactive hash resolution feature vectors are set to zero [S4]. The learning rate is $1 \times 10^{-3}$ with a linear warmup of 5k iterations, decaying by a factor of 10 at 300k and 400k iterations [S4]. It uses AdamW with weight decay $10^{-2}$ and $w_{eik} = 0.1$ [S4]. The SDF MLP has one layer, and the color MLP has four layers [S4]. Batch size is 1 for DTU and 16 for Tanks and Temples [S4].

### GO-NeRF Training Configuration
GO-NeRF optimizes the generation model on a single Nvidia 3090 GPU for 20,000 iterations, with 30% of iterations trained with background augmentation [S5]. The scheduler values for $\lambda_S$ and $\lambda_O$ range from 30 to 300, and $\lambda_R$ is set to 500 [S5].

### NeRF† Implementation Configuration
NeRF† is a variant of nerfacto using a standard MLP density field instead of HashMLPDensityField [S6]. For the Blender dataset, $t_n=2.0, t_f=6.0$, camera optimizer, appearance embedding, distortion loss, and scene contraction are disabled, background is white, batch size is 2048, and it trains for 16.5k epochs [S6]. For LLFF, camera optimizer, appearance embedding, and distortion loss are disabled, scene contraction uses $\ell_\infty$ norm, batch size is 1024 (training) / 2048 (evaluation), and it trains for 30k epochs [S6]. On Mip-NeRF 360, it achieves PSNR 24.20, SSIM 0.726, LPIPS 0.247 [S6]. It is comparable in quality to nerfacto but significantly slower [S6].

### DVGO Reference Architecture
The DVGO reference architecture uses Re:NeRF for compression [S7]. Experiments are performed on an NVIDIA A40 GPU using PyTorch 1.12 [S7].

### Nerfacto Training Configuration
Nerfacto uses the Adam optimizer with a learning rate schedule of $10^{-2} \to 10^{-4}$, trained for 30k iterations by default [S8, unofficial].

### StyleNeRF Training Configuration
StyleNeRF uses a minibatch size of 64 [S9, unofficial]. It is implemented based on the official Pytorch implementation of StyleGAN2-ADA and trained on 8 Tesla V100 GPUs [S9, unofficial].

### CoroNeRF Training Configuration
CoroNeRF uses a multiresolution hash grid ($2^{20}$ hashmap, $\times 2$ features, 20 levels, 16→512) [S10, unofficial]. The decoder has 2 hidden layers of width 64 [S10, unofficial]. It uses AdamW with learning rate $5 \times 10^{-4}$ and weight decay $10^{-5}$ [S10, unofficial]. Training involves 300 evenly-spaced views outside a 30° held-out arc with a 3° buffer [S10, unofficial]. Joint reconstructions use batches of 1024 rays for 60k steps; density-only uses 30k steps [S10, unofficial]. The loss is asinh with scales $s_c = [1.3 \times 10^{-2}, 4.5 \times 10^{-4}, 10^{-2}, 5.8 \times 10^{-2}]$ for Fe XIII 1075, Fe XIII 1080, Si IX 2585, Si IX 3935 respectively [S10, unofficial]. Ensemble seeds include 0xC0FFEE, 0xDECAF, etc. [S10, unofficial]. Shot coefficients $\alpha_c = [10^{-2}, 5 \times 10^{-4}, 10^{-2}, 5 \times 10^{-2}]$ [S10, unofficial]. Noise multiplier $\eta \in \{0, 1, 9, 25\}$ and Mismatch Scale $a \in \{0.6, 0.8, 1, 1.2, 1.4\}$ [S10, unofficial].

## Background
Not given in the sources.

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
