# Multi-stage Training Protocol

Also called: Pretrain and Joint Train Strategy

## Overview
Multi-stage training protocols decompose complex inverse rendering or radiance field optimization into sequential phases to stabilize convergence [S1, S2]. This method isolates the learning of geometric priors (albedo, normals, depth) before introducing appearance or lighting variables [S1]. In inverse rendering, pretraining geometric branches ensures reasonable initial values before optimizing the lighting joint prediction module [S1]. In UV-based representations, coarse geometry is established via UV volumes before optimizing the Neural Texture Stack for high-frequency signals [S2].

## How it works
**Inputs and Outputs**
- **Inputs**: Training images (LDR), camera poses, and geometric priors such as SMPL bounds or initialized visible surface volumes [S1, S2].
- **Outputs**: Optimized network weights and rendered outputs including albedo, normals, depth, and lighting estimates [S1, S2].

**Data Structures**
1. **Inverse Rendering Variant [S1]**:
   - **Direct Prediction Module ($h_{DP}$)**: Predicts intermediate outputs $(\tilde{A}, \tilde{N}, \tilde{D})$ for albedo, normal, and depth [S1].
   - **Lighting Joint Prediction Module**: Predicts lighting $\hat{L}$ conditioned on the direct prediction outputs [S1].
   - **Joint Re-prediction Module**: Refines the intermediate geometric outputs $(\tilde{A}, \tilde{N}, \tilde{D})$ [S1].
   - **Final Outputs**: Joint predictions $(\hat{A}, \hat{N}, \hat{D}, \hat{L})$ and intermediate outputs $(\tilde{A}, \tilde{N}, \tilde{D})$ [S1].
2. **UV Volume Variant [S2]**:
   - **UV Volumes**: Coarse geometry representation optimized in early stages [S2].
   - **Neural Texture Stack (NTS)**: High-frequency detail representation optimized in later stages [S2].
   - **Ray Sampling**: 64 points sampled along each camera ray between near and far bounds estimated from the SMPL model [S2].

**Numbered Steps**
1. **Pretrain Geometric Priors**: Train the albedo, normal, and depth branches of the Direct Prediction Module independently to establish reasonable initial values [S1].
2. **Joint Train Core Modules**: Unfreeze and jointly train the Direct Prediction Module and Lighting Joint Prediction Module using a multi-task loss [S1].
3. **Refine/Re-predict**: Freeze the weights of the Direct Prediction and Lighting Joint Prediction modules, then train the Joint Re-prediction Module to refine albedo, normals, and depth [S1].
4. **End-to-End Finetune**: Jointly finetune all three modules end-to-end using the multi-task loss on both joint predictions $(\hat{A}, \hat{N}, \hat{D}, \hat{L})$ and intermediate outputs $(\tilde{A}, \tilde{N}, \tilde{D})$ [S1].
5. **UV Volume Warm-start**: Optimize UV volumes primarily in early training stages to establish coarse geometry [S2].
6. **NTS Optimization**: Optimize the Neural Texture Stack in later stages to fit high-frequency signals once coarse geometry is established [S2].

**Formulas**
**Multi-task Loss for Inverse Rendering [S1]**:
$$ L = \lambda_A L_{\text{albedo}} + \lambda_N L_{\text{normal}} + \lambda_D L_{\text{depth}} + \lambda_L L_{\text{light}} + \lambda_{\text{visible}} L_{\text{visible}} + \lambda_{\text{reg}} L_{\text{reg}} + \lambda_{\text{rerender}} L_{\text{rerender}} $$
Where $\lambda$ are hyperparameters balancing the different loss terms [S1].

**Learning Rate Decay for UV Volume Variant [S2]**:
The learning rates for UV volumes and NTS decay exponentially over epochs:
$$ l_{\text{uv}} = 1 \times 10^{-3} \gamma_{250}^{\text{epoch}} $$
$$ l_{\text{nts}} = 5 \times 10^{-4} \gamma_{1000}^{\text{epoch}} $$
Where $\gamma = 1 \times 10^{-1}$ is the decay rate [S2].

**Parameters**
- **Optimizer**: Adam [S1, S2].
- **Ray Sampling**: 64 points per ray [S2].
- **Volume Resolution**: $128^3$ for initialized visible surface volume and predicted VSG lighting [S1].
- **Hardware**: Single NVIDIA A100 GPU [S2].
- **Training Duration**: ~200k iterations (~20 hours) for 26-view videos of 100 frames at 960×540 resolution [S2].

**Edge Cases and Pitfalls**
- **Dependency Violation**: In the inverse rendering variant, the Lighting Joint Prediction Module depends on albedo/normal/depth outputs, so training them simultaneously from scratch can prevent reasonable initial values [S1].
- **UV Volume Warm-start**: In the UV volume variant, NTS optimization is ineffective if UV volumes are not warmed up first, as NTS relies on coarse geometry to fit high-frequency signals [S2].
- **Precision**: The sources do not specify floating-point precision requirements, but standard practice suggests FP32 for training stability [G].

## Subtopics

### [MobileNeRF Staged Training](15503-mobilenerf-staged-training.md)
MobileNeRF Staged Training is a three-stage optimization protocol that sequentially trains the geometry, acceleration structures, and appearance networks of the MobileNeRF representation. It decouples joint optimization into phases with adaptive ray marching to stabilize convergence.

### [Multi-resolution Feature Grid Pre-train](17802-multi-resolution-feature-grid-pre-train.md)
Multi-resolution Feature Grid Pre-train is a method that constructs a multi-resolution ground feature plane representation for large urban scenes, capturing density and appearance separately to reduce memory footprint and guide subsequent NeRF sampling. It differs from standard NeRF training by decoupling the initial scene representation into a compact, low-rank tensor factorization (the grid branch) that is pre-trained before joint optimization with a full 3D NeRF branch. This approach leverages the planar nature of urban environments to achieve robust performance with sparse view data.

### UV Volume Training Strategy
The UV Volume Training Strategy uses two distinct optimization strategies for UV volumes and the Neural Texture Stack (NTS) branch [S2]. UV volumes are learned primarily in early stages to warm-start coarse geometry, while NTS is optimized later to fit high-frequency signals [S2]. The learning rates decay exponentially: $l_{\text{uv}} = 1 \times 10^{-3} \gamma_{250}^{\text{epoch}}$ and $l_{\text{nts}} = 5 \times 10^{-4} \gamma_{1000}^{\text{epoch}}$, with $\gamma = 1 \times 10^{-1}$ [S2]. Ray sampling uses 64 points along camera rays between SMPL-estimated bounds [S2]. Training takes approximately 20 hours (200k iterations) on a single NVIDIA A100 GPU for 26-view videos of 100 frames at 960×540 resolution [S2].

## Operating characteristics
- **Time Complexity**: The sequential phases require approximately 200k iterations (~20 hours) on a single NVIDIA A100 GPU for 26-view videos of 100 frames at 960×540 resolution [S2].
- **Memory Complexity**: The inverse rendering variant uses a $128^3$ volume for the visible surface and lighting [S1]. The UV volume variant stores UV volumes and the Neural Texture Stack [S2].
- **Strengths**: Stabilizes convergence by ensuring model components act as expected [S1]. Ensures geometric priors are reasonable before appearance optimization [S1]. Allows specialized learning rates for different components [S2].
- **Limitations**: Requires careful scheduling of when to freeze and unfreeze modules [S1].
- **When to Use**: When training inverse rendering models with separate lighting and geometry predictors, or when using UV-based representations where coarse geometry must precede fine detail [S1, S2].
- **When Not to Use**: For standard NeRF training without explicit inverse rendering components or UV mappings, where end-to-end training is sufficient [G].

## Background
The Multi-stage Training Protocol originates from research in inverse rendering and human performance modeling [S1, S2]. The inverse rendering variant was introduced in "Learning Indoor Inverse Rendering with 3D Spatially-Varying Lighting" (2021) to handle the coupling between albedo, normal, depth, and lighting predictions [S1]. The UV volume variant was introduced in "UV Volumes for Real-time Rendering of Editable Free-view Human Performance" (2023) to address the challenges of rendering editable human performances with high-frequency details [S2]. The progressive scheme ensures that dependent modules receive reasonable initial values before joint optimization [S1]. UV volume optimization establishes coarse geometry before the NTS branch fits high-frequency signals [S2].

## Sources
[S1] Learning Indoor Inverse Rendering with 3D Spatially-Varying Lighting, https://doi.org/10.1109/iccv48922.2021.01231, fetched 2026-10-26
[S2] UV Volumes for Real-time Rendering of Editable Free-view Human Performance, https://doi.org/10.1109/cvpr52729.2023.01595, fetched 2026-10-26
