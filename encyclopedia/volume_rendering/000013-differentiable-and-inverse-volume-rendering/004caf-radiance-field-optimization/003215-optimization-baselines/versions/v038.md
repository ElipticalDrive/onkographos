# Optimization Baselines
Also called: Baselines, CMA-ES, Classical Optimization Baselines, Covariance Matrix Adaptation Evolution Strategy

## Overview
Optimization Baselines provide gradient-free or surrogate-based methods for optimizing scene parameters when differentiable rendering is unavailable or unstable [S1, unofficial][S3]. They solve the problem of finding optimal parameters $\theta$ by evaluating a black-box renderer $f(\theta)$ directly, bypassing the need for explicit gradients $\nabla_\theta \mathcal{L}$ [S1, unofficial]. Unlike gradient-based methods like [Adam + Exponential Decay](2133-optimization-configuration-adam-exponential-decay-selective-.md) or [NeRF Training Loop](970-nerf-training-loop.md), these baselines rely on population-based search or finite-difference approximations to navigate the loss landscape, offering robustness to local minima and non-differentiable discontinuities [S1, unofficial][S3].

## Shared principles
The family shares the fundamental loop defined in [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md), with the critical distinction that the **Backward Pass** is replaced or augmented by a gradient-free optimization strategy [S1, unofficial][S3].

1. **Black-Box Evaluation:** The renderer $f(\theta)$ is treated as an opaque function, and the loss $\mathcal{L}$ is computed solely from the output image and target without backpropagation through the rendering integral [S1, unofficial].
2. **Search Distribution:** Methods like CMA-ES maintain a probability distribution $\mathcal{N}(\mu, \Sigma)$ over the parameter space $\mathbb{R}^d$, sampling candidates $\{x_i\}$, evaluating them, and updating the distribution to concentrate on high-performing regions [S1, unofficial].
3. **Population-Based Search:** Evolutionary variants maintain a population of candidates to explore multiple modes simultaneously, mitigating mode collapse in non-injective inverse problems [S1, unofficial].
4. **Finite Difference Approximation:** Other baselines (FD*, SPSA*) approximate gradients using finite differences or stochastic perturbations, requiring multiple forward passes per iteration to estimate the gradient direction [S3].

## Subtopics

### [Feature-Guided Diffusion for Inverse Rendering](7375-feature-guided-diffusion-for-inverse-rendering.md)
FIDE combines Covariance Matrix Adaptation Evolution Strategy (CMA-ES) with a diffusion-based inverse predictor to solve non-differentiable inverse rendering. It addresses the information bottleneck of scalar-loss black-box optimizers (e.g., DiBO) by using dense visual features from a frozen extractor (DINOv3) to guide the diffusion model, avoiding mode averaging in ambiguous inverse problems. Unlike standard CMA-ES, FIDE uses the CMA-ES distribution to train the denoiser online, while the denoiser seeds CMA-ES with high-quality candidates, accelerating convergence. It is chosen when the renderer is a black box, gradients are unavailable, and the inverse problem is multi-modal. See [Feature-Guided Diffusion for Inverse Rendering](7375-feature-guided-diffusion-for-inverse-rendering.md).

### [Genetic Algorithm Optimization](13247-genetic-algorithm-optimization.md)
Genetic Algorithm (GA) Optimization is a gradient-free method for optimizing Direct Volume Rendering Images (DVRIs) by searching for optimal opacity seed values for atomic structures within a segmented volume. It solves the problem of occlusion among structures with similar intensities, where traditional 1D transfer functions fail to guarantee visibility for all regions of interest. Unlike CMA-ES, which optimizes continuous parameters in a latent space, GA specifically encodes solutions as opacity seeds for decomposed atomic structures, allowing precise per-structure opacity control to ensure visibility guarantees. It is chosen for volume visualization tasks requiring explicit control over structural visibility. See [Genetic Algorithm Optimization](13247-genetic-algorithm-optimization.md).

### Simulated Annealing with Levenberg-Marquardt Fitting
An algorithm to optimize microstructure model parameters by minimizing residual error against measured data points, using Simulated Annealing (SA) for global search and Levenberg-Marquardt (LM) for local refinement [S2]. It initializes parameters $p$, best parameters $p_{OPT}$, current energy $G$, best energy $G_{OPT}$, temperature $T$, and step counter $m$ [S2]. The loop runs while $T > T_{min}$, generating trial parameters $p_{trial}[i] = p[i] + c[i] \cdot r$ where $r \in [-1, 1]$ [S2]. It accepts improvements ($\Delta E \le 0$) or worse solutions with probability $\exp(-\Delta E/T)$ [S2]. After the SA loop, it refines $p_{OPT}$ using LM [S2]. It is chosen for fitting parametric microstructure models to empirical measurements where the objective function is smooth but complex [S2]. Fitting a regular lattice model with 385,535 points took approximately 20 min on a Sun workstation with 2.8Ghz Intel Xeon processors, terminating after 42 iterations [S2].

### Finite Difference Baseline (FD*)
A baseline optimization method using finite difference gradient approximation, optimized by selecting the best variant from 10 configurations [S3]. It runs combinations of with/without random variables and 5 step sizes ($10^{-k}$ for $k=1..5$), selecting the variant with minimum error as FD* [S3]. It is chosen as a standard gradient-free baseline for differentiable shader optimization but fails on discontinuous landscapes (e.g., Celtic Knot) where small steps miss discontinuities and large steps approximate gradients inaccurately on flat landscapes [S3]. FD* requires an order of magnitude longer runtime than the proposed method for Olympic Rings and always exhibits higher gradient approximation error [S3].

### SPSA Baseline (SPSA*)
A baseline optimization method using Stochastic Parameter Sensitive Analysis (SPSA), optimized by selecting the best variant from 30 configurations [S3]. It runs combinations of 5 step sizes, 2 sample counts (1 vs half parameters), and 3 optimization processes, selecting the variant with minimum error as SPSA* [S3]. It is chosen as a stochastic gradient-free baseline but performs poorly on flat landscapes because it is stochastic and does not always follow the gradient direction [S3]. Low-sample-count variants are scaled up in iterations to match the runtime of the proposed method [S3].

## Background
CMA-ES (Covariance Matrix Adaptation Evolution Strategy) is a classical evolutionary algorithm for difficult non-linear non-convex black-box optimization problems [S1, unofficial]. It was introduced by Hansen and Ostermeier [Hansen 2006] and serves as a primary evolutionary baseline in inverse rendering due to its ability to adapt to the local loss landscape via covariance updates without explicit gradient information [S1, unofficial]. Simulated Annealing with Levenberg-Marquardt was applied to microstructure modeling to fit parametric models to empirical measurements [S2]. Finite Difference (FD*) and SPSA* baselines were established in the context of differentiable shader optimization to provide comparative metrics for gradient approximation quality against novel methods [S3].

## Sources
[S1] Feature-Guided Diffusion for Non-Differentiable Inverse Rendering, https://doi.org/10.48550/arXiv.2607.17411, fetched 2026-10-29 (unofficial)
[S2] Procedural function-based modelling of volumetric microstructures, https://doi.org/10.1016/j.gmod.2011.03.001, fetched 2026-10-26
[S3] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
