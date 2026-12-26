# Frozen Latent Code

Also called: Fixed Latent Code Optimization, Latent Code Freezing

## Overview
Frozen Latent Code is a finetuning variant in differentiable volume rendering where the per-identity latent code is kept fixed while only the model parameters are optimized [S1]. It solves the problem of adapting a pretrained volumetric prior to a target identity by reducing the optimization degrees of freedom compared to joint optimization [S1]. Builds on [Test-Time Finetuning](12983-test-time-finetuning.md), this method sets itself apart from [Model Fitting (Fine-tuning)](18287-model-fitting-fine-tuning.md) by optimizing only the model parameters rather than jointly optimizing the latent code and model weights, yielding visually similar results but with different quantitative metrics [S1].

## How it works
**Inputs:**
- Target identity's latent code $w_{\text{target}}$ [S1].
- Input views of the target identity [S1].
- Model parameters $\theta_{\text{target}}$ initialized from one of several techniques [S1].

**Outputs:**
- Finetuned model parameters $\theta_{\text{target}}$ [S1].

**Data Structures:**
- Model parameters $\theta_{\text{target}}$: Optimizable parameters of the volumetric representation [S1].
- Latent code $w_{\text{target}}$: Fixed vector representing the target identity's features [S1].
- Exact tensor layouts and bit packing are not given in the sources.

**Steps:**
1. Initialize $\theta_{\text{target}}$ using one of the available initialization techniques (Mean, Noise, Zeros, Furthest, Nearest, or Inversion) [S1].
2. Keep $w_{\text{target}}$ constant during the optimization process [S1].
3. For each training iteration:
   a. Render images from novel viewpoints using $\theta_{\text{target}}$ and fixed $w_{\text{target}}$ [S1].
   b. Compute loss against input views [S1].
   c. Update $\theta_{\text{target}}$ via gradient descent, keeping $w_{\text{target}}$ fixed [S1].
4. Return $\theta_{\text{target}}$ [S1].

**Formulas:**
The optimization objective compares joint optimization against parameter-only optimization: $\arg \min_{\theta_{\text{target}}, w_{\text{target}}}$ versus $\arg \min_{\theta_{\text{target}}}$ [S1]. Here, $\theta_{\text{target}}$ denotes the finetuned model parameters and $w_{\text{target}}$ denotes the fixed latent code [S1].

**Parameters:**
- Resolution: 1024 × 1024 for metric evaluation [S1].
- Subjects: 3 holdout subjects used for ablation [S1].

**Edge cases and pitfalls:**
- If geometry is not initialized correctly at the start, artifacts such as a second ear, unrealistic forehead, or fuzzy surface may occur [S1]. Starting from an inversion result mitigates these artifacts [S1].
- The method may fail on out-of-distribution facial expressions if the model was trained on neutral faces with closed mouths [S1].

## Subtopics

### [Model Fitting (Fine-tuning)](18287-model-fitting-fine-tuning.md)
Adapts pretrained volumetric prior weights to generate novel views of a target identity from sparse inputs. It sets itself apart by jointly optimizing the latent code $w_{\text{target}}$ and model weights $\theta_{\text{target}}$, whereas Frozen Latent Code keeps the latent code fixed. Choose this variant when higher quantitative metrics are required, as joint optimization yields different metrics despite visually similar results.

## Operating characteristics
- **Time and memory complexity:** Not given in the sources.
- **Measured performance:** Quantitative metrics were computed for three holdout subjects at 1024 × 1024 resolution [S1]. Visual results are very similar to joint optimization [S1].
- **Strengths and limitations:** Reduces optimization complexity by fixing the latent code [S1]. May yield different quantitative metrics compared to joint optimization [S1].
- **When to use:** When visual fidelity is comparable to joint optimization but simpler optimization is preferred [S1].
- **When not:** When joint optimization provides significantly better quantitative metrics [S1].

## Background
Originated in "A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis" [S1].

## Sources
[S1] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
