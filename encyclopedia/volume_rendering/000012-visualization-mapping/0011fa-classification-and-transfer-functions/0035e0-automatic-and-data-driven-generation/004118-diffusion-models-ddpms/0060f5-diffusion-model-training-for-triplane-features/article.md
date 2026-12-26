# Diffusion Model Training for Triplane Features

Also called: DDPM Training for Triplane Features

## Overview
This method trains a Denoising Diffusion Probabilistic Model (DDPM) to generate triplane feature representations for 3D scenes [S1]. It operates directly on triplane feature images rather than raw voxels or meshes [S1]. It differs from [Latent Diffusion Models (LDM) for 3D](12787-latent-diffusion-models-ldm-for-3d.md) by operating directly in the triplane feature space without an intermediate latent bottleneck, and from [Point Upsampling Diffusion](20024-point-upsampling-diffusion.md) by generating structured planar features suitable for neural rendering rather than point clouds [S1].

## How it works
**Inputs:** Learned triplane feature images representing 3D scenes [S1].
**Outputs:** A trained DDPM capable of sampling new triplane feature sets [S1].

**Data Structures:**
The input data consists of learned triplane feature images [S1]. The values are normalized to a fixed range to prevent outliers from skewing the distribution [S1].

**Formulas:**
Normalization applies to each feature channel $x$: $x_{\text{norm}} = \frac{\text{clip}(x, \mu - S\sigma, \mu + S\sigma) - \mu}{S\sigma}$, where $\mu$ is the channel mean, $\sigma$ is the channel standard deviation, and $S = 16$ [S1].

**Numbered Steps:**
1. Initialize a DDPM architecture identical to the class-specific LSUN model from [1] (referenced in [S1]) [S1].
2. Set batch size to 128 and distribute training across 8 NVIDIA A6000 GPUs [S1].
3. Select learning rate $\eta$: $\eta = 10^{-4}$ for car datasets, and $\eta = 3 \times 10^{-5}$ for chair and plane datasets to prevent instability [S1].
4. Iterate for $T$ steps: sample a batch of normalized triplane features, add noise according to the DDPM forward process, compute the denoising objective, and update weights using $\eta$ [G].
5. For car models, perform pretraining on a subset of data for 160k steps before continuing on the full dataset for the remaining 240k iterations [S1].

**Parameters:**
- Batch size: 128 [S1].
- Hardware: 8 A6000 GPUs [S1].
- Learning rate: $10^{-4}$ (cars), $3 \times 10^{-5}$ (chairs, planes) [S1].
- Training steps: 400k (cars), 200k (chairs), 200k (planes) [S1].
- Clipping constant $S$: 16 standard deviations [S1].

**Edge Cases:**
- Outliers in unbounded feature values can skew the distribution; strict normalization is required [S1].
- Instability during training for chairs and planes is mitigated by using a lower learning rate [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normalize_features(features, S=16):
    # Normalize feature channels to zero-mean
    mean = features.mean(dim=(0, 2, 3), keepdim=True)
    std = features.std(dim=(0, 2, 3), keepdim=True)
    features = (features - mean) / std
    # Clip each channel to S standard deviations of the mean
    features = torch.clamp(features, min=-S, max=S)
    # Scale each channel to the range [-1, 1]
    features = features / S
    return features

def train_ddpm(dataset, batch_size=128, lr=1e-4, total_steps=400000, pretrain_steps=160000):
    model = DDPM()  # Architecture identical to class-specific LSUN model in [1]
    optimizer = Adam(model.parameters(), lr=lr)
    current_dataset = dataset[:pretrain_steps] if pretrain_steps > 0 else dataset
    for step in range(total_steps):
        if step == pretrain_steps and pretrain_steps > 0:
            current_dataset = dataset
        batch = sample_batch(current_dataset, batch_size)
        batch = normalize_features(batch)
        noise = torch.randn_like(batch)
        t = sample_timesteps(batch_size)
        noisy_batch = add_noise(batch, noise, t)  # Standard DDPM forward process [G]
        pred_noise = model(noisy_batch, t)
        loss = mse_loss(pred_noise, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## Subtopics

### [Triplane Feature Synthesis](18449-triplane-feature-synthesis.md)
Generates expressive 3D features using three orthogonal 2D planes conditioned on a latent code, employing extra synthesis blocks for disentanglement.

### [Unbiased Score Distillation (USD) Rectification](21250-unbiased-score-distillation-usd-rectification.md)
Corrects unconditional noise bias in diffusion models for novel view synthesis by combining unconditional and conditional noise predictions.

## Operating characteristics
- **Time Complexity:** Training takes approximately 6 days for cars (400k steps) and 3 days each for chairs and planes (200k steps) on 8 A6000 GPUs [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** The method produces triplane features that can be used for 3D generation [S1].
- **Strengths:** Normalization handles unbounded feature values [S1].
- **Limitations:** Requires significant computational resources (8 GPUs, multiple days) [S1].

## Background
This method is based on the implementation of "3D Neural Field Generation Using Triplane Diffusion" [S1]. It builds on the official code-base of [1] (referenced in [S1]), available at https://github.com/openai/guideddiffusion [S1]. The DDPM hyperparameters are identical to the class-specific LSUN model in [1] [S1].

## Sources
[S1] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
