# Domain Adaption to In-the-wild Images

Also called: Subject-driven generation fine-tuning

## Overview
This method adapts a pre-trained text-to-image diffusion model (specifically Stable Diffusion) to a single reference image $y$ for subject-driven generation, ensuring the model generates images resembling the reference without overfitting to it [S1]. It addresses the limitation of standard fine-tuning methods (like Dreambooth or Textual Inversion) which require multiple images or are prone to overfitting when restricted to a single input [S1]. It sets itself apart from sibling methods by explicitly optimizing a text embedding, interpolating embeddings to preserve diversity, and using a hybrid sampling strategy during inference to balance fidelity and generalization [S1].

## How it works
**Inputs:**
- A pre-trained Stable Diffusion model $\epsilon_\theta(\cdot)$ [S1].
- A single reference image $y$ [S1].
- The original text embedding $z$ associated with the reference concept [S1].

**Outputs:**
- An optimized text embedding $z'$ [S1].
- A fine-tuned diffusion model $\epsilon_\theta(\cdot)$ [S1].

**Data Structures:**
- $z$: Original CLIP text embedding vector [S1].
- $z^*$: Optimized CLIP text embedding vector [S1].
- $z'$: Interpolated text embedding vector [S1].
- $\epsilon_\theta(\mathbf{x}_t; z)$: Noise prediction from the diffusion model at timestep $t$, given latent $\mathbf{x}_t$ and conditioning $z$ [S1].
- $F(\cdot)$: Pre-trained CLIP image encoder [S1].

**Parameters:**
- $\eta$: Weighting hyper-parameter for embedding interpolation [S1].
- $w$: Classifier-free guidance scale [S1].
- Augmentations: Random flip, transpose, shift, scale, and rotate [S1].

**Steps:**

1.  **Optimize Text Embedding:** Optimize the CLIP text embedding $z$ to fit the reference image $y$ [S1]. The optimization minimizes the fine-tuning loss $\mathcal{L}_{\text{finetune}}$ defined below [S1]. This step supervises the noise estimate and applies a CLIP image loss to the estimated denoised image $\hat{w}_0$ [S1].
    $$
    \mathcal{L}_{\text{finetune}} = \mathbb{E}_{t,\epsilon} \left[ \|\epsilon - \epsilon_\theta(\mathbf{x}_t; z)\|_2^2 - \mathbb{E}_{t,\epsilon} \left\langle F \left( \frac{\mathbf{x}_t - \sigma_t \epsilon_\theta(\mathbf{x}_t; z)}{\alpha_t} \right), F(y) \right\rangle \right] \quad (12)
    $$
    where $\alpha_t$ and $\sigma_t$ are standard diffusion schedule parameters [S1]. Let the optimized embedding be $z^*$ [S1].

2.  **Fine-tune Diffusion Model:** Fix $z^*$ and fine-tune the diffusion model $\epsilon_\theta(\cdot)$ using the same loss function $\mathcal{L}_{\text{finetune}}$ [S1]. Apply random image-level augmentations (flip, transpose, shift, scale, rotate) during training to preserve generalization and prevent overfitting [S1].

3.  **Interpolate Embedding:** To prevent overfitting and preserve the model's ability to generate diverse contents, interpolate between the original embedding $z$ and the optimized embedding $z^*$ [S1]:
    $$
    z' = \eta z^* + (1 - \eta)z \quad (11)
    $$
    where $\eta$ is a weighting hyper-parameter [S1].

4.  **Hybrid Sampling:** During inference, modify the sampling process to amplify conditional likelihood for $z^*$ while decreasing unconditional and original conditional likelihood [S1]. For 50% of iterations, use the standard sampling equation (Eq. 10 in source) [S1]. For the other 50%, replace the unconditional sampling term $\epsilon_\theta(\mathbf{x}_t)$ with conditional sampling using the original text embedding $z$ [S1]:
    $$
    \tilde{\epsilon}_\theta(\mathbf{x}_t; \mathbf{y}, z', z) = (1 + w)\epsilon_\theta(\mathbf{x}_t; z') - w\epsilon_\theta(\mathbf{x}_t; z) + \sqrt{1 - \alpha_t} \nabla \log p_\theta(\mathbf{y}|\mathbf{x}_t, z') \quad (13)
    $$
    where $\nabla \log p_\theta(\mathbf{y}|\mathbf{x}_t, z')$ represents the gradient of the log-likelihood of the reference image given the latent and optimized embedding [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def domain_adaptation(reference_image_y, original_embedding_z, diffusion_model, clip_encoder, alpha_schedule, sigma_schedule, lr_z, lr_theta, steps_z, steps_theta, eta):
    # Step 1: Optimize Text Embedding
    z_opt = original_embedding_z.clone()
    for _ in range(steps_z):
        t = random.randint(0, len(alpha_schedule) - 1)
        alpha_t, sigma_t = alpha_schedule[t], sigma_schedule[t]
        epsilon = torch.randn_like(z_opt)
        x_t = alpha_t * z_opt + sigma_t * epsilon
        pred_noise = diffusion_model(x_t, z_opt, t)
        noise_loss = torch.mean((epsilon - pred_noise) ** 2)
        x_0_hat = (x_t - sigma_t * pred_noise) / alpha_t
        y_enc = clip_encoder(reference_image_y)
        x_0_enc = clip_encoder(x_0_hat)
        clip_loss = -torch.nn.functional.cosine_similarity(x_0_enc, y_enc).mean()
        loss = noise_loss - clip_loss
        z_opt = z_opt - lr_z * torch.autograd.grad(loss, z_opt, retain_graph=True)[0]

    # Step 2: Fine-tune Diffusion Model
    for _ in range(steps_theta):
        t = random.randint(0, len(alpha_schedule) - 1)
        alpha_t, sigma_t = alpha_schedule[t], sigma_schedule[t]
        epsilon = torch.randn_like(z_opt)
        x_t = alpha_t * z_opt + sigma_t * epsilon
        y_aug = random_augment(reference_image_y, ['flip', 'transpose', 'shift', 'scale', 'rotate'])
        pred_noise = diffusion_model(x_t, z_opt, t)
        noise_loss = torch.mean((epsilon - pred_noise) ** 2)
        x_0_hat = (x_t - sigma_t * pred_noise) / alpha_t
        y_enc = clip_encoder(y_aug)
        x_0_enc = clip_encoder(x_0_hat)
        clip_loss = -torch.nn.functional.cosine_similarity(x_0_enc, y_enc).mean()
        loss = noise_loss - clip_loss
        for param in diffusion_model.parameters():
            param = param - lr_theta * torch.autograd.grad(loss, param, retain_graph=True)[0]

    # Step 3: Interpolate Embedding
    z_prime = eta * z_opt + (1 - eta) * original_embedding_z
    return diffusion_model, z_prime

def hybrid_sampling(diffusion_model, z_prime, z_original, w, alpha_schedule, timesteps, reference_image_y):
    for t in timesteps:
        alpha_t = alpha_schedule[t]
        if random.random() < 0.5:
            epsilon = diffusion_model(x_t, z_prime, t)
        else:
            epsilon_prime = diffusion_model(x_t, z_prime, t)
            epsilon_original = diffusion_model(x_t, z_original, t)
            # [G] Source provides formula structure but not computational method for the gradient term.
            log_likelihood_grad = compute_log_likelihood_gradient(x_t, reference_image_y, z_prime, t)
            epsilon = (1 + w) * epsilon_prime - w * epsilon_original + math.sqrt(1 - alpha_t) * log_likelihood_grad
        # Standard denoising update step using epsilon...

def random_augment(image, operations):
    if 'flip' in operations and random.random() > 0.5: image = torch.flip(image, dims=[2])
    if 'transpose' in operations and random.random() > 0.5: image = torch.transpose(image, 1, 2)
    if 'shift' in operations and random.random() > 0.5: image = torch.roll(image, shifts=random.randint(-1, 1), dims=(1, 2))
    if 'scale' in operations and random.random() > 0.5: image = torch.nn.functional.interpolate(image, scale_factor=random.uniform(0.9, 1.1))
    if 'rotate' in operations and random.random() > 0.5: image = torch.nn.functional.rotate(image, angle=random.uniform(-15, 15))
    return image

def compute_log_likelihood_gradient(latent, reference, embedding, timestep):
    # [G] Exact implementation depends on the specific likelihood formulation used in the parent pipeline.
    # Standard practice approximates this via score matching or explicit likelihood gradients.
    raise NotImplementedError("Gradient computation method not specified in sources.")
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Effective for single-image subject-driven generation; prevents overfitting through embedding interpolation and augmentations; maintains diversity [S1].
- **Limitations:** Relies on the quality of the single reference image; obtaining high-quality 3D objects without geometry regularization is inherently challenging, though accurate depth information can largely help [S1].
- **When to use:** When generating 3D-consistent views from a single in-the-wild image where standard fine-tuning fails due to lack of data [S1].

## Background
Originating from the paper "NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views" [S1], this method builds on techniques like Textual Inversion [18], Dreambooth [53], Imagic [25], and UniTune [65] [S1]. It was developed to address the challenge of adapting large diffusion models, typically trained for text-to-image tasks, to single in-the-wild images where fine-grained visual information exceeds textual description capabilities [S1].

## Sources
[S1] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
