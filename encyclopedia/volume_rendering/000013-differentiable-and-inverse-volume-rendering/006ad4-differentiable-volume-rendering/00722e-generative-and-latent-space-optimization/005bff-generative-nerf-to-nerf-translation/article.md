# Generative NeRF-to-NeRF Translation

Also called: Generative NeRF2NeRF Translation

## Overview
Generative NeRF-to-NeRF Translation (GenN2N) is a unified framework that lifts 2D image edits to 3D by modeling the distribution of edited NeRFs via a conditional generative model [S1]. It solves the problem of 3D consistency in NeRF editing by learning a latent space of edit codes that conditions a translated NeRF, enabling text-driven editing, colorization, super-resolution, and inpainting [S1]. Unlike task-specific specialists, it uses a plug-and-play 2D image-to-image translator to generate diverse 2D edits and distills them into a Gaussian-distributed latent space to ensure multi-view consistency [S1].

## How it works
**Inputs:**
- $N$ multi-view images $\{I_i\}_{i=0}^{N-1}$ of a scene [S1].
- A pre-trained original NeRF (trained via Nerfstudio) [S1].
- A plug-and-play 2D image-to-image translator (e.g., InstructPix2Pix) [S1].
- A pre-trained VAE encoder (e.g., from Stable Diffusion) [S1].

**Outputs:**
- A translated NeRF capable of rendering multi-view consistent edited scenes [S1].
- At inference, a latent vector $z$ sampled from a Gaussian distribution yields a specific edited 3D scene [S1].

**Data Structures:**
- **Edit Code Vector ($z_{ji}$):** A 64-dimensional real-valued vector ($z_{ji} \in \mathbb{R}^{64}$) [S1].
- **Translated Image Set:** $\{S_{ji}\}_{j=0}^{M-1}$ for each view $i$, where $M$ is the number of edited images generated per view [S1].
- **Rendered Image Set:** $\{C_i\}_{i=0}^{N-1}$ rendered from the translated NeRF conditioned on edit codes [S1].

**Parameters:**
- $N$: Number of source views [S1].
- $M$: Number of edited images generated per view [S1].
- Dimension of edit code: 64 [S1].

**Steps:**

1.  **Train Original NeRF:** Train the original NeRF on the input images $\{I_i\}_{i=0}^{N-1}$ using Nerfstudio [S1].
2.  **Generate 2D Edits:** Use the plug-and-play 2D image-to-image translator to edit each source image $I_i$ [S1]. Generate $M$ distinct edited images $S_{ji}$ for each view $i$ (where $j \in [0, M-1]$) to form the translated image set $\{S_{ji}\}$ [S1].
3.  **Latent Distillation:** Map each translated image $S_{ji}$ to an edit code vector $z_{ji}$ using the Latent Distill Module [S1]. The module uses a fixed pre-trained VAE encoder to extract features from $S_{ji}$ [S1]. A tiny MLP network processes these features to produce $z_{ji} \in \mathbb{R}^{64}$ [S1]. Only the MLP parameters are optimized; the VAE encoder remains fixed [S1].
4.  **Latent Constraint:** Apply a KL divergence loss $\mathcal{L}_{KL}$ to constrain the distribution of edit code vectors $\{z_{ji}\}$ to a standard Gaussian distribution [S1].
5.  **NeRF Translation:** Conditioned on the edit code $z_{ji}$, render multi-view images $\{C_i\}_{i=0}^{N-1}$ from the translated NeRF [S1]. The NeRF architecture incorporates the edit code as a condition [S1].
6.  **Optimization:** Optimize the translated NeRF parameters and the MLP in the Latent Distill Module using three loss functions [S1]:
    - **Reconstruction Loss ($\mathcal{L}_{recon}$):** Ensures the rendered images match the edited 2D images [S1].
    - **Adversarial Loss ($\mathcal{L}_{adv}$):** Improves rendering quality and realism [S1].
    - **Contrastive Loss ($\mathcal{L}_{contr}$):** Disentangles 3D content from editing style and ensures consistency [S1].
7.  **Inference:** Sample a latent vector $z$ from the learned Gaussian distribution [S1]. Condition the translated NeRF on $z$ to render a multi-view consistent 3D scene [S1].

**Loss Functions:**

1.  **KL Loss ($\mathcal{L}_{KL}$):**
    Constrains the edit codes $z_{ji}$ to a Gaussian distribution [S1].
    $$ \mathcal{L}_{KL} = D_{KL}(q(z_{ji}) || p(z)) $$
    Where $q(z_{ji})$ is the distribution of the generated edit codes and $p(z)$ is the target Gaussian distribution [S1].

2.  **Reconstruction Loss ($\mathcal{L}_{recon}$):**
    Minimizes the difference between rendered images $C_i$ and edited images $S_{ji}$ [S1].

3.  **Adversarial Loss ($\mathcal{L}_{adv}$):**
    Uses a discriminator to improve the realism of the translated NeRF outputs [S1].

4.  **Contrastive Loss ($\mathcal{L}_{contr}$):**
    Ensures that rendered images sharing the same edit code are similar in style, while images with different editing styles are dissimilar [S1].
    - For rendered images $C_{ji}$ and $C_{jl}$ sharing the same edit code, their extracted edit codes $z'_{ji}$ and $z'_{jl}$ (via the Latent Distill Module) are aggregated to minimize distance ($\mathcal{L}_{att}$) [S1].
    - For images $S_{ki}$ with varying editing styles from $S_{ji}$, the loss increases the distance between their respective edit codes ($\mathcal{L}_{rep}$) [S1].
    $$ \mathcal{L}_{contr} = \mathcal{L}_{att} + \mathcal{L}_{rep} $$
    Where $\mathcal{L}_{att}$ aggregates similar styles and $\mathcal{L}_{rep}$ repels different styles [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentDistillModule(nn.Module):
    """Maps 2D edited images to 64-dimensional edit codes using a fixed VAE encoder and trainable MLP [S1]."""
    def __init__(self, vae_encoder, mlp_hidden_dim=256):
        super().__init__()
        self.vae_encoder = vae_encoder  # Pre-trained, frozen during training [S1]
        self.mlp = nn.Sequential(
            nn.Linear(vae_encoder.output_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, 64)
        )

    def forward(self, image):
        features = self.vae_encoder(image)
        return self.mlp(features)

class TranslatedNeRF(nn.Module):
    """NeRF conditioned on an edit code. Conditioning architecture details are not specified in sources [S1]."""
    def __init__(self, original_nerf, code_dim=64):
        super().__init__()
        self.original_nerf = original_nerf
        self.code_dim = code_dim

    def forward(self, edit_code, camera_pose):
        # Standard NeRF forward pass conditioned on edit_code and camera_pose [S1]
        # Implementation details for conditioning are not specified in sources [S1]
        return torch.zeros(3, 256, 256)

class Discriminator(nn.Module):
    """Standard discriminator for adversarial loss [G]."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3*256*256, 1), nn.Sigmoid())
    def forward(self, x):
        return self.net(x)

class GenN2N:
    def __init__(self, original_nerf, vae_encoder, image_translator):
        self.original_nerf = original_nerf
        self.image_translator = image_translator
        self.latent_distill = LatentDistillModule(vae_encoder)
        self.translated_nerf = TranslatedNeRF(original_nerf)
        self.discriminator = Discriminator()
        self.optimizer = torch.optim.Adam(
            list(self.translated_nerf.parameters()) + list(self.latent_distill.mlp.parameters())
        )

    def train_step(self, images, N, M):
        self.optimizer.zero_grad()
        
        # Step 2: Generate 2D Edits
        edited_images = []
        for i in range(N):
            view_edits = []
            for j in range(M):
                edit = self.image_translator(images[i], noise_seed=j)
                view_edits.append(edit)
            edited_images.append(view_edits)

        # Flatten for distillation
        all_edited = [img for view in edited_images for img in view]
        edit_codes_flat = torch.stack([self.latent_distill(img) for img in all_edited]) # Shape: (N*M, 64)

        # Step 4: KL Loss
        mu = edit_codes_flat.mean(dim=0)
        log_var = edit_codes_flat.var(dim=0, unbiased=False).log()
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

        recon_loss = torch.tensor(0.0)
        adv_loss = torch.tensor(0.0)
        contr_loss = torch.tensor(0.0)

        # Step 5 & 6: NeRF Translation and Optimization
        for i in range(N):
            view_edits = edited_images[i]
            view_codes = edit_codes_flat[i * M : (i + 1) * M]
            
            rendered_images = []
            for j in range(M):
                C_ij = self.translated_nerf(view_codes[j], camera_pose=i)
                rendered_images.append(C_ij)

            # Reconstruction Loss
            for j in range(M):
                recon_loss += F.mse_loss(rendered_images[j], view_edits[j])

            # Adversarial Loss
            real_preds = self.discriminator(torch.stack(view_edits))
            fake_preds = self.discriminator(torch.stack(rendered_images))
            adv_loss += F.mse_loss(fake_preds, torch.ones_like(fake_preds))

            # Contrastive Loss
            rendered_codes = [self.latent_distill(C) for C in rendered_images]
            # L_att: minimize distance between codes from the same view (same style)
            for j in range(M):
                for k in range(j + 1, M):
                    contr_loss += F.mse_loss(rendered_codes[j], rendered_codes[k])
            # L_rep: maximize distance between codes from different views (different styles)
            for j in range(M):
                for l in range(N):
                    if l != i:
                        other_view_codes = edit_codes_flat[l * M : (l + 1) * M]
                        for k in range(M):
                            contr_loss += F.relu(1.0 - F.mse_loss(rendered_codes[j], other_view_codes[k]))

        total_loss = recon_loss + adv_loss + contr_loss + kl_loss
        total_loss.backward()
        self.optimizer.step()
        return total_loss.item()

    def inference(self, latent_vector, N):
        """Sample a latent vector z from the learned Gaussian distribution and render scene [S1]."""
        rendered_views = []
        for i in range(N):
            C_i = self.translated_nerf(latent_vector, camera_pose=i)
            rendered_views.append(C_i)
        return rendered_views
```

**Edge Cases and Pitfalls:**
- **3D Consistency:** 2D translators may generate inconsistent content across views due to different initial noise or stochasticity [S1]. The latent distillation and contrastive loss are designed to mitigate this [S1].
- **Precision:** The edit code is a 64-dimensional real-valued vector [S1].

## Operating characteristics
- **Time Complexity:** Training involves optimizing the NeRF and the MLP in the Latent Distill Module [S1]. The complexity scales linearly with the number of views $N$ and the number of edits per view $M$ [S1].
- **Memory Complexity:** Requires storing the NeRF parameters, the MLP parameters, and the latent codes for all edited images during training [S1].
- **Performance:** GenN2N performs as well or better than task-specific specialists for text-driven editing, colorization, super-resolution, and inpainting [S1].
- **Strengths:** Universal framework for multiple editing tasks; ensures 3D consistency via latent modeling; flexible generative power [S1].
- **Limitations:** Relies on the quality of the plug-and-play 2D translator; requires training a NeRF for each scene [S1].
- **When to use:** When a unified solution for multiple NeRF editing tasks is needed, and 3D consistency is critical [S1].

## Background
GenN2N was introduced in the paper "GenN2N: Generative NeRF2NeRF Translation" [S1]. It addresses the limitations of previous methods that were designed for individual translation tasks with task-specific schemes [S1]. The method builds on the idea of using 2D image-to-image translation and lifting it to 3D, but introduces a generative model to model the distribution of edited NeRFs [S1]. It is used for text-driven editing, colorization, super-resolution, and inpainting of NeRF scenes [S1].

## Sources
[S1] GenN2N: Generative NeRF2NeRF Translation, https://doi.org/10.1109/CVPR52733.2024.00488, fetched 2026-10-29
