# Disentangled Conditional NeRF

Also called: Disentangled Conditional NeRF Training

## Overview
Disentangled Conditional NeRF is a generative radiance field architecture that achieves independent control over the shape and appearance of 3D objects by isolating their conditioning mechanisms [S1]. Unlike trivial conditional NeRF formulations where concatenating latent codes leads to mutual intervention (e.g., shape changes affecting color), this method uses explicit volumetric deformation for shape and deferred color conditioning for appearance [S1]. It is built upon [Conditional and Latent Representations](15989-conditional-and-latent-representations.md) and differs from [HeadNerf](18595-headnerf.md) by its specific two-stage training pipeline involving CLIP-driven mappers for text-based manipulation [S1].

## How it works
The method consists of two distinct phases: training the disentangled generator and training the CLIP-driven manipulation mappers [S1].

### Inputs and Outputs
*   **Inputs:** Spatial position $\mathbf{x} \in \mathbb{R}^3$, view direction $\mathbf{v}$, shape latent code $\mathbf{z}_s$, appearance latent code $\mathbf{z}_a$, and optionally a text prompt $\mathbf{t}$ [S1].
*   **Outputs:** Volume density $\sigma$ and view-dependent color $\mathbf{c}$ [S1].

### Data Structures
1.  **Deformation Network $T$:** A neural network mapping $(\mathbf{x}, \mathbf{z}_s) \rightarrow \Delta \mathbf{x}$ [S1].
    *   Input: Position $\mathbf{x}$ and shape code $\mathbf{z}_s$ [S1].
    *   Output: Displacement vector $\Delta \mathbf{x} \in \mathbb{R}^{3 \times 2m}$, where $m$ is the number of frequency bands in the positional encoding [S1].
2.  **Generator $F_\Theta$:** The main NeRF MLP [S1].
    *   Input: Deformed positional encoding $\Gamma^*(\mathbf{x}, \mathbf{z}_s)$, view direction $\mathbf{v}$, and appearance code $\mathbf{z}_a$ [S1].
    *   Output: Density $\sigma$ and color $\mathbf{c}$ [S1].
3.  **Discriminator $D$:** A standard GAN discriminator evaluating image realism [S1].
4.  **CLIP Mappers:**
    *   Shape Mapper $M_s$: Maps CLIP text embedding to shape code adjustment [S1].
    *   Appearance Mapper $M_a$: Maps CLIP text embedding to appearance code adjustment [S1].
5.  **Positional Encoding $\Gamma(\mathbf{x})$:** Standard sine/cosine encoding with $m$ bands [G].

### Training Stage 1: Disentangled Generator
The generator $F_\Theta$ and deformation network $T$ are trained jointly using a non-saturating GAN objective [S1].

1.  **Sampling:** Randomly sample $\mathbf{z}_s \sim \mathcal{Z}_s$, $\mathbf{z}_a \sim \mathcal{Z}_a$, and camera pose $\mathbf{v}$ from the upper hemisphere $\mathcal{Z}_v$ [S1]. Sample real image $\mathbf{I}$ from the training distribution $\mathcal{D}$ [S1].
2.  **Deformation:** Compute displacement $\Delta \mathbf{x} = T(\mathbf{x}, \mathbf{z}_s)$ [S1].
3.  **Deformed Encoding:** Apply displacement to the positional encoding bands. The deformed encoding $\Gamma^*(\mathbf{x}, \mathbf{z}_s)$ is computed by adding $\Delta \mathbf{x}$ to the standard positional encoding components [S1].
4.  **Rendering:** Feed $\Gamma^*(\mathbf{x}, \mathbf{z}_s)$, $\mathbf{v}$, and $\mathbf{z}_a$ into $F_\Theta$ to predict $\sigma$ and $\mathbf{c}$ [S1]. Render the image $\mathbf{I}_{gen} = F_\Theta(\mathbf{v}, \mathbf{z}_s, \mathbf{z}_a)$ [S1].
5.  **Discriminator Update:** Update $D$ to distinguish real images $\mathbf{I}$ from generated images $\mathbf{I}_{gen}$ [S1].
6.  **Generator Update:** Update $F_\Theta$ and $T$ to fool $D$ [S1].

The GAN loss is defined as [S1]:
$$
L_{GAN} = \mathbb{E}_{\mathbf{z}_s \sim \mathcal{Z}_s, \mathbf{z}_a \sim \mathcal{Z}_a, \mathbf{v} \sim \mathcal{Z}_v} [f(D(F_\Theta(\mathbf{v}, \mathbf{z}_s, \mathbf{z}_a)))] + \mathbb{E}_{\mathbf{I} \sim \mathcal{D}} [f(-D(\mathbf{I}))] + \lambda_r \|\nabla_{\mathbf{I}} D(\mathbf{I})\|^2
$$
where $f(x) = -\log(1 + \exp(-x))$ and $\lambda_r$ is the gradient penalty regularization weight [S1].

### Training Stage 2: CLIP-Driven Manipulation
The generator weights are fixed ($\hat{F}_\Theta, \hat{D}$), and the mappers $M_s$ and $M_a$ are trained [S1].

1.  **Sampling:** Sample $\mathbf{z}_s, \mathbf{z}_a, \mathbf{v}$ as in Stage 1 [S1]. Sample text prompt $\mathbf{t}$ from a pre-defined library $\mathcal{T}$ [S1].
2.  **CLIP Encoding:** Encode text $\mathbf{t}$ using CLIP text encoder $\hat{E}_t$ to get embedding $\mathbf{e}_t = \hat{E}_t(\mathbf{t})$ [S1].
3.  **Mapper Application:**
    *   Shape adjustment: $\mathbf{z}'_s = M_s(\mathbf{e}_t) + \mathbf{z}_s$ [S1].
    *   Appearance adjustment: $\mathbf{z}'_a = M_a(\mathbf{e}_t) + \mathbf{z}_a$ [S1].
4.  **Rendering:** Render image using fixed generator: $\mathbf{I}_{clip} = \hat{F}_\Theta(\mathbf{v}, \mathbf{z}'_s, \mathbf{z}'_a)$ [S1].
5.  **Loss Calculation:**
    *   Shape Mapper Loss [S1]:
        $$
        L_{shape} = f(\hat{D}(\hat{F}_\Theta(\mathbf{v}, M_s(\hat{E}_t(\mathbf{t})) + \mathbf{z}_s, \mathbf{z}_a))) + \lambda_c D_{CLIP}(\hat{F}_\Theta(\mathbf{v}, M_s(\hat{E}_t(\mathbf{t})) + \mathbf{z}_s, \mathbf{z}_a), \mathbf{t})
        $$
    *   Appearance Mapper Loss [S1]:
        $$
        L_{appear} = f(\hat{D}(\hat{F}_\Theta(\mathbf{v}, \mathbf{z}_s, M_a(\hat{E}_t(\mathbf{t})) + \mathbf{z}_a))) + \lambda_c D_{CLIP}(\hat{F}_\Theta(\mathbf{v}, \mathbf{z}_s, M_a(\hat{E}_t(\mathbf{t})) + \mathbf{z}_a), \mathbf{t})
        $$
    where $\lambda_c$ is the weight for the CLIP distance term [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Constants
Z_S_DIM = 128
Z_A_DIM = 128
NUM_BANDS = 10
BATCH_SIZE = 64
LAMBDA_R = 10.0
LAMBDA_C = 1.0

def positional_encoding(x, num_bands):
    """Computes standard positional encoding for x. Returns tensor of shape (..., 2 * num_bands * 3)."""
    freq_bands = 2.0 ** torch.linspace(0, num_bands - 1, num_bands).to(x.device)
    x = x.unsqueeze(-1) * freq_bands
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1).reshape(x.shape[0], -1)

class DeformationNetwork(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 + Z_S_DIM, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 3 * 2 * NUM_BANDS)
        )
    def forward(self, x, z_s):
        return self.net(torch.cat([x, z_s], dim=-1))

class NeRFGenerator(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * NUM_BANDS * 3 + 3 + Z_A_DIM, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 4) # sigma, r, g, b
        )
    def forward(self, encoded_pos, v, z_a):
        out = self.net(torch.cat([encoded_pos, v, z_a], dim=-1))
        return out[:, :1], out[:, 1:]

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(3 * 256 * 256, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1)
        )
    def forward(self, x):
        return self.net(x)

class CLIPMapper(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Linear(input_dim, output_dim)
    def forward(self, x):
        return self.net(x)

def sample_camera_pose(batch_size, device):
    """Samples view directions uniformly on the upper hemisphere."""
    theta = torch.rand(batch_size, 1, device=device) * torch.pi / 2
    phi = torch.rand(batch_size, 1, device=device) * 2 * torch.pi
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)
    return torch.cat([x, y, z], dim=-1)

def sample_real_images(batch_size, device):
    """Returns a batch of real images (placeholder for dataset loader)."""
    return torch.randn(batch_size, 3, 256, 256, device=device)

def sample_points(batch_size, device):
    """Returns a batch of 3D points (placeholder for scene sampling)."""
    return torch.rand(batch_size, 3, device=device)

def volume_render(sigma, color, v):
    """Standard volume rendering (alpha compositing) along rays v."""
    alphas = 1.0 - torch.exp(-sigma)
    weights = alphas * torch.cumprod(1.0 - alphas + 1e-10, dim=-1)
    return torch.sum(weights.unsqueeze(-1) * color, dim=-2)

def clip_text_encoder(text_prompts):
    """Returns CLIP text embeddings (placeholder for pre-trained model)."""
    return torch.randn(text_prompts.shape[0], 512)

def clip_distance(rendered_images, text_prompts):
    """Returns CLIP distance between rendered images and text (placeholder)."""
    return torch.mean((rendered_images - text_prompts) ** 2)

def gan_loss(real_images, fake_logits, lambda_r, discriminator):
    """Computes the non-saturating GAN loss with gradient penalty."""
    f = lambda x: -torch.log(1 + torch.exp(-x))
    gen_loss = torch.mean(f(fake_logits))
    
    real_images.requires_grad = True
    real_logits = discriminator(real_images)
    real_loss = torch.mean(f(-real_logits))
    
    grad = torch.autograd.grad(
        outputs=real_logits.sum(), inputs=real_images,
        create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    grad_penalty = lambda_r * torch.mean((grad.norm(2, dim=1) - 1) ** 2)
    
    disc_loss = real_loss + grad_penalty
    return gen_loss, disc_loss

def train_stage_1(generator, deformation_net, discriminator, optimizer_gen, optimizer_disc, device):
    generator.train()
    deformation_net.train()
    discriminator.train()
    
    z_s = torch.randn(BATCH_SIZE, Z_S_DIM, device=device)
    z_a = torch.randn(BATCH_SIZE, Z_A_DIM, device=device)
    v = sample_camera_pose(BATCH_SIZE, device)
    real_images = sample_real_images(BATCH_SIZE, device)
    x = sample_points(BATCH_SIZE, device)
    
    delta_x = deformation_net(x, z_s)
    pe = positional_encoding(x, NUM_BANDS)
    deformed_pe = pe + delta_x
    
    sigma, color = generator(deformed_pe, v, z_a)
    fake_images = volume_render(sigma, color, v)
    
    gen_loss, disc_loss = gan_loss(real_images, discriminator(fake_images.detach()), LAMBDA_R, discriminator)
    
    optimizer_disc.zero_grad()
    disc_loss.backward()
    optimizer_disc.step()
    
    optimizer_gen.zero_grad()
    gen_loss.backward()
    optimizer_gen.step()

def train_stage_2(generator, deformation_net, discriminator, shape_mapper, appearance_mapper, optimizer_mappers, device):
    generator.eval()
    deformation_net.eval()
    discriminator.eval()
    shape_mapper.train()
    appearance_mapper.train()
    
    z_s = torch.randn(BATCH_SIZE, Z_S_DIM, device=device)
    z_a = torch.randn(BATCH_SIZE, Z_A_DIM, device=device)
    v = sample_camera_pose(BATCH_SIZE, device)
    text_prompts = torch.randn(BATCH_SIZE, 512, device=device) # Placeholder for actual prompts
    
    text_embeddings = clip_text_encoder(text_prompts)
    z_s_adj = shape_mapper(text_embeddings) + z_s
    z_a_adj = appearance_mapper(text_embeddings) + z_a
    
    x = sample_points(BATCH_SIZE, device)
    delta_x = deformation_net(x, z_s)
    pe = positional_encoding(x, NUM_BANDS)
    deformed_pe = pe + delta_x
    
    sigma_s, color_s = generator(deformed_pe, v, z_a)
    fake_images_shape = volume_render(sigma_s, color_s, v)
    logits_shape = discriminator(fake_images_shape)
    loss_gan_shape = torch.mean(lambda x: -torch.log(1 + torch.exp(-x))(logits_shape))
    loss_clip_shape = clip_distance(fake_images_shape, text_prompts)
    L_shape = loss_gan_shape + LAMBDA_C * loss_clip_shape
    
    pe_orig = positional_encoding(x, NUM_BANDS)
    delta_x_orig = deformation_net(x, z_s)
    deformed_pe_orig = pe_orig + delta_x_orig
    sigma_a, color_a = generator(deformed_pe_orig, v, z_a_adj)
    fake_images_appear = volume_render(sigma_a, color_a, v)
    logits_appear = discriminator(fake_images_appear)
    loss_gan_appear = torch.mean(lambda x: -torch.log(1 + torch.exp(-x))(logits_appear))
    loss_clip_appear = clip_distance(fake_images_appear, text_prompts)
    L_appear = loss_gan_appear + LAMBDA_C * loss_clip_appear
    
    optimizer_mappers.zero_grad()
    (L_shape + L_appear).backward()
    optimizer_mappers.step()
```

## Subtopics

### CLIP Manipulator Training
A variant training phase where the pre-trained generator is fixed, and specific mappers ($M_s, M_a$) are trained to map CLIP text embeddings to latent code adjustments [S1]. It is chosen when text-driven editing is required without retraining the entire NeRF. It differs from Stage 1 by freezing the generator and discriminator and optimizing only the mappers using a combination of GAN loss and CLIP distance [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Achieves clean disentanglement where shape changes do not affect color, and vice versa. Allows for text-driven manipulation via CLIP mappers [S1].
*   **Limitations:** Requires a GAN discriminator, which can be unstable to train. The deformation network must be carefully regularized to avoid unrealistic deformations [S1].
*   **When to use:** When independent control over shape and appearance is critical, and text-based editing is desired [S1].
*   **When not to use:** When computational resources are limited or when simple per-scene optimization suffices [G].

## Background
Disentangled Conditional NeRF was introduced in "CLIP-NeRF: Text-and-Image Driven Manipulation of Neural Radiance Fields" (CVPR 2022) [S1]. It addresses the mutual intervention problem found in earlier conditional NeRF models where latent codes for shape and appearance were concatenated directly, leading to entangled outputs [S1]. The method builds on the principles of conditional latent representations [S1].

## Sources
[S1] CLIP-NeRF: Text-and-Image Driven Manipulation of Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00381, fetched 2026-10-29
