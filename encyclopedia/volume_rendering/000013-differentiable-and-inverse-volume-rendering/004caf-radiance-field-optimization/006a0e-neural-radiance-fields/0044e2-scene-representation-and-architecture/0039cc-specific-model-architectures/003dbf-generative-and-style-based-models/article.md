# Generative and Style-based Models

Also called: 3D-aware generative models, Neural Radiance Field GANs, Hypernetwork-based NeRFs

## Overview
This family extends the NeRF paradigm from reconstructing a single static scene to learning a distribution of 3D scenes or synthesizing novel 3D-consistent images from unposed data [G]. It solves the limitation of standard NeRF, which requires known camera poses and a fixed scene, by integrating generative frameworks such as GANs, hypernetworks, and latent diffusion models [G]. Unlike standard differentiable rendering pipelines that rely solely on pixel-wise reconstruction losses, these methods often employ adversarial training or score distillation to enforce photorealism and high-frequency detail [G]. Key distinctions among siblings include the use of hypernetworks to generate network weights [S1], the integration of StyleGAN architectures for high-resolution synthesis [S2, S3], and the optimization of latent codes for specific scenes without adversarial components [S1].

## Shared principles
All methods in this family build on the mechanism of mapping 6D input coordinates (3D position $\mathbf{x}$ and 2D viewing direction $\mathbf{d}$) to 4D output values (density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G]. This allows the radiance field to be optimized through the volumetric rendering integral [G].

**Input Representation:**
Raw coordinates $\mathbf{x}$ and $\mathbf{d}$ are rarely used directly due to the spectral bias of MLPs, which struggle to fit high-frequency details [G]. They are mapped to a higher-dimensional space using positional encoding $\gamma(\cdot)$ [G]. For a coordinate $\mathbf{x}$, the encoding includes the original value and sinusoidal functions at increasing frequencies:
$$
\gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
$$
where $L$ is the number of frequency bands [G].

**Network Topology:**
The canonical implementation uses two coupled Multi-Layer Perceptrons (MLPs): a density network $F_\sigma$ and a color network $F_c$ [G].
1.  **Density Network:** Takes the encoded position $\gamma(\mathbf{x})$ as input [G]. It consists of $L$ hidden layers with ReLU activations and skip connections from the input to every 4th layer to preserve low-frequency information [G]. The output is the density $\sigma$.
2.  **Color Network:** Takes the encoded position $\gamma(\mathbf{x})$, the raw viewing direction $\mathbf{d}$, and the intermediate feature vector from the density network (usually the output of the last hidden layer before the density head) as input [G]. It predicts the color $\mathbf{c}$ using a final ReLU or sigmoid activation [G].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ along the ray [G]. The MLPs predict $\sigma_i$ and $\mathbf{c}_i$ [G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
and $\delta_i$ is the distance between samples [G].

## Subtopics

### [StyleNeRF](8659-stylenerf.md)
StyleNeRF is a 3D-aware generative model that integrates a neural radiance field (NeRF) into a style-based generator framework to enable photo-realistic, high-resolution image synthesis with high multi-view consistency. It solves the computational bottleneck of standard NeRF-based generative models by performing volume rendering only at a low resolution to produce feature maps, which are then upsampled in 2D space to the target high resolution. This approach allows each pixel to require only a single forward pass through the network after feature aggregation, making it 100–1000 times more efficient than NeRF-based models for generating $1024^2$ images.

### [HyperNeRFGAN](8765-hypernerfgan.md)
HyperNeRFGAN is a generative model that synthesizes 3D-aware images by using a hypernetwork to produce the weights of a simplified NeRF target network, trained via a standard GAN minimax objective. It distinguishes itself from sibling methods like GRAF and $\pi$-GAN by replacing the SIREN-based conditional MLP with a hypernetwork-generated NeRF that omits viewing direction inputs, thereby enabling 3D generation from datasets where camera poses are unavailable or unreliable. Unlike standard NeRF which requires multi-view consistency with known poses, HyperNeRFGAN learns a single implicit 3D representation per latent code from unposed 2D images.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HyperNeRFGAN:
    def __init__(self, k=10, hidden_channels=128, num_layers=4):
        self.G = StyleGAN2Generator()
        self.target_nerf = TargetNeRF(k=k, hidden_channels=hidden_channels, num_layers=num_layers)
        self.D = Discriminator()

    def forward_generator(self, z):
        modulations = self.G(z)
        return modulations

    def render_image(self, modulations, rays):
        x_samples = sample_points_along_rays(rays)
        sigma, color = self.target_nerf(x_samples, modulations)
        alpha = 1.0 - torch.exp(-sigma * rays.deltas)
        transmittance = torch.cumprod(1.0 - alpha, dim=0)
        image = torch.sum(transmittance * alpha.unsqueeze(-1) * color, dim=0)
        return image

    def train_step(self, real_images, z_batch):
        modulations = self.forward_generator(z_batch)
        fake_images = self.render_image(modulations, rays_for_fake_images)
        d_real = self.D(real_images)
        d_fake = self.D(fake_images.detach())
        loss_d = -torch.mean(torch.log(d_real + 1e-8)) - torch.mean(torch.log(1 - d_fake + 1e-8))
        loss_g = -torch.mean(torch.log(self.D(fake_images) + 1e-8))
        return {'loss_d': loss_d, 'loss_g': loss_g}

class TargetNeRF(nn.Module):
    def __init__(self, k, hidden_channels, num_layers):
        super().__init__()
        self.k = k
        self.num_layers = num_layers
        self.shared_W = nn.ParameterList([
            nn.Parameter(torch.randn(hidden_channels, 3)) if i == 0 else 
            nn.Parameter(torch.randn(hidden_channels, hidden_channels)) for i in range(num_layers)
        ])
        self.shared_b = nn.ParameterList([
            nn.Parameter(torch.zeros(hidden_channels)) for _ in range(num_layers)
        ])
        self.shared_W_out = nn.Parameter(torch.randn(4, hidden_channels))
        self.shared_b_out = nn.Parameter(torch.zeros(4))

    def forward(self, x, modulations):
        h = x
        for i in range(self.num_layers):
            A, B = modulations[i]
            W_mod = self.shared_W[i] * (A @ B)
            h = torch.relu(h @ W_mod + self.shared_b[i])
        out = h @ self.shared_W_out + self.shared_b_out
        sigma = torch.relu(out[:, :1])
        color = torch.sigmoid(out[:, 1:])
        return sigma, color
```

### [Latent-NeRF](9110-latent-nerf.md)
Latent-NeRF is a 3D generation method that optimizes a Neural Radiance Field (NeRF) to render feature maps directly in the latent space of a pretrained autoencoder (specifically Stable Diffusion), rather than in RGB space. This approach avoids the computational burden of encoding rendered RGB images to latent space at each guidance step. It sets itself apart from standard NeRF training by integrating score distillation from a latent diffusion model, allowing for text and shape guidance while maintaining spatial consistency through the implicit radiance field representation.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_latent_nerf(nerf_mlp, diffusion_model, text_prompt, sketch_shape=None):
    for iteration in range(max_iterations):
        points, deltas = sample_rays(ray_origins, ray_directions)
        encoded_pos, encoded_dir = positional_encoding(points, ray_directions)
        sigma, latent_channels = nerf_mlp(encoded_pos, encoded_dir)
        alpha = 1.0 - torch.exp(-sigma * deltas)
        transmittance = torch.cumprod(1.0 - alpha, dim=0)
        z = torch.sum(transmittance * alpha * latent_channels, dim=0)
        noise = torch.randn_like(z)
        t = random_diffusion_timestep()
        x_t = add_noise(z, noise, t)
        predicted_noise = diffusion_model(x_t, text_prompt)
        grad = noise - predicted_noise
        grad.backward()
        optimizer.step()
        if sketch_shape is not None:
            sketch_loss = compute_sketch_shape_loss(points, sigma, sketch_shape)
            sketch_loss.backward()
```

### [pi-GAN](10298-pi-gan.md)
pi-GAN is a generative adversarial network that learns an unconditional 3D-aware image synthesis model by embedding a periodic implicit radiance field (parameterized by a SIREN network) within a GAN framework. It solves the problem of synthesizing high-quality, view-consistent images from unposed 2D data without requiring explicit 3D supervision. It distinguishes itself from its sibling GRAF by replacing concatenation-based latent conditioning with a StyleGAN-inspired mapping network that uses Feature-wise Linear Modulation (FiLM) to condition the SIREN layers, and by employing a progressive growing strategy for the discriminator.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MappingNetwork(nn.Module):
    def __init__(self, latent_dim, hidden_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        layers = [nn.Linear(latent_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, 2 * num_layers))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        params = self.net(z)
        gammas = params[:, :self.num_layers]
        betas = params[:, self.num_layers:]
        return gammas, betas

class SIRENLayer(nn.Module):
    def __init__(self, in_features, out_features, gamma_init=30.0):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.data.uniform_(
            -1 / (in_features * gamma_init), 
            1 / (in_features * gamma_init)
        )
        self.linear.bias.data.zero_()

    def forward(self, x, gamma, beta):
        out = self.linear(x)
        return torch.sin(gamma * out + beta)

class Generator(nn.Module):
    def __init__(self, latent_dim, hidden_dim, num_siren_layers, siren_hidden_dim):
        super().__init__()
        self.mapping = MappingNetwork(latent_dim, hidden_dim, num_siren_layers)
        self.siren_layers = nn.ModuleList()
        in_dim = 3
        for i in range(num_siren_layers):
            out_dim = siren_hidden_dim
            self.siren_layers.append(SIRENLayer(in_dim, out_dim))
            in_dim = out_dim
        self.density_head = nn.Linear(siren_hidden_dim, 1)
        self.color_head = nn.Sequential(
            nn.Linear(siren_hidden_dim + 3, siren_hidden_dim),
            nn.ReLU(),
            nn.Linear(siren_hidden_dim, 3)
        )

    def forward(self, z, x, d):
        gammas, betas = self.mapping(z)
        x_curr = x
        for i, layer in enumerate(self.siren_layers):
            x_curr = layer(x_curr, gammas[:, i], betas[:, i])
        Phi_x = x_curr
        sigma = self.density_head(Phi_x)
        color = self.color_head(torch.cat([Phi_x, d], dim=-1))
        return sigma, color

def render_ray(Phi_x, sigma, d, near, far, num_samples):
    t = torch.linspace(near, far, num_samples)
    x = d.unsqueeze(0) * t.unsqueeze(-1)
    sigma_pred, color_pred = Generator.forward(None, None, x, d)
    alpha = 1.0 - torch.exp(-sigma_pred * (far - near) / num_samples)
    transmittance = torch.cumprod(1.0 - alpha, dim=0)
    return torch.sum(transmittance * alpha.unsqueeze(-1) * color_pred, dim=0)
```

### [GIRAFFE](11360-giraffe.md)
GIRAFFE represents scenes as compositions of $N$ entities (typically $N-1$ foreground objects and 1 background), where each entity is modeled by a separate generative neural feature field and an affine transformation. This architecture allows for the disentanglement of individual objects' shapes, appearances, and poses from the background without explicit supervision. It sets itself apart from single-field generative models like [GRAF](8658-graf.md) by enabling the synthesis of complex scenes with multiple distinct entities that can be controlled independently, while distinguishing itself from [StyleNeRF](8659-stylenerf.md) by using a 2D neural renderer to upsample low-resolution features rather than a StyleGAN-based 3D architecture.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GIRAFFE:
    def __init__(self, N_entities, M_f, H_out, W_out, H_v=16, W_v=16):
        self.N = N_entities
        self.M_f = M_f
        self.H_out, self.W_out = H_out, W_out
        self.H_v, self.W_v = H_v, W_v
        self.feature_field = nn.Sequential(
            nn.Linear(2 * 3 * 10 + 2 * 3 * 4 + 2 * 256, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU()
        )
        self.density_head = nn.Linear(128, 1)
        self.feature_head = nn.Linear(128, M_f)
        self.bg_feature_field = nn.Sequential(
            nn.Linear(2 * 3 * 10 + 2 * 3 * 4 + 2 * 256, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU()
        )
        self.bg_density_head = nn.Linear(64, 1)
        self.bg_feature_head = nn.Linear(64, M_f)
        self.neural_renderer = NeuralRenderer2D(H_v, W_v, M_f, H_out, W_out)

    def positional_encoding(self, x, L):
        freq_bands = 2.0 ** torch.linspace(0, L-1, L).to(x.device) * torch.pi
        x_expanded = x.unsqueeze(-1) * freq_bands.unsqueeze(0)
        return torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)

    def transform_to_canonical(self, x, d, s, t, R):
        x_canonical = torch.matmul(R.transpose(-2, -1), (x - t).unsqueeze(-1)).squeeze(-1) / s
        d_canonical = torch.matmul(R.transpose(-2, -1), d.unsqueeze(-1)).squeeze(-1) / s
        return x_canonical, d_canonical

    def query_field(self, x, d, z_s, z_a, is_bg=False):
        pos_enc = self.positional_encoding(x, 10)
        dir_enc = self.positional_encoding(d, 4)
        latents = torch.cat([z_s, z_a], dim=-1)
        input_feat = torch.cat([pos_enc, dir_enc, latents], dim=-1)
        if is_bg:
            h = self.bg_feature_field(input_feat)
            sigma = self.bg_density_head(h)
            f = self.bg_feature_head(h)
        else:
            h = self.feature_field(input_feat)
            sigma = self.density_head(h)
            f = self.feature_head(h)
        return sigma, f

    def forward(self, camera_poses, entity_transforms, z_s, z_a):
        B = camera_poses.shape[0]
        N = self.N
        feature_image = torch.zeros(B, self.H_v, self.W_v, self.M_f, device=camera_poses.device)
        x_samples, d_samples, deltas = sample_rays_batched(camera_poses, self.H_v, self.W_v)
        for i in range(N):
            s, t, R = entity_transforms[i]['s'], entity_transforms[i]['t'], entity_transforms[i]['R']
            x_c, d_c = self.transform_to_canonical(x_samples, d_samples, s, t, R)
            sigma_i, f_i = self.query_field(x_c, d_c, z_s[:, i], z_a[:, i], is_bg=(i == N-1))
            alpha_i = 1.0 - torch.exp(-sigma_i * deltas)
            tau_i = torch.cumprod(1.0 - alpha_i, dim=-3)
            feature_image += torch.sum(tau_i * alpha_i.unsqueeze(-1) * f_i, dim=-3)
        return self.neural_renderer(feature_image)
```

### [Generative Latent Optimization](11963-generative-latent-optimization.md)
Generative Latent Optimization (GLO) is a training procedure for generative radiance fields that jointly optimizes the generator parameters and a set of latent codes to minimize a reconstruction loss between rendered images and target images. It functions as a discriminator-less GAN, where the generator learns to map latent vectors to scenes using a reconstruction loss without an adversarial component. Unlike standard NeRF training which fixes the scene, GLO learns a distribution of scenes or a single scene conditioned on latent variables, enabling view synthesis and scene editing.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generative_latent_optimization(images, generator, num_latents, optimizer_config):
    latent_codes = [torch.randn(256) for _ in range(num_latents)]
    generator_params = initialize_generator_params()
    optimizer = Adam(params=latent_codes + [generator_params], **optimizer_config)
    for step in range(max_steps):
        optimizer.zero_grad()
        total_loss = 0
        for i in range(num_latents):
            u_i = get_auxiliary_inputs(images[i])
            generated_image = generator(latent_codes[i], u_i, generator_params)
            loss = l2_loss(generated_image, images[i])
            total_loss += loss
        total_loss.backward()
        optimizer.step()
    return generator_params, latent_codes
```

### [Adversarial Training (GAN)](14030-adversarial-training-gan.md)
Adversarial Training integrates a discriminator network into the optimization loop of a generative radiance field or synthesizer to enforce photorealism and reduce artifacts. It solves the problem of blurry or structurally inconsistent outputs common in supervised reconstruction by forcing the generator to produce images indistinguishable from ground-truth data. Unlike standard differentiable rendering pipelines that rely solely on pixel-wise or perceptual losses, this method introduces a competitive game where the discriminator classifies real versus fake images, providing high-frequency gradient signals that guide the generator.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_adversarial_scene_representation(generator, discriminator, pose_encoder, 
                                         discriminator_pose_branch, optimizer_G, 
                                         optimizer_D, dataset, config):
    lambda_pose = config.get('lambda_pose', 0.1)
    lambda_center = config.get('lambda_center', 0.0)
    lambda_knn = config.get('lambda_knn', 0.0)
    lambda_r1 = config.get('lambda_r1', 10.0)
    tau = config.get('tau', 0.07)
    Ns = config.get('Ns', 5)
    K = config.get('K', 5)
    def softplus(t):
        return -torch.log(1 + torch.exp(-t))
    for batch in dataset:
        I_gt, theta = batch
        I_gt = I_gt.to(device)
        theta = theta.to(device)
        z = sample_latent(config['latent_dim'])
        I_gen = generator(z, theta)
        D_real = discriminator(I_gt)
        D_fake = discriminator(I_gen.detach())
        loss_adv_D = 0.0
        for i in range(Ns):
            D_real_i = D_real[i] if isinstance(D_real, list) else D_real
            D_fake_i = D_fake[i] if isinstance(D_fake, list) else D_fake
            loss_adv_D += torch.mean(D_fake_i**2) + torch.mean((D_real_i - 1)**2)
        grad_real = torch.autograd.grad(
            outputs=D_real.sum(), inputs=I_gt, create_graph=True, retain_graph=True
        )[0]
        r1_reg = lambda_r1 * torch.mean(torch.pow(grad_real, 2))
        loss_D = loss_adv_D + r1_reg
        if lambda_pose > 0:
            p_I_gt = discriminator_pose_branch(I_gt)
            p_theta_gt = pose_encoder(theta)
        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()
        loss_adv_G = softplus(-D_fake).mean()
        loss_G = loss_adv_G + lambda_pose * pose_loss(p_I_gt, p_theta_gt)
        optimizer_G.zero_grad()
        loss_G.backward()
        optimizer_G.step()
```

### NeRFFaceShop
- **Definition:** A 3D-aware generative model that produces animatable and relightable human heads by training on large-scale in-the-wild videos [S1].
- **Mechanism:** It deforms feature maps rather than 3D points so that lighting and expression changes remain consistent during motion [S1]. It builds on a tri-plane generator and introduces a unified animation and lighting representation [S1]. Expression coefficients are extracted from video to learn a detailed animation space, enabling smooth, controllable head motion and relighting across humans and even nonhuman domains [S1].

### UPST-NeRF
- **Definition:** A method for 3D photorealistic style transfer that leverages a hypernetwork to control features of style images as latent codes for scene stylization [S2].
- **Mechanism:** HyperNet takes features extracted by StyleEncoder (using VGG) as input to update the weights of HyperLiner, followed by modifying RGBNet information to update the scene style [S2]. It also trains a 2D PST network for more realistic scene presentation [S2].

### ARF
- **Mechanism:** Introduces a nearest neighbor feature matching loss to impart detailed style structures onto the original NeRF [S2]. It employs a deferred back-propagation technique to optimize with full-resolution images, overcoming GPU memory constraints [S2].

### StyleNeRF / GIRAFFE HD
- **Mechanism:** These variants retain the 3D controllability of GIRAFFE while generating higher quality/resolution images (exceeding $512 \times 512$) using the architecture of StyleGAN2 [S3].

## Background
Generative models based on Neural Radiance Fields emerged to address the limitations of standard NeRF, which requires multi-view stereo data with known camera poses and reconstructs only a single static scene [G]. Early works like [GRAF](8658-graf.md) and $\pi$-GAN introduced GAN frameworks to learn 3D-aware distributions from unposed 2D images [G]. Subsequent developments focused on scalability and resolution, with methods like StyleNeRF and GIRAFFE HD integrating StyleGAN architectures to achieve high-fidelity synthesis [S3]. More recent approaches, such as Latent-NeRF, have integrated latent diffusion models to enable text-guided 3D generation [G]. These methods are widely used in 3D content creation, virtual reality, and digital human avatars [G].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
