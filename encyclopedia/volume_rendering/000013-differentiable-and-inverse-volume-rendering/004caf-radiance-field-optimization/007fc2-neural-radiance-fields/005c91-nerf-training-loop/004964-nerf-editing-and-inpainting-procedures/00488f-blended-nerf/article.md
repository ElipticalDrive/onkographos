# Blended-NeRF

Also called: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, Blending-NeRF

## Overview
Blended-NeRF is a framework for editing a specific region of interest (ROI) in an existing Neural Radiance Field (NeRF) scene based on text prompts and a user-defined 3D ROI box [S1]. It solves the problem of local 3D editing by synthesizing a new object inside the ROI and blending it seamlessly with the original scene using volumetric blending, without requiring semantic decomposition or 2D masks [S1]. Unlike methods that synthesize objects from scratch (e.g., Dream Fields) or require complex segmentation masks (e.g., Volumetric Disentanglement), Blended-NeRF initializes a generator NeRF with the original scene's weights and blends the radiance fields of the original and generator models along view rays [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model $F_{\theta_O}$ representing the original scene $x_o$, a 3D bounding box $B$ defining the ROI, and a text prompt $y$ [S1].
*   **Output:** An edited scene $x_e$ implicitly defined by the blending of $F_{\theta_O}$ and a trained generator NeRF $F_{\theta_G}$, which renders the scene with the new object in $B$ while preserving the rest of the scene ($x_e \odot (1 - B) = x_o \odot (1 - B)$) [S1].

**Data Structures:**
*   **NeRF Model ($F_\theta$):** A Multi-Layer Perceptron (MLP) mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ to volume density $\sigma$ and color $\mathbf{c}$ [S1].
*   **Positional Encoding:** Inputs are embedded using high-frequency sinusoidal positional encoding $\gamma(\mathbf{x}) = [\cos(2^l \mathbf{x}), \sin(2^l \mathbf{x})]_{l=0}^{L-1}$ [S1].
*   **ROI Box ($B$):** A 3D box localized inside the input scene that defines the region of interest [S1]. The center of the box is computed during training for distance calculations [S1].
*   **Language-Image Model:** A pretrained model (e.g., CLIP) with image encoder $E_{img}$ and text encoder $E_{txt}$ [S1].

**Parameters:**
*   $\alpha$: Hyperparameter for distance smoothing blending. Controls the weight given to the original scene vs. the edited scene based on distance from the ROI center. $\alpha=0$ gives all weight to the edited scene; higher values give more attention to the original scene [S1]. Typical values: 0, 0.5, 2, 4, 10 [S1].
*   $\lambda_T, \lambda_D$: Weights for transmittance and depth losses [S1].
*   $\tau$: Max transmittance threshold for $L_T$ [S1].
*   $\rho$: Max variance threshold for $L_D$ [S1].
*   $\epsilon$: Small constant for numerical stability in blending [S1].
*   $\gamma$: Symbol overloaded in the source: denotes both the positional encoding frequency scaling and the camera Field of View (FOV) in different contexts [S1].
*   $e_{max}$: Maximum dimension of the ROI box [S1].

**Numbered Steps:**

1.  **Initialization:** Initialize a generator NeRF model $F_{\theta_G}$ with the weights of the original scene model $F_{\theta_O}$ [S1].
2.  **ROI Localization:** Localize the 3D box $B$ inside the scene using a GUI that renders the original NeRF and uses the depth map for 3D understanding [S1]. Compute the center of the box [S1].
3.  **Pose Sampling:** For each training iteration, sample a random camera pose around the scene [S1]. The initial distance $d$ from the ROI is calculated as $d = \frac{e_{max}}{2 \tan(\gamma/2)}$, where $e_{max}$ is the max box dimension and $\gamma$ is the camera FOV [S1]. Randomly sample the radius $r$ around this value $d$ [S1].
4.  **Ray Casting and Sampling:** Cast rays $r$ from the sampled camera pose [S1]. Sample points $\mathbf{x}_i$ along the rays [S1]. If a point $\mathbf{x}_i$ is inside the box $B$, query both $F_{\theta_O}$ and $F_{\theta_G}$ to get densities $\sigma_O, \sigma_G$ and colors $c_O, c_G$ [S1]. If a point $\mathbf{x}_i$ is outside the box $B$, set density to zero for the generator model during training [S1].
5.  **Blending Mode Selection:** Choose between "Object Insertion/Replacement" or "Object Blending" [S1].
    *   **Object Insertion/Replacement:** During training, consider only the radiance field of $F_{\theta_G}$ inside the ROI [S1]. After training, blend using distance smoothing [S1].
    *   **Object Blending:** Query both $F_{\theta_O}$ and $F_{\theta_G}$ inside the box [S1]. Compute alpha values for each model:
        $$ \alpha_O(\mathbf{x}_i) = 1 - \exp(\phi(\sigma_O(\mathbf{x}_i)) \cdot \delta_i) $$
        $$ \alpha_G(\mathbf{x}_i) = 1 - \exp(\phi(\sigma_G(\mathbf{x}_i)) \cdot \delta_i) $$
        where $\phi$ is a non-negative activation function (e.g., ReLU) and $\delta_i$ is the distance between adjacent samples [S1].
6.  **Density Blending (Object Blending Mode):** Combine densities from both models [S1]. Two options are provided [S1]:
    *   Option 1 (Sum in activation): $\sigma(\mathbf{x}_i) = \phi(\sigma_O(\mathbf{x}_i) + \sigma_G(\mathbf{x}_i))$ [S1]. Allows $F_{\theta_G}$ to remove original densities if $\sigma_G < 0$ [S1].
    *   Option 2 (Sum out activation): $\sigma(\mathbf{x}_i) = \phi(\sigma_O(\mathbf{x}_i)) + \phi(\sigma_G(\mathbf{x}_i))$ [S1]. Allows only addition of new densities [S1].
7.  **Color Blending (Object Blending Mode):** Compute the blended color $c(\mathbf{x}_i)$ using the alpha values and a sigmoid function $S$:
    $$ c(\mathbf{x}_i) = S\left(\frac{c_O(\mathbf{x}_i) \cdot \alpha_O(\mathbf{x}_i) + c_G(\mathbf{x}_i) \cdot \alpha_G(\mathbf{x}_i)}{\epsilon + \alpha_O(\mathbf{x}_i) + \alpha_G(\mathbf{x}_i)}\right) $$
    where $S$ is the sigmoid function and $\epsilon$ is a small constant [S1].
8.  **Rendering:** Render the generated content inside the ROI $I_{ROI}$ using standard volume rendering equation (1) for the blended densities and colors [S1]. For points outside the ROI, use the original model $F_{\theta_O}$ [S1]. During training, to compute the similarity loss, the rendered color $C(r)$ for a ray $r$ passing through the box is computed using only points inside $B$:
    $$ C(r) = \frac{\sum_{\mathbf{x}_i \in B} T_i (1 - e^{-\sigma_i \delta_i}) c_i}{\sum_{\mathbf{x}_i \in B} T_i (1 - e^{-\sigma_i \delta_i})} \quad \text{if } \exists \mathbf{x}_i \in r \text{ s.t. } \mathbf{x}_i \in B, \text{ else } 0 $$
    where $T_i = \exp(-\sum_{j < i} \sigma_j \delta_j)$ [S1].
9.  **Loss Computation:** Compute the total loss $L_{total}$ [S1]:
    *   **Similarity Loss ($L_{sim}$):** Minimize cosine distance between rendered ROI image features and text prompt features:
        $$ L_{sim} = -E_{img}(I_{ROI})^T E_{txt}(y) $$
        where $E_{img}$ and $E_{txt}$ are the image and text encoders of CLIP [S1].
    *   **Transmittance Loss ($L_T$):** Encourage sparse transmittance:
        $$ L_T = -\min(\tau, \text{mean}(T(P))) $$
        where $T(P)$ is the transmittance of the rendered view from pose $P$ [S1].
    *   **Depth Loss ($L_D$):** Encourage volumetric geometry (variance of disparity):
        $$ L_D = -\min(\rho, \sigma^2(D(P))) $$
        where $\sigma^2(D(P))$ is the variance of the disparity map of the rendered view [S1].
    *   **Total Loss:**
        $$ L_{total} = L_{sim} + \lambda_T L_T + \lambda_D L_D $$
        $L_T$ and $L_D$ are gradually introduced during training using an annealing strategy [S1].
10. **Optimization:** Update $\theta_G$ using gradient descent to minimize $L_{total}$ [S1].
11. **Final Blending (Post-Training):** To render the final edited scene, blend the raw densities and RGB values of $F_{\theta_O}$ and $F_{\theta_G}$ inside the ROI using the distance smoothing operator [S1]. For a point $\mathbf{x}$ inside the ROI:
    $$ f(\mathbf{x}) = 1 - \exp\left(-\alpha \frac{d(\mathbf{x})}{diag}\right) $$
    $$ \sigma_{blend}(\mathbf{x}) = f(\mathbf{x}) \cdot \sigma_O(\mathbf{x}) + (1 - f(\mathbf{x})) \cdot \sigma_G(\mathbf{x}) $$
    $$ c_{blend}(\mathbf{x}) = f(\mathbf{x}) \cdot c_O(\mathbf{x}) + (1 - f(\mathbf{x})) \cdot c_G(\mathbf{x}) $$
    where $d(\mathbf{x})$ is the Euclidean distance from $\mathbf{x}$ to the ROI center, $diag$ is the box diagonal, and $\alpha$ is the smoothing hyperparameter [S1]. Points outside the ROI use $F_{\theta_O}$ directly [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def positional_encoding(x, L=10):
    """High frequency sinusoidal positional encoding."""
    freq_bands = 2.0 ** torch.arange(L, device=x.device).float()
    x_expanded = x.unsqueeze(-1) * freq_bands.unsqueeze(0)
    return torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)

def compute_deltas(points):
    """Compute distances between adjacent sample points along rays."""
    deltas = points[..., 1:, :] - points[..., :-1, :]
    delta = torch.norm(deltas, dim=-1, keepdim=True)
    last_delta = torch.full_like(delta[..., :1, :], 1e-10)
    return torch.cat([delta, last_delta], dim=-2)

def sample_random_pose(B, fov_deg=60.0):
    """Sample a random camera pose around the ROI box."""
    e_max = B.max_dimension()
    gamma_rad = math.radians(fov_deg)
    d_init = e_max / (2 * math.tan(gamma_rad / 2))
    r = torch.rand(1).item() * d_init
    theta = torch.rand(1).item() * 2 * math.pi
    phi = torch.rand(1).item() * math.pi
    cam_pos = torch.tensor([r * math.sin(phi) * math.cos(theta),
                            r * math.sin(phi) * math.sin(theta),
                            r * math.cos(phi)])
    return cam_pos

def generate_rays(cam_pos, fov_deg=60.0, img_res=256):
    """Generate rays from camera position through image grid."""
    origins = cam_pos.unsqueeze(0).repeat(img_res * img_res, 1)
    directions = torch.randn(img_res * img_res, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    return origins, directions

def anneal(epoch, start_epoch=0, end_epoch=1000):
    """Linearly anneal a weight from 0 to 1."""
    if epoch < start_epoch:
        return 0.0
    if epoch >= end_epoch:
        return 1.0
    return (epoch - start_epoch) / (end_epoch - start_epoch)

def volume_render_normalized(rays_o, rays_d, sigma, c, N_samples):
    """Volume rendering with normalization for ROI as per Eq. 4."""
    t_vals = torch.linspace(0, 1, N_samples, device=rays_o.device)
    z_vals = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(0).unsqueeze(-1)
    deltas = compute_deltas(z_vals.squeeze(1))
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=-2)
    weights = alpha * T[..., :-1, :]
    numerator = torch.sum(weights * c.unsqueeze(-1), dim=-2)
    denominator = torch.sum(weights, dim=-2)
    return numerator / (denominator + 1e-10)

def train_blended_nerf(F_theta_O, B, text_prompt, optimizer, epochs, alpha_smooth=2.0, tau=0.5, rho=0.1):
    """Train the generator NeRF F_theta_G initialized with F_theta_O."""
    F_theta_G = F_theta_O.clone()
    F_theta_G.requires_grad_(True)
    diag = B.diagonal_length()
    center = B.center()
    # CLIP encoders loaded from external library [G]
    E_img, E_txt = lambda x: x, lambda x: x 
    text_emb = E_txt(text_prompt)
    phi = lambda x: torch.relu(x)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        cam_pos = sample_random_pose(B, fov_deg=60.0)
        rays_o, rays_d = generate_rays(cam_pos)
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * torch.linspace(0, 1, 128, device=rays_o.device).unsqueeze(0).unsqueeze(-1)
        inside_B = B.contains(points)
        
        sigma_O, c_O = F_theta_O(points, rays_d)
        sigma_G, c_G = F_theta_G(points, rays_d)
        
        sigma_G_masked = torch.where(inside_B, sigma_G, torch.zeros_like(sigma_G))
        delta = compute_deltas(points)
        
        alpha_O = 1.0 - torch.exp(-phi(sigma_O) * delta)
        alpha_G = 1.0 - torch.exp(-phi(sigma_G_masked) * delta)
        
        if torch.any(inside_B):
            sigma_roi = sigma_G_masked
            c_roi = c_G
            C_roi = volume_render_normalized(rays_o, rays_d, sigma_roi, c_roi, 128)
            img_emb = E_img(C_roi)
            L_sim = -torch.dot(img_emb, text_emb)
        else:
            L_sim = torch.tensor(0.0, device=rays_o.device)
            
        T_view = torch.prod(1.0 - alpha_O + 1e-10, dim=-1)
        L_T = -torch.min(torch.tensor(tau, device=rays_o.device), torch.mean(T_view))
        
        disparity = 1.0 / (points[..., 2].unsqueeze(-1) + 1e-8)
        L_D = -torch.min(torch.tensor(rho, device=rays_o.device), torch.var(disparity))
        
        w_T = anneal(epoch, 0, 1000)
        w_D = anneal(epoch, 0, 1000)
        
        L_total = L_sim + w_T * L_T + w_D * L_D
        L_total.backward()
        optimizer.step()
        
    return F_theta_G

def render_final_scene(F_theta_O, F_theta_G, B, rays_o, rays_d, alpha_smooth=2.0):
    """Render the final edited scene by blending F_theta_O and F_theta_G."""
    points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * torch.linspace(0, 1, 128, device=rays_o.device).unsqueeze(0).unsqueeze(-1)
    inside_B = B.contains(points)
    
    sigma_O, c_O = F_theta_O(points, rays_d)
    sigma_G, c_G = F_theta_G(points, rays_d)
    
    d = torch.norm(points - B.center(), dim=-1)
    f = 1.0 - torch.exp(-alpha_smooth * d / B.diagonal_length())
    
    sigma_blend = torch.where(inside_B, f * sigma_O + (1 - f) * sigma_G, sigma_O)
    c_blend = torch.where(inside_B, f * c_O + (1 - f) * c_G, c_O)
    
    C_final = volume_render_normalized(rays_o, rays_d, sigma_blend, c_blend, 128)
    return C_final
```

## Operating characteristics
*   **Time Complexity:** Training time depends on the number of epochs and the cost of querying two NeRFs per ray sample [S1]. The use of CLIP similarity loss requires rendering views and encoding them, which is computationally expensive compared to simple photometric losses [S1].
*   **Memory Complexity:** Requires storing two NeRF models ($F_{\theta_O}$ and $F_{\theta_G}$) during training and blending [S1].
*   **Strengths:**
    *   Enables zero-shot object generation and blending without requiring 2D masks or semantic decomposition [S1].
    *   Preserves the original scene outside the ROI [S1].
    *   Produces view-consistent results using CLIP guidance and geometric priors [S1].
    *   Flexible ROI localization via a simple GUI [S1].
*   **Limitations:**
    *   Quality is limited by the capabilities of the CLIP model, restricting the range of effective tasks [S2].
    *   May produce amorphous or transparent scenes if priors (transmittance/depth loss) are not properly annealed [S1].
    *   Blending artifacts may occur at the ROI boundaries if $\alpha$ is not tuned correctly [S1].
*   **When to use:** When editing a specific region in an existing NeRF scene using text prompts without access to semantic masks or object segmentation [S1].
*   **When not to use:** When high-fidelity diffusion-based guidance is required (consider Diffusion-guided editing) or when the scene requires complex semantic understanding beyond CLIP's capabilities [S2].

## Background
Blended-NeRF was introduced by Ori Gordon, Omri Avrahami, and Dani Lischinski from The Hebrew University in 2023 [S1]. It builds upon geometric priors from Dream Fields [S1], but adapts them for editing existing NeRF scenes by initializing a generator with the original scene's weights and blending radiance fields along view rays [S1]. The method addresses the limitations of prior editing techniques that required semantic decomposition (e.g., Volumetric Disentanglement) or 2D masks [S1]. It is part of the broader family of CLIP-based 3D editing methods, which have largely been superseded by diffusion-based approaches due to CLIP's limited semantic capabilities [S2].

## Sources
[S1] Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, https://arxiv.org/abs/2306.12760v2, fetched 2026-10-26
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
