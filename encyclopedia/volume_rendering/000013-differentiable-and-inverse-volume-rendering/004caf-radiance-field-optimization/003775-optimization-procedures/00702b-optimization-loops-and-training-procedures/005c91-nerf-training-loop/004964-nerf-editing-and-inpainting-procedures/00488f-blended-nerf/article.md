# Blended-NeRF

Also called: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, Blending-NeRF

## Overview
Blended-NeRF is a framework for editing a specific region of interest (ROI) in an existing Neural Radiance Field (NeRF) scene based on text prompts and a user-defined 3D ROI box [S1]. It solves the problem of local 3D editing by synthesizing a new object inside the ROI and blending it seamlessly with the original scene using volumetric blending, without requiring semantic decomposition or 2D masks [S1]. Unlike methods that synthesize objects from scratch (e.g., Dream Fields) or require complex segmentation masks (e.g., Volumetric Disentanglement), Blended-NeRF initializes a generator NeRF with the original scene's weights and blends the radiance fields of the original and generator models along view rays [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model $F_{\theta_O}$ representing the original scene $x_o$, a 3D bounding box $B$ defining the ROI, and a text prompt $y$ [S1].
*   **Output:** An edited NeRF model $F_{\theta_E}$ (implicitly defined by the blending of $F_{\theta_O}$ and $F_{\theta_G}$) that renders the scene with the new object in $B$ while preserving the rest of the scene [S1].

**Data Structures:**
*   **NeRF Model ($F_\theta$):** A Multi-Layer Perceptron (MLP) mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ to volume density $\sigma$ and color $\mathbf{c}$ [S1].
*   **Positional Encoding:** Inputs are embedded using high-frequency sinusoidal positional encoding $\gamma(\mathbf{x}) = [\cos(2^l \mathbf{x}), \sin(2^l \mathbf{x})]_{l=0}^{L-1}$ [S1].
*   **ROI Box ($B$):** A 3D axis-aligned or oriented box localized within the scene. The center of the box is computed during training for distance calculations [S1].
*   **Language-Image Model:** A pretrained model (e.g., CLIP) with image encoder $E_{img}$ and text encoder $E_{txt}$ [S1].

**Parameters:**
*   $\alpha$: Hyperparameter for distance smoothing blending. Controls the weight given to the original scene vs. the edited scene based on distance from the ROI center. $\alpha=0$ gives all weight to the edited scene; higher values give more attention to the original scene [S1]. Typical values: 0, 0.5, 2, 4, 10 [S1].
*   $\lambda_T, \lambda_D$: Weights for transmittance and depth losses [S1].
*   $\tau$: Max transmittance threshold for $L_T$ [S1].
*   $\rho$: Max variance threshold for $L_D$ [S1].
*   $\epsilon$: Small constant for numerical stability in blending [S1].
*   $\gamma$: Camera Field of View (FOV) [S1].
*   $e_{max}$: Maximum dimension of the ROI box [S1].

**Numbered Steps:**

1.  **Initialization:** Initialize a generator NeRF model $F_{\theta_G}$ with the weights of the original scene model $F_{\theta_O}$ [S1].
2.  **ROI Localization:** Localize the 3D box $B$ inside the scene using a GUI that renders the original NeRF and uses the depth map for 3D understanding [S1]. Compute the center of the box [S1].
3.  **Pose Sampling:** For each training iteration, sample a random camera pose around the scene. The initial distance $d$ from the ROI is calculated as $d = \frac{e_{max}}{2 \tan(\gamma/2)}$, where $e_{max}$ is the max box dimension and $\gamma$ is the camera FOV. Randomly sample the radius $r$ around this value $d$ [S1].
4.  **Ray Casting and Sampling:** Cast rays $r$ from the sampled camera pose. Sample points $\mathbf{x}_i$ along the rays.
    *   If a point $\mathbf{x}_i$ is inside the box $B$, query both $F_{\theta_O}$ and $F_{\theta_G}$ to get densities $\sigma_O, \sigma_G$ and colors $c_O, c_G$ [S1].
    *   If a point $\mathbf{x}_i$ is outside the box $B$, set density to zero for the generator model during training (or use $F_{\theta_O}$ directly for rendering the final scene) [S1].
5.  **Blending Mode Selection:** Choose between "Object Insertion/Replacement" or "Object Blending" [S1].
    *   **Object Insertion/Replacement:** During training, consider only the radiance field of $F_{\theta_G}$ inside the ROI. After training, blend using distance smoothing [S1].
    *   **Object Blending:** Query both $F_{\theta_O}$ and $F_{\theta_G}$ inside the box. Compute alpha values for each model:
        $$ \alpha_O(\mathbf{x}_i) = 1 - \exp(\phi(\sigma_O(\mathbf{x}_i)) \cdot \delta_i) $$
        $$ \alpha_G(\mathbf{x}_i) = 1 - \exp(\phi(\sigma_G(\mathbf{x}_i)) \cdot \delta_i) $$
        where $\phi$ is a non-negative activation function (e.g., ReLU) and $\delta_i$ is the distance between adjacent samples [S1].
6.  **Density Blending (Object Blending Mode):** Combine densities from both models. Two options are provided [S1]:
    *   Option 1 (Sum in activation): $\sigma(\mathbf{x}_i) = \phi(\sigma_O(\mathbf{x}_i) + \sigma_G(\mathbf{x}_i))$. Allows $F_{\theta_G}$ to remove original densities if $\sigma_G < 0$ [S1].
    *   Option 2 (Sum out activation): $\sigma(\mathbf{x}_i) = \phi(\sigma_O(\mathbf{x}_i)) + \phi(\sigma_G(\mathbf{x}_i))$. Allows only addition of new densities [S1].
7.  **Color Blending (Object Blending Mode):** Compute the blended color $c(\mathbf{x}_i)$ using the alpha values and a sigmoid function $S$:
    $$ c(\mathbf{x}_i) = S\left(\frac{c_O(\mathbf{x}_i) \cdot \alpha_O(\mathbf{x}_i) + c_G(\mathbf{x}_i) \cdot \alpha_G(\mathbf{x}_i)}{\epsilon + \alpha_O(\mathbf{x}_i) + \alpha_G(\mathbf{x}_i)}\right) $$
    where $S$ is the sigmoid function and $\epsilon$ is a small constant [S1].
8.  **Rendering:** Render the generated content inside the ROI $I_{ROI}$ using standard volume rendering equation (1) for the blended densities and colors [S1]. For points outside the ROI, use the original model $F_{\theta_O}$ [S1].
    *   Note: During training, to compute the similarity loss, the rendered color $C(r)$ for a ray $r$ passing through the box is computed using only points inside $B$:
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
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, L=10):
    """High frequency sinusoidal positional encoding."""
    # x shape: (..., 3)
    # Output shape: (..., 3 * 2 * L)
    freq_bands = 2.0 ** torch.arange(L, device=x.device).float()
    x_expanded = x.unsqueeze(-1) * freq_bands.unsqueeze(0)
    encoded = torch.cat([torch.sin(x_expanded), torch.cos(x_expanded)], dim=-1)
    return encoded

def volume_render(rays_o, rays_d, sigma, c, N_samples):
    """
    Standard volume rendering.
    rays_o: (..., 3) origin
    rays_d: (..., 3) direction
    sigma: (..., N_samples) density
    c: (..., N_samples, 3) color
    """
    # Calculate sample positions
    t_vals = torch.linspace(0, 1, N_samples, device=rays_o.device)
    z_vals = rays_o + rays_d * t_vals.unsqueeze(-1) # (..., N_samples, 3)
    
    # Calculate distances between samples
    delta = torch.diff(z_vals, dim=-2, append=torch.zeros_like(z_vals[..., -1:, :]))
    delta = delta.norm(dim=-1, keepdim=True) # (..., N_samples, 1)
    
    # Transmittance
    alpha = 1.0 - torch.exp(-sigma * delta)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=-2)
    weights = alpha * T[..., :-1, :] # (..., N_samples, 1)
    
    # Rendered color
    C = torch.sum(weights * c.unsqueeze(-1), dim=-2) # (..., 3)
    return C

def blend_colors(c_o, c_g, alpha_o, alpha_g, epsilon=1e-8):
    """Blend colors using alpha compositing and sigmoid."""
    numerator = c_o * alpha_o + c_g * alpha_g
    denominator = epsilon + alpha_o + alpha_g
    blended = numerator / denominator
    return torch.sigmoid(blended)

def distance_smoothing_factor(d, diag, alpha):
    """Compute blending weight based on distance from ROI center."""
    return 1.0 - torch.exp(-alpha * d / diag)

def train_blended_nerf(F_theta_O, B, text_prompt, optimizer, epochs, alpha_smooth=2.0):
    """
    Train the generator NeRF F_theta_G initialized with F_theta_O.
    """
    # Initialize Generator with Original weights
    F_theta_G = F_theta_O.clone() # Assuming copy semantics
    F_theta_G.requires_grad_(True)
    
    # Precompute box diagonal
    diag = B.diagonal_length()
    center = B.center()
    
    # Load CLIP encoders
    E_img, E_txt = load_clip_encoders()
    text_emb = E_txt(text_prompt)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Sample random camera pose
        pose = sample_random_pose(B, fov=60.0)
        rays_o, rays_d = generate_rays(pose)
        
        # Sample points along rays
        # Assume we sample N points per ray
        points = sample_points_along_rays(rays_o, rays_d, N=128)
        
        # Determine mask for ROI
        inside_B = B.contains(points)
        
        # Query Original NeRF
        sigma_O, c_O = F_theta_O(points, rays_d)
        
        # Query Generator NeRF
        sigma_G, c_G = F_theta_G(points, rays_d)
        
        # Apply training mask: set generator density to 0 outside ROI
        sigma_G_masked = torch.where(inside_B, sigma_G, torch.zeros_like(sigma_G))
        
        # Compute Alpha for Original
        # Delta calculation omitted for brevity, assume delta is computed from points
        delta = compute_delta(points)
        phi = lambda x: torch.relu(x) # Non-negative activation
        alpha_O = 1.0 - torch.exp(-phi(sigma_O) * delta)
        
        # Compute Alpha for Generator (masked)
        alpha_G = 1.0 - torch.exp(-phi(sigma_G_masked) * delta)
        
        # Render ROI content for Similarity Loss
        # Only consider points inside B
        if torch.any(inside_B):
            # Use blended or masked densities/colors for rendering inside ROI
            # For similarity loss, we typically render the generated content
            # Using Option 2 (Sum out activation) or just Generator if Insertion mode
            sigma_roi = sigma_G_masked
            c_roi = c_G
            
            # Render
            C_roi = volume_render(rays_o, rays_d, sigma_roi, c_roi, N=128)
            
            # Similarity Loss
            img_emb = E_img(C_roi)
            L_sim = -torch.dot(img_emb, text_emb)
        else:
            L_sim = torch.tensor(0.0)
            
        # Transmittance Loss
        # Compute transmittance for the view
        T_view = torch.prod(1.0 - alpha_O + 1e-10, dim=-1) # Approximate
        L_T = -torch.min(torch.tensor(0.5), torch.mean(T_view))
        
        # Depth Loss
        # Compute disparity map variance
        disparity = 1.0 / (points[..., 2] + 1e-8) # Simplified depth
        L_D = -torch.min(torch.tensor(0.1), torch.var(disparity))
        
        # Annealing weights (simplified)
        w_T = anneal(epoch, start=0, end=1000)
        w_D = anneal(epoch, start=0, end=1000)
        
        L_total = L_sim + w_T * L_T + w_D * L_D
        
        L_total.backward()
        optimizer.step()
        
    return F_theta_G

def render_final_scene(F_theta_O, F_theta_G, B, rays_o, rays_d, alpha_smooth=2.0):
    """
    Render the final edited scene by blending F_theta_O and F_theta_G.
    """
    points = sample_points_along_rays(rays_o, rays_d, N=128)
    inside_B = B.contains(points)
    
    # Query both models
    sigma_O, c_O = F_theta_O(points, rays_d)
    sigma_G, c_G = F_theta_G(points, rays_d)
    
    # Distance smoothing
    d = torch.norm(points - B.center(), dim=-1)
    f = distance_smoothing_factor(d, B.diagonal_length(), alpha_smooth)
    
    # Blend densities and colors inside ROI
    sigma_blend = torch.where(inside_B, 
                              f * sigma_O + (1 - f) * sigma_G, 
                              sigma_O)
    c_blend = torch.where(inside_B, 
                          f * c_O + (1 - f) * c_G, 
                          c_O)
                          
    # Render
    C_final = volume_render(rays_o, rays_d, sigma_blend, c_blend, N=128)
    return C_final
```

## Operating characteristics
*   **Time Complexity:** Training time depends on the number of epochs and the cost of querying two NeRFs per ray sample. The use of CLIP similarity loss requires rendering views and encoding them, which is computationally expensive compared to simple photometric losses.
*   **Memory Complexity:** Requires storing two NeRF models ($F_{\theta_O}$ and $F_{\theta_G}$) during training and blending.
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
Blended-NeRF was introduced by Ori Gordon, Omri Avrahami, and Dani Lischinski from The Hebrew University in 2023 [S1]. It builds upon the principles of Dream Fields, which used CLIP similarity loss and geometric priors for 3D generation, but adapts them for editing existing NeRF scenes [S1]. The method addresses the limitations of prior editing techniques that required semantic decomposition (e.g., Volumetric Disentanglement) or 2D masks [S1]. It is part of the broader family of CLIP-based 3D editing methods, which have largely been superseded by diffusion-based approaches due to CLIP's limited semantic capabilities [S2].

## Sources
[S1] Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, https://arxiv.org/abs/2306.12760v2, fetched 2026-10-26
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
