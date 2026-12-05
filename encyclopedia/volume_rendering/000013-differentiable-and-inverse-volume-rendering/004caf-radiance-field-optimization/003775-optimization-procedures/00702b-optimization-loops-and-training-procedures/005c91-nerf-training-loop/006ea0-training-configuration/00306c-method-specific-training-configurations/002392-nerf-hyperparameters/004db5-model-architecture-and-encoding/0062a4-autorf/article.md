# AutoRF

Also called: AutoDecoder, AutoRF AutoDecoder, Learning 3D Object Radiance Fields from Single View Observations

## Overview
AutoRF is a method for learning 3D object radiance fields from a single view observation without prior geometry knowledge (e.g., CAD models) [S1]. It disentangles object representation into shape and appearance components using a normalized, object-centric encoding conditioned on 3D bounding boxes and 2D masks [S1]. Unlike multi-view methods such as [PixelNeRF](14964-suds.md) which assume access to at least a second view, AutoRF operates strictly on single images, leveraging panoptic segmentation and 3D detection to supervise the implicit field [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A single RGB image $I$ of an object instance.
*   **Auxiliary Inputs:** A 3D bounding box $\beta$ (from a detector) and an occupancy mask $Y$ (from panoptic segmentation) derived from $I$.
*   **Output:** A radiance field representation defined by a density network $\sigma$ and an appearance network $\xi$, capable of rendering novel views of the object.

**Data Structures and Layouts**
1.  **Normalized Object Coordinate Space (NOCS) $O$:** A centered unit cube defined as $O := [-1/2, 1/2]^3$ [S1].
2.  **Occupancy Mask $Y$:** A 2D mask where each pixel $u$ has a label $Y_u \in \{+1, 0, -1\}$ [S1]:
    *   $+1$: Foreground (pixels belonging to the object instance mask).
    *   $-1$: Background (pixels belonging to semantic categories not supposed to occlude the object, e.g., sky, road).
    *   $0$: Unknown (pixels where occlusion cannot be determined).
3.  **Object-Centric Camera $\gamma$:** Maps pixels $u$ to unit-speed rays $\gamma_u$ in NOCS. Derived by remapping the camera ray $\rho_u$ from camera space to NOCS using the bounding box $\beta$. $\gamma_u$ is a unit-speed reparametrization of $\beta \circ \rho_u$ [S1].

**Method Steps**

1.  **Pre-processing:**
    *   Run a pre-trained 3D object detector and panoptic segmentation on image $I$ to extract the 3D bounding box $\beta$ and instance mask for each object [S1].
    *   Produce a masked 2D image $I$ fitting a fixed input resolution. Rescale the input image to a maximum of 320px in each dimension while preserving the aspect ratio [S1].
    *   Compute the Occupancy Mask $Y$ based on the instance mask and semantic categories [S1].

2.  **Encoding:**
    *   Feed image $I$ into the Shape and Appearance Encoder $\Phi_E$ (a CNN feature extractor with two parallel heads) to produce a shape code $\phi_S$ and an appearance code $\phi_A$ [S1].
    *   Implementation: $\Phi_E$ uses a ResNet34 backbone with InstanceNorm layers. The first four layers are shared; the following two are replicated for separate heads. For a $3 \times H \times W$ input, the feature map shape for each head is $256 \times H/16 \times W/16$. Adaptive max pooling yields codes of dimension 128: $(\phi_S, \phi_A) := \Phi_E(I)$ [S1].

3.  **Shape Decoding:**
    *   Feed shape code $\phi_S$ into the Shape Decoder $\Psi_S$ to produce the occupancy network $\sigma$ [S1].
    *   $\sigma := \Psi_S(\phi_S)$. The network $\sigma: O \to \mathbb{R}^+$ outputs density for a 3D point $x \in O$ [S1].
    *   Implementation: $\Psi_S$ is an MLP made of 5 ResNet blocks with hidden dimension 128. At each layer, the previous feature map and the positional encoding of query points are fed. A linear layer matches the positional encoding dimensionality to the MLP hidden dimensions. Output is aggregated with intermediate feature maps via per-channel mean pooling [S1].

4.  **Appearance Decoding:**
    *   Feed shape code $\phi_S$ and appearance code $\phi_A$ into the Appearance Decoder $\Psi_A$ to produce the appearance network $\xi$ [S1].
    *   $\xi := \Psi_A(\phi_A, \phi_S)$. The network $\xi: O \times S^2 \to \mathbb{R}^3$ outputs RGB color for point $x \in O$ and viewing direction $d \in S^2$ [S1].
    *   Implementation: $\Psi_A$ is an MLP of 5 ResNet blocks with hidden dimension 128. Intermediate features are aggregated with positional encodings by mean pooling. On the third layer, the output of the corresponding layer of the shape encoder is passed to incorporate estimated shape information. On the final two layers, the view direction (encoded as a 3-dimensional vector) is passed to account for view-dependent effects [S1].

5.  **Volume Rendering:**
    *   Compute the color $C(\gamma_u)$ by integrating along the ray $\gamma_u$ within the time window $[a_u, b_u]$ where the ray intersects the object space $O$ [S1]:
        $$ C(\gamma_u) = \int_{a_u}^{b_u} \dot{\alpha}_t(\gamma_u, \sigma) \xi(\gamma_u(t), d_u) dt $$
    *   Here, $d_u$ is the unit velocity of $\gamma_u$. $\dot{\alpha}_t$ is the time derivative of the accumulated transmittance $\alpha_t$ [S1]:
        $$ \alpha_t(\gamma_u, \sigma) := \exp\left(-\int_{a_u}^{t} \sigma(\gamma_u(s)) ds\right) $$
    *   The integral is solved with a quadrature rule by leveraging 64 uniformly sampled points along the ray [S1].

6.  **Loss Computation:**
    *   **Photometric Loss $L_{RGB}$:** Mean squared error between input image pixel $I_u$ and rendered color $V(\gamma_u|\sigma, \xi)$ for foreground pixels $u$ where $Y_u = +1$ and $\gamma_u$ intersects $O$ [S1]:
        $$ L_{RGB}(\Theta|\Omega) := \frac{1}{|W_{RGB}|} \sum_{u \in W_{RGB}} \| I_u - V(\gamma_u|\sigma, \xi) \|^2 $$
    *   **Occupancy Loss $L_{OCC}$:** Supervises the accumulated transmittance $\alpha(\gamma_u, \sigma)$ using the occupancy mask $Y$ for pixels where $Y_u \neq 0$ and rays intersect $O$ [S1]:
        $$ L_{OCC}(\Theta|\Omega) := -\frac{1}{|W_{OCC}|} \sum_{u \in W_{OCC}} \left[ \frac{Y_u}{2} \log\left(\frac{1}{2} - \alpha(\gamma_u, \sigma)\right) + \frac{1}{2} \log\left(\frac{1}{2} + \alpha(\gamma_u, \sigma)\right) \right] $$
        *Note: The source text contains a typo in the formula representation ('log Yu ( 2 − α...)'), but the context implies a classification loss on $\alpha$ weighted by $Y_u$ [S1].*
    *   **Final Loss:**
        $$ L(\Theta|\Omega) = L_{RGB}(\Theta|\Omega) + \lambda L_{OCC}(\Theta|\Omega) $$
        where $\lambda \ge 0$ is a hyperparameter [S1].

7.  **Training Optimization:**
    *   Train with batch size 1. Use the Adam optimizer with a learning rate of $10^{-5}$ [S1].
    *   Render resolution: $80 \times 120$ pixels.
    *   Sample 1024 random rays per image.

8.  **Test-Time Optimization:**
    *   Refine the output by optimizing the loss $L$ with respect to $\phi_S$, $\phi_A$, and the 3D bounding box $\beta$ [S1].
    *   Initialize with encoder output and detector box.
    *   Use Adam optimizer with learning rates: $\phi_S$ (0.05), $\phi_A$ (0.02), and camera position (0.02) for 32 iterations [S1].
    *   In monocular settings, keep the bounding box size fixed to the detector's regression and optimize only pose (rotation and translation) to avoid scale-depth ambiguity [S1].
    *   Render resolution: $64 \times 64$ pixels [S1].

9.  **Explicit Meshing (Post-processing):**
    *   Render depth and color from multiple views using AutoRF, positioning cameras facing the object center.
    *   Apply TSDF-fusion on the resulting pairs of depth and color images to create a 3D mesh [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class AutoRF:
    def __init__(self, lambda_occ=1.0):
        """
        Initialize AutoRF model.
        lambda_occ: Weight for occupancy loss.
        """
        self.lambda_occ = lambda_occ
        # Encoder: ResNet34 backbone with InstanceNorm
        self.encoder = ShapeAppearanceEncoder()
        # Decoders
        self.shape_decoder = ShapeDecoder()
        self.appearance_decoder = AppearanceDecoder()
        # Optimizers
        self.opt_params = list(self.encoder.parameters()) + \
                          list(self.shape_decoder.parameters()) + \
                          list(self.appearance_decoder.parameters())
        self.optimizer = torch.optim.Adam(self.opt_params, lr=1e-5)

    def encode(self, image):
        """
        Encode image into shape and appearance codes.
        Args:
            image: Tensor of shape (3, H, W), max dimension 320px.
        Returns:
            phi_S: Shape code (128,)
            phi_A: Appearance code (128,)
        """
        # Preprocessing: Rescale to max 320px preserving aspect ratio
        image = preprocess_image(image)
        # Encoder forward pass
        phi_S, phi_A = self.encoder(image)
        return phi_S, phi_A

    def decode(self, phi_S, phi_A, query_points, view_directions):
        """
        Decode codes into density and color.
        Args:
            phi_S: Shape code (128,)
            phi_A: Appearance code (128,)
            query_points: 3D points in NOCS, shape (N, 3)
            view_directions: View directions, shape (N, 3)
        Returns:
            sigma: Density values, shape (N,)
            color: RGB color values, shape (N, 3)
        """
        # Shape decoding
        sigma = self.shape_decoder(phi_S, query_points)
        # Appearance decoding
        color = self.appearance_decoder(phi_S, phi_A, query_points, view_directions)
        return sigma, color

    def render_ray(self, phi_S, phi_A, ray_origin, ray_direction, num_samples=64):
        """
        Render a single ray using volumetric rendering.
        Args:
            phi_S: Shape code
            phi_A: Appearance code
            ray_origin: Origin of the ray in NOCS
            ray_direction: Direction of the ray in NOCS
            num_samples: Number of uniform samples along the ray
        Returns:
            color: Rendered RGB color
            alpha: Accumulated transmittance
        """
        # Determine intersection interval [a_u, b_u] with unit cube O
        a, b = compute_intersection(ray_origin, ray_direction)
        
        # Uniform sampling
        t = torch.linspace(a, b, num_samples)
        points = ray_origin + t.unsqueeze(1) * ray_direction
        
        # Get density and color
        sigma, color = self.decode(phi_S, phi_A, points, ray_direction)
        
        # Compute transmittance and alpha derivative
        # alpha_t = exp(-integral(sigma))
        # dt = step size
        dt = (b - a) / num_samples
        alpha_t = torch.exp(-torch.cumsum(sigma * dt, dim=0))
        alpha_dot = sigma * alpha_t # Derivative of transmittance
        
        # Volume rendering integral
        # C = integral(alpha_dot * color)
        weights = alpha_dot * dt
        rendered_color = torch.sum(weights * color, dim=0)
        
        # Final transmittance (alpha at end of ray)
        final_alpha = alpha_t[-1]
        
        return rendered_color, final_alpha

    def compute_loss(self, phi_S, phi_A, rays, image, occupancy_mask):
        """
        Compute photometric and occupancy losses.
        Args:
            rays: List of (origin, direction) for foreground/background pixels
            image: Ground truth image crop
            occupancy_mask: Mask Y with values +1, -1, 0
        Returns:
            loss: Total loss value
        """
        rendered_colors = []
        alphas = []
        valid_indices = []
        
        for i, (origin, direction) in enumerate(rays):
            color, alpha = self.render_ray(phi_S, phi_A, origin, direction)
            rendered_colors.append(color)
            alphas.append(alpha)
            # Only consider pixels where Y != 0 for occupancy, Y=+1 for photometric
            if occupancy_mask[i] != 0:
                valid_indices.append(i)
                
        rendered_colors = torch.stack(rendered_colors)
        alphas = torch.stack(alphas)
        
        # Photometric Loss (Foreground only: Y=+1)
        fg_mask = occupancy_mask == 1
        if torch.any(fg_mask):
            fg_colors = rendered_colors[fg_mask]
            fg_gt = image[fg_mask] # Corresponding GT pixels
            l_rgb = torch.mean((fg_colors - fg_gt) ** 2)
        else:
            l_rgb = torch.tensor(0.0)
            
        # Occupancy Loss (Foreground and Background: Y!=0)
        occ_mask = occupancy_mask != 0
        if torch.any(occ_mask):
            occ_alphas = alphas[occ_mask]
            occ_labels = occupancy_mask[occ_mask] # +1 or -1
            
            # Formula: -1/|W| * sum [ Y/2 * log(1/2 - alpha) + 1/2 * log(1/2 + alpha) ]
            # Note: Source formula has typo, interpreted as classification on alpha
            term1 = (occ_labels / 2.0) * torch.log(0.5 - occ_alphas + 1e-8)
            term2 = 0.5 * torch.log(0.5 + occ_alphas + 1e-8)
            l_occ = -torch.mean(term1 + term2)
        else:
            l_occ = torch.tensor(0.0)
            
        loss = l_rgb + self.lambda_occ * l_occ
        return loss

    def train_step(self, image, occupancy_mask, rays):
        self.optimizer.zero_grad()
        phi_S, phi_A = self.encode(image)
        loss = self.compute_loss(phi_S, phi_A, rays, image, occupancy_mask)
        loss.backward()
        self.optimizer.step()
        return loss

    def test_time_optimize(self, image, occupancy_mask, rays, num_iters=32):
        """
        Optimize codes and bounding box pose at test time.
        """
        # Initialize codes from encoder
        phi_S, phi_A = self.encode(image)
        phi_S.requires_grad = True
        phi_A.requires_grad = True
        
        # Assume bounding box parameters are accessible and differentiable
        # For simplicity, we optimize codes here. Pose optimization requires 
        # modifying ray origins/directions based on beta.
        
        opt_codes = torch.optim.Adam([phi_S, phi_A], lr=0.05) # Higher LR for codes
        
        for _ in range(num_iters):
            opt_codes.zero_grad()
            loss = self.compute_loss(phi_S, phi_A, rays, image, occupancy_mask)
            loss.backward()
            opt_codes.step()
            
        return phi_S.detach(), phi_A.detach()

class ShapeAppearanceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # ResNet34 backbone with InstanceNorm
        self.backbone = ResNet34InstanceNorm()
        # Shared layers
        self.shared = nn.Sequential(...)
        # Replicated layers for heads
        self.head_shape = nn.Sequential(...)
        self.head_appearance = nn.Sequential(...)
        
    def forward(self, x):
        features = self.backbone(x)
        shared_features = self.shared(features)
        phi_S = self.head_shape(shared_features)
        phi_A = self.head_appearance(shared_features)
        # Adaptive max pooling to get 128-dim vectors
        phi_S = F.adaptive_max_pool1d(phi_S, 1).squeeze()
        phi_A = F.adaptive_max_pool1d(phi_A, 1).squeeze()
        return phi_S, phi_A

class ShapeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 5 ResNet blocks, hidden dim 128
        self.blocks = nn.ModuleList([ResNetBlock(128) for _ in range(5)])
        self.linear = nn.Linear(128, 128) # Match pos encoding dim
        
    def forward(self, phi_S, points):
        # Positional encoding of points
        pos_enc = positional_encoding(points)
        x = phi_S
        for block in self.blocks:
            # Aggregate intermediate features with pos enc by mean pooling
            # Simplified logic:
            x = block(x)
            x = x + self.linear(pos_enc) # Linear match and aggregate
            # Mean pooling aggregation logic implied by source
        return x # Density output

class AppearanceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 5 ResNet blocks, hidden dim 128
        self.blocks = nn.ModuleList([ResNetBlock(128) for _ in range(5)])
        self.linear = nn.Linear(128, 128)
        
    def forward(self, phi_S, phi_A, points, directions):
        pos_enc = positional_encoding(points)
        x = phi_A
        for i, block in enumerate(self.blocks):
            x = block(x)
            # On 3rd layer, incorporate shape info
            if i == 2:
                # phi_S info passed here (simplified)
                pass
            # Aggregate with pos enc
            x = x + self.linear(pos_enc)
            # On final 2 layers, pass view direction
            if i >= 3:
                x = x + directional_encoding(directions)
        # Output RGB
        return x # Color output
```

## Operating characteristics
*   **Time Complexity:** Rendering a $64 \times 64$ image takes approximately 0.23 seconds [S1]. Test-time optimization (32 steps, rendering $32 \times 32$ images) takes approximately 3.3 seconds per object [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** AutoRF outperforms its auto-decoder variant (AutoRF AutoDecoder) on all metrics (PSNR, SSIM, LPIPS, FID) on nuScenes cars [S1]. It converges much faster than the auto-decoder variant because the encoder provides a good initial estimate of the codes in a single shot [S1]. AutoRF produces less fuzzy radiance fields compared to PixelNeRF on the SRN-Chairs dataset [S1].
*   **Scaling:** The method is designed for single-view synthesis and does not explicitly scale to multi-view aggregation in its core definition, though it can be applied per object instance [S1].
*   **Strengths:** Enables 3D object radiance field learning from a single view without prior geometry knowledge; disentangles shape and appearance; fast convergence due to encoder initialization [S1].
*   **Limitations:** Relies on accurate 3D bounding boxes and panoptic segmentation; scale-depth ambiguity in monocular settings requires fixing bounding box size [S1].
*   **When to use:** When only a single view of an object is available and no CAD models or multi-view data exist [S1].
*   **When not:** When multi-view data is available (e.g., use PixelNeRF) or when high-fidelity multi-view consistency is required without test-time optimization [S1].

## Background
AutoRF was introduced by Norman Müller, Andrea Simonelli, Lorenzo Porzi, Samuel Rota Bulò, Matthias Nießner, and Peter Kontschieder in 2022 [S1]. It addresses the challenge of learning compact 3D object representations from real-world images (e.g., nuScenes) where only single views are available during inference, unlike previous methods that assumed access to at least a second view during training [S1]. It is used on the nuScenes dataset (cars) and the SRN-Chairs dataset [S1].

## Sources
[S1] AutoRF: Learning 3D Object Radiance Fields from Single View Observations, https://doi.org/10.1109/cvpr52688.2022.00394, fetched 2026-10-30
