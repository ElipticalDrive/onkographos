# Neural Surface Rendering Training (Eikonal & Boundary Regularization)

Also called: Eikonal and Boundary Regularization for Neural Surfaces, Neural SDF Training with Image Reconstruction and Eikonal Regularization

## Overview
This method trains a neural Signed Distance Function (SDF) to render images matching ground truth RGB while enforcing geometric priors via Eikonal and boundary regularization [S1, S2, unofficial]. It solves the shape-radiance ambiguity and surface smoothing issues common in basic neural volume rendering by ensuring the SDF gradient magnitude is unity and the surface boundary is sharp [S1, S2, unofficial]. Unlike standard MSE-only training which often produces blurry surfaces or incorrect geometry, this approach explicitly constrains the SDF properties, yielding higher geometric accuracy and sharper renderings [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Ground truth RGB images, camera parameters (intrinsics, extrinsics), 3D bounding box (`bounds`), and hyperparameters (learning rate, weights, scheduler settings) [S1, S2, unofficial].
- **Outputs:** Trained neural SDF model (MLP) and associated color prediction network [S1, S2, unofficial].

**Data Structures:**
- **Ray Bundle:** Contains ray origins and directions for each pixel, generated from camera parameters and sampled pixel coordinates [S1, unofficial].
- **Batch:** Contains `image` (H, W, 3) and `camera` object [S1, unofficial].
- **Model:** Consists of `HarmonicEmbedding` mapping 3D coordinates to frequency domain, `MLPWithInputSkips` with two separate MLPs (one for distance, one for color) with skip connections from input embeddings to hidden layers, and `SphereTracingRenderer` for iterative ray stepping [S1, unofficial].

**Numbered Steps:**

1. **Pretraining (Optional):** Pretrain the SDF using the sphere loss method before image training begins [S1, unofficial].
2. **Initialization:** Initialize Adam optimizer and learning rate scheduler [S1, unofficial]. Set weights for Eikonal loss ($\lambda_{\text{eik}}$) and boundary loss ($\lambda_{\text{inter}}$) [S2, unofficial].
3. **Training Loop:** For each epoch and iteration:
    a. **Data Loading:** Extract `image` and `camera` from batch, move to GPU [S1, unofficial].
    b. **Ray Sampling:**
        i. Sample random pixel coordinates `xy_grid` of size `batch_size` [S1, unofficial].
        ii. Generate `ray_bundle` from `xy_grid` and `camera` [S1, unofficial].
        iii. Sample ground truth RGB at `xy_grid`: $\text{rgb}_{gt} = \text{sample\_images\_at\_xy}(\text{image}, \text{xy\_grid})$ [S1, unofficial].
    c. **Eikonal & Boundary Point Sampling:**
        i. Sample `batch_size` random points `eikonal_points` uniformly within `bounds` [S2, unofficial].
        ii. Compute SDF values $d(\mathbf{x})$ and gradients $\nabla d(\mathbf{x})$ at these points using the implicit function [S2, unofficial].
    d. **Forward Pass (Rendering):** Pass `ray_bundle` through the model to get predicted color $\text{rgb}_{hat}$ [S1, unofficial].
    e. **Loss Computation:**
        i. **Image Loss:** Mean Squared Error between predicted and ground truth colors:
           $$\mathcal{L}_{\text{image}} = \frac{1}{N} \sum_{i=1}^{N} (\text{rgb}_{gt}^{(i)} - \text{rgb}_{hat}^{(i)})^2$$ [S2, unofficial].
        ii. **Eikonal Loss:** Enforce $\|\nabla d(\mathbf{x})\| = 1$ for all sampled points:
            $$\mathcal{L}_{\text{eikonal}} = \lambda_{\text{eik}} \cdot \frac{1}{M} \sum_{j=1}^{M} (\|\nabla d(\mathbf{x}_j)\| - 1)^2$$ [S2, unofficial].
        iii. **Boundary Loss:** Encourage points near the surface to have SDF values close to zero, using an exponential penalty:
            $$\mathcal{L}_{\text{boundary}} = \lambda_{\text{inter}} \cdot \mathbb{E}[\exp(-100 \cdot |d(\mathbf{x})|)]$$ [S2, unofficial].
        iv. **Total Loss:**
            $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{image}} + \mathcal{L}_{\text{eikonal}} + \mathcal{L}_{\text{boundary}}$$ [S2, unofficial].
    f. **Optimization Step:**
        i. Zero gradients: `optimizer.zero_grad()` [S1, unofficial].
        ii. Backpropagate: `loss.backward()` [S1, unofficial].
        iii. Step optimizer: `optimizer.step()` [S1, unofficial].
    g. **Scheduler Update:** Update learning rate at epoch end: $\eta_{\text{epoch}} = \eta_{\text{initial}} \cdot \gamma^{\frac{\text{epoch}}{\text{step\_size}}}$ [S1, unofficial].

**Parameters:**
- `cfg.training.lr`: Initial learning rate for Adam optimizer [S1, unofficial].
- `cfg.training.lr_scheduler_gamma` ($\gamma$): Decay factor for LR schedule [S1, unofficial].
- `cfg.training.lr_scheduler_step_size`: Divisor for epoch index in LR schedule exponent [S1, unofficial].
- `eikonal_weight` ($\lambda_{\text{eik}}$): Weight for Eikonal loss [S2, unofficial].
- `inter_weight` ($\lambda_{\text{inter}}$): Weight for boundary loss [S2, unofficial].
- `bounds`: 3D bounding box defining the sampling volume for Eikonal points [S2, unofficial].
- `cfg.training.checkpoint_interval`: Epochs between model checkpoints [S1, unofficial].
- `cfg.training.render_interval`: Epochs between visualization renders [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def train_neural_surface_model(model, dataloader, cfg):
    """
    Trains a neural SDF model with Eikonal and Boundary regularization.
    
    Args:
        model: NeuralSurface model instance
        dataloader: Iterator yielding (image, camera) batches
        cfg: Configuration object with training parameters
    """
    optimizer = optim.Adam(model.parameters(), lr=cfg.training.lr)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.training.lr_scheduler_gamma)
    
    # Pretrain SDF using sphere loss method before image training begins [S1, unofficial]
    if cfg.training.pretrain:
        pretrain_sdf(model, cfg)

    for epoch in range(cfg.training.num_epochs):
        for iteration, (image, camera) in enumerate(dataloader):
            # Move data to device [S1, unofficial]
            image = image.cuda().unsqueeze(0)
            camera = camera.cuda()
            
            # 1. Sample rays for image loss [S1, unofficial]
            xy_grid = get_random_pixels_from_image(cfg.training.batch_size, cfg.data.image_size, camera)
            ray_bundle = get_rays_from_pixels(xy_grid, cfg.data.image_size, camera)
            rgb_gt = sample_images_at_xy(image, xy_grid)
            
            # 2. Sample points for regularization [S2, unofficial]
            eikonal_points = get_random_points(cfg.training.batch_size, cfg.training.bounds, "cuda")
            eikonal_distances, eikonal_gradients = model.implicit_fn.get_distance_and_gradient(eikonal_points)
            
            # 3. Forward pass for rendering [S1, unofficial]
            out = model(ray_bundle)
            rgb_hat = out['color']
            
            # 4. Compute losses [S2, unofficial]
            # Image Loss (MSE)
            image_loss = torch.mean(torch.square(rgb_gt - rgb_hat))
            
            # Eikonal Loss: ||grad(d)|| = 1
            grad_norms = torch.linalg.norm(eikonal_gradients, dim=-1)
            eikonal_loss_val = torch.mean(torch.square(grad_norms - 1.0)) * cfg.training.eikonal_weight
            
            # Boundary Loss: exp(-100 * |d|)
            boundary_loss = torch.exp(-1e2 * torch.abs(eikonal_distances)).mean() * cfg.training.inter_weight
            
            # Total Loss
            loss = image_loss + eikonal_loss_val + boundary_loss
            
            # 5. Optimization step [S1, unofficial]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Checkpointing step: Not given in the sources. [G]
            # if iteration % cfg.training.checkpoint_interval == 0:
            #     save_checkpoint(model, optimizer, epoch, iteration)
                
        # Update scheduler at epoch end [S1, unofficial]
        scheduler.step()
        
        # Visualization step: Not given in the sources. [G]
        if epoch % cfg.training.render_interval == 0:
            pass

def pretrain_sdf(model, cfg):
    """Pretrain SDF using analytical shapes."""
    sdf_type = cfg.sdf.type
    if sdf_type == 'sphere':
        model.implicit_fn.sdf.center.data = torch.tensor(cfg.sdf.center.val).float().unsqueeze(0)
        model.implicit_fn.sdf.side_lengths.data = torch.tensor(cfg.sdf.side_lengths.val).float().unsqueeze(0)
    elif sdf_type == 'box':
        pass
    elif sdf_type == 'torus':
        pass
    # Additional pretraining steps to minimize distance error to ground truth SDF: Not given in the sources. [G]
    pass

def get_random_pixels_from_image(batch_size, image_size, camera):
    # Returns random (x, y) coordinates in [0, image_size)
    return torch.randint(0, image_size, (batch_size, 2), device=camera.device)

def get_rays_from_pixels(xy_grid, image_size, camera):
    # Constructs ray origins and directions from pixel coordinates and camera intrinsics/extrinsics
    origins = camera.extrinsics @ torch.ones((xy_grid.shape[0], 1, 3))
    directions = F.normalize(camera.intrinsics @ xy_grid.float().T, dim=0).T
    return {"origins": origins, "directions": directions}

def sample_images_at_xy(image, xy_grid):
    # Bilinear sampling of RGB image at given pixel coordinates
    xy_norm = (xy_grid.float() / (image.shape[1:3] - 1) * 2 - 1).unsqueeze(0).unsqueeze(0)
    return F.grid_sample(image, xy_norm, align_corners=True).squeeze()

def get_random_points(batch_size, bounds, device):
    # Uniform sampling within 3D bounding box [min_x, max_x], [min_y, max_y], [min_z, max_z]
    min_pt, max_pt = bounds
    points = torch.rand(batch_size, 3, device=device) * (max_pt - min_pt) + min_pt
    return points
```

**Edge Cases and Pitfalls:**
- **Precision:** The boundary loss uses $\exp(-100 \cdot |d|)$, which can underflow for large $|d|$. Ensure numerical stability in implementation [S2, unofficial].
- **Boundary Conditions:** Random point sampling must cover the entire bounding box uniformly to avoid bias in Eikonal regularization [S2, unofficial].
- **Gradient Explosion:** The exponential term in boundary loss can cause large gradients if $|d|$ is small. Monitor gradient norms [G].

## Subtopics

### [Surf²f Training and Rendering Pipeline](9947-surf-f-training-and-rendering-pipeline.md)
Surf²f is a hybrid neural representation that simultaneously learns an implicit Signed Distance Function (SDF) $f$ and an explicit surrogate surface mesh, unified by a shared neural shader for both volume and surface rendering. It solves the synchronization and efficiency issues inherent in separate implicit and explicit surface representations by maintaining a parallel dual-stream architecture. Unlike methods that rely solely on SDF volume rendering or static mesh extraction, Surf²f enables real-time interactive rendering of the extracted mesh while leveraging volume rendering for training stability. Choose this variant when interactive rendering speed and geometric accuracy are prioritized over pure implicit optimization.

### [S-VolSDF](24498-s-volsdf.md)
S-VolSDF is a neural surface reconstruction method that regularizes implicit neural rendering optimization with multi-view stereo (MVS) priors to handle sparse input views. It explicitly utilizes MVS data through noise-tolerant test-time optimization, distinguishing it from generic methods that implicitly condition the rendering MLP on cost volume features. The method solves the shape-radiance ambiguity problem inherent in sparse-view neural rendering by leveraging photometric consistency across multiple views. Choose this variant when training on sparse multi-view datasets where standard SDF regularization alone fails to recover coherent geometry.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Scaling:** Not given in the sources. [G]
- **Strengths:** Enforces strict SDF properties, leading to sharper surfaces and better geometry [S1, S2, unofficial].
- **Limitations:** Requires careful tuning of regularization weights ($\lambda_{\text{eik}}, \lambda_{\text{inter}}$) [S2, unofficial].
- **When to Use:** When high-quality geometric reconstruction is required alongside photorealistic rendering [G].
- **When Not to Use:** For scenes with transparent or translucent objects where SDF assumption breaks down [G].

## Background
Originated from the need to improve neural surface reconstruction quality by enforcing SDF properties during training [S1, S2, unofficial]. Developed as an extension of neural volume rendering techniques, specifically addressing the limitations of MSE-only optimization which often results in blurry or incorrect surfaces [S1, S2, unofficial]. The method leverages the Eikonal equation $\|\nabla d(\mathbf{x})\| = 1$ and boundary regularization to guide the network towards a valid SDF representation [S1, S2, unofficial].

## Sources
[S1] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S2] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
