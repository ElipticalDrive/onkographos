# Mixed Precision Training

Also called: AMP Training, FP16 Training, Mixed Precision Training with Fallback

## Overview
Mixed Precision Training accelerates NeRF optimization on CUDA devices by performing forward and backward passes in lower precision (FP16) while maintaining master weights in higher precision (FP32) to preserve numerical stability [S1, unofficial]. It distinguishes itself from sibling methods by reducing memory bandwidth usage and leveraging tensor cores, whereas [Adam Optimisation with Adaptive Scaling](3093-adam-optimisation-with-adaptive-scaling.md) focuses on gradient adaptation and [Regularization and Priors](6281-regularization-and-priors.md) focuses on scene constraints [G].

## How it works
**Inputs and Outputs:**
- Input: `use_mixed_precision` (boolean flag), model parameters, optimizer, scaler instance, training data (images, poses) [S1, unofficial][S2, unofficial].
- Output: Updated model weights, loss history, checkpoint files [S2, unofficial].

**Data Structures:**
- `scaler`: A gradient scaler object (e.g., `torch.cuda.amp.GradScaler`) that maintains a scale factor for loss values to prevent underflow in FP16 gradients [S1, unofficial].
- `Loss`: List of scalar loss values recorded at intervals [S2, unofficial].
- `Epochs`: List of iteration indices corresponding to recorded losses [S2, unofficial].

**Parameters:**
- `use_mixed_precision`: Boolean. If true, enables AMP context. Default is often true for CUDA training [S1, unofficial].
- `scaler`: Gradient scaler instance. Required if `use_mixed_precision` is true [S1, unofficial].
- `chunksize`: Integer. Used to split query points into batches to avoid out-of-memory errors during the forward pass [S2, unofficial].
- `save_every`: Integer. Frequency of checkpointing and logging [S2, unofficial].

**Steps:**
1. **Initialization**: Initialize empty lists `Loss` and `Epochs`. Create the `scaler` instance if AMP is enabled [S1, unofficial][S2, unofficial].
2. **Iteration Loop**: Iterate from `start_iter` to `num_iters` [S2, unofficial].
3. **Mode Set**: Set the model to training mode (`model.train()`) [S2, unofficial].
4. **Data Selection**: Randomly select 4 target images from the dataset using `np.random.choice` on `images.shape[0]` [S2, unofficial]. Extract `target_img` and `target_tform_cam2world`, moving the transform to the device [S2, unofficial].
5. **Autocast Context**: If `use_mixed_precision` is true, wrap the forward pass in `torch.amp.autocast('cuda')` (or `torch.cuda.amp.autocast()` for older PyTorch versions) [S1, unofficial].
6. **Forward Pass**: Call the rendering function with parameters `height`, `width`, `focal_length`, `target_tform_cam2world`, `near_thresh`, `far_thresh`, `depth_samples_per_ray`, and `get_minibatches` to obtain `rgb_predicted` [S2, unofficial].
7. **Loss Computation**: Squeeze the first dimension of `rgb_predicted` [S2, unofficial]. Compute the Mean-Squared Error (MSE) loss between `rgb_predicted` and `target_img` [S2, unofficial].
8. **Backward Pass**: Scale the loss by the scaler's current factor, call `backward()` to compute gradients, call `optimizer.step()` to update weights, call `scaler.update()` to adjust the scale factor, and zero gradients with `set_to_none=True` [S1, unofficial][S2, unofficial].
9. **Scheduler Step**: Step the learning rate scheduler [S2, unofficial].
10. **Checkpointing**: If iteration `i` is divisible by `save_every`: append `loss.item()` to `Loss` and `i+1` to `Epochs`, save a checkpoint containing `model_state_dict`, `optimizer_state_dict`, `loss`, `iteration`, `scaler.state_dict()`, and `scheduler.state_dict()` to `checkpoint_dir/checkpoint_{i}.pt`, and plot figures [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

def get_minibatches(tensor, chunksize):
    """Splits a tensor into chunks of size chunksize."""
    return [tensor[i:i+chunksize] for i in range(0, tensor.shape[0], chunksize)]

def plot_figures(Epochs, log_loss):
    """Plots the loss curve and saves it."""
    plt.figure(figsize=(10, 4))
    plt.plot(Epochs, log_loss)
    plt.title("loss")
    plt.savefig("Loss.png")

def run_one_iter_of_tinynerf(
    model, height, width, focal_length, target_tform_cam2world,
    near_thresh, far_thresh, depth_samples_per_ray, chunksize, get_minibatches_function
):
    """Simulates the forward pass for a batch of rays/images."""
    ray_origins = torch.zeros(4, height, width, 3, device=target_tform_cam2world.device)
    ray_directions = torch.zeros(4, height, width, 3, device=target_tform_cam2world.device)
    depth_values = torch.linspace(near_thresh, far_thresh, depth_samples_per_ray, device=target_tform_cam2world.device)

    query_points = torch.stack([ray_origins, ray_directions], dim=-1).reshape(-1, 3)
    flattened_query_points = query_points.to(target_tform_cam2world.device)

    batches_pos = get_minibatches_function(flattened_query_points, chunksize)

    rgb = []
    for batch_pos in batches_pos:
        color, sigma = model(batch_pos, ray_directions)
        rgb.append(color)

    rgb_flattened = torch.cat(rgb, dim=0)
    unflattened_shape = list(query_points.shape[:-1]) + [3]
    rbg_field = torch.reshape(rgb_flattened, unflattened_shape)

    # Volume rendering step not given in the sources. [G]
    rgb_predicted = rbg_field.mean(dim=-1, keepdim=True)
    return rgb_predicted

def mixed_precision_training_loop(
    model, optimizer, scheduler, dataset, num_iters, start_iter,
    save_every, checkpoint_dir, use_mixed_precision=True
):
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision else None
    Loss = []
    Epochs = []

    images, tforms, focal_length = dataset.get_full_data(device='cuda')

    for i in range(start_iter, num_iters):
        model.train()

        indices = np.random.choice(images.shape[0], 4)
        target_img = images[indices].to('cuda')
        target_tform_cam2world = tforms[indices].to('cuda')

        height, width = target_img.shape[1], target_img.shape[2]
        near_thresh = 0.0
        far_thresh = 1.0
        depth_samples_per_ray = 128
        chunksize = 1024

        if use_mixed_precision:
            try:
                autocast_ctx = torch.amp.autocast('cuda')
            except AttributeError:
                autocast_ctx = torch.cuda.amp.autocast()
        else:
            autocast_ctx = torch.no_grad()

        with autocast_ctx:
            rgb_predicted = run_one_iter_of_tinynerf(
                model=model,
                height=height,
                width=width,
                focal_length=focal_length,
                target_tform_cam2world=target_tform_cam2world,
                near_thresh=near_thresh,
                far_thresh=far_thresh,
                depth_samples_per_ray=depth_samples_per_ray,
                chunksize=chunksize,
                get_minibatches_function=get_minibatches
            )

            if rgb_predicted.dim() > 3:
                rgb_predicted = rgb_predicted.squeeze(0)

            loss = torch.mean((rgb_predicted - target_img) ** 2)

        if use_mixed_precision:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if i % save_every == 0:
            Loss.append(loss.item())
            Epochs.append(i + 1)

            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
                'iteration': i,
                'scaler_state_dict': scaler.state_dict() if use_mixed_precision else None,
                'scheduler_state_dict': scheduler.state_dict()
            }

            torch.save(checkpoint, f"{checkpoint_dir}/checkpoint_{i}.pt")
            plot_figures(Epochs, Loss)
```

**Edge Cases and Pitfalls:**
- **NaN/Inf Gradients**: FP16 has a smaller dynamic range than FP32. Gradients can overflow or underflow. The gradient scaler handles this by scaling the loss up before backward pass and detecting overflow to skip the update step [S1, unofficial].
- **PyTorch Version Compatibility**: Older PyTorch versions require `torch.cuda.amp.autocast()` instead of `torch.amp.autocast('cuda')` [S1, unofficial].
- **Memory Limits**: Large scenes or high-resolution images may cause Out-Of-Memory (OOM) errors during the forward pass. Chunking query points (as in `get_minibatches_function`) is necessary [S2, unofficial].

## Subtopics

### [Mixed Precision & Gradient Scaling/Clipping](8686-mixed-precision-gradient-scaling-clipping.md)
This method combines Automatic Mixed Precision (AMP) gradient scaling with L2 norm clipping to stabilize optimization in differentiable volume rendering. Scaling the loss before backpropagation and clipping gradients prevents silent failures from NaN/Inf values and mitigates texture contamination from high-variance Monte Carlo estimates.

### [Mixed Precision GAN Generator Training](21647-mixed-precision-gan-generator-training.md)
A GAN training loop variant that applies Automatic Mixed Precision (AMP) specifically to the generator update step to reduce memory usage and accelerate computation on CUDA devices. It distinguishes itself from sibling methods by isolating AMP usage to the generator, often delegating discriminator updates to a base class or non-AMP path to avoid compatibility issues with specific regularization techniques like spectral normalization.

### Post-training Precision Reduction
After training, all Gaussian parameters are stored with 16-bit precision using half-tensors, as the accuracy drop is insignificant [S3]. This is a post-processing step rather than a training loop modification, used to reduce model size and inference memory footprint [G].

## Operating characteristics
- **Time Complexity**: Reduces computation time per iteration compared to pure FP32 training due to faster FP16 tensor core operations on modern GPUs [S1, unofficial].
- **Memory Complexity**: Reduces memory usage for activations and gradients, allowing for larger batch sizes or higher resolution scenes [S1, unofficial].
- **Measured Performance**: Specific speedups depend on GPU architecture (e.g., NVIDIA Tensor Cores) [S1, unofficial].
- **Strengths**: Significant speedup and memory savings on CUDA-capable GPUs [S1, unofficial].
- **Limitations**: Potential numerical instability if not properly scaled; compatibility issues with older PyTorch versions or non-CUDA hardware [S1, unofficial].
- **When to Use**: Standard for NeRF training on modern GPUs [S1, unofficial].
- **When Not to Use**: On hardware without FP16 acceleration support or when debugging numerical issues in the loss landscape [G].

## Background
Mixed Precision Training was introduced to leverage the computational efficiency of FP16 on GPUs while maintaining the accuracy of FP32 [G]. In the context of NeRF, it has become a standard optimization procedure to accelerate the slow convergence of volume rendering [S1, unofficial]. The method is widely adopted in libraries like PyTorch via `torch.cuda.amp` [S1, unofficial].

## Sources
[S1] InanXR/FLASH, https://github.com/InanXR/FLASH, fetched 2026-10-27 (unofficial)
[S2] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S3] Trick-GS: A Balanced Bag of Tricks for Efficient Gaussian Splatting, https://doi.org/10.1109/icassp49660.2025.10889395, fetched 2026-10-30
