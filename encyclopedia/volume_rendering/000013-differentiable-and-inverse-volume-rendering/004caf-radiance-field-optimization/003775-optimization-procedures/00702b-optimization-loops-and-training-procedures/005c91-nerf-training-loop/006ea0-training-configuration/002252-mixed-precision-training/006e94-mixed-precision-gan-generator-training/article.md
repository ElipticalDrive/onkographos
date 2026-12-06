# Mixed Precision GAN Generator Training

Also called: AMP GAN training, DeepScan3D GAN Trainer, GAN Training with Mixed Precision

## Overview
A GAN training loop variant that applies Automatic Mixed Precision (AMP) specifically to the generator update step to reduce memory usage and accelerate computation on CUDA devices [S1, unofficial]. It distinguishes itself from sibling methods by isolating AMP usage to the generator, often delegating discriminator updates to a base class or non-AMP path to avoid compatibility issues with specific regularization techniques like spectral normalization [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Generator model $G$, Discriminator model $D$, Generator optimizer $\mathcal{O}_G$, latent vector $z$, condition $y$, and a boolean flag `use_amp` [S1, unofficial].
- **Outputs:** Generator loss value, updated generator weights [S1, unofficial].

**Data Structures:**
- `scaler`: An instance of `torch.cuda.amp.GradScaler` used to scale gradients and manage overflow detection during backpropagation [S1, unofficial].
- `g_optimizer`: The optimizer instance for the generator [S1, unofficial].

**Parameters:**
- `use_amp` (bool): Enables AMP if `True` [S1, unofficial].
- `scaler`: Initialized as `torch.cuda.amp.GradScaler()` when AMP is enabled [S1, unofficial].

**Steps:**
1. **Gradient State Setup:** Set the generator's gradients to be computed (`requires_grad=True`) and the discriminator's gradients to be disabled (`requires_grad=False`) to prevent updating $D$ during the generator step [S1, unofficial].
2. **Mode Setup:** Set both $G$ and $D$ to training mode (`train()`) to enable dropout and batch normalization updates [S1, unofficial].
3. **Optimization Reset:** Zero the gradients of the generator optimizer $\mathcal{O}_G$ [S1, unofficial].
4. **Forward Pass (AMP Context):** If `use_amp` is true, wrap the forward pass in an automatic mixed precision context [S1, unofficial]. Generate fake samples $x_{\text{fake}} = G(z, y)$ [S1, unofficial]. Compute the discriminator's output on these samples $d_{\text{fake}} = D(x_{\text{fake}}, y)$ [S1, unofficial]. Compute generator loss `gloss` [S1, unofficial].
5. **Backpropagation and Update:** If AMP is enabled, scale the loss, call backward, step the optimizer, and update the scaler [S1, unofficial]. If AMP is disabled, delegate to the base class implementation [S1, unofficial].
6. **Validation:** Assert that the batch size matches expected dimensions if required by the base class logic [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generator_trainstep(generator, discriminator, g_optimizer, scaler, use_amp, z, y):
    # 1. Toggle gradients: generator True, discriminator False
    for param in generator.parameters():
        param.requires_grad = True
    for param in discriminator.parameters():
        param.requires_grad = False
    # 2. Set train mode
    generator.train()
    discriminator.train()
    # 3. Zero gradients
    g_optimizer.zero_grad()
    # 4. Forward pass
    if use_amp:
        with torch.cuda.amp.autocast():
            x_fake = generator(z, y)
            d_fake = discriminator(x_fake, y)
            # [G] Standard GAN loss computation (binary cross-entropy)
            gloss = torch.nn.functional.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
            # 5. AMP update
            scaled_loss = scaler.scale(gloss)
            scaled_loss.backward()
            scaler.step(g_optimizer)
            scaler.update()
    else:
        # If AMP disabled, call base class implementation [S1, unofficial]
        pass
    return gloss.item()
```

**Edge Cases and Pitfalls:**
- **Spectral Norm Compatibility:** The discriminator training step in this implementation does *not* use AMP [S1, unofficial]. Spectral normalization layers raise errors when used with AMP in the specific PyTorch version/environment cited [S1, unofficial]. Consequently, the discriminator update is delegated to a base class implementation that likely handles this without AMP [S1, unofficial].
- **Batch Size Mismatch:** The implementation includes an assertion to ensure batch size consistency, which must be handled if custom batching logic is introduced [S1, unofficial].

## Subtopics

### Mixed Precision & Gradient Scaling/Clipping
Focuses on the mechanics of gradient scaling and clipping strategies to stabilize mixed precision training. Choose this when dealing with gradient overflow/underflow issues specifically. [Mixed Precision & Gradient Scaling/Clipping](8686-mixed-precision-gradient-scaling-clipping.md)

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Reduced memory footprint for activations and gradients in the generator, allowing for larger batch sizes or models [S1, unofficial].
- **Strengths:** Accelerates training speed and reduces VRAM usage for the generator component [S1, unofficial].
- **Limitations:** Requires careful handling of components incompatible with AMP (e.g., spectral norm in the discriminator in this specific codebase) [S1, unofficial]. Stability depends on proper gradient scaling [S1, unofficial].
- **When to use:** When training large GAN generators on CUDA hardware with limited VRAM and when the discriminator architecture is compatible with AMP or handled separately [S1, unofficial].
- **When not to use:** If the discriminator relies on operations strictly incompatible with AMP and cannot be offloaded to a non-AMP path, or if hardware lacks FP16 support [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
