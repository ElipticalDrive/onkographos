# Optimizer Step & GPU Cache Management

Also called: PyTorch Optimization Loop, gaussians.optimizer.step

## Overview
This method executes the parameter update cycle during 3D Gaussian Splatting training, applying accumulated gradients to Gaussian attributes and managing GPU memory allocation [S1, unofficial]. It builds on [Parameter-Specific Learning Rates](4276-parameter-specific-learning-rates.md) by invoking the configured optimizer step and explicitly releasing cached memory to prevent out-of-memory conditions [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: `gaussians` object containing parameter tensors and an optimizer instance; `iteration` (current training step); `opt.iterations` (maximum training steps) [S1, unofficial].
- **Outputs**: Updated parameter tensors; released GPU cache memory [S1, unofficial].

### Data Structures
Parameters are stored as contiguous arrays or tensors [S2, unofficial]:
- `locations`: Size $N \times 3$, storing 3D positions $(x, y, z)$ [S2, unofficial].
- `shs`: Size $N \times 3 \times C$, storing spherical harmonic coefficients for color [S2, unofficial].
- `scales`: Size $N \times 3$, storing axis scale factors [S2, unofficial].
- `opacities`: Size $N$, storing opacity values [S2, unofficial].
- `rotations`: Size $N \times 4$, storing quaternions $(w, x, y, z)$ [S2, unofficial].

### Steps
1. **Check Iteration Limit**: If `iteration < opt.iterations`, proceed; otherwise terminate training [S1, unofficial].
2. **Apply Gradients**: Execute the optimizer's update routine to apply accumulated gradients using the configured learning rates [S1, unofficial].
3. **Clear Gradients**: Execute the optimizer's gradient reset routine with `set_to_none=True` to free tensor memory for the next iteration [S1, unofficial].
4. **Release Cache**: Immediately after the gradient update, release unused cached GPU memory back to the host system [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimizer_step_and_manage_cache(gaussians, iteration, opt_iterations):
    if iteration < opt_iterations:
        # Apply accumulated gradients to parameters using configured learning rates
        gaussians.optimizer.step()
        # Clear gradients for the next iteration; set_to_none=True frees tensor memory
        gaussians.optimizer.zero_grad(set_to_none=True)
        # Release unused cached GPU memory to the host system
        # torch.cuda.empty_cache()
    # Training complete if iteration >= opt_iterations
```

### Parameters
- `iteration`: Current training iteration index [S1, unofficial].
- `opt.iterations`: Total number of training iterations [S1, unofficial].
- `set_to_none`: Boolean flag for the gradient reset routine. Set to `True` to reduce memory overhead by assigning `None` to gradient tensors instead of zeroing them [S1, unofficial].

### Edge Cases and Pitfalls
- **Clamping Bounds**: Scale values must be clamped to $[0.0, \text{maxScale}]$ and opacity to $[0.0, 1.0]$ after updates to prevent invalid geometry [S2, unofficial].
- **Gradient Accumulation**: Omitting the gradient reset causes gradients to accumulate across iterations, corrupting updates [S1, unofficial].
- **Iteration Bounds**: Incorrect loop bounds or missing termination checks cause infinite training loops or premature stops [S1, unofficial].

## Subtopics

### Feature-Specific Gradient Application
A CUDA kernel that applies accumulated gradients to splat parameters using distinct learning rates per feature type, with clamping constraints [S2, unofficial]. It uses a grid-stride loop where thread index `i` starts at `blockIdx.x * blockDim.x + threadIdx.x` and increments by `step` (`blockDim.x * gridDim.x`) until `i < count` [S2, unofficial]. For each Gaussian $i$, it updates: location by adding `gradLocations[i*3+f] * lr` for $f \in \{0, 1, 2\}$; SH coefficients by adding `gradShs[i*3*shCoeffs+f] * lrSh` for $f \in \{0, \dots, \text{shCoeffs} \times 3 - 1\}$; scales by adding `gradScales[i*3+f] * lrScale` for $f \in \{0, 1, 2\}$ then clamping to $[0.0, \text{maxScale}]$; opacity by adding `gradOpacities[i] * lrOpacity` then clamping to $[0.0, 1.0]$; and rotations by adding `gradRotations[i*4+f] * lrRotation` for $f \in \{0, 1, 2, 3\}$ [S2, unofficial].

## Operating characteristics
- **Time Complexity**: The optimizer step scales as $O(N)$ where $N$ is the number of Gaussians; cache management is $O(1)$ but incurs system-level synchronization overhead [S1, unofficial].
- **Memory Complexity**: $O(N)$ for parameter and gradient storage; explicit cache release mitigates peak memory fragmentation [S1, unofficial].
- **Performance**: Efficient for large-scale training, though frequent cache clearing introduces latency; best applied once per iteration [S1, unofficial].
- **Strengths**: Prevents out-of-memory crashes, ensures correct gradient application, and supports feature-specific learning rates [S1, S2, unofficial].
- **Limitations**: Does not handle gradient clipping or normalization internally; relies on the optimizer for these operations [S1, unofficial].

## Background
This method originates from the training loop of 3D Gaussian Splatting, combining standard PyTorch optimization practices with explicit memory management techniques required for large-scale Gaussian primitive rendering [S1, S2, unofficial].

## Sources
[S1] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
[S2] osreboot/Gaussian-Splatterer, https://github.com/osreboot/Gaussian-Splatterer, fetched 2026-11-03 (unofficial)
