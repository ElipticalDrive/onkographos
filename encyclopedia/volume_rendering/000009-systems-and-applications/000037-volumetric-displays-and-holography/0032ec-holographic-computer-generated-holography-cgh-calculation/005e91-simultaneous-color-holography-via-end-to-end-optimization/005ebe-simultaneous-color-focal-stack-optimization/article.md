# Simultaneous Color Focal Stack Optimization

Also called: Learned Wave Propagation SLM Optimization, Multi-plane Focal Stack Optimization

## Overview
Simultaneous Color Focal Stack Optimization is a method for generating computer-generated holograms (CGH) that reconstruct a multi-plane 3D target using a single spatial light modulator (SLM) pattern illuminated by simultaneous red, green, and blue light sources [S1]. It solves the problem of generating depth-aware color holograms without field-sequential color or multiple SLMs by optimizing the SLM phase pattern via gradient descent through a learned wave propagation model [S1]. It builds on [Simultaneous Color Holography via End-to-End Optimization](17688-simultaneous-color-holography-via-end-to-end-optimization.md) by extending the optimization target from a single plane to a focal stack of multiple depth planes [S1].

## How it works
The method optimizes a phase-only SLM pattern $P_{SLM}$ to produce a specific intensity distribution $I_{target}[d]$ at multiple discrete depth planes $d$ in a focal stack [S1]. The core mechanism is gradient-based optimization using a learned model for wave propagation that approximates the physical diffraction process [S1].

### Inputs and Outputs
*   **Inputs:**
    *   $P_{SLM}$: The initial SLM phase pattern (initialized to zero or random values) [G].
    *   $I_{target}[d]$: The target intensity image for each depth plane $d$ in the focal stack [S1].
    *   $Holo(\cdot)$: A learned model for wave propagation that takes the SLM pattern and a depth parameter and outputs the complex field at that depth [S1].
    *   $LossFunc(\cdot)$: A custom perceptual loss function comparing the simulated field to the target intensity [S1].
*   **Outputs:**
    *   $P_{SLM}$: The optimized SLM phase pattern [S1].
    *   $FocalStack$: A list of captured images at each depth plane (experimental verification step) [S1].

### Data Structures
*   **SLM Pattern ($P_{SLM}$):** A 2D array of phase values. The values are typically constrained to a range, often $[0, 2\pi]$ or an extended range depending on the SLM hardware [S1].
*   **Target Intensity ($I_{target}$):** A list or tensor of 2D intensity images, one for each depth plane in the focal stack [S1].
*   **Learned Propagation Model ($Holo$):** A neural network or differentiable module that maps $(P_{SLM}, d)$ to a complex field $F_{out}$. The model is pre-trained or loaded from a previous step [S1].

### Parameters
*   **Convergence Criterion:** The optimization loop continues until the change in $P_{SLM}$ or the loss value falls below a threshold, or a maximum number of iterations is reached [G]. The sources do not specify a fixed number of iterations for the focal stack optimization itself, but note that source power optimization (a related step) takes 15-30 iterations [S1].
*   **Learning Rate:** Not specified in the sources [G]. Standard gradient descent or Adam optimizer parameters would be used [G].
*   **Bit Depth:** The effective bit depth of the SLM is a critical parameter. The minimum effective bit depth required for adequate image quality is 6 bits [S1]. For an 8-bit SLM, this implies a maximum phase range of $8\pi$ [S1].

### Steps
1.  **Initialize:** Load the learned wave propagation model $Holo$. Initialize the SLM pattern $P_{SLM}$ and define the target intensities $I_{target}[d]$ for each depth plane $d$ in the focal stack [S1].
2.  **Optimize Loop:** While $P_{SLM}$ has not converged:
    a.  **Iterate over Depth Planes:** For each depth plane $d$ in the focal stack:
        i.  **Clear Gradients:** Reset the gradients of $P_{SLM}$ to zero [S1].
        ii. **Forward Propagation:** Generate the field from the current SLM pattern and propagate it to depth plane $d$ using the learned model:
            $$ F_{out} = Holo(P_{SLM}, \text{depth}=d) $$
        iii. **Compute Loss:** Calculate the loss using the custom perceptual loss function:
            $$ L = LossFunc(F_{out}, I_{target}[d]) $$
        iv. **Backpropagation:** Compute the gradient of the loss with respect to the SLM pattern:
            $$ \nabla_{P_{SLM}} L = \frac{\partial L}{\partial P_{SLM}} $$
        v.  **Update SLM Pattern:** Update $P_{SLM}$ using the calculated gradients (e.g., via gradient descent or Adam) [S1].
3.  **Capture (Experimental):** After convergence, display the optimized $P_{SLM}$ on the SLM. Move the camera to each depth plane $d$ in the multiplane hologram and capture the image:
    $$ Hologram_d = CaptureImage(camera, \text{position}=d) $$
    Append each captured image to the $FocalStack$ list [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_slm_pattern(shape):
    """Initialize SLM pattern to zeros with the given spatial dimensions."""
    return [[0.0 for _ in range(shape[1])] for _ in range(shape[0])]

def capture_image(camera_position):
    """Simulate capturing an image at a specific depth plane."""
    # In practice, this moves a physical camera and captures the reconstructed hologram
    return [[0.0 for _ in range(100)] for _ in range(100)]

def simultaneous_color_focal_stack_optimization(target_intensities, learned_prop_model, loss_function, max_iterations=1000, convergence_threshold=1e-4, learning_rate=0.01):
    """
    Optimizes an SLM pattern for a multi-plane focal stack using a learned wave propagation model.
    
    Args:
        target_intensities: List of target intensity images, one for each depth plane.
        learned_prop_model: A differentiable model Holo(P_SLM, depth) that outputs the complex field.
        loss_function: A function LossFunc(F_out, I_target) that computes perceptual loss.
        max_iterations: Maximum number of optimization iterations.
        convergence_threshold: Threshold for convergence detection.
        learning_rate: Step size for gradient descent.
        
    Returns:
        P_SLM: The optimized SLM phase pattern.
        focal_stack: List of captured images at each depth plane (simulated as None in code).
    """
    # Initialize SLM pattern P_SLM to zeros with same shape as first target
    P_SLM = initialize_slm_pattern(target_intensities[0].shape)
    gradients = [[0.0 for _ in range(len(P_SLM[0]))] for _ in range(len(P_SLM))]
    prev_loss = float('inf')
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        total_loss = 0.0
        
        # Iterate over each depth plane in the focal stack
        for d, I_target_d in enumerate(target_intensities):
            # Clear previous gradients for P_SLM
            gradients = [[0.0 for _ in range(len(P_SLM[0]))] for _ in range(len(P_SLM))]
            
            # Generate field from current SLM pattern and propagate to depth plane d
            F_out = learned_prop_model(P_SLM, depth=d)
            
            # Compute loss using custom perceptual loss function
            loss = loss_function(F_out, I_target_d)
            
            # Backpropagate the gradient of Loss with respect to P_SLM
            gradients = compute_gradients(loss, P_SLM)
            
            # Update the SLM pattern P_SLM using the calculated gradients
            for i in range(len(P_SLM)):
                for j in range(len(P_SLM[0])):
                    P_SLM[i][j] -= learning_rate * gradients[i][j]
                    
            total_loss += loss
        
        # Check for convergence
        if abs(prev_loss - total_loss) < convergence_threshold:
            break
        prev_loss = total_loss
        
    # Capture the simultaneous color focal stack (Experimental step)
    focal_stack = []
    for d in range(len(target_intensities)):
        # Move camera to depth plane d
        # Capture hologram
        hologram_d = capture_image(d)
        # Add captured hologram to the focal stack
        focal_stack.append(hologram_d)
        
    return P_SLM, focal_stack
```

### Edge Cases and Pitfalls
*   **Convergence Failure:** If the optimization fails to converge, or if the source power optimization (see Subtopics) results in a product of initial source power and weighting function exceeding 100%, the exposure time should be increased and the optimization restarted [S1].
*   **Bit Depth Quantization:** Significant drops in image quality (PSNR and SSIM) occur between 5 and 6 bits of effective bit depth. Using less than 6 bits results in poor reconstruction [S1].
*   **Phase Range:** The effective bit depth is defined as the number of bits in a $2\pi$ interval. For an 8-bit SLM, the maximum phase range should be $8\pi$ to maintain 6-bit effective resolution [S1].

## Subtopics

### [Physics-Informed Deep Learning Framework for Multi-Plane CGH](18363-physics-informed-deep-learning-framework-for-multi-plane-cgh.md)
This method generates phase-only CGH for multi-plane 3D targets by mapping spatial intensity distributions to depth-dependent reconstructions using a differentiable physics model. It explicitly addresses axial crosstalk by combining a specialized U-Net architecture with a trainable Fourier transform layer and cosine similarity loss. Unlike traditional iterative optimization methods such as Gerchberg-Saxton (GS) or Iterative-SGD, which require 1.38 s and 14.40 s respectively, this framework generates holograms in 0.13 s (~110× speedup) by learning the inverse mapping end-to-end, while maintaining physical plausibility through physics-informed self-supervision. Choose this method when inference speed is critical and a pre-trained model is available.

### Source Power Optimization
An active camera-in-the-loop iterative process to optimize the power of each color channel of the SLED source for color fidelity [S1]. It involves setting the source power to an arbitrary value less than 100%, capturing a baseline reference image, debayering it, and mapping it to SLM space [S1]. Three learnable weighting parameters (one per color channel) are initialized to unity and applied to the captured reference image as a proxy for source power [S1]. The process iteratively captures an image, calculates loss against the target, and backpropagates through the weighting parameters to update the initial source power [S1]. The source power optimization typically converges in 15-30 iterations [S1]. A pitfall is that if convergence fails or the product of initial source power and weighting function exceeds 100%, the exposure time must be increased and the optimization restarted [S1].

### SLM Bit Depth Analysis
This analysis defines effective bit depth as the number of bits contained in a $2\pi$ interval of the extended phase range [S1]. It determines the minimum bit depth required for adequate image quality by simulating holograms with gradient descent and quantizing to target bit depths [S1]. Significant drops in PSNR and SSIM are observed between 5 and 6 bits [S1]. The minimum effective bit depth required is 6 bits [S1]. For 6-bit SLM simulation, PSNR is 31.00 and SSIM is 0.856 [S1]. For 8-bit SLM simulation, PSNR is 34.98 and SSIM is 0.943 [S1]. No image quality improvement is achieved for simultaneous color holograms once each color channel has a bit depth of at least 6 bits across a $2\pi$ phase range [S1].

## Operating characteristics
*   **Time Complexity:** The optimization time depends on the number of depth planes, the number of iterations, and the cost of the learned wave propagation model [G]. The sources do not provide a specific time complexity formula, but note that the physics-informed deep learning variant achieves ~110× speedup over iterative methods like GS (1.38 s) and Iterative-SGD (14.40 s) [S1].
*   **Memory Complexity:** Memory usage is dominated by the storage of the SLM pattern, the target intensities for all depth planes, and the intermediate gradients during backpropagation [G]. The learned wave propagation model also consumes memory [G]. Specific memory requirements are not given in the sources [S1].
*   **Measured Performance:** For 6-bit effective bit depth, PSNR is 31.00 and SSIM is 0.856 [S1]. For 8-bit effective bit depth, PSNR is 34.98 and SSIM is 0.943 [S1].
*   **Strengths:** Enables simultaneous color holography for multi-plane targets [S1]. Leverages learned models for faster optimization compared to traditional iterative methods [S1]. Provides a framework for optimizing source power for color fidelity [S1].
*   **Limitations:** Requires a pre-trained learned wave propagation model [S1]. Performance is sensitive to the effective bit depth of the SLM (minimum 6 bits required) [S1]. Convergence can fail if source power settings are not properly managed [S1].
*   **When to Use:** When generating holograms for multi-plane 3D displays using simultaneous color illumination and an SLM with sufficient bit depth (≥6 bits effective) [S1].
*   **When Not to Use:** When the SLM has less than 6 bits of effective bit depth, or when a learned wave propagation model is not available and iterative methods are too slow [S1].

## Background
The method was introduced by Markley et al. in the paper "Simultaneous Color Computer Generated Holography" [S1]. The work focuses on near-eye holographic displays and addresses the challenges of color fidelity and multi-plane reconstruction in simultaneous color holography [S1]. The paper includes experimental setups for capturing focal stacks and analyzes the impact of SLM bit depth on image quality [S1].

## Sources
[S1] Simultaneous Color Computer Generated Holography, https://doi.org/10.48550/arxiv.2303.11287, fetched 2026-10-30
