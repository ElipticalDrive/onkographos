# Perceptually-motivated variance metric

Also called: AO estimation error metric, log-mean and log-gradient MSE metric

## Overview
This metric quantifies the error between an 8-bit ambient occlusion (AO) approximation $T$ and a high-fidelity ray-traced reference $R$ by computing the mean squared error (MSE) across log-transformed mean values and log-transformed spatial gradients [S1, unofficial]. It is designed to align with human visual sensitivity to radiance and its changes, specifically tracking both absolute radiance and spatial variations with decreasing marginal sensitivity [S1, unofficial]. Unlike raw pixel MSE, which treats all errors equally, this metric penalizes errors in dark regions and sharp gradients more heavily, reflecting the linear relationship between reflected ambient radiance and accessibility [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An 8-bit "test" accessibility approximation image $T$ where $0 < T_{x,y} < 255$ for all pixels $(x,y)$, and a ray-traced reference image $R$ computed with high accuracy (e.g., 5000 samples per pixel) [S1, unofficial].
*   **Output:** A scalar error value $E[T]$ representing the perceptual variance error [S1, unofficial].

**Data Structures:**
*   $T$: 2D array of unsigned 8-bit integers (or normalized floats in $[0, 1]$ if scaled appropriately, though the source specifies 8-bit range $0-255$).
*   $R$: 2D array of the same dimensions as $T$, representing the ground truth.
*   Gradients: 2D arrays for horizontal ($\frac{\partial T}{\partial x}$) and vertical ($\frac{\partial T}{\partial y}$) differences.

**Definitions:**
*   $\text{MSE}(A, B)$: The mean squared error between two images $A$ and $B$, calculated as $\frac{1}{N} \sum_{i} (A_i - B_i)^2$, where $N$ is the number of pixels.
*   $\log^\dagger x$: A modified logarithm function defined as $\text{sign}(x) \cdot \log(|x| + 1)$ [S1, unofficial]. This function preserves the sign of the input and avoids singularities at $x=0$ by adding 1 to the absolute value before taking the natural logarithm.

**Steps:**
1.  Compute the horizontal and vertical spatial gradients of the test image $T$. Let $\nabla_x T$ and $\nabla_y T$ denote these gradient fields.
2.  Apply the modified logarithm $\log^\dagger$ to the test image $T$ to obtain $L_{test} = \log^\dagger T$.
3.  Apply the modified logarithm $\log^\dagger$ to the reference image $R$ to obtain $L_{ref} = \log^\dagger R$.
4.  Calculate the mean squared error between the log-transformed test and reference images: $\text{MSE}_{mean} = \text{MSE}(L_{test}, L_{ref})$.
5.  Apply the modified logarithm $\log^\dagger$ to the horizontal gradient $\nabla_x T$ and the vertical gradient $\nabla_y T$.
6.  Calculate the mean squared error between the log-transformed gradients of $T$ and the corresponding gradients of $R$. Let $\nabla_x R$ and $\nabla_y R$ be the gradients of the reference image.
    *   $\text{MSE}_{x} = \text{MSE}(\log^\dagger (\nabla_x T), \log^\dagger (\nabla_x R))$
    *   $\text{MSE}_{y} = \text{MSE}(\log^\dagger (\nabla_y T), \log^\dagger (\nabla_y R))$
7.  Combine the errors using the formula:
    $$E[T] = \text{MSE}_{mean} + \frac{1}{2} \left( \text{MSE}_{x} + \text{MSE}_{y} \right)$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def log_dag(x):
    """Modified logarithm: sign(x) * log(|x| + 1)"""
    return math.copysign(1, x) * math.log(abs(x) + 1)

def mse(image1, image2):
    """Compute Mean Squared Error between two 2D images."""
    n = len(image1) * len(image1[0])
    sum_sq_diff = 0.0
    for i in range(len(image1)):
        for j in range(len(image1[0])):
            diff = image1[i][j] - image2[i][j]
            sum_sq_diff += diff * diff
    return sum_sq_diff / n

def compute_gradients(image):
    """Compute horizontal and vertical gradients using finite differences."""
    height = len(image)
    width = len(image[0])
    grad_x = [[0.0] * width for _ in range(height)]
    grad_y = [[0.0] * width for _ in range(height)]
    
    for i in range(height):
        for j in range(width):
            # Horizontal gradient: difference with right neighbor
            if j < width - 1:
                grad_x[i][j] = image[i][j+1] - image[i][j]
            else:
                grad_x[i][j] = 0.0 # Boundary condition
            
            # Vertical gradient: difference with bottom neighbor
            if i < height - 1:
                grad_y[i][j] = image[i+1][j] - image[i][j]
            else:
                grad_y[i][j] = 0.0 # Boundary condition
                
    return grad_x, grad_y

def perceptually_motivated_variance_metric(T, R):
    """
    Compute the perceptually-motivated variance metric.
    T: 2D array of test approximation (8-bit values, 0 < T < 255)
    R: 2D array of reference (ray-traced, 8-bit values)
    """
    # Step 1: Compute gradients for T and R
    T_grad_x, T_grad_y = compute_gradients(T)
    R_grad_x, R_grad_y = compute_gradients(R)
    
    # Step 2: Log-transform T and R
    T_log = [[log_dag(T[i][j]) for j in range(len(T[0]))] for i in range(len(T))]
    R_log = [[log_dag(R[i][j]) for j in range(len(R[0]))] for i in range(len(R))]
    
    # Step 3: Log-transform gradients
    T_grad_x_log = [[log_dag(T_grad_x[i][j]) for j in range(len(T_grad_x[0]))] for i in range(len(T_grad_x))]
    T_grad_y_log = [[log_dag(T_grad_y[i][j]) for j in range(len(T_grad_y[0]))] for i in range(len(T_grad_y))]
    
    R_grad_x_log = [[log_dag(R_grad_x[i][j]) for j in range(len(R_grad_x[0]))] for i in range(len(R_grad_x))]
    R_grad_y_log = [[log_dag(R_grad_y[i][j]) for j in range(len(R_grad_y[0]))] for i in range(len(R_grad_y))]
    
    # Step 4: Compute MSEs
    mse_mean = mse(T_log, R_log)
    mse_x = mse(T_grad_x_log, R_grad_x_log)
    mse_y = mse(T_grad_y_log, R_grad_y_log)
    
    # Step 5: Combine
    error = mse_mean + 0.5 * (mse_x + mse_y)
    
    return error
```

**Parameters:**
*   $R$: The reference image must be computed with high accuracy to serve as a reliable ground truth. The source specifies using 5000 samples per pixel for the ray-traced reference [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Values:** The standard logarithm is undefined at 0. The metric uses $\log^\dagger$ which adds 1 inside the log and preserves the original sign, preventing numerical singularities when $T$ or its gradients approach 0 [S1, unofficial].
*   **Boundary Conditions:** Gradient computation requires handling image boundaries. The pseudocode uses zero-difference (clamping) for boundaries, but other schemes (e.g., mirroring) may be used depending on implementation needs. The source does not specify the gradient boundary condition explicitly [S1, unofficial].

## Subtopics

### LAO Illumination Quality Measurement
A variant used for Local Ambient Occlusion (LAO) in direct volume rendering. Instead of using the log-mean/log-gradient MSE, it quantifies LAO quality using perceptually adapted color error in the CIE 1976 L*u*v* (CIELUV) color space, providing Just Noticeable Difference (JND) metrics ($\Delta E$) [S2, unofficial]. Performance tests on an Nvidia GeForce 8800 Ultra showed that LAO maps for a $512 \times 256 \times 256$ voxel volume at 4.4:1 data reduction took 63 ms/ray. Data reduction of 92.8:1 resulted in $\Delta E_{\text{RMS}} = 6.0$ and $\Delta E_6 = 18.0$ percent compared to an 8.5:1 reference, while 15.7:1 reduction resulted in $\Delta E_{\text{RMS}} = 3.8$ and $\Delta E_6 = 4.7$ percent. Illumination quality degrades sharply when using 16 or 8 ray directions compared to 128 directions (gold standard), although LAO appearance is maintained [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The metric requires computing gradients and applying logarithmic transformations to all pixels, which is $O(N)$ where $N$ is the number of pixels. The MSE calculation is also $O(N)$. Thus, the total time complexity is linear with respect to the image resolution.
*   **Memory Complexity:** $O(N)$ to store the test image, reference image, their gradients, and log-transformed versions.
*   **Strengths:** Aligns with human visual perception by tracking both radiance and spatial changes with decreasing marginal sensitivity. It is particularly effective for evaluating ambient occlusion approximations where reflected ambient radiance is linear in accessibility [S1, unofficial].
*   **Limitations:** Requires a high-quality reference image (e.g., 5000 samples/pixel) for accurate evaluation, which can be computationally expensive to generate. It is specific to AO approximation quality and not a general-purpose image quality metric like PSNR or SSIM.
*   **When to use:** When evaluating the perceptual quality of ambient occlusion approximations, especially in contexts where human visual sensitivity to dark regions and gradients is critical.
*   **When not to use:** When a general-purpose image quality metric is needed, or when computational resources for generating a high-quality reference are unavailable.

## Background
The metric was introduced by Sean McGuire in the context of Ambient Occlusion Volumes (AOV) [S1, unofficial]. It was designed to provide a quantitative measure of error for AO approximations that better correlates with human visual perception than raw pixel MSE. The metric is based on the observation that reflected ambient radiance is linear in accessibility, and the human visual system exhibits decreasing marginal sensitivity to changes in radiance [S1, unofficial].

## Sources
[S1] Ambient Occlusion Volumes, https://research.nvidia.com/sites/default/files/pubs/2010-06_Ambient-Occlusion-Volumes/McGuire10AOV.pdf, fetched 2026-10-28 (unofficial)
[S2] PDF Local Ambient Occlusion in Direct Volume Rendering - DiVA, https://www.diva-portal.org/smash/get/diva2:321233/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
