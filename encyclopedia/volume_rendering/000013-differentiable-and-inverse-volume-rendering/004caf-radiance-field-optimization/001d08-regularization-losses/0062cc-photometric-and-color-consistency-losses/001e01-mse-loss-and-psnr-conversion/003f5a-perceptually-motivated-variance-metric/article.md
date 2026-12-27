# Perceptually-motivated variance metric

Also called: AO estimation error metric, log-mean and log-gradient MSE metric

## Overview
This metric quantifies the error of an 8-bit ambient occlusion (AO) approximation $T$ against a ray-traced reference $R$ by computing the mean squared error across the log-transformed mean values and log-transformed spatial gradients [S1, unofficial]. It is designed to align with human visual sensitivity to radiance and its changes, specifically tracking both absolute radiance and spatial variations with decreasing marginal sensitivity [S1, unofficial]. Unlike raw pixel MSE, which treats all errors equally, this metric penalizes errors in dark regions and sharp gradients more heavily, reflecting the linear relationship between reflected ambient radiance and accessibility [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An 8-bit "test" accessibility approximation image $T$ where $0 < T_{x,y} < 255$ for all pixels $(x,y)$ [S1, unofficial].
*   **Input:** A ray-traced reference image $R$ computed with high accuracy to serve as ground truth [S1, unofficial].
*   **Output:** A scalar error value $E[T]$ representing the perceptual variance error [S1, unofficial].

**Data Structures:**
*   $T, R$: 2D arrays of unsigned 8-bit integers (or normalized floats) [S1, unofficial].
*   Gradients: 2D arrays for horizontal ($\frac{\partial T}{\partial x}$) and vertical ($\frac{\partial T}{\partial y}$) differences [S1, unofficial].

**Definitions:**
*   $\text{MSE}(A, B)$: The mean squared error between two images $A$ and $B$, calculated as $\frac{1}{N} \sum_{i} (A_i - B_i)^2$, where $N$ is the number of pixels [G].
*   $\log^\dagger x$: A modified logarithm function defined as $\text{sign}(x) \cdot \log(|x| + 1)$ [S1, unofficial]. This function preserves the sign of the input and avoids singularities at $x=0$ by adding 1 to the absolute value before taking the natural logarithm [S1, unofficial].

**Steps:**
1.  Compute the horizontal and vertical spatial gradients of the test image $T$ and reference image $R$ [S1, unofficial].
2.  Apply the modified logarithm $\log^\dagger$ to $T$ and $R$ to obtain $L_{test} = \log^\dagger T$ and $L_{ref} = \log^\dagger R$ [S1, unofficial].
3.  Apply $\log^\dagger$ to the horizontal and vertical gradients of both $T$ and $R$ [S1, unofficial].
4.  Calculate the mean squared error between the log-transformed test and reference images: $\text{MSE}_{mean} = \text{MSE}(L_{test}, L_{ref})$ [S1, unofficial].
5.  Calculate the mean squared error between the log-transformed horizontal gradients: $\text{MSE}_{x} = \text{MSE}(\log^\dagger \nabla_x T, \log^\dagger \nabla_x R)$ [S1, unofficial].
6.  Calculate the mean squared error between the log-transformed vertical gradients: $\text{MSE}_{y} = \text{MSE}(\log^\dagger \nabla_y T, \log^\dagger \nabla_y R)$ [S1, unofficial].
7.  Combine the errors using the formula:
    $$E[T] = \text{MSE}_{mean} + \frac{1}{2} \left( \text{MSE}_{x} + \text{MSE}_{y} \right)$$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def log_dag(x):
    """Modified logarithm: sign(x) * log(|x| + 1)"""
    return math.copysign(1, x) * math.log(abs(x) + 1)

def mse(a, b):
    """Mean squared error between two 2D images."""
    n = len(a) * len(a[0])
    return sum((a[i][j] - b[i][j]) ** 2 for i in range(len(a)) for j in range(len(a[0]))) / n

def compute_gradients(image):
    """Compute horizontal and vertical gradients using forward finite differences."""
    height = len(image)
    width = len(image[0])
    grad_x = [[0.0] * width for _ in range(height)]
    grad_y = [[0.0] * width for _ in range(height)]
    for i in range(height):
        for j in range(width):
            if j < width - 1:
                grad_x[i][j] = image[i][j+1] - image[i][j]
            if i < height - 1:
                grad_y[i][j] = image[i+1][j] - image[i][j]
    return grad_x, grad_y

def perceptually_motivated_variance_metric(T, R):
    """
    Compute the perceptually-motivated variance metric.
    T: 2D array of test approximation (8-bit values, 0 < T < 255)
    R: 2D array of ray-traced reference image
    """
    # Step 1: Compute gradients
    T_grad_x, T_grad_y = compute_gradients(T)
    R_grad_x, R_grad_y = compute_gradients(R)

    # Step 2 & 3: Log-transform images and gradients
    T_log = [[log_dag(T[i][j]) for j in range(len(T[0]))] for i in range(len(T))]
    R_log = [[log_dag(R[i][j]) for j in range(len(R[0]))] for i in range(len(R))]
    T_grad_x_log = [[log_dag(T_grad_x[i][j]) for j in range(len(T_grad_x[0]))] for i in range(len(T_grad_x))]
    R_grad_x_log = [[log_dag(R_grad_x[i][j]) for j in range(len(R_grad_x[0]))] for i in range(len(R_grad_x))]
    T_grad_y_log = [[log_dag(T_grad_y[i][j]) for j in range(len(T_grad_y[0]))] for i in range(len(T_grad_y))]
    R_grad_y_log = [[log_dag(R_grad_y[i][j]) for j in range(len(R_grad_y[0]))] for i in range(len(R_grad_y))]

    # Step 4, 5, 6: Compute MSE between test and reference
    mse_mean = mse(T_log, R_log)
    mse_x = mse(T_grad_x_log, R_grad_x_log)
    mse_y = mse(T_grad_y_log, R_grad_y_log)

    # Step 7: Combine
    return mse_mean + 0.5 * (mse_x + mse_y)
```

**Parameters:**
*   $R$: The reference image must be computed with high accuracy to serve as a reliable ground truth. The source specifies using 5000 samples per pixel for the ray-traced reference [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Values:** The standard logarithm is undefined at 0. The metric uses $\log^\dagger$ which adds 1 inside the log and preserves the original sign, preventing numerical singularities when $T$ or its gradients approach 0 [S1, unofficial].
*   **Boundary Conditions:** Gradient computation requires handling image boundaries. The pseudocode uses zero-difference (clamping) for boundaries, but other schemes (e.g., mirroring) may be used depending on implementation needs [G]. The source does not specify the gradient boundary condition explicitly [S1, unofficial].

## Subtopics

### LAO Illumination Quality Measurement
A variant used for Local Ambient Occlusion (LAO) in direct volume rendering [S2, unofficial]. Instead of using the log-mean/log-gradient MSE, it quantifies LAO quality using perceptually adapted color error in the CIE 1976 L*u*v* (CIELUV) color space, providing Just Noticeable Difference (JND) metrics ($\Delta E$) [S2, unofficial]. Performance tests on an Nvidia GeForce 8800 Ultra showed that LAO maps for a $512 \times 256 \times 256$ voxel volume at 4.4:1 data reduction took 63 ms/ray [S2, unofficial]. Data reduction of 92.8:1 resulted in $\Delta E_{\text{RMS}} = 6.0$ and $\Delta E_6 = 18.0$ percent compared to an 8.5:1 reference, while 15.7:1 reduction resulted in $\Delta E_{\text{RMS}} = 3.8$ and $\Delta E_6 = 4.7$ percent [S2, unofficial]. Illumination quality degrades sharply when using 16 or 8 ray directions compared to 128 directions (gold standard), although LAO appearance is maintained [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The metric requires computing gradients and applying logarithmic transformations to all pixels, which is $O(N)$ where $N$ is the number of pixels. The MSE calculation is also $O(N)$. Thus, the total time complexity is linear with respect to the image resolution [G].
*   **Memory Complexity:** $O(N)$ to store the test image, reference image, their gradients, and log-transformed versions [G].
*   **Strengths:** Aligns with human visual perception by tracking both radiance and spatial changes with decreasing marginal sensitivity. It is particularly effective for evaluating ambient occlusion approximations where reflected ambient radiance is linear in accessibility [S1, unofficial].
*   **Limitations:** Requires a high-quality reference image (e.g., 5000 samples/pixel) for accurate evaluation, which can be computationally expensive to generate [S1, unofficial].
*   **When to use:** When evaluating the perceptual quality of ambient occlusion approximations, especially in contexts where human visual sensitivity to dark regions and gradients is critical [S1, unofficial].
*   **When not to use:** When a general-purpose image quality metric is needed, or when computational resources for generating a high-quality reference are unavailable [G].

## Background
The metric was introduced in the context of Ambient Occlusion Volumes (AOV) [S1, unofficial]. It was designed to provide a quantitative measure of error for AO approximations that better correlates with human visual perception than raw pixel MSE [S1, unofficial]. The metric is based on the observation that reflected ambient radiance is linear in accessibility, and the human visual system exhibits decreasing marginal sensitivity to changes in radiance [S1, unofficial].

## Sources
[S1] Ambient Occlusion Volumes, https://research.nvidia.com/sites/default/files/pubs/2010-06_Ambient-Occlusion-Volumes/McGuire10AOV.pdf, fetched 2026-10-28 (unofficial)
[S2] PDF Local Ambient Occlusion in Direct Volume Rendering - DiVA, https://www.diva-portal.org/smash/get/diva2:321233/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
