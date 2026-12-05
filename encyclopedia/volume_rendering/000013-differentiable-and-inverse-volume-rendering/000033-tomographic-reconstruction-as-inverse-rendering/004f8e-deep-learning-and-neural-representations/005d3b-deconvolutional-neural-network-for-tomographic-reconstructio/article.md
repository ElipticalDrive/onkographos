# Deconvolutional Neural Network for Tomographic Reconstruction
Also called: Inverse CNN, Transposed Convolution Network

## Overview
This method reconstructs a 2D plasma radiation profile (image) from 1D line-integrated bolometer measurements (vector) by acting as the logical inverse of a standard Convolutional Neural Network (CNN) [S1]. Unlike traditional algebraic reconstruction techniques that explicitly invert the line-integral forward model, this approach learns the inverse mapping directly from data, enabling full-pulse reconstruction in seconds rather than days [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 1D vector of $N=56$ bolometer measurements [S1].
*   **Output:** A 2D image of size $200 \times 120$ representing the plasma radiation profile [S1].

**Data Structures:**
The network consists of dense layers, a reshape operation, transposed convolutional layers, and a final convolutional layer [S1].
1.  **Dense Layers:** Two fully connected layers, each with 7500 nodes [S1].
2.  **Reshape:** The output of the second dense layer is reshaped into a 3D tensor of size $25 \times 15 \times 20$ [S1]. This is interpreted as 20 feature maps, each of spatial size $25 \times 15$ [S1].
3.  **Transposed Convolutions:** A series of transposed convolutional layers that upsample the feature maps [S1].
4.  **Final Convolution:** A standard convolutional layer with stride 1 [S1].

**Algorithm Steps:**
1.  **Input Processing:** The 56-element input vector is passed through the first dense layer (7500 nodes) [S1].
2.  **Hidden Representation:** The output of the first dense layer is passed through the second dense layer (7500 nodes) [S1].
3.  **Reshaping:** The 7500-element output vector is reshaped into a 3D tensor of shape $(25, 15, 20)$ [S1].
4.  **Upsampling:** A series of transposed convolutions are applied to the feature maps [S1]. Each transposed convolution uses a stride of 2 pixels to double the height and width of the feature maps [S1]. This process upsamples the feature maps from $25 \times 15$ to $200 \times 120$ [S1].
5.  **Output Generation:** A final convolutional layer with a stride of 1 is applied to the upsampled feature maps to generate the $200 \times 120$ output image [S1].

**Formulas:**
The transposed convolution is defined as the inverse of the standard convolution [S1]. If a sliding window is applied to the output of the transposed convolution, the result is the feature map given as input [S1]. Mathematically, learning a transposed convolution is equivalent to learning a weight matrix that is the transpose of a regular convolution weight matrix [S1].

**Parameters:**
*   **Upsampling Stride:** 2 pixels for all transposed convolutional layers [S1].
*   **Final Convolution Stride:** 1 [S1].
*   **Learning Rate:** $10^{-4}$ [S1].
*   **Batch Size:** 411 [S1].
*   **Optimizer:** Adaptive gradient descent algorithm [S1].
*   **Training Data:** 21,783 sample tomograms (90% of 24,203 total) [S1].
*   **Validation Data:** 2,420 sample tomograms (10% of 24,203 total) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def deconvolutional_tomography(input_vector, weights):
    """
    Reconstructs a 200x120 plasma radiation profile from 56 bolometer measurements.
    """
    # Step 1: First Dense Layer (7500 nodes)
    h1 = np.dot(weights['dense1_w'], input_vector) + weights['dense1_b']
    
    # Step 2: Second Dense Layer (7500 nodes)
    h2 = np.dot(weights['dense2_w'], h1) + weights['dense2_b']
    
    # Step 3: Reshape to 3D tensor (25, 15, 20) -> 20 feature maps of size 25x15
    feature_maps = h2.reshape((25, 15, 20))
    
    # Step 4: Transposed Convolutions (Upsampling)
    # Each transposed conv doubles spatial dimensions with stride 2.
    # Progression: 25x15 -> 50x30 -> 100x60 -> 200x120 (3 steps)
    # Note: Exact kernel sizes and padding are not specified in sources [S1].
    fm1 = transposed_conv_step(feature_maps, weights['transposed_conv_weights'][0])
    fm2 = transposed_conv_step(fm1, weights['transposed_conv_weights'][1])
    fm3 = transposed_conv_step(fm2, weights['transposed_conv_weights'][2])
    
    # Step 5: Final Convolution (Stride 1)
    # Generates the 200x120 output image
    output_image = convolution_step(fm3, weights['final_conv_weights'])
    
    return output_image

def transposed_conv_step(input_tensor, kernel):
    # Standard transposed convolution for stride 2:
    # Pad input with 1 zero on each spatial dimension, then convolve with kernel.
    # This doubles the spatial size.
    padded = np.pad(input_tensor, ((1, 1), (1, 1), (0, 0)), mode='constant')
    out_h, out_w = input_tensor.shape[0] * 2, input_tensor.shape[1] * 2
    output = np.zeros((out_h, out_w, input_tensor.shape[2]))
    kh, kw = kernel.shape[0], kernel.shape[1]
    for i in range(out_h):
        for j in range(out_w):
            for c in range(input_tensor.shape[2]):
                val = 0.0
                for ki in range(kh):
                    for kj in range(kw):
                        pi = i - (kh // 2) + ki
                        pj = j - (kw // 2) + kj
                        if 0 <= pi < padded.shape[0] and 0 <= pj < padded.shape[1]:
                            val += padded[pi, pj, c] * kernel[ki, kj, c]
                output[i, j, c] = val
    return output

def convolution_step(input_tensor, kernel):
    # Standard convolution with stride 1
    out_h, out_w = input_tensor.shape[0] - kernel.shape[0] + 1, input_tensor.shape[1] - kernel.shape[1] + 1
    output = np.zeros((out_h, out_w, kernel.shape[2]))
    kh, kw = kernel.shape[0], kernel.shape[1]
    for i in range(out_h):
        for j in range(out_w):
            for c in range(kernel.shape[2]):
                val = 0.0
                for ki in range(kh):
                    for kj in range(kw):
                        val += input_tensor[i+ki, j+kj, c] * kernel[ki, kj, c]
                output[i, j, c] = val
    return output
```

**Edge Cases and Pitfalls:**
*   **Overfitting:** The validation error began to increase after epoch 6911, indicating overfitting [S1]. The weights from epoch 6911 were selected to prevent this [S1].
*   **Data Preprocessing:** Previous versions required data preprocessing, but this architecture removes that requirement, allowing direct input of bolometer data [S1].

## Subtopics

### [Deep Learning for Plasma Tomography](19607-deep-learning-for-plasma-tomography.md)
Reconstructs a 3D plasma emissivity volume from 2D bolometer projection data using a fully convolutional neural network trained end-to-end. It differs from traditional algebraic reconstruction techniques by learning the inverse mapping directly from data, bypassing the explicit inversion of the line-integral forward model.

## Operating characteristics
*   **Time Complexity:** The method provides a large computational speedup compared to iterative constrained optimization methods [S1]. Full-pulse reconstruction (6000 reconstructions) takes seconds instead of 250 days [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:**
    *   **Hardware:** Nvidia Titan X GPU [S1].
    *   **Training Duration:** 60 hours (12,652 epochs) to reach minimum validation error at epoch 6,911 [S1].
    *   **Minimum Validation Error:** ~10 kW m$^{-3}$ (pixel-wise mean absolute error) [S1].
    *   **Quality Metrics (Validation Set):** Mean SSIM 0.9573, Mean PSNR 33.791, Mean NRMSE 0.0678 [S1].
*   **Scaling:** The network was trained on a wide range of pulses from 80000 (Aug. 2011) to 92504 (Nov. 2016), demonstrating robustness to potential bolometer system degradation over 5 years [S1].
*   **Strengths:** High accuracy with significant computational speedup; enables detailed time evolution analysis of radiation profiles; no data preprocessing required [S1].
*   **Limitations:** Prone to overfitting if training is not stopped early (e.g., at epoch 6911) [S1].

## Background
*   **Origin:** Based on previous work [14] which used deconvolutional networks with convolution+upsampling layers [S1]. This work improved the architecture by replacing those with proper transposed convolutions and removing data preprocessing requirements [S1].
*   **History:** The method was developed for the JET tokamak to analyze time evolution of radiation profiles during disruptions and impurity transport [S1]. It leverages the success of CNNs in image processing by inverting the typical CNN structure (input image, output vector) to suit tomography (input vector, output image) [S1].

## Sources
[S1] Full-pulse Tomographic Reconstruction with Deep Neural Networks, https://arxiv.org/abs/1802.02242v1, fetched 2026-10-26
