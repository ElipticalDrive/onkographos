# Deep Learning for Plasma Tomography

Also called: CNN-based Tomography, Neural Network Tomography

## Overview
Reconstructs a 3D plasma emissivity volume from 2D bolometer projection data using a fully convolutional neural network trained end-to-end [S1, unofficial]. It builds on [Deconvolutional Neural Network for Tomographic Reconstruction](17350-deconvolutional-neural-network-for-tomographic-reconstructio.md) by learning the inverse mapping directly from data, bypassing the explicit inversion of the line-integral forward model [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 1D vector of 56 bolometer readings (counts), shape `(56,)`, dtype `float32` [S1, unofficial].
*   **Output:** A 3D tensor representing the reconstructed emissivity volume, shape `(196, 117, 1)` after slicing, dtype `float32` [S1, unofficial].

**Data Structures:**
*   **Training Data:** Pairs of `(X, Y)` where `X` is the bolometer vector and `Y` is the ground truth emissivity volume, stored in HDF5 format [S1, unofficial].
*   **Normalization:** Input and target values are clipped to non-negative values and divided by $10^6$ to convert from raw counts to MW m$^{-3}$ [S1, unofficial].

**Algorithm Steps:**
1.  **Preprocessing:** Load bolometer data `bolo`. Clip negative values to zero and normalize: `bolo = np.clip(bolo, 0., None) / 1e6` [S1, unofficial].
2.  **Encoding:** Pass the input vector through two Dense layers. Each layer has 750 units with ReLU activation [S1, unofficial].
3.  **Reshaping:** Reshape the output of the second Dense layer into a 3D tensor of shape `(25, 15, 20)` [S1, unofficial].
4.  **Upsampling:** Apply three `Conv2DTranspose` layers sequentially. Each layer uses: kernel size `(3, 3)`, stride `(2, 2)`, padding `'same'`, 20 filters, and ReLU activation [S1, unofficial].
5.  **Final Convolution:** Apply a `Conv2D` layer with: kernel size `(3, 3)`, stride `(1, 1)`, padding `'same'`, 1 filter, and ReLU activation [S1, unofficial].
6.  **Slicing:** Slice the output tensor `t` using `t[:, 2:-2, 2:-3, 0]` to produce the final volume [S1, unofficial].

**Training:**
*   **Loss Function:** Mean Absolute Error (MAE) [S1, unofficial]:
    $$ L = \frac{1}{N} \sum_{i=1}^{N} |Y_{valid} - Y_{pred}| $$
    where $Y_{valid}$ is the ground truth and $Y_{pred}$ is the network output [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
*   **Learning Rate:** $1 \times 10^{-4}$ [S1, unofficial].
*   **Batch Size:** 2632 samples [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.ndimage import convolve as nd_convolve

def relu(x):
    return np.maximum(0, x)

def conv2d(x, filters, kernel_size, strides, padding):
    # Standard 2D convolution with specified parameters
    # x shape: (H, W, C_in), filters shape: (KH, KW, C_in, C_out)
    out_h = (x.shape[0] + 2 * padding - kernel_size[0]) // strides[0] + 1
    out_w = (x.shape[1] + 2 * padding - kernel_size[1]) // strides[1] + 1
    out = np.zeros((out_h, out_w, filters.shape[3]))
    for i in range(filters.shape[3]):
        out[:, :, i] = nd_convolve(x[:, :, 0], filters[:, :, 0, i], mode='constant')
    return out

def conv2d_transpose(x, filters, kernel_size, strides, padding):
    # Standard 2D transposed convolution (deconvolution)
    # Upsamples spatial dimensions by strides factor
    out_h = (x.shape[0] - 1) * strides[0] + kernel_size[0]
    out_w = (x.shape[1] - 1) * strides[1] + kernel_size[1]
    out = np.zeros((out_h, out_w, filters.shape[3]))
    for i in range(filters.shape[3]):
        out[:, :, i] = nd_convolve(x[:, :, 0], filters[:, :, 0, i][::-1, ::-1, :], mode='constant')
    return out

def forward_pass(input_vector, W1, b1, W2, b2, conv_params):
    # Step 2: Two Dense layers (750 units, ReLU)
    x = relu(input_vector @ W1 + b1)
    x = relu(x @ W2 + b2)
    
    # Step 3: Reshape to (25, 15, 20)
    x = x.reshape(25, 15, 20)
    
    # Step 4: Three Conv2DTranspose layers (kernel 3x3, stride 2x2, padding same, 20 filters, ReLU)
    for _ in range(3):
        x = relu(conv2d_transpose(x, filters=conv_params['trans_filters'], kernel_size=(3, 3), strides=(2, 2), padding='same'))
    
    # Step 5: Conv2D layer (kernel 3x3, stride 1x1, padding same, 1 filter, ReLU)
    x = relu(conv2d(x, filters=conv_params['final_filters'], kernel_size=(3, 3), strides=(1, 1), padding='same'))
    
    # Step 6: Slicing to (196, 117, 1)
    output = x[:, 2:-2, 2:-3, 0]
    return output

def preprocess_bolo(bolo_raw):
    # Clip negative values to 0 and normalize by 1e6
    return np.clip(bolo_raw, 0.0, None) / 1e6

def compute_loss(y_valid, y_pred):
    return np.mean(np.abs(y_valid - y_pred))
```

**Parameters:**
*   Learning rate: $10^{-4}$ [S1, unofficial].
*   Batch size: 2632 [S1, unofficial].
*   Optimizer: Adam [S1, unofficial].

**Pitfalls:**
*   Bolometer readings can be negative due to noise or calibration. These must be clipped to zero before normalization to prevent invalid inputs [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Applied to JET tokamak data. Specific accuracy metrics (e.g., RMSE) are not provided in the source, only training/validation loss plots [S1, unofficial].
*   **Strengths:** End-to-end learning avoids manual feature engineering and explicit inversion of the projection matrix [S1, unofficial].
*   **Limitations:** Requires large amounts of labeled training data (ground truth emissivity volumes) which may be simulated or from high-fidelity diagnostics [S1, unofficial]. Generalization to unseen plasma scenarios may be limited [S1, unofficial].

## Background
*   **Origin:** Developed by diogoff for plasma tomography using bolometer data from the JET tokamak [S1, unofficial].
*   **Application:** Used for plasma tomography and disruption prediction [S1, unofficial].
*   **Data Source:** JET tokamak bolometer data [S1, unofficial].

## Sources
[S1] diogoff/plasma-tomography, https://github.com/diogoff/plasma-tomography, fetched 2026-10-27 (unofficial)
