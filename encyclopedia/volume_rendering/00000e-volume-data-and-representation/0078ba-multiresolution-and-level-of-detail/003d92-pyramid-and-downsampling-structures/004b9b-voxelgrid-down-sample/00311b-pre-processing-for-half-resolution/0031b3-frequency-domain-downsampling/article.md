# Frequency-Domain Downsampling

Also called: 3D Downsampling Module, FFT-based Downsampling, Fourier Downsampling

## Overview
Frequency-Domain Downsampling reduces high-resolution volumetric data to a low-resolution counterpart by transforming the data into the frequency domain, applying a low-pass filter, and transforming back to the spatial domain [S1]. It is a non-parametric, training-free module designed to serve as a pre-processing step for subsequent implicit neural representations or super-resolution tasks [S1].

## How it works
**Inputs and Outputs**
- Input: A high-resolution 3D volume $x$ [S1].
- Output: A low-resolution 3D volume $y$ [S1].
- Noise term: A noise vector $n$ added to the output [S1].

**Data Structures**
- The input volume $x$ is treated as a 3D tensor of voxel intensities [G].
- The frequency domain representation is a complex-valued 3D tensor resulting from the Fast Fourier Transform (FFT) [G].
- The low-pass filter $D$ is a 3D mask in the frequency domain, typically matching the high-resolution volume dimensions before cropping [S1].

**Steps**
1. **Forward FFT**: Apply the 3D Fast Fourier Transform to the high-resolution input volume $x$ to obtain its frequency domain representation $F_{HR}(x)$ [S1].
2. **Low-Pass Filtering**: Multiply the frequency domain representation by the low-pass filter $D$ [S1]. This step eliminates high-frequency components [S1]. The operation is $F_{filtered} = D \cdot F_{HR}(x)$ [S1].
3. **Inverse FFT**: Apply the 3D Inverse Fast Fourier Transform corresponding to the low-resolution regime to the filtered frequency data [S1]. This yields the spatial domain low-resolution volume [S1].
4. **Noise Addition**: Add the noise term $n$ to the result to produce the final output $y$ [S1].

**Formula**
The relationship between the high-resolution volume $x$ and the low-resolution volume $y$ is modeled as [S1]:

$$ y = F_{LR}^{-1} D F_{HR} x + n $$

Where:
- $x$: High-resolution volume.
- $y$: Low-resolution volume.
- $F_{HR}$: FFT operator for the high-resolution regime.
- $F_{LR}^{-1}$: Inverse FFT operator for the low-resolution regime.
- $D$: Low-pass operator in the frequency domain.
- $n$: Noise term.

**Parameters**
- $D$: The low-pass filter operator in the frequency domain. It is controllable and generates downsampling scales of $\times 1/2$, $\times 1/4$, and $\times 1/8$ [S1].
- $s$: The downsampling scale. Tested values are $1/2$, $1/4$, and $1/8$ [S1]. Non-standard scales (e.g., $1/3, 1/5$) are avoided due to complexity and inconsistency [S1].
- $n$: Noise term. The source mentions adding noise $n$ to the output $y$ but does not specify its distribution or magnitude [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def frequency_domain_downsample(x, scale, noise_std=0.0):
    """
    Downsample a 3D volume using frequency-domain filtering.
    
    Args:
        x (np.ndarray): High-resolution 3D volume of shape (H, W, D).
        scale (float): Downsampling scale (e.g., 0.5 for 1/2, 0.25 for 1/4).
        noise_std (float): Standard deviation for the noise term n.
        
    Returns:
        np.ndarray: Low-resolution 3D volume y.
    """
    # 1. Apply high-resolution FFT
    F_HR = np.fft.fftn(x)
    
    # 2. Create and apply low-pass filter D
    H, W, D = x.shape
    new_H, new_W, new_D = int(H * scale), int(W * scale), int(D * scale)
    
    # Create a zero mask of the same shape as F_HR
    D_mask = np.zeros((H, W, D), dtype=np.float64)
    
    # Define the center of the volume
    cH, cW, cD = H // 2, W // 2, D // 2
    
    # Define the half-dimensions for the low-pass region
    hH, hW, hD = new_H // 2, new_W // 2, new_D // 2
    
    # Fill the central region of the mask with ones (pass-through)
    # Standard FFT centering places DC component at the center [G]
    D_mask[cH-hH:cH+hH+(new_H%2), cW-hW:cW+hW+(new_W%2), cD-hD:cD+hD+(new_D%2)] = 1.0
    
    # Multiply by the low-pass filter
    F_filtered = F_HR * D_mask
    
    # 3. Apply inverse low-resolution FFT
    # Crop the filtered spectrum to the low-resolution size before IFFT
    # to match the F_LR^-1 operator in the formula [G]
    start_H, start_W, start_D = (H - new_H) // 2, (W - new_W) // 2, (D - new_D) // 2
    F_LR = F_filtered[start_H:start_H+new_H, start_W:start_W+new_W, start_D:start_D+new_D]
    y_full = np.fft.ifftn(F_LR).real
    
    # 4. Add noise term n
    # Note: The source does not specify the exact mask shape or noise distribution [S1].
    if noise_std > 0:
        n = np.random.normal(0, noise_std, y_full.shape)
        y = y_full + n
    else:
        y = y_full
        
    return y
```

**Edge Cases and Pitfalls**
- **Non-standard scales**: Scales like $1/3$ or $1/5$ are avoided as they introduce unnecessary complexity and inconsistencies [S1].
- **Noise**: The addition of noise $n$ is mentioned but not defined. Its purpose (e.g., regularization, privacy) is not explained [S1].

## Subtopics

### [K-space subsampling for low-resolution generation](19804-k-space-subsampling-for-low-resolution-generation.md)
Generates a low-resolution volumetric representation from a high-resolution input by subsampling the central region of its Fourier transform (k-space) and reconstructing via inverse transform. It differs from spatial downsampling by retaining only low-frequency components, serving as a frequency-domain alternative to spatial pooling.

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1].
- **Memory Complexity**: Not given in the sources [S1].
- **Performance**: The module is non-parametric and does not require training, making it computationally efficient to apply [S1].
- **Strengths**: Preserves essential information while reducing data size; controllable via the filter $D$ [S1].
- **Limitations**: The source does not provide specific performance metrics or hardware benchmarks. The addition of noise $n$ may affect reconstruction quality if not carefully controlled [S1].
- **When to use**: Suitable as a pre-processing step for implicit neural representations or super-resolution tasks where memory efficiency is critical [S1].

## Background
The method originates from research on end-to-end implicit neural representation architectures for medical volume data [S1]. It leverages the widespread use of Fourier Transform techniques in medical imaging [S1]. The specific implementation was proposed to address the trade-off between compression efficiency and reconstruction accuracy in medical imaging applications [S1].

## Sources
[S1] An end-to-end implicit neural representation architecture for medical volume data., https://doi.org/10.1371/journal.pone.0314944, fetched 2026-10-26
