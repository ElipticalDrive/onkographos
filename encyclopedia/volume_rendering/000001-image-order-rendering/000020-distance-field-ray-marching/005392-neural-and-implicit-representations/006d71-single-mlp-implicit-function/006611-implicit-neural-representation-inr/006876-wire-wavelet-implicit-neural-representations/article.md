# WIRE (Wavelet Implicit Neural Representations)

Also called: Gabor Wavelet INR, Wavelet Implicit Neural Representations

## Overview
WIRE is an Implicit Neural Representation (INR) that uses a continuous complex Gabor wavelet as the activation nonlinearity in its Multi-Layer Perceptron (MLP) to achieve high accuracy, fast training, and robustness to noise by leveraging optimal space-frequency compactness [S1]. It differs from [SIREN](19545-implicit-neural-representation-inr.md) by adding a Gaussian window to provide spatial compactness, and from pure Gaussian activations by adding a complex exponential term to provide frequency compactness [S1]. This combination allows WIRE to decompose images as a linear combination of sparse images, providing high representational capacity for a given parameter count [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Coordinates $x \in \mathbb{R}^{D_i}$ (e.g., 2D image coordinates or 3D spatial coordinates) [S1].
*   **Output:** A real-valued scalar (e.g., pixel intensity, density, or color component) [S1].

**Data Structures:**
*   **Weights and Biases:** The MLP weights $W_m$ and biases $b_m$ are complex-valued to preserve phase relationships throughout the network [S1].
*   **Layer Outputs:** Intermediate activations $y_m$ are complex-valued [S1].
*   **Final Output:** The real part of the final network output is taken; the imaginary part is discarded [S1].

**Activation Function:**
The core nonlinearity is the Gabor wavelet $\sigma(x)$, defined as:
$$ \sigma(x) = \psi(x; \omega_0, s_0) = e^{j\omega_0 x} e^{-|s_0 x|^2} $$
where:
*   $\omega_0$ controls the frequency of the sinusoid [S1].
*   $s_0$ controls the spread (width) of the Gaussian envelope [S1].
*   $j$ is the imaginary unit [S1].

An alternate form for problems where complex weights are infeasible uses the real (or imaginary) part of the complex Gabor wavelet:
$$ \psi(x; \omega_0, s_0) = \sin(\omega_0 x)e^{-(s_0 x)^2} $$
Note that setting $s_0 = 0$ results in the pure sine nonlinearity used in SIREN, and setting $\omega_0 = 0$ results in the Gaussian nonlinearity [S1].

**Multi-dimensional Localization (2D WIRE):**
For multidimensional localization, the output of each unit is computed by augmenting the Gabor wavelet with additional Gaussian windows:
$$ y_m = \psi(W_m y_{m-1} + b^{(1)}_m; \omega_0, s_0) \cdot e^{-\sum_{k=2}^{D_m} |s_0 (W_m y_{m-1} + b_m)|^2} $$
This ensures activations are compact along both spatial axes, whereas 1D WIRE blurs features along one axis when representing sparse point singularities [S1].

**Parameters:**
*   **$\omega_0, s_0$:** Default hyperparameters for standard image representation are $\omega_0 = 20$ and $s_0 = 10$ [S1]. A Constant-Q embodiment sets $\omega_0 s_0 = Q$ for constant fractional bandwidth [S1].
*   **Learning Rate:** WIRE performs best with a high learning rate of $2 \times 10^{-2}$ [S1].
*   **Hidden Layers:** Fixed to 2 for standard image representation experiments [S1]. Using $\ge 3$ layers causes performance to converge to SIREN/Gaussian levels, increases computational cost, and often causes instability [S1].
*   **Hidden Features:** For NeRF applications, 128 features are used per layer (calculated as $182/\sqrt{2}$) to account for parameter doubling from complex weights [S1].

**Initialization:**
WIRE is robust to initialization and works with standard uniform initialization [S1]. However, SIREN-like initialization yields up to 1 dB higher accuracy [S1]:
*   First layer weights: $U(-1/N, 1/N)$
*   Subsequent layer weights: $U(-6/(\omega_0 N), 6/(\omega_0 N))$
where $N$ is the number of input features (fan-in) to the layer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import cmath
import random

def gabor_wavelet(x, omega_0, s_0, use_complex=True):
    if use_complex:
        return cmath.exp(1j * omega_0 * x) * cmath.exp(-(s_0 * x) ** 2)
    return math.sin(omega_0 * x) * math.exp(-(s_0 * x) ** 2)

def gabor_wavelet_2d(x, omega_0, s_0):
    z1 = x[0]
    gabor_val = math.sin(omega_0 * z1) * math.exp(-(s_0 * z1) ** 2)
    gauss_val = 1.0
    for coord in x[1:]:
        gauss_val *= math.exp(-(s_0 * coord) ** 2)
    return gabor_val * gauss_val

def linear(x, weight, bias):
    return [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(weight, bias)]

class WIREMLP:
    def __init__(self, input_dim, hidden_dim, output_dim, num_hidden_layers=2,
                 omega_0=20.0, s_0=10.0, use_complex_weights=True):
        self.num_hidden_layers = num_hidden_layers
        self.omega_0 = omega_0
        self.s_0 = s_0
        self.use_complex_weights = use_complex_weights
        self.weights = []
        self.biases = []
        n = input_dim
        self.weights.append([[complex(0, 0) for _ in range(n)] for _ in range(hidden_dim)])
        self.biases.append([complex(0, 0) for _ in range(hidden_dim)])
        for _ in range(num_hidden_layers - 1):
            self.weights.append([[complex(0, 0) for _ in range(hidden_dim)] for _ in range(hidden_dim)])
            self.biases.append([complex(0, 0) for _ in range(hidden_dim)])
        self.weights.append([[complex(0, 0) for _ in range(hidden_dim)] for _ in range(output_dim)])
        self.biases.append([complex(0, 0) for _ in range(output_dim)])
        self._init_weights(omega_0, input_dim, hidden_dim)

    def _init_weights(self, omega_0, input_dim, hidden_dim):
        for i in range(len(self.weights)):
            fan_in = len(self.weights[i][0])
            if i == 0:
                limit = 1.0 / fan_in
            else:
                limit = 6.0 / (omega_0 * fan_in)
            for j in range(len(self.weights[i])):
                self.weights[i][j] = complex(random.uniform(-limit, limit), random.uniform(-limit, limit))
                self.biases[i][j] = complex(0, 0)
        fan_in = len(self.weights[-1][0])
        limit = 1.0 / math.sqrt(fan_in)
        for j in range(len(self.weights[-1])):
            self.weights[-1][j] = complex(random.uniform(-limit, limit), random.uniform(-limit, limit))
            self.biases[-1][j] = complex(0, 0)

    def forward(self, x):
        h = x
        for i in range(self.num_hidden_layers + 1):
            h = linear(h, self.weights[i], self.biases[i])
            if i < self.num_hidden_layers:
                h = [gabor_wavelet(v, self.omega_0, self.s_0, self.use_complex_weights) for v in h]
        return [v.real for v in h] if self.use_complex_weights else h
```

## Operating characteristics
*   **Time and Memory Complexity:** WIRE converges an order of magnitude faster than SIREN and Gaussian INRs [S1]. However, using a large number of hidden layers ($\ge 3$) increases computational cost and often causes an unstable learning regime [S1].
*   **Measured Performance:**
    *   **Image Representation:** 43.2 dB PSNR on Kodak dataset (vs 42.4 dB SIREN, 40.0 dB Gauss) [S1].
    *   **Occupancy Volume:** 0.99 IOU on Thai statue mesh (vs 0.97 SIREN/Gauss) [S1].
    *   **Denoising:** 30.2 dB PSNR on DIV2K with 17.6 dB input noise (vs 28.1 dB DIP, 30.1 dB Gauss) [S1].
    *   **Super-Resolution:** 27.3 dB PSNR for 4x single image SR (vs 26.4 dB Bilinear, 25.6 dB SIREN) [S1].
    *   **NeRF:** WIRE achieves 0.1 dB higher accuracy than SIREN for 25, 50, and 75 training images, and 0.4 dB higher for 100 images [S1].
*   **Strengths:** High accuracy, fast training, robustness to noise and undersampling, sparse second-layer outputs enabling high approximation capacity for high-frequency signals [S1].
*   **Limitations:** Performance degrades to SIREN/Gaussian levels with $\ge 3$ hidden layers, increases computational cost, and often causes instability [S1]. 1D WIRE blurs features along one axis compared to 2D WIRE [S1].
*   **When to use:** Ideal for image representation, denoising, super-resolution, CT reconstruction, and NeRF training, especially when data is noisy or undersampled [S1].

## Background
WIRE was introduced in the paper "WIRE: Wavelet Implicit Neural Representations" by Vishwanath et al., published on arXiv in January 2023 [S1]. It was developed to address the trade-off between high accuracy and robustness in INRs, leveraging the optimal space-frequency compactness of Gabor wavelets from harmonic analysis [S1]. It builds on the properties of SIREN (sinusoidal activations) and Gaussian activations, inheriting their favorable traits while mitigating their weaknesses (global ringing for SIREN, compact but large error at edges for Gauss) [S1].

## Sources
[S1] WIRE: Wavelet Implicit Neural Representations, http://arxiv.org/abs/2301.05187v1, fetched 2026-10-27
