# GANrec

Also called: GAN-based tomographic reconstruction, Tomographic reconstruction with a generative adversarial network

## Overview
GANrec is a deep learning algorithm for tomographic reconstruction that uses a generative adversarial network (GAN) to solve the inverse of the Radon transform directly [S1]. It solves the problem of reconstructing 3D volumes from extremely undersampled data, such as missing-wedge or limited-angle tomography, where traditional algorithms suffer from severe artefacts due to missing data [S1]. Unlike supervised learning methods that require external training datasets, GANrec is a self-training procedure based on the physics model (forward projection consistency) and works for independent sinograms without additional training steps [S1]. Evaluations with synthetic data showed significant improvements in reconstruction accuracy, and it was validated on a real X-ray ptychographic tomography (PXCT) dataset of a macroporous zeolite particle [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sinogram $x$ (normalized) [S1].
*   **Output:** A candidate reconstruction (2D slice or 3D volume) [S1].

**Data Structures:**
*   **Generator $G$:** A neural network mapping sinogram to reconstruction [S1].
    *   Architecture: 4 fully connected (FC) layers followed by 9 convolutional (Conv) layers [S1].
    *   Input: Sinogram $x$ flattened to a 1D array [S1].
    *   Intermediate: The 1D array is reshaped into a 2D image after the FC layers [S1].
    *   Output: 2D candidate reconstruction image [S1].
*   **Discriminator $D$:** A neural network evaluating the consistency between the input sinogram and the model sinogram [S1].
    *   Architecture: 4 convolutional layers with stride 2 [S1].
    *   Input: Input sinogram $x$ and model sinogram $R(G(x))$ [S1].
    *   Output: 1D array of the feature pool from the last convolutional layer (no final fully connected layer) [S1].

**Formulas:**
The overall objective is defined as [S1]:
$$G(x)^* = \arg \min_G \max_D \mathcal{L}_{\text{TGAN}}(G, D) + \lambda \mathcal{L}_{L1}(G)$$

Where:
*   $\mathcal{L}_{\text{TGAN}}$ is the GAN loss calculated using sigmoid cross entropy [S1]:
    $$\mathcal{L}_{\text{TGAN}}(G, D) = \mathbb{E}_x[\log S(D(x))] + \mathbb{E}_x[\log(1 - S(D(x, R(G(x))))) ]$$
*   $\mathcal{L}_{L1}$ is the penalized L1 loss [S1]:
    $$\mathcal{L}_{L1}(G) = \|x - R(G(x))\|$$
*   $S(\cdot)$ is the sigmoid operator [S1].
*   $R(\cdot)$ is the Radon transform (forward projection) [S1].
*   $\lambda$ is the weighting factor for the L1 loss term [S1].

**Parameters:**
*   **Activation Functions:** Softplus for fully connected layers; ReLU for convolutional layers [S1].
*   **Iterations:** Initialization (first slice): 1000–2000 iterations [S1]. Subsequent slices: <100 iterations [S1].
*   **Image Size:** Tested on $256 \times 256$ pixels [S1].
*   **Hardware:** Distributed on GPU cluster (e.g., NVIDIA Tesla P100) [S1].

**Steps:**
1.  **Initialize:** Initialize weights for Generator $G$ and Discriminator $D$ [S1].
2.  **Slice Processing Strategy:** If the object is continuous along the rotation axis, process the first slice with 1000–2000 iterations [S1]. Use the final weights of $G$ and $D$ from the first slice as the initial weights for all remaining slices [S1].
3.  **Forward Pass (Generator):** For each iteration, pass the input sinogram $x$ to the generator $G$ [S1]. Flatten $x$ to 1D, pass through 4 FC layers (Softplus activation), reshape to 2D, and pass through 9 Conv layers (ReLU activation) to produce candidate reconstruction $I_{rec}$ [S1].
4.  **Forward Projection:** Compute the model sinogram $x_{model}$ by applying the Radon transform to $I_{rec}$: $x_{model} = R(I_{rec}) = R(G(x))$ [S1].
5.  **Discriminator Evaluation:** Pass the input sinogram $x$ and the model sinogram $x_{model}$ to the discriminator $D$ [S1]. $D$ consists of 4 Conv layers (stride 2, ReLU) and outputs a 1D feature vector from the last layer [S1].
6.  **Loss Calculation:** Compute $\mathcal{L}_{\text{TGAN}}$ using the sigmoid cross-entropy formula involving $D(x)$ and $D(x, x_{model})$ [S1]. Compute $\mathcal{L}_{L1} = \|x - x_{model}\|$ [S1]. Total Loss for Generator: $\mathcal{L}_G = \mathcal{L}_{\text{TGAN}} + \lambda \mathcal{L}_{L1}$ [S1]. Total Loss for Discriminator: $\mathcal{L}_D = \mathcal{L}_{\text{TGAN}}$ (maximized) [S1].
7.  **Optimization:** Update weights of $G$ and $D$ using gradient descent/ascent to minimize $\mathcal{L}_G$ and maximize $\mathcal{L}_D$ [S1].
8.  **Repeat:** Iterate steps 3–7 for the specified number of iterations [S1].
9.  **Output:** The final candidate reconstruction $I_{rec}$ from the last iteration [S1].

**Edge Cases and Pitfalls:**
*   **Domain Mismatch:** Standard U-Net architectures are unsuitable because the input (sinogram) and output (image) are in different domains [S1]. The mixing architecture (FC + Conv) is required [S1].
*   **Noise/Artefacts:** Using only fully connected layers for image processing generates noise/artefacts due to the difficulty of fitting randomly initialized weights [S1]. Convolutional layers are necessary for refinement [S1].
*   **Normalization:** Input and output data for both $G$ and $D$ must be normalized to handle range changes [S1].
*   **Computational Cost:** GANrec is significantly slower than traditional algorithms and requires substantial computational power (e.g., GPU clusters) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def softplus(x):
    return np.log(1.0 + np.exp(np.clip(x, -500, 500)))

def relu(x):
    return np.maximum(0, x)

def conv2d(image, kernel, stride=1, padding=0):
    h, w = image.shape
    kh, kw = kernel.shape
    out_h = (h + 2 * padding - kh) // stride + 1
    out_w = (w + 2 * padding - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = np.sum(image[i*stride:i*stride+kh, j*stride:j*stride+kw] * kernel)
    return out

class Generator:
    def __init__(self, input_dim, fc_dim, img_h, img_w):
        self.fc_dim = fc_dim
        self.img_h, self.img_w = img_h, img_w
        self.fc_w = [np.random.randn(input_dim, fc_dim),
                     np.random.randn(fc_dim, fc_dim),
                     np.random.randn(fc_dim, fc_dim),
                     np.random.randn(fc_dim, img_h * img_w)]
        self.conv_kernels = [np.random.randn(3, 3) for _ in range(9)]

    def forward(self, sinogram_1d):
        x = sinogram_1d.flatten()
        for w in self.fc_w:
            x = x @ w.T
            x = softplus(x)
        image_2d = x.reshape(self.img_h, self.img_w)
        for k in self.conv_kernels:
            image_2d = relu(conv2d(image_2d, k))
        return image_2d

class Discriminator:
    def __init__(self, sin_h, sin_w):
        self.sin_h, self.sin_w = sin_h, sin_w
        self.conv_kernels = [np.random.randn(3, 3) for _ in range(4)]

    def forward(self, sin_real, sin_fake):
        x = np.stack([sin_real, sin_fake], axis=0)
        for k in self.conv_kernels:
            x = relu(conv2d(x, k, stride=2))
        return x.flatten()

def train_ganrec(sinogram_x, angles, img_h, img_w, num_iter_init=1500, num_iter_sub=100, lambda_l1=1.0):
    G = Generator(input_dim=sinogram_x.size, fc_dim=1024, img_h=img_h, img_w=img_w)
    D = Discriminator(sin_h=sinogram_x.shape[0], sin_w=sinogram_x.shape[1])

    for i in range(num_iter_init):
        rec_image = G.forward(sinogram_x)
        # Standard Radon transform computes line integrals for given angles [G]
        model_sinogram = radon_transform(rec_image, angles)
        
        disc_real = D.forward(sinogram_x, sinogram_x)
        disc_fake = D.forward(sinogram_x, model_sinogram)
        
        score_real = sigmoid(disc_real)
        score_fake = sigmoid(disc_fake)
        
        l_tgan_real = np.mean(np.log(score_real + 1e-8))
        l_tgan_fake = np.mean(np.log(1 - score_fake + 1e-8))
        l_tgan = l_tgan_real + l_tgan_fake
        
        l_l1 = np.linalg.norm(sinogram_x - model_sinogram)
        loss_g = l_tgan + lambda_l1 * l_l1
        
        # Update G weights to minimize loss_g
        # Update D weights to maximize l_tgan (minimize -l_tgan)
        pass

    return G
```

## Operating characteristics
*   **Time Complexity:** Iterative. Each iteration involves a forward pass through the generator, a Radon transform, a forward pass through the discriminator, and loss calculation [S1].
*   **Memory Complexity:** Depends on the network size and image dimensions. The generator uses 4 FC and 9 Conv layers; the discriminator uses 4 Conv layers [S1].
*   **Measured Performance:** On a GPU cluster node with four NVIDIA Tesla P100 processors, GANrec took approximately 0.07 seconds per iteration for a $256 \times 256$ pixel image [S1].
*   **Scaling:** The method is not competitive in speed compared to traditional algorithms [S1]. It requires significantly more computational power [S1].
*   **Strengths:** Excellent accuracy for extremely undersampled data (e.g., missing wedges up to $60^\circ$) where traditional algorithms fail [S1]. Does not require external training data [S1].
*   **Limitations:** Slow speed [S1]. Requires careful initialization (using the first slice to initialize weights for subsequent slices) [S1].
*   **When to use:** When data is extremely undersampled (limited-angle or missing-wedge tomography) and traditional reconstruction fails [S1].
*   **When not to use:** When speed is critical and sufficient angular data is available [S1].

## Background
*   **Origin:** Developed by Xiaogang Yang et al. at DESY (Hamburg, Germany) [S1].
*   **Paper:** "Tomographic reconstruction with a generative adversarial network" published in *Journal of Synchrotron Radiation* (2020) [S1].
*   **History:** The method integrates the Radon transform into a conditional GAN (Isola et al., 2017) [S1]. It was validated on synthetic data and a real X-ray ptychographic tomography (PXCT) dataset of a macroporous zeolite particle [S1].
*   **Usage:** Used for missing-wedge tomography, limited-angle tomography, and in situ PXCT studies under controlled gas and temperature conditions [S1]. The framework can be adapted to other inverse problems by replacing the Radon transform with the corresponding forward model (e.g., Fresnel diffraction propagation for phaseGAN) [S1].

## Sources
[S1] Tomographic reconstruction with a generative adversarial network, https://doi.org/10.1107/s1600577520000831, fetched 2026-10-27
