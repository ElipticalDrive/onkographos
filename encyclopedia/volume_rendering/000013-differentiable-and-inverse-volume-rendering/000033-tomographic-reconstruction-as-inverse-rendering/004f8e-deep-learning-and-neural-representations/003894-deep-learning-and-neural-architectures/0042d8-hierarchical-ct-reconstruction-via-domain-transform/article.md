# Hierarchical CT Reconstruction via Domain Transform

Also called: Hierarchical Domain Transform Decomposition, Hierarchical Deep Learning Tomographic Reconstruction, Hierarchical Deep Learning for Tomographic Reconstruction

## Overview
Hierarchical CT Reconstruction via Domain Transform is a deep learning framework that solves large-scale inverse problems, such as tomographic reconstruction, by decomposing the non-local, space-variant integral transform into a sequence of simpler, local hierarchical steps [S1, S2]. It introduces virtual intermediate data representations (partial line integrals) to bridge the gap between the sinogram domain and the voxel domain, thereby avoiding the need for a brute-force fully connected network [S1, S2]. Unlike generic fully connected networks that require $O(n^2)$ parameters for 2D data, this method uses sparse connections to achieve $O(n \log n)$ parameter complexity, making high-resolution 3D reconstruction computationally feasible [S2]. It builds on [Deep Learning and Neural Architectures](8282-deep-learning-and-neural-architectures.md) by applying a specific hierarchical decomposition strategy to the domain transform [S1].

## How it works
The method solves the tomographic inverse problem by transforming data from the line integral domain (sinogram) to the partial line integral domain, and finally to the voxel domain (image) [S1]. This breaks a large-scale non-local transform into a series of local transforms suitable for neural networks [S1].

### Inputs and Outputs
*   **Input:** Sinogram data $p(v)$, representing line integrals. For the standard implementation, this is a 2D array with dimensions corresponding to radial bins ($N_r$) and projection angles ($N_\theta$) [S1].
*   **Output:** Reconstructed image $f(u)$, representing voxel values in the spatial domain [S1].

### Data Structures
The data at each hierarchical stage $L$ is represented as a 3D tensor with dimensions:
1.  Number of depth bins ($N_t$)
2.  Number of projection angles ($N_\theta$)
3.  Number of radial bins ($N_r$) [S1]

The progression of these dimensions across stages $L=0$ to $L=5$ for a $512 \times 512$ reconstruction is:
*   $L=0$ (Line Integrals): $(1, 512, 512)$
*   $L=1$: $(2, 256, 512)$
*   $L=2$: $(8, 64, 512)$
*   $L=3$: $(32, 16, 512)$
*   $L=4$: $(128, 4, 512)$
*   $L=5$ (Image Voxels): $(512, 1, 512)$ [S1]

The total data size ($N_t \times N_\theta \times N_r$) remains approximately constant across stages to preserve information [S1].

### Formulas
The forward model is defined by the Fredholm integral equation of the first kind [S1]:
$$
p(v) = \int K(u,v)f(u)du
$$
where $K(u,v)$ is the kernel function. For CT, $K_{u,v} = \delta(u_x \cos v_\theta + u_y \sin v_\theta - v_r)$, where $\delta(\cdot)$ is the Dirac delta function, $u=(u_x,u_y)$ are image-domain coordinates, and $v=(v_r,v_\theta)$ are projection-domain coordinates [S1].

Virtual intermediate data $q_\alpha(v,t)$, representing partial line integrals, is synthesized by applying a window function $\Pi(\cdot)$ to the integration [S1]:
$$
q_\alpha(v,t) = \int K(u,v)f(u)\Pi\left(\frac{t-u}{\alpha}\right)du
$$
where:
*   $\Pi(x) = 1$ for $x < 0.5$ and $\Pi(x) = 0$ elsewhere [S1].
*   $\alpha$ is a scale factor controlling the window size [S1].
*   $t$ is a parameter specifying the location of the window [S1].

The limits of $\alpha$ define the boundaries of the hierarchy:
*   $\alpha \to \infty$: The window becomes infinite, $q_\alpha(v,t) = p(v)$ (line integral domain) [S1].
*   $\alpha \to 0$: The window becomes a Dirac delta impulse, $\lim_{\alpha \to 0} q_\alpha(v,t) = K(t,v)f(t)$, effectively yielding the voxel domain when $\theta=0$ and $\alpha$ equals the voxel size [S1].

### Parameters
*   $\alpha$: Scale factor for the window function. Decreases from $\infty$ to $0$ across stages [S1].
*   $t$: Location parameter for the window [S1].
*   $\Pi(x)$: Rectangular window function [S1].
*   Input dimensions: 512 radial bins, 512 projection angles [S1].
*   Output dimensions: $512 \times 512$ image [S1].
*   Number of stages: $O(\log n)$, where $n$ is the data dimension [S1].
*   Neighborhood size for sparse connections: Empirically 3 depths $\times$ 5 angles $\times$ 3 radial bins [S1].
*   Training Loss: Mean squared error [S1].
*   Optimizer: Stochastic gradient descent with a batch size of 20 [S1].
*   Weight Initialization: Sparse connections initialized with all ones; convolution kernels with Glorot uniform initializer [S1].
*   Hardware: NVIDIA Tesla V100 GPU [S1].

### Steps
1.  **Define Hierarchy:** Establish a sequence of integration windows $\alpha_1 > \alpha_2 > \dots > \alpha_N$. Define the data dimensions for each stage $L$ such that $N_\theta$ decreases and $N_t$ increases, keeping total size constant [S1].
2.  **Initialize Network:** Construct a feed-forward network with $L$ hierarchical stages (e.g., $L1$ to $L5$). Implement elementary partial reconstruction in each stage as a 'sparse connection' layer [S1].
3.  **Pre-training (Optional):** Pre-train sparse connection layers individually to initialize weights to a reasonable order of magnitude. This reduces total training time but does not affect the final loss function [S1].
4.  **End-to-End Training (Noise-Based):**
    *   Generate training pairs using 200 realizations of computer-generated white Gaussian random noise patterns and their corresponding distance-driven forward projections [S1].
    *   Train the entire network end-to-end without intermediate training labels [S1].
    *   To address vanishing gradients, update only a single network layer per iteration while freezing others. The layer to be updated is randomly selected at each iteration [S1].
    *   Exclude non-linear activation units during this phase to constrain the network to learning a linear inverse operator [S1].
5.  **End-to-End Training (Clinical Refinement):**
    *   Create training pairs by reprojecting 200 clinical CT images with parallel-beam geometry and inserting random noise [S1].
    *   Refine the network end-to-end [S1].
    *   Include non-linear activation units (e.g., ReLU) in convolutional layers to learn non-linear prior information [S1].
6.  **Reconstruction:**
    *   Input the measured sinogram $p(v)$ into the trained network [S1].
    *   Propagate through the hierarchical stages: $p(v) \to q_{\alpha_1}(v,t) \to \dots \to q_{\alpha_N}(v,t) \to f(u)$ [S1].
    *   In the final stage, set rotation angle $\theta=0$ so radial and depth coordinates $(r,t)$ become spatial coordinates $(x,y)$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def forward_projection(volume, angles, radial_bins):
    """Distance-driven forward projection [G]. Computes line integrals for given angles."""
    batch_size, height, width = volume.shape
    num_angles = len(angles)
    sinogram = np.zeros((batch_size, num_angles, radial_bins))
    for b in range(batch_size):
        for i, theta in enumerate(angles):
            # Rotate volume to align projection axis
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            # Simple ray-marching approximation for distance-driven projection
            for r in range(radial_bins):
                # Map radial bin to spatial coordinates
                x = r - radial_bins // 2
                # Sum along the projection line
                line_sum = 0.0
                for y in range(height):
                    # Inverse rotation to find voxel coordinates
                    vx = x * cos_t + y * sin_t
                    vy = -x * sin_t + y * cos_t
                    # Bilinear interpolation or nearest neighbor
                    line_sum += volume[b, int(vy), int(vx)]
                sinogram[b, i, r] = line_sum
    return sinogram

class SparseConnectionLayer:
    """Sparse connection layer where each input neuron connects to a small neighborhood of output neurons."""
    def __init__(self, neighborhood_shape, input_shape, output_shape):
        self.neighborhood_shape = neighborhood_shape  # e.g., (3, 5, 3)
        self.input_shape = input_shape
        self.output_shape = output_shape
        # Initialize weights as all ones for the sparse connections [S1]
        self.weights = np.ones(self.neighborhood_shape)
        
    def forward(self, inputs):
        """Forward operator: product of input data and sparse matrix [S1]."""
        outputs = np.zeros(self.output_shape)
        nt, ntheta, nr = self.input_shape
        out_nt, out_ntheta, out_nr = self.output_shape
        d_t, d_theta, d_r = self.neighborhood_shape
        
        for t in range(nt):
            for theta in range(ntheta):
                for r in range(nr):
                    # Map input to output neighborhood
                    for dt in range(d_t):
                        for d_theta in range(d_theta):
                            for dr in range(d_r):
                                out_t = t + dt
                                out_theta = theta + d_theta
                                out_r = r + dr
                                if 0 <= out_t < out_nt and 0 <= out_theta < out_ntheta and 0 <= out_r < out_nr:
                                    outputs[out_t, out_theta, out_r] += inputs[t, theta, r] * self.weights[dt, d_theta, dr]
        return outputs

    def backward(self, grad_output, inputs):
        """Backpropagation operator: product of transpose of sparse matrix and gradient [S1]."""
        grad_input = np.zeros(self.input_shape)
        nt, ntheta, nr = self.input_shape
        out_nt, out_ntheta, out_nr = self.output_shape
        d_t, d_theta, d_r = self.neighborhood_shape
        
        for t in range(nt):
            for theta in range(ntheta):
                for r in range(nr):
                    for dt in range(d_t):
                        for d_theta in range(d_theta):
                            for dr in range(d_r):
                                out_t = t + dt
                                out_theta = theta + d_theta
                                out_r = r + dr
                                if 0 <= out_t < out_nt and 0 <= out_theta < out_ntheta and 0 <= out_r < out_nr:
                                    grad_input[t, theta, r] += grad_output[out_t, out_theta, out_r] * self.weights[dt, d_theta, dr]
        return grad_input

class HierarchicalCTReconstruction:
    def __init__(self, stage_dimensions, neighborhood_shape):
        self.stages = []
        for i in range(len(stage_dimensions) - 1):
            input_shape = stage_dimensions[i]
            output_shape = stage_dimensions[i+1]
            self.stages.append(SparseConnectionLayer(neighborhood_shape, input_shape, output_shape))
            
    def forward(self, inputs):
        x = inputs
        for layer in self.stages:
            x = layer.forward(x)
        return x

def train_noise_based(model, num_samples=200, batch_size=20, epochs=100):
    """Noise-based training: updates single layer per iteration, no non-linear activations [S1]."""
    optimizer_lr = 0.01
    for epoch in range(epochs):
        for _ in range(num_samples // batch_size):
            # Generate random noise pattern
            noise = np.random.normal(size=(batch_size, 512, 512))
            # Compute forward projection
            sinogram = forward_projection(noise, angles=np.linspace(0, 2*np.pi, 512, endpoint=False), radial_bins=512)
            
            # Forward pass
            reconstruction = model.forward(sinogram)
            loss = np.mean((reconstruction - noise) ** 2)
            
            # Randomly select one layer to update [S1]
            layer_idx = np.random.randint(0, len(model.stages))
            layer = model.stages[layer_idx]
            
            # Backward pass for selected layer
            grad_output = 2 * (reconstruction - noise) / (batch_size * 512 * 512)
            grad_input = layer.backward(grad_output, sinogram)
            
            # Update weights
            layer.weights -= optimizer_lr * grad_input
            
def train_clinical(model, clinical_data, batch_size=20, epochs=100):
    """Clinical refinement: updates all layers, includes non-linear activations [S1]."""
    optimizer_lr = 0.01
    for epoch in range(epochs):
        for clinical_image, sinogram in clinical_data:
            reconstruction = model.forward(sinogram)
            loss = np.mean((reconstruction - clinical_image) ** 2)
            
            # Full backpropagation
            grad_output = 2 * (reconstruction - clinical_image) / (batch_size * 512 * 512)
            for layer in reversed(model.stages):
                grad_output = layer.backward(grad_output, sinogram)
                layer.weights -= optimizer_lr * grad_output
```

### Edge Cases and Pitfalls
*   **Vanishing Gradients:** During end-to-end training, gradients may vanish. This is addressed by updating only a single network layer per iteration while freezing others, with the layer randomly selected [S1].
*   **Parameter Explosion:** Implementing the method as fully connected layers would require $512^4$ (69 billion) parameters per stage, which is unrealistic. The sparse connection layer avoids this by storing only non-zero weights [S1].
*   **Noise Learning:** Using random noise training without non-linear activations constrains the network to learn a linear inverse operator, preventing it from adversely learning the appearance of noise as prior information [S1].
*   **Dimension Ratios:** The ratio of depth bins to projection angles between stages does not need to be a power of two or an integer, as the network is trained to perform resampling and interpolation [S1].

## Subtopics

### [Hierarchical CT Reconstruction via Partial Line Integrals](23797-hierarchical-ct-reconstruction-via-partial-line-integrals.md)
This method solves the tomographic inverse problem by decomposing the transformation from line integrals (sinograms) to image voxels into a hierarchy of incremental steps using an intermediate representation called partial line integrals. Unlike generic fully connected networks that require $O(n^2)$ parameters, this approach uses sparse connections to achieve $O(n \log n)$ parameter complexity, making high-resolution 3D reconstruction computationally feasible. It builds on the domain transform concept by explicitly defining the intermediate data structure and the hierarchical progression of integration lengths.

## Operating characteristics
*   **Time Complexity:** The computational complexity scales linearly with data size, even for extension to three dimensions, due to sparse network connections between hierarchical levels [S1].
*   **Memory Complexity:** The method requires $O(n \log n)$ parameters for 2D data and $O(n^2 \log n)$ for 3D data, compared to $O(n^2)$ and $O(n^3)$ for fully connected networks [S2].
*   **Measured Performance:** In a $512 \times 512$ 2D implementation, the network used ~42 million parameters, which is 0.06% of the 69 billion parameters required by a fully connected layer [S1]. Training time was ~4 hours for pre-training individual layers and ~1 day for end-to-end refinement on an NVIDIA Tesla V100 GPU [S1].
*   **Strengths:** Scalable to full-size problems (e.g., $512^4$ system matrix); avoids the intractable parameter count of fully connected networks; visually matches FBP reconstruction quality [S1, S2].
*   **Limitations:** Requires careful selection of hierarchical stage dimensions; initial implementation limited to 2D datasets (3D extension is conceptual) [S1].
*   **When to Use:** Suitable for large-scale tomographic reconstruction problems where traditional iterative methods are too slow or fully connected deep learning models are too memory-intensive [S1].
*   **When Not to Use:** Not suitable for problems that cannot be decomposed into a hierarchy of local transforms [S1].

## Background
The hierarchical approach was conceived independently of the AUTOMAP approach [S1]. Prior attempts using supervised learning relied on brute-force fully connected networks limited to $128^4$ system matrix sizes [S1]. This method was applied to computed tomography (CT) image reconstruction for a $512^4$ system matrix size, demonstrating feasibility for full-scale 2D CT problems [S1]. It is extendable to 3D, MRI, and other Fourier-related transforms [S2].

## Sources
[S1] Deep learning tomographic reconstruction through hierarchical decomposition of domain transforms., https://doi.org/10.1186/s42492-022-00127-y, fetched 2026-10-26
[S2] A hierarchical approach to deep learning and its application to tomographic reconstruction, https://doi.org/10.1117/12.2534615, fetched 2026-10-27
