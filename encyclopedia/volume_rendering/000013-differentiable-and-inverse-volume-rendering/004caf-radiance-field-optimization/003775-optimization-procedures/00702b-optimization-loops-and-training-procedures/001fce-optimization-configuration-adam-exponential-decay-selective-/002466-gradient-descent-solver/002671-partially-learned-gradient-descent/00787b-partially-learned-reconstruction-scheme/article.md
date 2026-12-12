# Partially Learned Reconstruction Scheme

Also called: Iterative Deep Neural Network for Inverse Problems, Learned Gradient Descent, Learned Primal-Dual, Partially Learned Gradient Descent, Partially learned gradient scheme, Partially learned pseudo-inverse

## Overview
The Partially Learned Reconstruction Scheme is an iterative method for solving ill-posed inverse problems that combines classical gradient descent with a learned updating operator [S1]. It addresses the limitation of standard iterative schemes by learning the error gradient from data while retaining the physics-based forward operator and regularizer [S1]. Unlike [Velocity Reconstruction (VelRecon)](4632-velocity-reconstruction-velrecon.md) or [Gradient Descent for Nonlinear Tomographic Reconstruction](24041-gradient-descent-for-nonlinear-tomographic-reconstruction.md), which may use fixed or purely learned updates, this scheme explicitly integrates the gradients of the data fidelity and regularization terms into the neural network input, allowing the network to learn the residual correction [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Measurements $g \in Y$, forward operator $\mathcal{T}: X \to Y$, regularizer $\mathcal{S}: X \to \mathbb{R}$, learned parameters $\Theta$ [S1].
*   **Output:** Reconstruction estimate $f_I \in X$ [S1].

**Data Structures:**
*   **Parameter Space $Z$:** The parameters $\Theta$ consist of convolution kernels $w_n^{j,l} \in X$ and scalar biases $b_n^l \in \mathbb{R}$ for $N$ layers [S1].
    $$Z = (X^{c_N \times c_{N-1}} \times \mathbb{R}^{c_N}) \times \dots \times (X^{c_1 \times c_0} \times \mathbb{R}^{c_1})$$
*   **State Memory $s$:** A persistent memory vector $s \in X^M$, where $M$ is the memory size [S1].
*   **Image Estimate $f$:** The current reconstruction iterate in $X$ [S1].

**Parameters:**
*   $N$: Number of neural network layers (typically 3) [S1].
*   $c_n$: Number of channels in layer $n$. $c_0 = M + 3$, $c_N = M + 1$ [S1].
*   $I$: Number of outer iterations (typically 10) [S1].
*   $M$: Memory size (typically 5) [S1].
*   Kernel size: $3 \times 3$ pixels [S1].

**Algorithm Steps (Algorithm 3):**
1.  Initialize memory $s_0 \leftarrow 0$ [S1].
2.  Initialize image estimate $f_0 \leftarrow \mathcal{T}^{\dagger}(g)$, where $\mathcal{T}^{\dagger}$ is a pseudo-inverse (e.g., Filtered Back Projection) [S1].
3.  For $i = 1$ to $I$:
    a. Construct input vector $u_i^1$ by concatenating four components:
       $$u_i^1 = (f_{i-1}, s_{i-1}, \nabla[\mathcal{L}(\mathcal{T}(\cdot), g)](f_{i-1}), \nabla\mathcal{S}(f_{i-1}))$$
       where $\mathcal{L}$ is the data fidelity loss [S1].
    b. Apply first layer: $u_i^2 \leftarrow \text{ReLU}(\mathcal{W}_{w_1, b_1}(u_i^1))$ [S1].
    c. Apply second layer: $u_i^3 \leftarrow \text{ReLU}(\mathcal{W}_{w_2, b_2}(u_i^2))$ [S1].
    d. Apply third layer to produce intermediate state and update: $(u_i^4, \Delta f_i) \leftarrow \mathcal{W}_{w_3, b_3}(u_i^3)$ [S1].
    e. Update memory: $s_i \leftarrow \text{ReLU}(u_i^4)$ [S1].
    f. Update image: $f_i \leftarrow f_{i-1} + \Delta f_i$ [S1].
4.  Output $f_I$ [S1].

**Neural Network Operator Definition:**
The updating operator $\Lambda_\Theta$ is defined as a chain of affine and non-linear operators:
$$\Lambda_{\Theta} := (\mathcal{A}_N \circ \mathcal{W}_{w_N, b_N}) \circ \dots \circ (\mathcal{A}_1 \circ \mathcal{W}_{w_1, b_1})$$
where $\mathcal{A}_n$ is the ReLU activation function [S1]. The affine operator $\mathcal{W}_{w_n, b_n}$ for channel $l$ is:
$$\mathcal{W}_{w_n, b_n}^l(f_1, \dots, f_{c_{n-1}}) = b_n^l + \sum_{j=1}^{c_{n-1}} w_n^{j, l} * f_j$$
where $*$ denotes convolution [S1].

**Gradients:**
*   **Data Fidelity Gradient:** Computed via the adjoint of the forward operator derivative:
    $$\nabla [\mathcal{L}(\mathcal{T}(\cdot), g)](f) = [\partial \mathcal{T}](f)^* \left( [\nabla \mathcal{L}(\cdot, g)](\mathcal{T}(f)) \right)$$
    For Gaussian noise (Ellipses case): $\nabla[\mathcal{L}(\mathcal{P}(\cdot), g)](f) = \mathcal{P}^*(\mathcal{P}(f) - g)$ [S1].
    For Poisson noise (Heads case): $\nabla[\mathcal{L}(\mathcal{T}(\cdot), g)](f) = -\mu \mathcal{P}^*(\mathcal{T}(f) - g)$ [S1].
*   **Regularizer Gradient:** For Dirichlet energy $\mathcal{S}(f) = \frac{1}{2} \|\nabla f\|_2^2$, the gradient is $\nabla \mathcal{S}(f) = \nabla^*(\nabla f)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def partially_learned_reconstruction(g, forward_op, adjoint_op, regularizer_grad, 
                                     num_layers, channels_in, channels_out, 
                                     memory_size, num_iterations, weights, biases):
    # Initialize state memory s_0 to zero tensor with memory_size channels
    s = [0.0] * memory_size
    
    # Initialize image estimate f_0 using pseudo-inverse T^dagger(g)
    # Implementation detail [G]: T^dagger(g) is computed via a separate reconstruction routine (e.g., FBP).
    f = pseudo_inverse(g, forward_op)
    
    for i in range(1, num_iterations + 1):
        # 1. Compute gradients
        data_grad = compute_data_gradient(f, g, forward_op, adjoint_op)
        reg_grad = regularizer_grad(f)
        
        # 2. Construct input vector u_i^1 by concatenating [f, s, data_grad, reg_grad]
        u_prev = concatenate([f, s, data_grad, reg_grad], axis=2)
        
        # 3. Neural Network Layers
        # Layer 1: Conv + ReLU
        u_layer1 = conv2d(u_prev, weights[0], biases[0])
        u_layer1 = relu(u_layer1)
        
        # Layer 2: Conv + ReLU
        u_layer2 = conv2d(u_layer1, weights[1], biases[1])
        u_layer2 = relu(u_layer2)
        
        # Layer 3: Conv (no activation) -> splits into u_i^4 and Delta f
        u_layer3 = conv2d(u_layer2, weights[2], biases[2])
        
        # Split output: last M channels are u_i^4, remaining 1 channel is Delta f
        u_intermediate = u_layer3[:, :, :memory_size]
        delta_f = u_layer3[:, :, memory_size:]
        
        # 4. Update state and image
        s = relu(u_intermediate)
        f = f + delta_f
        
    return f

def conv2d(input_tensor, weights, biases):
    # Performs translation-invariant convolution: W(f) = b + sum_j w^{j,l} * f_j
    # weights shape: (num_out_channels, num_in_channels, kernel_h, kernel_w)
    # biases shape: (num_out_channels,)
    # input_tensor shape: (H, W, num_in_channels)
    output_channels = weights.shape[0]
    in_channels = weights.shape[1]
    h, w, c = input_tensor.shape
    out = [[[0.0] * w for _ in range(h)] for _ in range(output_channels)]
    
    for l in range(output_channels):
        for r in range(h):
            for c_idx in range(w):
                val = biases[l]
                for j in range(in_channels):
                    kernel = weights[l, j]
                    kh, kw = kernel.shape
                    for kr in range(kh):
                        for kc in range(kw):
                            ir, ic = r + kr - kh // 2, c_idx + kc - kw // 2
                            if 0 <= ir < h and 0 <= ic < w:
                                val += input_tensor[ir][ic][j] * kernel[kr][kc]
                out[l][r][c_idx] = val
    return out

def relu(x):
    return [[max(0, val) for val in row] for row in x]

def pseudo_inverse(g, forward_op):
    # Computes T^dagger(g), e.g., via Filtered Back Projection [G]
    pass

def compute_data_gradient(f, g, forward_op, adjoint_op):
    # Computes nabla[L(T(.), g)](f)
    # For Gaussian noise: adjoint_op(forward_op(f) - g)
    # For Poisson noise: -mu * adjoint_op(forward_op(f) - g)
    return adjoint_op(forward_op(f) - g)

def concatenate(tensors, axis):
    # Concatenates tensors along the specified axis
    pass
```

## Subtopics

### Feature Reconstruction via Composed Operator
An extension of the scheme that composes the learned reconstruction operator $\mathcal{T}_{\Theta}^{\dagger}$ with a differentiable feature extraction operator $\mathcal{R}: X \to \mathbb{F}$ [S1]. The loss functional is defined using the composed operator $\mathcal{R} \circ \mathcal{T}_{\Theta}^{\dagger}$, enabling end-to-end optimization for task-dependent problems like segmentation or object recognition [S1].

## Operating characteristics
*   **Time Complexity:** The runtime is dominated by the forward/backward projections and the neural network inference. For the "Heads" dataset ($512 \times 512$), the learned method takes 430 ms, compared to 173,845 ms for Total Variation (TV) regularization [S1]. It is slower than Filtered Back Projection (FBP) (130 ms) but significantly faster than iterative TV [S1].
*   **Memory Complexity:** Storing the forward operator (ray transform) explicitly as a sparse matrix can require ~10 GB of GPU memory for large datasets (e.g., Heads) [S1]. The method avoids this by using abstract operator structures (ODL) and GPU-accelerated backends (astra_gpu) [S1].
*   **Performance:** Outperforms FBP and TV in PSNR. For "Ellipses" (high noise), Learned PSNR is 32.02 dB vs FBP 19.75 dB and TV 29.83 dB [S1]. For "Heads" (low noise), Learned PSNR is 43.82 dB vs FBP 36.12 dB and TV 38.40 dB [S1].
*   **Strengths:** Handles ill-posed problems effectively; integrates prior knowledge (forward operator, noise model); faster than variational methods like TV; produces smoother images with better boundary preservation than FBP in low-noise scenarios [S1].
*   **Limitations:** Requires training data; convergence to zero error is not rigorously proven if trained on noisy data and applied to noiseless data [S1]; performance depends on hyperparameter selection (though $\lambda$ and $\sigma$ are learned) [S1].
*   **When to use:** When high-quality reconstruction is needed for ill-posed inverse problems (e.g., CT) and training data is available; when computational speed is critical compared to variational methods [S1].

## Background
The method originates from the work of Andersson et al. (2017) [S1]. It extends the concept of "learning to learn" by incorporating the solution scheme (the neural network) into the learning process for inverse problems [S1]. It builds on the idea of partially learned gradient descent, where the gradient of the error functional is approximated by a neural network [S1]. The implementation uses Python, ODL (Operator Discretization Library), and TensorFlow [S1].

## Sources
[S1] Solving ill-posed inverse problems using iterative deep neural networks, https://doi.org/10.1088/1361-6420/aa9581, fetched 2026-10-29
