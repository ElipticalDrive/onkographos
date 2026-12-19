# Partially Learned Gradient Descent

Also called: Learned Gradient Descent, Learned iterative reconstruction, Partially learned gradient descent without regularizer, Unrolled Optimization with Learned Updates, Unrolled optimization

## Overview
Partially Learned Gradient Descent is an iterative reconstruction method that unrolls a fixed number of optimization steps into a neural network, combining a fixed physics-based gradient step with a learnable neural network update [S1, unofficial]. It addresses the limitations of standard iterative schemes by learning the error gradient from data while retaining the physics-based forward operator, making it more interpretable and robust to distribution shifts than fully learned end-to-end CNNs [S1, unofficial]. Unlike [Gradient Descent for Nonlinear Tomographic Reconstruction](24041-gradient-descent-for-nonlinear-tomographic-reconstruction.md), which relies purely on physics-based gradient steps, this method explicitly integrates gradients into a convolutional network to learn the optimization dynamics [S1, 24041-gradient-descent-for-nonlinear-tomographic-reconstruction.md].

## How it works
**Inputs and Outputs:**
- Input: Noisy measurement data $y$, initial estimate $x_0$ (typically Filtered Backprojection of $y$), and the forward operator $\mathcal{A}$ (e.g., RayTransform) [S1, unofficial].
- Output: Reconstructed volume $x$ after $n_{iter}$ iterations [S1, unofficial].

**Data Structures:**
- $x$: Current reconstruction estimate. Shape: `[batch, height, width, 1]` [S1, unofficial].
- $s$: Hidden state memory buffer. Shape: `[batch, height, width, n_memory]`. Initialized to zeros [S1, unofficial].
- $n_{memory}$: Number of memory channels. Typical value: 5 [S1, unofficial].

**Parameters:**
- $n_{iter}$: Number of unrolled iterations. Typical value: 10 [S1, unofficial].
- $\mu_{water}$: Attenuation coefficient for nonlinear models. Typical value: 0.02 [S1, unofficial].
- $photons_{per\_pixel}$: Photon count for noise simulation. Typical value: 10000 [S1, unofficial].
- $\epsilon$: Small constant for log stability. Value: $1/photons_{per\_pixel}$ [S1, unofficial].
- Network weights: $W_1, b_1, W_2, b_2, W_3, b_3$ [S1, unofficial].

**Convolutional Network Layout:**
The network consists of three convolutional layers. The input tensor shape is `[batch, height, width, channels]` [S1, unofficial].
1. **Layer 1:**
   - Weights $W_1$: `[3, 3, n_channels_in, 32]` [S1, unofficial].
   - Biases $b_1$: `[1, 1, 1, 32]` [S1, unofficial].
   - Activation: ReLU [S1, unofficial].
2. **Layer 2:**
   - Weights $W_2$: `[3, 3, 32, 32]` [S1, unofficial].
   - Biases $b_2$: `[1, 1, 1, 32]` [S1, unofficial].
   - Activation: ReLU [S1, unofficial].
3. **Layer 3:**
   - Weights $W_3$: `[3, 3, 32, n_memory + 1]` [S1, unofficial].
   - Biases $b_3$: `[1, 1, 1, n_memory + 1]` [S1, unofficial].
   - Activation: Linear [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:**
   - Compute $x_0$ using Filtered Backprojection (FBP) of $y$ [S1, unofficial].
   - Initialize $s = 0$ with shape `[batch, height, width, n_memory]` [S1, unofficial].
   - Normalize the operator $\mathcal{A}$ and its pseudoinverse by the operator norm $\|\mathcal{A}\|$ for scale invariance: $\mathcal{A} \leftarrow \mathcal{A}/\|\mathcal{A}\|$, $\mathcal{A}^\dagger \leftarrow \mathcal{A}^\dagger \cdot \|\mathcal{A}\|$ [S1, unofficial].

2. **Iteration Loop** (for $i = 0$ to $n_{iter}-1$):
   - **Compute Gradients:**
     - Forward projection: $Tx = \mathcal{A}(x)$ [S1, unofficial].
     - Nonlinear model output (if applicable): $y_{pred} = \exp(-\mu_{water} \cdot Tx)$ [S1, unofficial].
     - Data gradient: $g_{data} = \mu_{water} \cdot \mathcal{A}^*(y - y_{pred})$ [S1, unofficial].
     - Regularization gradient (if using variant with regularizer): $g_{reg} = (\partial_0^* \partial_0 + \partial_1^* \partial_1)(x)$ [S1, unofficial].
   - **Concatenate Inputs:**
     - For the base method (No Regularizer): $u = \text{concat}(x, g_{data}, s)$ along the channel axis [S1, unofficial]. Total channels: $1 + 1 + n_{memory}$ [S1, unofficial].
     - For the variant (With Regularizer): $u = \text{concat}(x, g_{data}, g_{reg}, s)$ along the channel axis [S1, unofficial]. Total channels: $1 + 1 + 1 + n_{memory}$ [S1, unofficial].
   - **Network Forward Pass:**
     - $h_1 = \text{ReLU}(W_1 * u + b_1)$ [S1, unofficial].
     - $h_2 = \text{ReLU}(W_2 * h_1 + b_2)$ [S1, unofficial].
     - $h_3 = W_3 * h_2 + b_3$ [S1, unofficial].
   - **Split Output:**
     - Step size: $dx = h_3[:, :, :, 0:1]$ [S1, unofficial].
     - New memory state: $s_{new} = \text{ReLU}(h_3[:, :, :, 1:])$ [S1, unofficial].
   - **Update State:**
     - $s \leftarrow s_{new}$ [S1, unofficial].
     - $x \leftarrow x + dx$ [S1, unofficial].

3. **Loss and Training:**
   - Loss function: Mean squared error between final $x$ and ground truth $x_{true}$, summed over spatial dimensions: $\mathcal{L} = \frac{1}{N} \sum_{b=1}^{N} \sum_{i,j} (x_{b,i,j} - x_{true,b,i,j})^2$ [S1, unofficial].
   - Optimizer: RMSProp with inverse time decay learning rate [S1, unofficial].
     - Starter learning rate: $1e-3$ [S1, unofficial].
     - Decay rate: $1.0$ [S1, unofficial].
     - Decay steps: $500$ [S1, unofficial].
     - Staircase: True [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def partially_learned_gradient_descent(x_0, y, operator_adjoint, operator_forward, 
                                       n_memory=5, n_iter=10, use_regularizer=False):
    """
    Implements Partially Learned Gradient Descent.
    x_0: Initial estimate tensor [batch, height, width, 1]
    y: Noisy measurement tensor [batch, proj_height, proj_width, 1]
    operator_adjoint: Function computing A^*(residual)
    operator_forward: Function computing A(x)
    """
    # Initialize memory state
    s = tf.zeros_like(x_0)
    # Expand s to have n_memory channels. Assuming x_0 is [B, H, W, 1]
    # s should be [B, H, W, n_memory]
    s = tf.zeros([tf.shape(x_0)[0], tf.shape(x_0)[1], tf.shape(x_0)[2], n_memory])
    
    x = x_0
    
    # Load or initialize weights W1, b1, W2, b2, W3, b3
    # W1: [3, 3, n_channels_in, 32], b1: [1, 1, 1, 32]
    # W2: [3, 3, 32, 32], b2: [1, 1, 1, 32]
    # W3: [3, 3, 32, n_memory + 1], b3: [1, 1, 1, n_memory + 1]
    # Note: n_channels_in depends on use_regularizer
    n_channels_in = 2 + n_memory if not use_regularizer else 3 + n_memory
    
    for i in range(n_iter):
        # 1. Compute gradients
        # Forward projection
        Tx = operator_forward(x)
        
        # Data gradient: A^*(y - A(x))
        # Note: In nonlinear case, y_pred = exp(-mu * Tx), gradient involves mu
        # For linear case or simplified implementation:
        residual = y - Tx
        gradx = operator_adjoint(residual)
        
        # Regularization gradient (optional)
        if use_regularizer:
            # g_reg = (d0^* d0 + d1^* d1)(x)
            gradreg = compute_laplacian_adjoint(x)
            
        # 2. Concatenate inputs
        if use_regularizer:
            # Concatenate x, gradx, gradreg, s
            # x is [B, H, W, 1], gradx is [B, H, W, 1], gradreg is [B, H, W, 1], s is [B, H, W, n_memory]
            update_input = tf.concat([x, gradx, gradreg, s], axis=3)
        else:
            # Concatenate x, gradx, s
            update_input = tf.concat([x, gradx, s], axis=3)
            
        # 3. Convolutional Network
        # Layer 1
        h1 = tf.nn.relu(conv2d(update_input, W1) + b1)
        # Layer 2
        h2 = tf.nn.relu(conv2d(h1, W2) + b2)
        # Layer 3 (Linear)
        h3 = conv2d(h2, W3) + b3
        
        # 4. Split output
        # h3 shape: [B, H, W, n_memory + 1]
        # Last channel is step size dx, rest is new memory
        dx = h3[:, :, :, 0:1]
        s_new = tf.nn.relu(h3[:, :, :, 1:])
        
        # 5. Update
        s = s_new
        x = x + dx
        
    return x

def conv2d(x, W, stride=(1, 1)):
    """Standard 2D convolution with SAME padding."""
    return tf.nn.conv2d(x, W, strides=[1, stride[0], stride[1], 1], padding='SAME')

def compute_laplacian_adjoint(x):
    """
    Computes the adjoint of the Laplacian regularizer:
    g_reg = (partial0.adjoint * partial0 + partial1.adjoint * partial1)(x)
    This is equivalent to the discrete Laplacian operator applied to x.
    """
    # Using finite differences for Laplacian
    # partial0 is derivative along axis 0 (height)
    # partial0.adjoint * partial0 is -d^2/dx^2
    # In TensorFlow, this can be implemented using tf.image.sobel_edges or custom kernels
    # For simplicity, assuming a standard 3x3 Laplacian kernel
    laplacian_kernel = tf.constant([[-1, -1, -1],
                                    [-1,  8, -1],
                                    [-1, -1, -1]], dtype=tf.float32, shape=[3, 3, 1, 1])
    # Expand x to have 1 channel if it doesn't
    if x.shape[-1] != 1:
        x = tf.expand_dims(x, -1)
    return tf.nn.conv2d(x, laplacian_kernel, strides=[1, 1, 1, 1], padding='SAME')
```

## Subtopics

### [Velocity Reconstruction (VelRecon)](4632-velocity-reconstruction-velrecon.md)
Velocity Reconstruction (VelRecon) is an optimization-based method for estimating 3D velocity fields from temporal sequences of volumetric density fields. Unlike tracer-based techniques (e.g., tomographic PIV) that require specialized hardware and physical tracers, VelRecon is a tracer-free approach that infers motion directly from captured video data by solving a constrained primal-dual optimization problem.

### [Partially Learned Reconstruction Scheme](23980-partially-learned-reconstruction-scheme.md)
The Partially Learned Reconstruction Scheme is an iterative method for solving ill-posed inverse problems that combines classical gradient descent with a learned updating operator. It addresses the limitation of standard iterative schemes by learning the error gradient from data while retaining the physics-based forward operator and regularizer. Unlike [Velocity Reconstruction (VelRecon)](4632-velocity-reconstruction-velrecon.md) or [Gradient Descent for Nonlinear Tomographic Reconstruction](24041-gradient-descent-for-nonlinear-tomographic-reconstruction.md), which may use fixed or purely learned updates, this scheme explicitly integrates the gradients of the data fidelity and regularization terms into the neural network input, allowing the network to learn the residual correction.

### [Gradient Descent for Nonlinear Tomographic Reconstruction](24041-gradient-descent-for-nonlinear-tomographic-reconstruction.md)
This method solves the nonlinear tomographic reconstruction problem by minimizing a nonconvex loss function using gradient descent, proving that geometric convergence is achievable with far fewer measurements than the signal dimension $n$. It distinguishes itself from linearized approaches by handling nonlinear forward models directly, which significantly reduces artifacts in challenging scenarios such as metal dental crowns and low-dose X-rays. Unlike its sibling [Partially Learned Gradient Descent](3771-partially-learned-gradient-descent.md), this method relies purely on physics-based gradient steps without learnable neural network updates or regularization terms.

### Partially Learned Gradient Descent (With Regularizer)
A variant of partially learned gradient descent that includes a Tikhonov-like regularization term (adjoint of partial derivatives) in the network input concatenation [S1, unofficial]. It computes the regularization gradient $g_{reg} = (\partial_0^* \partial_0 + \partial_1^* \partial_1)(x)$ and concatenates it with the current estimate $x$, data gradient $g_{data}$, and memory $s$ along the channel axis [S1, unofficial]. The input tensor to the first convolutional layer has shape `[batch, height, width, channels]` where channels = $n_{memory} + 3$ [S1, unofficial]. The weight tensor $W_1$ shape is `[3, 3, n_memory + 3, 32]` and $W_3$ shape is `[3, 3, 32, n_memory + 1]` [S1, unofficial].

### Sample Reuse
A technique to reuse samples from the previous gradient-descent iteration at the current iteration by merging reservoirs from current and previous iterations, treating different iterations as different frames [S2]. It handles sign changes in gradients by reusing both positive and negative samples from the previous iteration for both positive and negative reservoirs in the current iteration [S2]. The candidate count $M$ is capped at $M_{cap}$, typically 32 for base color optimization and 16 otherwise [S2]. Random replay is used for shift mapping due to its simplicity and generalizability, especially for direct lighting, although it does not save computation cost compared to other shift mappings [S2].

### Offset Refinement Recursion
A recursive inference step to refine noisy primitive positions by updating offsets $\Delta \mu_i$ based on previous estimation $\Delta \mu_{prev}$, stabilizing at a stationary point [S3]. It defines the iterative update rule for Gaussian position offsets $\Delta \mu_i$ during training, using a Tanh-scaled decoder output multiplied by a volume size factor [S3]. During inference, offsets are recursively updated for $i = 0, 1, 2, 3$. The update rule is $\Delta \mu_i^k = \text{Tanh}(\mathcal{D}_{pos}(\mathbf{f}_i)) \cdot v_{size}$, where $\mathbf{f}_i = \mathcal{F}(\mu_i^{init} + \Delta \mu_i^{k-1})$ [S3]. On the Waymo dataset, the first inference ($i=0$) increases PSNR by approx 0.46 dB, and additional updates ($i=1,2,3$) maintain a stable PSNR of 23.78 dB [S3].

## Operating characteristics
- **Time Complexity:** Linear in the number of iterations $n_{iter}$ and the number of pixels/voxels. Each iteration involves a forward projection, adjoint projection, and a small convolutional network pass [S1, unofficial].
- **Memory Complexity:** Requires storing the current estimate $x$, the measurement $y$, and the memory state $s$ ($n_{memory}$ channels) [S1, unofficial].
- **Performance:** The method is stable for ill-conditioned systems due to the physics-based gradient step [3280-gradient-descent-solver.md]. It is robust to distribution shifts compared to fully learned methods [S1, unofficial].
- **Strengths:** Combines the interpretability and stability of physics-based optimization with the flexibility of learned updates [S1, unofficial]. Effective for medical imaging and tomographic reconstruction [S1, unofficial].
- **Limitations:** Requires training data to learn the network weights [S1, unofficial]. The nonlinear forward model can be numerically unstable if not scaled correctly [S1, unofficial]. Sample reuse in rendering contexts may not save computation cost [S2].

## Background
Partially Learned Gradient Descent originates from the work on learned iterative reconstruction for tomography, specifically the "learned_gradient_tomography" repository [S1, unofficial]. It builds on the concept of unrolling optimization algorithms into neural networks, such as LISTA (Learned Iterative Shrinkage-Thresholding Algorithm) [S1, unofficial]. The method has been applied to head CT reconstruction and phantom data [S1, unofficial]. The concept of sample reuse in gradient descent for differentiable rendering is discussed in "Parameter-space ReSTIR for Differentiable and Inverse Rendering" [S2]. The offset refinement recursion is part of "EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis" [S3].

## Sources
[S1] adler-j/learned_gradient_tomography, https://github.com/adler-j/learned_gradient_tomography, fetched 2026-10-27 (unofficial)
[S2] Parameter-space ReSTIR for Differentiable and Inverse Rendering, https://doi.org/10.1145/3588432.3591512, fetched 2026-10-27
[S3] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
