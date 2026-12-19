# Analytic Normal Calculation for MLPs

Also called: Analytic SDF Gradient for MLPs, MLP Gradient Normal Estimation

## Overview
This method computes the gradient $\nabla f_\theta(p)$ of a neural Signed Distance Function (SDF) parameterized by a Multi-Layer Perceptron (MLP) analytically, providing smooth surface normals for shading [S1, unofficial]. It avoids the approximation errors and computational overhead of numerical finite-difference methods by leveraging the chain rule and optimizing Jacobian-vector products for real-time parallel execution on GPUs using General Matrix Multiplication (GEMM) kernels [S1, unofficial].

## How it works
The method computes the gradient of an MLP-based neural SDF for a batch of points by analytically applying the chain rule through the network layers [S1, unofficial]. It optimizes the computation of Jacobian-vector products using GEMMs and element-wise kernels [S1, unofficial].

### Inputs and Outputs
*   **Input**:
    *   Neural SDF parameters $\theta$, consisting of weight matrices $W_i \in \mathbb{R}^{N_{i+1} \times N_i}$ and bias vectors $b_i \in \mathbb{R}^{N_{i+1}}$ for layers $i = 0, \dots, n$ [S1, unofficial]. Here, $N_0 = 3$ (input dimension) and $N_n = 1$ (output scalar SDF) [S1, unofficial].
    *   Input position matrix $P \in \mathbb{R}^{3 \times k}$, where each column $P[j]$ represents a 3D point $p$ [S1, unofficial]. The batch size is $k$ [S1, unofficial].
*   **Output**:
    *   Gradient matrix $\nabla f_\theta(P) \in \mathbb{R}^{3 \times k}$, where the $j$-th column is the gradient $\nabla f_\theta(P[j])$ [S1, unofficial].

### Data Structures
*   **Weight Matrices**: $W_i$ stores the linear transformation weights for layer $i$ [S1, unofficial].
*   **Bias Vectors**: $b_i$ stores the bias for layer $i$ [S1, unofficial].
*   **Activation Derivatives**: $\varphi'(x)$ is the element-wise derivative of the activation function $\varphi$ [S1, unofficial].
*   **Intermediate States**:
    *   $A_i \in \mathbb{R}^{N_{i+1} \times k}$: Pre-activation values for layer $i$ [S1, unofficial].
    *   $P_i \in \mathbb{R}^{N_{i+1} \times k}$: Post-activation values (outputs) of layer $i$, serving as input to layer $i+1$ [S1, unofficial].
    *   $G_i \in \mathbb{R}^{N_{i+1} \times k}$: The accumulated gradient vector propagated backwards from layer $i$ to $i-1$, containing the partial derivatives of the final output with respect to the pre-activation $A_i$ [S1, unofficial].

### Formulas
The MLP forward pass is defined as [S1, unofficial]:
$$ f_\theta(p) = W_n \circ f_{n-1} \circ \dots \circ f_0(p) + b_n $$
where $f_i(p_i) = \varphi(W_i p_i + b_i)$ [S1, unofficial].

The gradient is computed via the chain rule [S1, unofficial]:
$$ \nabla f_\theta(p) = W_n \cdot \mathbf{J} f_{n-1}(p_{n-1}) \cdot \dots \cdot \mathbf{J} f_0(p) $$
where $\mathbf{J}$ is the Jacobian [S1, unofficial]. The Jacobian of layer $i$ is given by [S1, unofficial]:
$$ \mathbf{J} f_i(p_i) = W_i \odot \varphi'[a_i | \dots | a_i] $$
Here, $\odot$ is the Hadamard (element-wise) product, $a_i = W_i(p_i) + b_i$, and $[a_i | \dots | a_i]$ is a matrix formed by replicating the vector $a_i$ $N_i$ times [S1, unofficial].

For implementation, the gradient update for hidden layers simplifies to [S1, unofficial]:
$$ G_i = (W_i \cdot G_{i-1}) \odot \varphi'(A_i) $$
This avoids explicit construction of the full Jacobian matrix, reducing computational complexity [S1, unofficial].

### Parameters
*   $n$: Number of layers in the MLP (indices $0$ to $n$) [S1, unofficial].
*   $k$: Batch size (number of points processed in parallel) [S1, unofficial].
*   $N_i$: Number of neurons in layer $i$ [S1, unofficial].
*   $\varphi$: Activation function (e.g., ReLU, Sigmoid, Tanh) [S1, unofficial]. Its derivative $\varphi'$ must be computable [S1, unofficial].

### Pseudocode
The algorithm processes the three output gradient coordinates (x, y, z) asynchronously using three independent GEMM streams to handle the initial Jacobian shape mismatch [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def matmul(A, B):
    """Matrix multiplication: A (M x K) @ B (K x N) -> (M x N)"""
    return [[sum(A[i][k] * B[k][j] for k in range(len(A[0]))) for j in range(len(B[0]))] for i in range(len(A))]

def zeros(shape):
    """Initialize matrix with zeros"""
    return [[0.0] * shape[1] for _ in range(shape[0])]

def compute_analytic_normals(W, b, P, phi, phi_prime):
    """
    Compute analytic normals for a neural SDF MLP.
    W: List of weight matrices [W_0, ..., W_n]. W_i shape: (N_{i+1}, N_i).
    b: List of bias vectors [b_0, ..., b_n]. b_i shape: (N_{i+1},).
    P: Input positions matrix, shape (3, k).
    phi: Forward activation function.
    phi_prime: Element-wise derivative of activation function.
    Returns: Gradients matrix, shape (3, k).
    """
    n = len(W) - 1
    k = len(P[0])
    G_final = zeros((3, k))

    for j in range(3):
        # Input layer (i=0)
        A_0 = matmul(W[0], P)
        for r in range(len(A_0)):
            for c in range(k):
                A_0[r][c] += b[0][r]

        phi_prime_A0 = [[phi_prime(A_0[r][c]) for c in range(k)] for r in range(len(A_0))]
        P_0 = [[phi(A_0[r][c]) for c in range(k)] for r in range(len(A_0))]

        # G_0 = W_0[:, j] o phi'(A_0)
        W_0_col_j = [W[0][r][j] for r in range(len(W[0]))]
        G_0 = [[W_0_col_j[r] * phi_prime_A0[r][c] for c in range(k)] for r in range(len(W[0]))]

        P_prev, G_prev = P_0, G_0

        # Hidden layers (i=1 to n-1)
        for i in range(1, n):
            A_i = matmul(W[i], P_prev)
            for r in range(len(A_i)):
                for c in range(k):
                    A_i[r][c] += b[i][r]

            phi_prime_Ai = [[phi_prime(A_i[r][c]) for c in range(k)] for r in range(len(A_i))]
            P_i = [[phi(A_i[r][c]) for c in range(k)] for r in range(len(A_i))]

            G_intermediate = matmul(W[i], G_prev)
            G_i = [[G_intermediate[r][c] * phi_prime_Ai[r][c] for c in range(k)] for r in range(len(W[i]))]

            P_prev, G_prev = P_i, G_i

        # Output layer (i=n)
        G_n = matmul(W[n], G_prev)

        for c in range(k):
            G_final[j][c] = G_n[0][c]

    return G_final
```

### Edge Cases and Pitfalls
*   **Jacobian Shape Mismatch**: The Jacobian of the input layer $\mathbf{J}f_0(p)$ has shape $\mathbb{R}^{3 \times N_1}$, which does not fit standard GEMM layouts where input points are columns [S1, unofficial]. The solution is to compute each of the 3 normal coordinates independently using 3 separate GEMM streams [S1, unofficial].
*   **Precision**: Analytic gradients avoid the approximation errors inherent in finite difference methods, providing higher accuracy for shading [S1, unofficial].
*   **Activation Function**: The method requires the activation function $\varphi$ to be differentiable, and its derivative $\varphi'$ must be efficiently computable [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources. The computation is dominated by GEMM operations per layer [S1, unofficial].
*   **Memory Complexity**: Not given in the sources. Requires storing intermediate activations and gradients for the batch [S1, unofficial].
*   **Performance**: Designed for real-time applications. Experiments on an NVIDIA GeForce RTX 3090 demonstrate efficient parallel execution [S1, unofficial].
*   **Strengths**: High accuracy, smooth normals, no need for spatial data structures (unlike octree-based approaches), supports animated surfaces [S1, unofficial].
*   **Limitations**: Requires the MLP to be differentiable [S1, unofficial].
*   **When to use**: When smooth, accurate normals are required for shading in neural SDF rendering, especially in real-time applications [S1, unofficial].
*   **When not to use**: Not given in the sources.

## Background
Neural Signed Distance Functions (SDFs) emerged as an important model representation in computer graphics, allowing for flexible and efficient rendering of level sets via sphere tracing [S1, unofficial]. The method was proposed in "Neural Implicit Mapping via Nested Neighborhoods" to improve shading performance and accuracy by computing analytic neural SDF gradients [S1, unofficial]. It addresses the limitations of numerical gradients and traditional normal mapping, which often depend on surface parametrizations or additional sphere tracing iterations [S1, unofficial]. The approach is part of a broader trend in using neural networks for geometric representation, offering advantages over octree-based methods by supporting dynamic models without spatial data structures [S1, unofficial].

## Sources
[S1] Neural Implicit Mapping via Nested Neighborhoods, https://arxiv.org/abs/2201.09147v2, fetched 2026-10-26 (unofficial)
