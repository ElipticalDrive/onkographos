# Voxel-based Light Transition Matrix Method

Also called: Discrete Light Transition Function, Light Propagation via Voxel Transition

## Overview
The Voxel-based Light Transition Matrix Method reconstructs a radiance field by modeling light transport as a discrete transition function between voxels [S1]. It solves the global illumination problem by iteratively calculating irradiance updates using a transition matrix and finally encoding the resulting irradiance distribution into spherical harmonic coefficients via a neural network [S1]. It sets itself apart from sibling methods like [Voxel-Based Transport Decomposition](24015-voxel-based-transport-decomposition.md) by explicitly modeling inter-voxel transitions via a matrix summation and relying on a neural network to predict the final radiance encoding [S1].

## How it works
The method operates in two main phases: an iterative matrix-based simulation of light bounces to compute intermediate irradiance values, and a neural network regression that maps voxel attributes to spherical harmonic coefficients representing the final radiance field [S1].

### Inputs and Outputs
**Inputs:**
*   A voxel grid of size $N^3$ [S1].
*   For each voxel $j$, a set of 10 properties including locations, colors, emissions, and a special hash code [S1]. Normals are implicit and not stored [S1].
*   Light source definitions such as area lights and directional lights [S1].

**Outputs:**
*   For each voxel $i$, a vector of 27 spherical harmonic coefficients representing the encoded radiance [S1].

### Data Structures
**Voxel Attributes:**
Each voxel $j$ stores 10 properties [S1]. All attributes are standardized to the range $[-1, 1]$ before processing [S1].

**Transition Matrix Components:**
The transition function $T(V_i, V_j)$ depends on:
*   $\beta$: A coefficient transforming from voxel $i$ to $j$ [S1].
*   $\mathbf{k}_{p_i}$: A property of voxel $i$ [S1].
*   $n_x, n_y, n_z$: Normal components (implicit) [S1].
*   $p_a, p_b, p_c$: Position components [S1].
*   $PDF(V_i, V_j)$: The probability that light could be transmitted from voxel $i$ to $j$ [S1].

**Neural Network Architecture:**
*   **Input Layer:** Receives standardized voxel attributes [S1].
*   **Hidden Layers:** Linear layers [S1]. An adjustable pool layer is included to handle arbitrary voxel lengths by limiting or expanding data length [S1].
*   **Activation:** Tanh activation function is used to allow prediction of negative numbers [S1].
*   **Output Layer:** Produces 27 coefficients corresponding to Spherical Harmonics [S1].

### Algorithm Steps

1.  **Initialize Irradiance:**
    Set the initial irradiance $E_{p_j}^0$ for all voxels $j$ in the grid of size $N^3$ [S1]. This typically involves setting non-zero values for voxels directly illuminated by light sources [G].

2.  **Iterative Irradiance Update:**
    For each time step (bounce) $t$ from $0$ to $T_{max}$:
    For each voxel $i$:
    $$ E_{p_i}^{t+1} = \sum_{j=1}^{N^3} E_{p_j}^t T(V_i, V_j) $$
    where $T(V_i, V_j)$ is the transition function [S1].

3.  **Compute Final Irradiance:**
    After $T_{max}$ steps, compute the final irradiance $E_{V_i}$ for each voxel by summing the initial irradiance and all subsequent time-step values:
    $$ E_{V_i} = E_{p_i}^0 + E_{p_i}^1 + \dots + E_{p_i}^{T_{max}} $$
    This represents the sum of radiance of total bounces of light [S1].

4.  **Neural Network Training:**
    Train a neural network to map voxel attributes to spherical harmonic coefficients [S1].
    *   **Preprocessing:** Standardize all voxel attributes to $[-1, 1]$ [S1].
    *   **Loss Function:** Minimize the following objective function:
        $$ Loss = \|\mathbf{Y}_{model} - \mathbf{Y}_{data}\|_2^2 + \lambda \cdot \|\mathbf{W}\|_2^2 $$
        where $\mathbf{Y}_{model}$ is the model output (27 SH coefficients), $\mathbf{Y}_{data}$ is the target data (reference SH coefficients), $\lambda$ is the regularization weight, and $\mathbf{W}$ represents the network weights [S1]. The L2 norm term reduces overfitting [S1].

5.  **Inference:**
    Feed the voxel attributes into the trained network to predict the 27 spherical harmonic coefficients for each voxel [S1].

### Formulas

**Transition Function:**
$$ T(V_i, V_j) = \beta \mathbf{k}_{p_i} |n_x p_a + n_y p_b + n_z p_c| \cdot PDF(V_i, V_j) $$
The value is clamped such that $0 \leq T \leq 1$ [S1].

**Irradiance Propagation:**
$$ E_{p_i}^{t+1} = \sum_{j=1}^{N^3} E_{p_j}^t T(V_i, V_j) $$
This can be expanded recursively:
$$ E_{p_i}^{t+1} = \sum_{j=1}^{N^3} \left( \sum_{k=1}^{N^3} E_{p_k}^{t-1} T(V_j, V_k) \right) T(V_i, V_j) $$
[S1]

**Final Irradiance:**
$$ E_{V_i} = \sum_{k=0}^{T_{max}} E_{p_i}^k $$
[S1]

**Loss Function:**
$$ Loss = \|\mathbf{Y}_{model} - \mathbf{Y}_{data}\|_2^2 + \lambda \cdot \|\mathbf{W}\|_2^2 $$
[S1]

### Parameters
*   $\beta$: Coefficient for transformation from voxel $i$ to $j$ [S1]. No specific value is given in the sources [S1].
*   $N^3$: Total number of voxels in the grid [S1].
*   $\lambda$: Regularization weight [S1]. Value not specified, but used to reduce overfitting [S1].
*   $T_{max}$: Maximum number of bounces/time steps [S1]. Not specified in the sources [S1].

### Edge Cases and Pitfalls
*   **Arbitrary Voxel Length:** The number of valid voxels may vary [S1]. The neural network must include an adjustable pool layer to limit or expand the data length [S1].
*   **Overfitting:** The objective function includes an L2 norm regularization term to significantly reduce overfitting [S1].
*   **Negative Values:** The activation function must be tanh to predict negative numbers, as radiance/irradiance components can be negative in certain formulations or after standardization [S1].
*   **Network Choice:** Standard CNNs cannot fit the distribution well unless extra linear layers are used to reconnect it [S1]. MLP and Rasnet networks fit the distribution well [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_transition_matrix(voxels, beta):
    """
    Computes the transition matrix T for all pairs of voxels.
    voxels: List of voxel objects with attributes:
            - pos: (x, y, z)
            - color: (r, g, b)
            - emission: (r, g, b)
            - hash_code: int
            - normal: (nx, ny, nz)
    beta: float, transformation coefficient
    Returns:
        T: numpy array of shape (N, N) where T[i, j] is T(V_i, V_j)
    """
    N = len(voxels)
    T = np.zeros((N, N))
    
    for i in range(N):
        for j in range(N):
            if i == j:
                T[i, j] = 0.0
                continue
            
            k_pi = voxels[i].color
            n = voxels[i].normal
            p = voxels[j].pos
            
            geo_term = abs(n[0]*p[0] + n[1]*p[1] + n[2]*p[2])
            
            # PDF(V_i, V_j) is not defined in the sources [G].
            pdf = 1.0 
            
            t_val = beta * k_pi * geo_term * pdf
            t_val = np.clip(t_val, 0.0, 1.0)
            T[i, j] = t_val
            
    return T

def iterative_irradiance(T, initial_irradiance, num_bounces):
    """
    Iteratively updates irradiance using the transition matrix.
    T: Transition matrix (N, N)
    initial_irradiance: Array of shape (N,) representing E_p^0
    num_bounces: Number of iterations T_max
    Returns:
        final_irradiance: Array of shape (N,) representing E_V
    """
    current_irradiance = initial_irradiance.copy()
    total_irradiance = initial_irradiance.copy()
    
    for _ in range(num_bounces):
        current_irradiance = T @ current_irradiance
        total_irradiance += current_irradiance
        
    return total_irradiance

def train_neural_network(voxel_data, target_sh_coeffs, num_epochs=100, lr=0.01, lambda_reg=0.01):
    """
    Trains a neural network to predict SH coefficients from voxel attributes.
    voxel_data: Array of shape (N, 10) standardized to [-1, 1]
    target_sh_coeffs: Array of shape (N, 27)
    Returns:
        model: Trained neural network
    """
    model = SimpleMLP(input_dim=10, output_dim=27)
    
    for epoch in range(num_epochs):
        predictions = model.forward(voxel_data)
        mse_loss = np.mean((predictions - target_sh_coeffs) ** 2)
        reg_loss = lambda_reg * np.mean(np.sum(np.array([l**2 for l in model.weights]) ** 2, axis=1))
        total_loss = mse_loss + reg_loss
        model.backward(predictions, target_sh_coeffs, lr)
        
    return model

class SimpleMLP:
    def __init__(self, input_dim, output_dim):
        self.W1 = np.random.randn(input_dim, 64) * 0.1
        self.b1 = np.zeros(64)
        self.W2 = np.random.randn(64, 64) * 0.1
        self.b2 = np.zeros(64)
        self.W3 = np.random.randn(64, output_dim) * 0.1
        self.b3 = np.zeros(output_dim)
        self.weights = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        
    def forward(self, x):
        self.z1 = x @ self.W1 + self.b1
        self.a1 = np.tanh(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = np.tanh(self.z2)
        self.z3 = self.a2 @ self.W3 + self.b3
        return self.z3
        
    def backward(self, predictions, targets, lr):
        dL_dz3 = 2.0 * (predictions - targets) / predictions.shape[0]
        dW3 = self.a2.T @ dL_dz3
        db3 = np.sum(dL_dz3, axis=0)
        
        dL_da2 = dL_dz3 @ self.W3.T
        dL_dz2 = dL_da2 * (1 - self.a2 ** 2)
        dW2 = self.a1.T @ dL_dz2
        db2 = np.sum(dL_dz2, axis=0)
        
        dL_da1 = dL_dz2 @ self.W2.T
        dL_dz1 = dL_da1 * (1 - self.a1 ** 2)
        dW1 = x.T @ dL_dz1
        db1 = np.sum(dL_dz1, axis=0)
        
        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
```

## Subtopics

### [Voxel-Based Transport Decomposition](24015-voxel-based-transport-decomposition.md)
A technique for pre-resolving and compressing light transport by subdividing the space around prefiltered assets into a voxel grid, splitting the path integral into intra-voxel transport and inter-voxel transport. It sets itself apart by using a generalized angular path space with null-scattering interactions to aggregate intra-voxel transport into a compact throughput function, achieving significantly higher compression (~7 scalars per voxel vs. 256) and faster training times (10–20 minutes vs. 0.5–2 days).

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In a dataset with 5 scenes, each having 10,000 voxels, MLP and Rasnet networks achieved a Mean Squared Error (MSE) loss of less than 0.01 with regularization [S1]. Test Loss was 0.003-0.007 for MLP and 0.006-0.009 for Rasnet [S1]. CNNs had a much higher loss (0.6-0.78) unless extra linear layers were added [S1].
*   **Strengths:** Can handle global illumination effects via the iterative matrix method [S1]. MLP and Rasnet networks fit the distribution well [S1].
*   **Limitations:** The iterative matrix method can be slow for large $N$ and high bounce counts [S1]. The neural network requires training and may not generalize well to unseen scenes without retraining [S1]. CNNs are not suitable without architectural modifications [S1].

## Background
The method was proposed in the paper "Reconstruction of radiance field with neural network for real-time rendering" [S1]. It builds on the concept of representing light transport as a discrete transition function between voxels [S1]. The work demonstrates a method to represent a radiance field using spherical harmonics and map voxel 3D scenes to a grid of irradiance [S1]. With a neural network-generated 3D function that maps voxel attributes to 27 coefficients of Spherical Harmonics, the mesh can get the intermediate light bounced multiple times from other objects and also light in real time [S1].

## Sources
[S1] Reconstruction of radiance field with neural network for real-time rendering, https://doi.org/10.54254/2755-2721/6/20230949, fetched 2026-10-26
