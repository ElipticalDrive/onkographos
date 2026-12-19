# Neural Field Derivatives via Autograd

Also called: Differential Operators (Gradient, Divergence, Laplace), Gradient, Laplace via Autograd, autograd operators, neural field derivatives

## Overview
This method computes differential operators (gradient, divergence, Laplacian) of neural field outputs with respect to their spatial inputs using automatic differentiation [S1, unofficial]. It enables supervision on gradient targets by leveraging the computational graph built by the neural network [S1, unofficial].

## How it works
**Inputs:**
- `x`: Input tensor of shape $(N, D)$, where $N$ is the number of points and $D$ is the spatial dimension (e.g., 3 for 3D space) [G].
- `model`: A neural network (e.g., MLP) mapping $\mathbb{R}^D \to \mathbb{R}^K$ [G]. For gradient computation, $K=1$ [G]. For divergence/Laplacian, $K=D$ for vector fields or $K=1$ for scalar fields [G].

**Outputs:**
- `grad_y_x`: Gradient of output $y$ w.r.t. input $x$, shape $(N, D)$ [G].
- `div_y_x`: Divergence of vector field $y$ w.r.t. $x$, shape $(N,)$ [G].
- `lap_y_x`: Laplacian of scalar field $y$ w.r.t. $x$, shape $(N,)$ [G].

**Data Structures:**
- The computation graph is maintained by the deep learning framework [G]. No explicit Jacobian matrices are stored in memory; instead, the graph traverses the forward pass during the backward pass [G].

**Parameters:**
- `create_graph=True`: A boolean flag passed to the differentiation engine [S1, unofficial]. When true, the gradient computation itself is added to the computation graph, allowing for higher-order derivatives such as computing the Laplacian as the divergence of the gradient [S1, unofficial].

**Steps:**
1. **Forward Pass:** Compute the output $y = \text{model}(x)$ [G].
2. **Gradient Computation:** Compute gradient of $y$ with respect to $x$ using `torch.autograd.grad` with `grad_outputs=torch.ones_like(y)` and `create_graph=True` [S1, unofficial].
3. **Divergence Computation:** Compute divergence of $y$ with respect to $x$ by summing the diagonal of the Jacobian [S1, unofficial]. For each component $i$ of $y$, compute gradient of $y[..., i]$ with respect to $x$, then sum `grad_i[..., i : i + 1]` [S1, unofficial].
4. **Laplacian Computation:** Compute Laplacian of $y$ with respect to $x$ as the divergence of the gradient [S1, unofficial].

**Formulas:**
$$ \nabla_x y = \text{autograd.grad}(y, x, \text{grad\_outputs}=\mathbf{1}, \text{create\_graph}=\text{True}) $$
$$ \nabla \cdot \mathbf{y} = \sum_{i=0}^{D-1} \frac{\partial y_i}{\partial x_i} $$
$$ \Delta y = \nabla \cdot (\nabla_x y) $$

**Pseudocode (PyTorch-like):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_gradient(model, x, create_graph=True):
    """
    Compute the gradient of model(x) with respect to x.
    
    Args:
        model: Neural network returning a scalar for each input point.
        x: Input tensor of shape (N, D).
        create_graph: If True, allows computing higher-order derivatives.
        
    Returns:
        grad: Gradient tensor of shape (N, D).
    """
    y = model(x)
    grad = torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=create_graph
    )[0]
    return grad

def compute_divergence(model, x, create_graph=True):
    """
    Compute the divergence of a vector field model(x) with respect to x.
    
    Args:
        model: Neural network returning a vector of dimension D for each input point.
        x: Input tensor of shape (N, D).
        create_graph: If True, allows computing higher-order derivatives.
        
    Returns:
        div: Divergence tensor of shape (N,).
    """
    y = model(x)
    N, D = x.shape
    div_sum = torch.zeros(N, device=x.device)
    
    for i in range(D):
        grad_i = torch.autograd.grad(
            outputs=y[:, i],
            inputs=x,
            grad_outputs=torch.ones(N, device=x.device),
            create_graph=create_graph,
            retain_graph=True
        )[0]
        div_sum = div_sum + grad_i[:, i]
        
    return div_sum

def compute_laplacian(model, x, create_graph=True):
    """
    Compute the Laplacian of a scalar field model(x) with respect to x.
    
    Args:
        model: Neural network returning a scalar for each input point.
        x: Input tensor of shape (N, D).
        create_graph: If True, allows computing higher-order derivatives.
        
    Returns:
        lap: Laplacian tensor of shape (N,).
    """
    grad_y = compute_gradient(model, x, create_graph=True)
    N, D = x.shape
    lap_sum = torch.zeros(N, device=x.device)
    
    for i in range(D):
        grad_grad_i = torch.autograd.grad(
            outputs=grad_y[:, i],
            inputs=x,
            grad_outputs=torch.ones(N, device=x.device),
            create_graph=create_graph,
            retain_graph=True
        )[0]
        lap_sum = lap_sum + grad_grad_i[:, i]
        
    return lap_sum
```

**Edge Cases and Pitfalls:**
- **Discontinuities:** If the neural network contains non-differentiable activation functions (e.g., standard ReLU), the derivative is undefined at the boundary [G]. In practice, autograd frameworks often return zero or a subgradient at these points [G]. For SDFs, this can affect the accuracy of the Laplacian near the zero-level set [S2, unofficial].

## Subtopics

### [Implicit Differentiation for Sphere Tracing](2012-implicit-differentiation-for-sphere-tracing.md)
This method computes the gradients of the sphere tracing output with respect to input parameters (such as SDF parameters) using implicit differentiation, avoiding the need to backpropagate through the iterative sphere tracing loop. It differs from naive backpropagation by treating the converged ray positions as fixed points and computing gradients via the chain rule on the SDF evaluation, while explicitly handling the convergence mask. It is chosen when differentiating through the ray-marching process itself is too expensive or unstable. See [Implicit Differentiation for Sphere Tracing](2012-implicit-differentiation-for-sphere-tracing.md).

### [Differentiable Advection Gradients](20606-differentiable-advection-gradients.md)
Differentiable Advection Gradients compute the backward pass for semi-Lagrangian (SL) advection operators in differentiable fluid reconstruction. They solve the problem of computing gradients of the advected field with respect to both the input scalar field (density) and the velocity field, enabling end-to-end optimization via automatic differentiation. See [Differentiable Advection Gradients](20606-differentiable-advection-gradients.md).

### SDF Laplacian Estimation
A numerical estimation of the Laplacian $\Delta f$ of an SDF $f$ at a point $p$, using the average value of $f$ over a small sphere centered at $p$ [S2, unofficial].

**Formula:**
The average value of $f$ over a small sphere of radius $h$ centered at $p$ is approximated as:
$$ \overline{f}(p, h) \approx f(p) - \frac{(\Delta f)(p)}{2n}h^2 $$
where $n$ is the dimension of the space (3 for 3D SDFs) [S2, unofficial].

To estimate the Laplacian, we approximate the average value $\overline{f}(p, \epsilon)$ using 4 points on the sphere:
$$ \overline{f}(p, \epsilon) \approx \frac{1}{4}\sum_{i=0}^3f(p+\epsilon v_i) $$
where $v_i$ are vectors defining the points on the sphere for averaging [S2, unofficial].

Combining these, the Laplacian is estimated as:
$$ (\Delta f)(p) \approx \frac{6}{\epsilon^2} \left( f(p) - \frac{1}{4}\sum_{i=0}^3f(p+\epsilon v_i) \right) $$

**Parameters:**
- $n$: The dimension of the space (3 for 3D SDFs) [S2, unofficial].
- $\epsilon$: The radius of the small sphere used for averaging [S2, unofficial].
- $v_i$: Vectors defining the points on the sphere for averaging ($i=0$ to $3$) [S2, unofficial].

**Pitfall:**
The sign convention for the Laplacian is positive-definite in this formulation [S2, unofficial].

### Jacobian-Free Reparameterization
In Jax, compute the Jacobian $J_f(\mu)$ application without explicit matrix construction by using the `linearize` operator, applying it twice in sequence to $\Sigma$, with dimensions of the covariance matrix transposed after each application [S3].

### Efficient Second-Order Derivatives for ReLU MLPs
A technique to compute second-order derivatives of ReLU-based MLPs efficiently by exploiting the property that the second derivative of the MLP output with respect to its input is zero, simplifying the chain rule calculations for backpropagation of Eikonal loss [S4].

**Steps:**
1. Define $P_l^j$ as the product of matrices $G_l, H_{l-1}, \dots, G_2, H_1^{(-j)}$ where $H_1^{(-j)}$ is the $j$-th column of $H_1$ [S4].
2. Define $S_l^i$ as the product of matrices $H_L^{(i,-)}, G_L, \dots, H_{l+1}, G_{l+1}$ where $H_L^{(i,-)}$ is the $i$-th row of $H_L$ [S4].
3. Define $G_l$ as a diagonal matrix with 1s where $H_{l-1} \dots g(H_1 x) > 0$ and 0 otherwise [S4].
4. Use Theorem 1 to determine that $\frac{\partial^2 e}{\partial e^2} = 0$ because $e$ is computed by a ReLU-based MLP [S4].

**Formula:**
$$ P_l^j = G_l H_{l-1} \dots G_2 H_1^{(-j)} $$
$$ S_l^i = H_L^{(i,-)} G_L \dots H_{l+1} G_{l+1} $$
$$ G_l = \begin{cases} 1, & H_{l-1} \dots g(H_1 x) > 0 \\ 0, & \text{otherwise} \end{cases} $$
$$ \frac{\partial^2 y}{\partial x^2} = 0 $$

**Parameters:**
- $L$: number of hidden layers in the ReLU-based MLP [S4].
- $H_l$: weight matrix for layer $l$, dimensions $\mathbb{R}^{n_l \times \mathbb{R}^{n_{l-1}}}$ [S4].
- $n_l$: number of neurons in layer $l$ [S4].
- $P_l^j$: matrix in $\mathbb{R}^{n_{l-1} \times 1}$, used in second-order derivative calculation [S4].
- $S_l^i$: matrix in $\mathbb{R}^{1 \times n_l}$, used in second-order derivative calculation [S4].

### Optimization Layers (Implicit Function Theorem Differentiation)
Enables efficient differentiation through expensive optimization problems that form the loss or state evolution in quasistatic simulation or optimization-based controllers [S5].

**Steps:**
1. Apply the implicit function theorem or bespoke optimization layers to compute gradients of the optimization solution with respect to parameters [S5].

**Pitfall:**
Standard backpropagation is slow or difficult for discrete structures or hard boundary conditions like contact, which can repeat many times [S5].

**Comparison:**
Alleviates gradient non-smoothness compared to hard contact models by using smoothed, relaxed contact models or learning such a model [S5].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** In NeuS2, using the efficient second-order derivative technique for ReLU MLPs significantly reduced computational overhead compared to naive autograd [S4].
- **Scaling:** Scales linearly with the number of points $N$ [G].
- **Strengths:** Exact derivatives (within floating-point precision), easy to implement using existing deep learning frameworks, supports higher-order derivatives [S1, unofficial].
- **Limitations:** High memory usage for `create_graph=True`, undefined derivatives at non-differentiable points (e.g., ReLU boundaries) [G].
- **When to use:** When training neural implicit surfaces with gradient-based losses (e.g., Eikonal loss) [S4].
- **When not to use:** When the network is not differentiable (e.g., composed geometric primitives) or when memory is constrained [S2, unofficial].

## Background
NeuS [S4] implicitly represents the surface and appearance of a scene as a signed distance field $f(x) : \mathbb{R}^3 \to \mathbb{R}$ and a radiance field $c(x, v) : \mathbb{R}^3 \times S^2 \to \mathbb{R}^3$, where $x$ denotes a 3D position and $v \in S^2$ is a viewing direction [S4]. The surface $S$ of the object can be obtained by extracting the zero-level set of the SDF $S = \{x \in \mathbb{R}^3 | f(x) = 0\}$ [S4]. To render an object into an image, NeuS leverages volume rendering [S4]. Specifically, for each pixel of an image, we sample $n$ points $\{p(t_i) = o + t_i v | i = 0, 1, \dots, n-1\}$ along its camera ray, where $o$ is the center of the camera and $v$ is the view direction [S4]. By accumulating the SDF-based densities and colors of the sample points, we can compute the color $\hat{C}$ of the ray [S4]. As the rendering process is differentiable, NeuS can learn the signed distance field $f$ and the radiance field $c$ from the multi-view images [S4].

## Sources
[S1] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S2] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S3] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S4] NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction, https://doi.org/10.1109/iccv51070.2023.00305, fetched 2026-10-26
[S5] Differentiable visual computing for inverse problems and machine learning, https://doi.org/10.1038/s42256-023-00743-0, fetched 2026-10-27
