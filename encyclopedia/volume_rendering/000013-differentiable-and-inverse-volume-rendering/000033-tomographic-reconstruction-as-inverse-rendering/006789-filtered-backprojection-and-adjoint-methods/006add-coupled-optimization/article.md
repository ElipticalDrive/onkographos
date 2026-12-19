# Coupled Optimization


## Overview
Coupled Optimization is a tomographic reconstruction method that reconstructs fluid density and velocity fields by jointly optimizing for target image fidelity and physical transport consistency [S1]. It solves temporal incoherence in reconstruction by coupling the optimization of consecutive time steps through transport losses, significantly reducing transport error compared to forward-only reconstruction [S1]. Builds on [Filtered Backprojection and Adjoint Methods](19895-filtered-backprojection-and-adjoint-methods.md).

## How it works
**Inputs:** A sequence of $n+1$ frames of input images $\{I_0, \dots, I_n\}$, a rendering function $R$, a transport operator $A$, and optimizer hyperparameters [S1].
**Outputs:** Reconstructed density fields $\{\rho_t\}_{t=0}^F$ and velocity fields $\{u_t\}_{t=0}^{F-1}$ for each frame $t$ in the sequence [S1].

**Data Structures:**
*   $\rho_t$: 3D tensor representing density at time $t$.
*   $u_t$: 3D vector field tensor representing velocity at time $t$.
*   $L_{tar}$: Target image loss (e.g., MSE between rendered and input image).
*   $L_A(\rho)$: Advection/Transport loss for density.
*   $L_A(u)$: Advection/Transport loss for velocity.
*   $L_{div}$: Divergence loss for velocity (incompressibility constraint).
*   $L_D$: Discriminator loss (optional) [S1].

**Formulas:**
The transport loss is defined as:
$$ L_A(\rho) = \|A(\rho_{t-1}) - \rho_t\|^2 $$
This term measures the deviation between the advected previous state and the current state [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize $\rho$ and $u$ via `ReconstructForward` [S1].
2.  **Iterative Optimization:** For each optimization step $i$ from $0$ to $n$:
    a.  **Temporal Loop:** For each time step $t$ from $0$ to $F$:
        i.  **Density Update:** Compute gradient $\nabla_\rho$ of $L_{total} = L_{tar} + L_A(\rho) + L_D$ with respect to $\rho$ [S1]. Update $\rho_t$ using Adam optimizer. Clip negative densities: $\rho \leftarrow \max(\rho, 0)$ [S1].
        ii. **Velocity Update:** Compute gradient $\nabla_u$ of $L_{total} = L_A(\rho) + L_A(u) + L_{div}$ with respect to $u$ [S1]. Update $u$ using Adam optimizer. Enforce boundary condition: $u_{F-1} \leftarrow A(u_{F-2}, u_{F-2})$ [S1].
    b.  **Discriminator Update (Optional):** If `use_discriminator` is true, call `UpdateDiscriminator({ρ})` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def CoupledOptimization(frames, render_func, transport_op, n, F, use_discriminator=False):
    # 1. Initialize via forward reconstruction [S1]
    rho, u = ReconstructForward(frames) # Not given in the sources. [G]
    lr = 0.001
    history = []
    disc_params = initialize_discriminator() # Standard initialization [G]

    for i in range(n + 1):
        for t in range(F + 1):
            # Density update [S1]
            loss_rho = ComputeTargetLoss(rho[t], frames[t])
            if t > 0:
                loss_rho += ComputeTransportLoss(rho[t-1], rho[t])
            if use_discriminator:
                loss_rho += ComputeDiscriminatorLoss(rho[t])
            grad_rho = ComputeGradient(loss_rho, rho[t])
            rho[t] -= lr * grad_rho # Adam update [G]
            rho[t] = max(rho[t], 0) # Clip negative density [S1]

            # Velocity update [S1]
            loss_u = 0.0
            if t > 0:
                loss_u += ComputeTransportLoss(rho[t-1], rho[t])
                loss_u += ComputeTransportLoss(u[t-1], u[t])
            loss_u += ComputeDivergenceLoss(u[t])
            grad_u = ComputeGradient(loss_u, u[t])
            u[t] -= lr * grad_u # Adam update [G]
            if t == F - 1:
                u[t] = transport_op(u[t-1], u[t-1]) # Boundary condition [S1]

        # Optional discriminator update [S1]
        if use_discriminator:
            UpdateDiscriminator(rho, render_func, history, disc_params, lr)

def UpdateDiscriminator(rho, render_func, history, disc_params, lr):
    real_samples = SampleRealImages() # Ir ~ R [S1]
    views = SampleRandomViews() # f ~ Ω [S1]
    fake_samples = [render_func(rho[t], views[t]) for t in range(len(rho))] # I^f <- R(ρ, L, f) [S1]
    history.extend(fake_samples) # history <- history ◦ I^f [S1]
    history_samples = SampleFromHistory(history) # I^h ~ history [S1]
    all_samples = fake_samples + history_samples # I^f ◦ I^h [S1]
    loss_disc = ComputeDiscriminatorLoss(all_samples) # L_D(ρ, 1) [S1]
    grad_disc = ComputeGradient(loss_disc, disc_params)
    disc_params -= lr * grad_disc # Adam update [G]

def ComputeGradient(loss, var):
    return grad(loss, var) # Standard gradient computation [G]

def ComputeTargetLoss(rendered, target):
    return mean((rendered - target) ** 2)

def ComputeTransportLoss(prev, curr):
    return mean((prev - curr) ** 2)

def ComputeDivergenceLoss(u):
    return mean(abs(div(u))) # Simplified divergence proxy [G]

def ComputeDiscriminatorLoss(samples):
    return mean(log(sigmoid(samples))) # Standard GAN discriminator loss [G]

def SampleRealImages():
    return random_batch(size=8) # Batch size 8 real samples [S1]

def SampleRandomViews():
    return random_views(size=4) # Batch size 4 rendered fake samples [S1]

def SampleFromHistory(history):
    return random.choice(history, size=4) # Sample from history buffer [G]

def ReconstructForward(frames):
    # Standard forward pass initialization [G]
    pass

def initialize_discriminator():
    return {} # Standard initialization [G]
```

**Parameters:**
*   `n`: Number of global optimization iterations [S1].
*   `F`: Number of time steps [S1].
*   `use_discriminator`: Boolean flag to enable discriminator training [S1].
*   `batch_size`: 8 real samples and 4 rendered fake samples for discriminator training [S1].

**Edge Cases:**
*   **Negative Density:** Densities must be non-negative; clipping is applied after every update [S1].
*   **Temporal Boundaries:** Velocity at the final frame $F-1$ is updated using the transport operator on previous velocity states [S1].
*   **Index Bounds:** Transport loss is only computed for $t > 0$ to avoid out-of-bounds access at the sequence start [G].

## Subtopics

### Multi-Scale Coupled Optimization
A variant that activates multi-scale reconstruction during the coupled optimization phase [S1]. It improves the reconstruction of larger structures but increases transport error compared to the standard coupled version [S1].

## Operating characteristics
*   **Accuracy:** Coupled Optimization (C) improves transport accuracy to approximately 25% of the error of the forward-only version [S1].
*   **Trade-offs:** Standard Coupled Optimization balances density error and transport accuracy [S1]. Multi-Scale Coupled Optimization trades increased transport error for better reconstruction of large structures [S1].
*   **Performance:** The method involves iterative gradient updates for both density and velocity, making it computationally more expensive than analytic methods [G].
*   **Limitations:** The method is sensitive to the choice of transport operator $A$ and the balance between $L_{tar}$ and physical losses [G].

## Background
Coupled Optimization was introduced in the context of global transport for fluid reconstruction with learned self-supervision [S1]. It builds upon forward reconstruction methods by adding temporal coupling via transport losses [S1].

## Sources
[S1] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
