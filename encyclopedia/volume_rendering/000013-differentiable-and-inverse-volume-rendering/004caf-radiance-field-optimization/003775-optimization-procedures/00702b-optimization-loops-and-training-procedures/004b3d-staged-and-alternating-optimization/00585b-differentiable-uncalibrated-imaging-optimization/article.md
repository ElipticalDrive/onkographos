# Differentiable uncalibrated imaging optimization

Also called: Joint optimization of volume and measurement coordinates, Uncalibrated tomographic reconstruction via differentizable rendering

## Overview
This method jointly optimizes volume reconstruction and measurement coordinates (angles/detectors) by minimizing an objective function using automatic differentiation [S1, unofficial]. It solves tomographic reconstruction when imaging geometry is unknown or uncertain, avoiding the need for precise calibration [S1, unofficial]. It sets itself apart from standard differentiable rendering by treating measurement coordinates as learnable parameters alongside the volume representation, using automatic differentiation to propagate gradients from the image loss back to both the volume and the geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Initial estimates of measurement coordinates (angles/detectors), an initial volume representation (Implicit Neural Network or Spline/NURBS), and observed projection images [S1, unofficial].
*   **Outputs:** Optimized volume representation and optimized measurement coordinates [S1, unofficial].

**Data Structures:**
1.  **Implicit Neural Network:** A multi-layer perceptron mapping spatial and angular coordinates to density/scattering coefficients, implemented in PyTorch [S1, unofficial]. Parameters include weights and biases [G].
2.  **Spline/NURBS Representation:** For 2D measurement coordinates, the representation is a NURBS surface defined as the tensor product of two 1D NURBS curves [S1, unofficial]. For 3D, it uses higher-dimensional spline structures [G]. Parameters include control points, knot vectors, and weights [G].
3.  **Measurement Coordinates:** Treated as learnable parameters. For angular data, the input to the implicit NN is the cosine of the view angle to handle circularity [S1, unofficial].

**Objective Function:**
The optimization minimizes an objective function defined as equation (8) in the source [S1, unofficial]. If any term in the objective function is zero, it is taken to be zero [S1, unofficial]. A regularization term weighted by $\lambda$ is included [S1, unofficial].

**Numbered Steps:**
1.  Initialize the volume representation (Implicit NN or Spline) and measurement coordinates [S1, unofficial].
2.  Run an optimization loop using the Adam optimizer with automatic differentiation [S1, unofficial].
3.  Terminate the loop when the absolute difference in loss between successive iterations falls below a representation- and modality-specific threshold [S1, unofficial].

**Parameters and Typical Values:**
*   **Optimizer:** Adam [S1, unofficial].
*   **Regularization Weight ($\lambda$):** Implicit NN (2D/3D): $0.1$ [S1, unofficial]. Spline (2D, angle-only uncertainty): $0.025$ [S1, unofficial]. Spline (2D, detector-only uncertainty): $0.25$ [S1, unofficial]. Spline (3D): $0.6$ [S1, unofficial].
*   **Learning Rates:**
    *   Implicit NN: 2D: NN params $5 \times 10^{-4}$, Input coords $5 \times 10^{-4}$ [S1, unofficial]. 3D: NN params $1 \times 10^{-3}$, Input coords $1 \times 10^{-4}$ [S1, unofficial].
    *   Spline: 2D: NN params $5 \times 10^{-2}$, Input coords $2 \times 10^{-4}$ [S1, unofficial]. 3D: NN params $5 \times 10^{-3}$, Input coords $1 \times 10^{-4}$ [S1, unofficial].
*   **Termination Thresholds:** Implicit NN: $1 \times 10^{-10}$ for 2D CT, $1 \times 10^{-11}$ for 3D CT [S1, unofficial]. Spline (all cases): $1 \times 10^{-11}$ [S1, unofficial].
*   **Iteration Counts:** Implicit NN: 8,000 to 20,000 [S1, unofficial]. Spline (with angle/tilt uncertainty): 2,000 to 5,000 [S1, unofficial]. Spline (detector-only uncertainty): 6,000 to 15,000 [S1, unofficial].

**Pitfalls:**
*   **Circularity of Angles:** Raw angles cause discontinuities at $\pm\pi$. The implementation must encode circularity by passing the cosine of the view angle as the input coordinate to the implicit NN [S1, unofficial].
*   **Precision:** Termination thresholds are very low ($10^{-10}$ to $10^{-11}$), requiring stable gradient computation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class ImplicitNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x):
        return self.fc(x)

class SplineRepresentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.control_points = nn.Parameter(torch.randn(10, 3))

    def forward(self, x):
        return torch.sum(self.control_points, dim=0)

def cosine_encode_angle(angle):
    return torch.cos(angle)

class DifferentiableUncalibratedOptimization:
    def __init__(self, volume_rep_type, modality, uncertainty_type):
        self.volume_rep_type = volume_rep_type
        self.modality = modality
        self.uncertainty_type = uncertainty_type
        self.set_hyperparameters()

        if volume_rep_type == 'nn':
            self.volume_model = ImplicitNeuralNetwork()
        else:
            self.volume_model = SplineRepresentation()

        self.measurement_coords = nn.Parameter(torch.randn(1))

        self.optimizer = optim.Adam([
            {'params': self.volume_model.parameters()},
            {'params': [self.measurement_coords]}
        ], lr=0)
        self.optimizer.param_groups[0]['lr'] = self.lr_nn
        self.optimizer.param_groups[1]['lr'] = self.lr_coords

    def set_hyperparameters(self):
        if self.volume_rep_type == 'nn':
            self.lambda_reg = 0.1
            if self.modality == '2d':
                self.lr_nn = 5e-4
                self.lr_coords = 5e-4
                self.max_iter = 20000
                self.min_iter = 8000
                self.threshold = 1e-10
            else:
                self.lr_nn = 1e-3
                self.lr_coords = 1e-4
                self.max_iter = 20000
                self.min_iter = 8000
                self.threshold = 1e-11
        else:
            if self.modality == '2d':
                self.lambda_reg = 0.025 if self.uncertainty_type == 'angle' else 0.25
                self.lr_nn = 5e-2
                self.lr_coords = 2e-4
                if self.uncertainty_type in ['angle', 'angle_and_detector']:
                    self.max_iter = 5000
                    self.min_iter = 2000
                else:
                    self.max_iter = 15000
                    self.min_iter = 6000
                self.threshold = 1e-11
            else:
                self.lambda_reg = 0.6
                self.lr_nn = 5e-3
                self.lr_coords = 1e-4
                self.max_iter = 15000
                self.min_iter = 2000
                self.threshold = 1e-11

    def render(self, spatial_coords, measurement_coords):
        if self.volume_rep_type == 'nn':
            encoded_angle = cosine_encode_angle(measurement_coords)
            input_tensor = torch.cat([spatial_coords, encoded_angle], dim=-1)
            return self.volume_model(input_tensor)
        else:
            return self.volume_model(spatial_coords)

    def optimize(self, observed_images, spatial_coords):
        prev_loss = float('inf')
        for i in range(self.max_iter):
            self.optimizer.zero_grad()
            rendered_images = self.render(spatial_coords, self.measurement_coords)
            loss_data = torch.mean((rendered_images - observed_images) ** 2)
            loss_reg = sum(p.norm() for p in self.volume_model.parameters())
            loss = loss_data + self.lambda_reg * loss_reg
            loss.backward()
            self.optimizer.step()

            if i >= self.min_iter:
                if abs(prev_loss - loss.item()) < self.threshold:
                    break
            prev_loss = loss.item()
        return self.volume_model, self.measurement_coords
```

## Operating characteristics
*   **Time Complexity:** Depends on iteration counts (8,000–20,000 for NN, 2,000–15,000 for Spline) and differentiable rendering cost per iteration [S1, unofficial].
*   **Memory Complexity:** Proportional to volume representation size and batch size [G].
*   **Strengths:** Handles uncalibrated/uncertain geometry without pre-calibration; uses automatic differentiation for end-to-end optimization [S1, unofficial].
*   **Limitations:** Computationally expensive due to high iteration counts; sensitive to hyperparameter tuning [S1, unofficial].
*   **When to use:** When imaging geometry is unknown or uncertain [S1, unofficial].
*   **When not to use:** When geometry is well-calibrated, as standard methods are faster [G].

## Background
This method originates from "Differentiable Uncalibrated Imaging" [S1, unofficial]. All parameters were tuned on a held-out set of images for three randomly chosen measurement and operator error combinations [S1, unofficial]. The NURBS implementation was modified from the PyTorch source code released by the NURBS-Diff module authors [S1, unofficial].

## Sources
[S1] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)
