# Camera-Calibrated Wave Propagation Model Training

Also called: Hardware-in-the-loop Training

## Overview
This method trains a data-driven surrogate model using experimentally captured phase-to-intensity data to predict light propagation from a Spatial Light Modulator (SLM) to multiple target planes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A dataset of phase patterns $\Phi$ (2D or 3D) and their corresponding captured intensity images $I$ at eight specific propagation distances [S1].
*   **Output:** A trained neural network model $M_\theta$ that predicts intensity $I_{pred}$ given an input phase $\Phi$ [S1].

**Data Structures:**
*   **Phase Patterns:** Stored as 2D arrays representing phase values [S1].
*   **Intensity Images:** Captured by the camera at the target planes [S1].
*   **Region of Interest (ROI):** The effective usable area is defined as $880 \times 1600$ pixels due to laser uniformity and modulator efficiency [S1].

**Steps:**
1.  **Dataset Construction:** Collect 5860 phase patterns [S1]. These include 2D phases generated via stochastic gradient descent, higher-order gradient descent, and double-phase amplitude encoding, as well as true 3D phases derived from the Flying Planes mesh-wave field-hologram dataset [S1].
2.  **Data Capture:** For each phase pattern, record the resulting intensity at eight target planes located at distances $d \in \{10.00, 10.07, 10.14, 10.21, 10.28, 10.35, 10.42, 10.49\}$ cm from the SLM [S1].
3.  **Preprocessing:** To mitigate anti-aliasing, magnify the wave field by a factor of two in both dimensions and apply a fill factor of $0.93$ [S1]. Perform grid interpolation to handle spatial transformations [S1].
4.  **Optimization Loop:** Train the model on a single NVIDIA RTX 4090 GPU with a batch size of one for twenty epochs, utilizing the Adam optimizer with a learning rate of $0.0005$ [S1].

**Formulas:**
The exact network architecture is not specified in the sources [S1]. The training minimizes a loss function $L$ between predicted and captured intensities, typically using Mean Squared Error [G]:
$$L = \frac{1}{N} \sum_{i=1}^{N} (I_{pred}^{(i)} - I_{captured}^{(i)})^2$$

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** $\eta = 0.0005$ [S1].
*   **Batch Size:** $B = 1$ [S1].
*   **Epochs:** $E = 20$ [S1].

**Edge Cases and Pitfalls:**
*   **Anti-aliasing:** Addressed by 2× magnification and a $0.93$ fill factor [S1].
*   **Boundary/ROI:** The usable area is restricted to $880 \times 1600$ pixels due to laser uniformity and modulator efficiency limits [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interpolate_2d(image, scale_factor):
    # Bilinear interpolation to magnify image by scale_factor
    new_h, new_w = len(image) * scale_factor, len(image[0]) * scale_factor
    out = [[0.0] * new_w for _ in range(new_h)]
    for i in range(new_h):
        for j in range(new_w):
            src_i = i / scale_factor
            src_j = j / scale_factor
            i0, i1 = int(src_i), min(int(src_i) + 1, len(image) - 1)
            j0, j1 = int(src_j), min(int(src_j) + 1, len(image[0]) - 1)
            w0, w1 = src_i - i0, src_j - j0
            out[i][j] = (1 - w0) * (1 - w1) * image[i0][j0] + \
                        w0 * (1 - w1) * image[i1][j0] + \
                        (1 - w0) * w1 * image[i0][j1] + \
                        w0 * w1 * image[i1][j1]
    return out

def adam_update(params, grads, m, v, t, lr=0.0005, beta1=0.9, beta2=0.999, eps=1e-8):
    m = [beta1 * m[i] + (1 - beta1) * grads[i] for i in range(len(params))]
    v = [beta2 * v[i] + (1 - beta2) * grads[i]**2 for i in range(len(params))]
    m_hat = [m[i] / (1 - beta1**t) for i in range(len(params))]
    v_hat = [v[i] / (1 - beta2**t) for i in range(len(params))]
    params = [params[i] - lr * m_hat[i] / (v_hat[i]**0.5 + eps) for i in range(len(params))]
    return params, m, v, t + 1

def train_camera_calibrated_model(model, dataloader, epochs=20, batch_size=1):
    # Initialize Adam state variables
    m = [0.0] * len(model.parameters)
    v = [0.0] * len(model.parameters)
    t = 1
    lr = 0.0005

    for epoch in range(epochs):
        model.set_training_mode(True)
        for phases, targets in dataloader:
            # Preprocessing: magnify 2x and apply fill factor 0.93
            processed_phases = []
            for phase in phases:
                mag = interpolate_2d(phase, 2.0)
                processed_phases.append([[val * 0.93 for val in row] for row in mag])

            predictions = model.forward(processed_phases)
            loss = sum((predictions[i] - targets[i])**2 for i in range(len(predictions))) / len(predictions) # MSE [G]
            gradients = model.compute_gradients(loss)

            # Apply Adam optimizer step [G]
            model.parameters, m, v, t = adam_update(model.parameters, gradients, m, v, t, lr)
        print(f"Epoch {epoch+1}/{epochs} completed.")
```

## Subtopics

### [Camera-Calibrated Learned Wave Propagation Model](12907-camera-calibrated-learned-wave-propagation-model.md)
A data-driven surrogate for numerical propagation operators. It solves the problem of model mismatch between idealized physics simulations and real-world optical hardware, specifically accounting for spatial light modulator (SLM) non-linearities, optical aberrations, stray light, and limited diffraction efficiency. Unlike analytical models that assume perfect free-space propagation, this learned model maps input phase patterns directly to captured multi-plane intensity images, providing a more accurate gradient signal for phase-aware gradient descent (PAGD).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Training is performed on a single NVIDIA RTX 4090 GPU [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths and Limitations:** Not given in the sources [S1].
*   **When to use:** Not given in the sources [S1].

## Background
This method originates from research on mesh-represented and learning-empowered hologram synthesis for full 3D holographic displays [S1].

## Sources
[S1] Mesh-represented and learning-empowered hologram synthesis for full 3D holographic displays, https://www.nature.com/articles/s41467-026-74557-0, fetched 2026-10-30
