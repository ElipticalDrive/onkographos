# Attenuation Field

Also called: Beer-Lambert NeRF, X-ray NeRF

## Overview
The Attenuation Field maps 3D spatial coordinates to attenuation coefficients ($\mu$) rather than color or density, specifically for X-ray volume reconstruction [S1]. It models X-ray beam absorption through diverse structures using the Beer–Lambert Law, differing from standard NeRF variants like [PixelNeRF](7471-pixelnerf.md) which model radiance or density for visible light [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D spatial coordinates $\mathbf{x}$, initial X-ray intensity $I_0$, and sampling steps $\delta_i$ [S1].
*   **Output:** Attenuated intensity $I$ at the detector plane [S1].

**Data Structures:**
The neural network maps 3D coordinates to a scalar attenuation coefficient $\mu$ [S1].

**Steps:**
1.  **Sampling:** Uniform sampling is performed along the X-ray path [S1]. Unlike natural image reconstruction where stratified sampling prioritizes surfaces, uniform sampling ensures every region of the medical volume contributes equally and no regions are overlooked [S1].
2.  **Network Forward Pass:** For each sampled point $\mathbf{x}_i$, the network computes the attenuation coefficient $\mu_i$ [S1].
3.  **Integration:** The total attenuation along the ray is computed using the Beer–Lambert Law [S1]:
    $$ I = I_0 e^{-\sum_i \mu_i \delta_i} $$
    where $I$ is the resultant attenuated intensity [S1], $I_0$ is the initial intensity emitted by the X-ray source [S1], $\mu_i$ is the attenuation coefficient at sample $i$ [S1], and $\delta_i$ is the sampling step size [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sinusoidal_encoding(coords, num_bands=6):
    # Standard positional encoding per parent principles [G]
    # Handles both (N, 3) batched coordinates and single (3,) vectors
    if coords.dim() == 1:
        coords = coords.unsqueeze(0)
    freq_bands = 2.0 ** torch.arange(num_bands, dtype=coords.dtype, device=coords.device)
    scaled = coords.unsqueeze(-1) * freq_bands * torch.pi
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)

def attenuation_field_forward(coords, network, initial_intensity, step_size):
    # 1. Encode coordinates
    encoded_coords = sinusoidal_encoding(coords)
    
    # 2. Map to attenuation coefficients
    mu_values = network(encoded_coords)  # Shape: (N,)
    
    # 3. Ensure non-negative attenuation coefficients [G]
    mu_values = torch.clamp(mu_values, min=0.0)
    
    # 4. Compute total attenuation along the ray: sum(mu_i * delta_i)
    total_attenuation = torch.sum(mu_values * step_size)
    
    # 5. Apply Beer-Lambert Law
    attenuated_intensity = initial_intensity * torch.exp(-total_attenuation)
    
    return attenuated_intensity
```

**Parameters:**
*   **Sampling Strategy:** Uniform sampling is required [S1].
*   **Initial Intensity ($I_0$):** Constant for the source [S1].

**Edge Cases:**
*   **Negative Attenuation:** Attenuation coefficients must be non-negative [G]. In standard implementations, this is handled by the network activation (e.g., ReLU) or post-processing [G].
*   **Empty Space:** Standard attenuation fields may assign false density to empty space (air) if not decoupled [S2, unofficial].

## Subtopics

### Trainable Flat Field
A technique to decouple the attenuation path into material ($M$) and air ($A$) components using a trainable parameter $f_f$ to prevent false density in empty space [S2, unofficial]. It is chosen when accurate density representation is required and background attenuation must be distinguished from material density [S2, unofficial]. The intensity is modeled as:
$$ I = I_0 \exp \left( - \int_M \mu(s) ds - \int_A \mu(s) ds \right) = I_0 \exp(-\mu_A) \exp \left( - \int_M \mu(s) ds \right) $$
where $\mu_A$ is the air attenuation, approximated as constant for all rays [S2, unofficial]. The parameter $f_f$ is used to derive $\mu_A$ via truncation: $\mu_A = \max(0, f_f)$ to ensure non-negativity [S2, unofficial]. Without this, assuming a white background leads to false density fields [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Accurately models X-ray physics; uniform sampling ensures complete volume coverage [S1].
*   **Limitations:** Requires uniform sampling which may be less efficient than importance sampling for natural images; susceptible to false density in air if not using variants like Trainable Flat Field [S1][S2, unofficial].
*   **When to use:** X-ray volume reconstruction and medical imaging where absorption physics is critical [S1].
*   **When not to use:** Natural image synthesis where radiance/density modeling is preferred [S1].

## Background
The Attenuation Field was introduced in the context of adapting Neural Radiance Fields for high-fidelity volume reconstruction in medical images, specifically for X-ray data [S1]. It relies on the Beer–Lambert Law, a fundamental principle in physics describing the attenuation of light as it passes through a medium [S1]. The method addresses the limitation of standard NeRFs, which are designed for reflected light, by mapping coordinates to absorption coefficients instead [S1].

## Sources
[S1] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S2] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
