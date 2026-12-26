# Acoustic Volume Rendering
## Overview
Acoustic Volume Rendering (AVR) adapts volume rendering techniques to model acoustic impulse responses (IRs), which are time-series signals, by using frequency-domain rendering and spherical integration to fit IR measurements [S1]. It represents a scene as a field where a network outputs acoustic volume density and a time-varying signal for any point and direction, solving the problem of modeling complex sound interactions (absorption, reflection, scattering) by accumulating signals along a ray [S1]. Unlike light volume rendering, AVR handles time delays as phase shifts in the frequency domain and integrates over a sphere to account for omnidirectional microphone capture, distinguishing it from [Neural Impulse Response Fields](17205-acoustic-volume-rendering-for-neural-impulse-response-fields.md) by explicitly modeling acoustic wave propagation physics (time delay and energy decay) within the rendering integral [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Emitter pose $(p_e \in \mathbb{R}^3, \omega_e \in \mathbb{R}^3)$, listener position $(p_l \in \mathbb{R}^3)$, listener orientation $(\omega_l \in \mathbb{R}^3)$, and query direction $\omega$ [S1].
*   **Outputs:** The synthesized impulse response $h(t)$ (or its discrete version $h[n]$) at the listener's position [S1].

**Data Structures:**
The scene is represented by a neural network $F_\Theta$ [S1].
*   **Network Input:** Concatenated embeddings of emitter location $p_e$, emitter orientation $\omega_e$, query point location $p$, and query direction $\omega$ [S1].
*   **Network Output:**
    *   Acoustic volume density $\sigma \in \mathbb{R}$ [S1].
    *   Discrete time signal $s[n] \in \mathbb{R}^T$, where $T$ is the number of time samples [S1].

**Parameters:**
*   $v$: Velocity of sound, used in time delay calculation [S1].
*   $t_v$: Energy decay constant (scalar factor). The factor applied to all signals is $1/t_v$, representing the traveled distance [S1].
*   $u_n, u_f$: Near and far bounds for ray marching [S1].
*   $T$: Number of time samples for the output signal [S1].
*   $N_\theta, N_\phi, N_r$: Number of spherical and ray samples (typical values: $80, 40, 64$) [S1].

**Method Steps:**

1.  **Frequency Domain Conversion:** Convert the target impulse response $h(t)$ from the time domain to the frequency domain $H(f)$ using the Fourier Transform [S1]. This handles time delays as phase shifts and reduces spatial variation for easier network optimization [S1].
    $$ H(f) = \mathcal{F}\{h(t)\} = \int_{-\infty}^{\infty} h(t)e^{-j2\pi f t} dt $$
    For a direct path from emitter $p_e$ to listener $p_l$ with velocity $v$, the time delay is $\tau = \|p_l - p_e\| / v$, and the frequency domain representation is:
    $$ H(f) = \frac{1}{\|p_l - p_e\|^2} e^{-j2\pi f \tau} $$
    [S1]

2.  **Scene Representation:** Define the neural field $F_\Theta$ [S1]. Given emitter pose $(p_e, \omega_e)$ and a query point $p$ with direction $\omega$, the network outputs density $\sigma$ and signal $s(t)$ (or $s[n]$) [S1].
    $$ F_\Theta: (p, \omega, p_e, \omega_e) \mapsto (\sigma, s(t)) $$
    [S1]

3.  **Ray Casting and Acoustic Volume Rendering:** For a listener at position $p$ looking in direction $\omega$, cast a ray $p(u) = p + u \cdot \omega$ with near bound $u_n$ and far bound $u_f$ [S1]. Accumulate signals along the ray using the acoustic volume rendering equation [S1]:
    $$ h_\omega(t) = \frac{1}{t_v} \int_{u_n}^{u_f} L(u) \sigma(p(u)) s\left(t - \frac{u}{v}; p(u), \omega\right) du $$
    where $L(x)$ is the transmittance:
    $$ L(x) = \exp\left( -\int_{u_n}^x \sigma(p(x')) dx' \right) $$
    [S1]
    *   **Time Delay:** The signal $s(t)$ is delayed by $u/v$ to account for sound propagation time [S1].
    *   **Energy Decay:** A factor of $1/t_v$ is applied to all signals along the ray to account for energy decay, assuming a constant traveled distance $t_v$ for signals originating from the impulse at $t=0$ [S1].

4.  **Spherical Integration:** Since microphones capture signals from all directions, integrate the directional signals $h_\omega(t)$ over the sphere $\Omega$ to synthesize the final impulse response [S1]:
    $$ h(t) = \int_{\Omega} G(\omega) h_\omega(t) d\omega $$
    [S1]

5.  **Discretization:** The method operates in the frequency domain to handle discrete sampling limits, bypassing finite time domain sampling constraints [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def hash_grid_encode(x, res=16):
    """Simple hash grid encoding: quantize coordinates and concatenate sin/cos features."""
    idx = np.floor(x * res).astype(int) % res
    return np.concatenate([np.sin(idx * np.pi), np.cos(idx * np.pi)], axis=-1)

class NeuralField:
    """Implements F_Theta: hash grid encoding + 6-layer MLP per source architecture."""
    def __init__(self, hidden_dim=256, T=256):
        self.hidden_dim = hidden_dim
        self.T = T
        # Initialize learned weights (zeros for reproducibility; replaced by trained values in practice)
        self.W_loc = [np.zeros((hidden_dim, hidden_dim)) for _ in range(3)]
        self.b_loc = [np.zeros(hidden_dim) for _ in range(3)]
        self.W_dir = [np.zeros((hidden_dim, hidden_dim)) for _ in range(3)]
        self.b_dir = [np.zeros(hidden_dim) for _ in range(3)]
        self.W_out = np.zeros((T, hidden_dim))
        self.b_out = np.zeros(T)

    def __call__(self, p, omega, p_e, omega_e):
        # Encode locations and directions
        loc_enc = np.concatenate([hash_grid_encode(p_e), hash_grid_encode(p)], axis=-1)
        dir_enc = np.concatenate([hash_grid_encode(omega_e), hash_grid_encode(omega)], axis=-1)
        
        # First 3 layers on locations -> predict density sigma and feature
        x = loc_enc
        for i in range(3):
            x = np.tanh(x @ self.W_loc[i] + self.b_loc[i])
        sigma = np.tanh(x @ self.W_loc[3] + self.b_loc[3]) # Scalar density
        feature = x # 256-dim feature
        
        # Concatenate feature with encoded directions
        x = np.concatenate([feature, dir_enc], axis=-1)
        # Last 3 layers -> output signal sequence s[n]
        for i in range(3):
            x = np.tanh(x @ self.W_dir[i] + self.b_dir[i])
        s = x @ self.W_out + self.b_out
        return sigma, s

def acoustic_volume_rendering(p_l, p_e, omega_e, v, t_v, F_theta, u_n, u_f, N_theta, N_phi, N_r, T, G_func=None):
    """
    Synthesize impulse response h(t) at listener position p_l using Acoustic Volume Rendering.
    """
    # 1. Generate uniform samples on the sphere for spherical integration
    thetas = np.linspace(0, np.pi, N_theta)
    phis = np.linspace(0, 2 * np.pi, N_phi)
    theta_grid, phi_grid = np.meshgrid(thetas, phis)
    
    # Convert spherical to Cartesian directions
    directions = np.stack([
        np.sin(theta_grid) * np.cos(phi_grid),
        np.sin(theta_grid) * np.sin(phi_grid),
        np.cos(theta_grid)
    ], axis=-1).reshape(-1, 3)
    
    # 2. Initialize accumulator for h(t)
    h_accum = np.zeros(T, dtype=np.float64)
    
    # 3. Spherical Integration
    for omega in directions:
        # Ray marching
        u_samples = np.linspace(u_n, u_f, N_r)
        p_samples = p_l + u_samples[:, np.newaxis] * omega[np.newaxis, :]
        
        # Query network for density and signal
        sigma, s = F_theta(p_samples, omega, p_e, omega_e) # sigma: (N_r,), s: (N_r, T)
        
        # Calculate transmittance L(u) = exp(-int_{u_n}^u sigma dx)
        d_u = u_samples[1] - u_samples[0]
        sigma_cum = np.cumsum(sigma) * d_u
        L = np.exp(-sigma_cum)
        # Prepend 1.0 for L(u_n)=1, then slice to match segment count
        L = np.concatenate([[1.0], L])[:-1] 
        
        # Frequency domain rendering for time delay
        S_k = np.fft.fft(s, axis=1) # (N_r, T)
        f = np.fft.fftfreq(T, d=1.0) # Normalized sampling rate
        delays = u_samples / v
        phase_shift = np.exp(-1j * 2 * np.pi * f[np.newaxis, :] * delays[:, np.newaxis])
        S_shifted = S_k * phase_shift
        s_shifted = np.fft.ifft(S_shifted).real
        
        # Apply energy decay factor 1/t_v
        s_shifted = s_shifted / t_v
        
        # Acoustic volume rendering integral: h_omega(t) = int L(u) sigma(u) s(t - u/v) du
        # Discrete approximation: sum L[i] * sigma[i] * s_shifted[i] * d_u
        h_dir = np.sum(L[:, np.newaxis] * sigma[:, np.newaxis] * s_shifted * d_u, axis=0)
        
        # Apply listener gain pattern G(omega) if provided, else assume omnidirectional (G=1)
        if G_func is not None:
            h_dir = h_dir * G_func(omega)
        
        # Accumulate directional signal
        h_accum += h_dir
        
    # Normalize for spherical integration approximation
    h = h_accum / (N_theta * N_phi)
    return h
```

**Edge Cases and Pitfalls:**
*   **Discrete Sampling Limits:** Real-world impulse responses are discrete, limiting time domain sampling. AVR addresses this by applying phase shifts in the frequency domain to account for time delays, bypassing finite time domain sampling limits [S1].
*   **Omnidirectional Capture:** Microphones capture combined signals from all directions, unlike cameras. AVR handles this by casting rays uniformly across a sphere and using spherical integration [S1].
*   **Energy Decay Model:** The model applies a constant factor $1/t_v$ to all signals, assuming a constant traveled distance $t_v$ [S1].

## Operating characteristics
*   **Time Complexity:** Computation scales linearly with spherical integration samples ($N_\theta \times N_\phi$) and ray marching steps ($N_r$) [S1].
*   **Memory Complexity:** Depends on the neural network size (hash grid + 6-layer MLP) and the storage of frequency-domain signals [S1].
*   **Performance:** AVR achieves state-of-the-art performance in synthesizing impulse responses for novel poses, surpassing current leading methods by a substantial margin in both simulated and real-world datasets [S1].
*   **Strengths:** Handles complex sound interactions (absorption, reflection, scattering); supports zero-shot rendering of binaural audio; integrates individual HRTFs at inference time; uses frequency-domain rendering to handle time delays and reduce spatial variation [S1].
*   **Limitations:** Training uses simulated or measured impulse responses; the authors developed AcoustiX to provide more accurate simulations than existing tools [S1]. Energy decay is simplified to a constant scalar factor $1/t_v$ [S1].
*   **When to Use:** Virtual and augmented reality applications requiring realistic audio synthesis; scenarios where capturing complex acoustic phenomena is essential [S1].

## Background
Acoustic Volume Rendering (AVR) was introduced by Zitong Lan, Chenhao Zheng, Zhiwei Zheng, and Mingmin Zhao in the paper "Acoustic Volume Rendering for Neural Impulse Response Fields" (arXiv:2411.06307v1, 2024) [S1]. The work was developed in parallel with AcoustiX, an acoustic simulation platform that generates more physically accurate impulse responses than existing simulators like SoundSpaces 2.0 [S1]. The method addresses challenges in impulse response synthesis, such as time-series signal nature, high spatial variation, and omnidirectional microphone capture, by adapting volume rendering techniques to the frequency domain [S1].

## Sources
[S1] Acoustic Volume Rendering for Neural Impulse Response Fields, https://doi.org/10.52202/079017-1417, fetched 2026-10-26
