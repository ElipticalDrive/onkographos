# Dynamic Neural Radiance Fields (TöRF)
Also called: Time-of-Flight Radiance Fields, TöRF

## Overview
TöRF is a dynamic neural radiance field method that reconstructs dynamic scenes using raw Time-of-Flight (ToF) sensor measurements (phasors) alongside RGB images, replacing data-driven motion priors with explicit geometric constraints [S1, unofficial][S2, unofficial]. It distinguishes itself from RGB-only dynamic NeRF variants (e.g., [Neural Deformable Voxel Grid](11353-neural-deformable-voxel-grid-ndvg.md)) by leveraging ToF data to handle weakly-reflecting regions and moving camera rigs, achieving superior accuracy [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Synchronized color camera images and Continuous-Time-of-Flight (C-ToF) camera images (phasors) for each time step $\tau$. The ToF input consists of raw phasor measurements rather than processed depth maps [S1, unofficial][S2, unofficial].
*   **Outputs:** Novel-view RGB images and ToF phasor images for arbitrary viewpoints and times [S2, unofficial].

**Data Structures and Network Topology:**
The method employs two coupled neural networks to model the scene [S2, unofficial]:
1.  **Static Network ($F_{\theta}^{\text{stat}}$):** A 5D function mapping position $\mathbf{x}_t$ and viewing direction $\boldsymbol{\omega}_0$ to static density $\sigma^{\text{stat}}$, static radiance $L_s^{\text{stat}}$, and static radiant intensity $I_s^{\text{stat}}$ [S2, unofficial].
2.  **Dynamic Network ($F_{\theta}^{\text{dyn}}$):** A 6D function mapping position $\mathbf{x}_t$, viewing direction $\boldsymbol{\omega}_0$, and time $\tau$ to dynamic density $\sigma^{\text{dyn}}$, dynamic radiance $L_s^{\text{dyn}}$, dynamic radiant intensity $I_s^{\text{dyn}}$, and a blending weight $b(\mathbf{x}_t, \tau)$ [S2, unofficial].
    *   The dynamic network predicts the blending weight $b(\mathbf{x}_t, \tau)$ which is position- and time-dependent [S2, unofficial].
    *   Inputs to the networks are typically positional encoded coordinates [G].

**Blending Mechanism:**
The outputs of the static and dynamic networks are blended to produce the final scene representation [S2, unofficial]:
$$
\begin{aligned}
\sigma^{\text{blend}} &= b \cdot \sigma^{\text{dyn}} + (1-b) \cdot \sigma^{\text{stat}} \\
L_s^{\text{blend}} &= b \cdot L_s^{\text{dyn}} + (1-b) \cdot L_s^{\text{stat}} \\
I_s^{\text{blend}} &= b \cdot I_s^{\text{dyn}} + (1-b) \cdot I_s^{\text{stat}}
\end{aligned}
$$
The blending weight $b$ is predicted directly by the dynamic network [S2, unofficial].

**Rendering Integration:**
TöRF defines two distinct rendering integrals for RGB and ToF modalities [S2, unofficial].

1.  **RGB Rendering:**
    The RGB radiance $L_{\text{RGB}}$ along a ray originating at $\mathbf{x}$ with direction $\boldsymbol{\omega}_0$ at time $\tau$ is computed as [S2, unofficial]:
    $$
    L_{\text{RGB}}(\mathbf{x}, \boldsymbol{\omega}_0, \tau) = \int_{t_n}^{t_i} T^{\text{blend}}(\mathbf{x}, \mathbf{x}_t, \tau) \sigma^{\text{blend}}(\mathbf{x}_t, \tau) L_s^{\text{blend}}(\mathbf{x}_t, \boldsymbol{\omega}_0, \tau) dt
    $$
    where $T^{\text{blend}}(\mathbf{x}, \mathbf{x}_t, \tau) = \exp\left(-\int_{t_n}^{t} \sigma^{\text{blend}}(\mathbf{x}_s, \tau) ds\right)$ is the transmittance derived from the blended density [G].

2.  **ToF Rendering:**
    The ToF response $L_{\text{ToF}}$ is modeled based on single-scattering events along the ray [S2, unofficial]:
    $$
    L_{\text{ToF}}(\mathbf{x}, \boldsymbol{\omega}_0, \tau) = \int_{t_n}^{t_f} \frac{T^{\text{blend}}(\mathbf{x}, \mathbf{x}_t, \tau)^2}{\|\mathbf{x} - \mathbf{x}_t\|^2} \sigma^{\text{blend}}(\mathbf{x}_t, \tau) I_s^{\text{blend}}(\mathbf{x}_t, \boldsymbol{\omega}_0, \tau) W(2 \|\mathbf{x} - \mathbf{x}_t\|) dt
    $$
    where $W(\cdot)$ is the sensor's modulation transfer function or windowing function [S2, unofficial].

**Optimization:**
Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Weak Reflections:** Standard depth sensors fail on dark or weakly-reflecting objects. TöRF handles this by modeling raw phasors, allowing geometry recovery via triangulation when signal magnitude is low [S2, unofficial].
*   **Moving Cameras:** Unlike many dynamic NeRF methods that assume static cameras, TöRF supports moving camera pairs (RGB + ToF) [S2, unofficial].

## Operating characteristics
*   **Accuracy:** Provides superior accuracy compared to NSFF [LNSW21] and space-time neural irradiance fields [XHKK21] [S1, unofficial].
*   **Hardware Requirements:** Requires synchronized RGB and C-ToF camera hardware [S2, unofficial].
*   **Strengths:** Supports moving camera rigs; robust to weakly-reflecting surfaces; reduces the number of required input views [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires specialized ToF sensor hardware; relies on the accuracy of the ToF sensor's modulation function $W$ [S2, unofficial].

## Background
TöRF was introduced by Alldieck et al. in 2021 [S1, unofficial][S2, unofficial]. It addresses the limitations of RGB-only dynamic NeRF methods which often rely on data-driven priors for motion, struggling with weakly-reflecting regions and requiring many views [S1, unofficial]. By integrating raw ToF phasors, it provides explicit geometric constraints [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] TöRF: Time-of-Flight Radiance Fields for Dynamic Scene View Synthesis, https://doi.org/10.48550/arxiv.2109.15271, fetched 2026-10-29 (unofficial)
