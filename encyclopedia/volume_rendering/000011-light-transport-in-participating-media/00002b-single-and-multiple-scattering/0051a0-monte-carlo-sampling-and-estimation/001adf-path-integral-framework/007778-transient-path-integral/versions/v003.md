# Transient Path Integral


## Overview
The transient path integral models the intensity $I$ recorded by a virtual sensor by integrating over all light paths $\bar{\mathbf{x}}$ and temporal delays $\mathbf{t}$, explicitly accounting for finite light propagation time [S1]. It extends the standard path integral framework by adding a temporal dimension to the path space, allowing for the simulation of time-of-flight phenomena where the arrival time of photons is resolved [S1].

## How it works
The method formulates light transport as a Monte Carlo integration problem over the joint space of geometric paths and time delays [S1].

**Inputs and Outputs**
*   **Input:** Scene geometry, participating media properties (scattering function $\rho$, refractive indices $\eta$), light source emission function $L_e$, and sensor sensitivity function $W_e$ [S1].
*   **Output:** The scalar intensity $I$ recorded by the sensor [S1].

**Data Structures**
A light path is represented as a sequence of vertices $\bar{\mathbf{x}} = \mathbf{x}_0, \dots, \mathbf{x}_k$ and a corresponding sequence of temporal delays $\mathbf{t} = t_0, \dots, t_k$ [S1]. Vertex $\mathbf{x}_0$ lies on the light source and vertex $\mathbf{x}_k$ lies on the sensor [S1]. Intermediate vertices $\mathbf{x}_i$ ($0 < i < k$) represent scattering events [S1]. Each $t_i$ denotes the temporal delay accumulated at vertex $\mathbf{x}_i$ [S1].

**Formulas**
The total intensity is defined as [S1]:
$$I = \int_{\Omega} \int_{\mathcal{T}} f_i(\bar{\mathbf{x}}, \mathbf{t}) d\mu(\mathbf{t}) d\mu(\bar{\mathbf{x}})$$
where $\Omega = \cup_{k=1}^{\infty} \Omega_k$ is the path space with $\Omega_k$ representing paths of $k+1$ vertices, $\mathcal{T}$ is the space of temporal delays, $d\mu(\bar{\mathbf{x}})$ is the differential geometric measure, and $d\mu(\mathbf{t})$ denotes temporal integration at each vertex [S1].

The path contribution function $f_i(\bar{\mathbf{x}}, \mathbf{t})$ is given by [S1]:
$$f_i(\bar{\mathbf{x}}, \mathbf{t}) = L_e(\mathbf{x}_0 \rightarrow \mathbf{x}_1, t_0) \mathfrak{T}(\bar{\mathbf{x}}, \mathbf{t}) W_e(\mathbf{x}_{k-1} \rightarrow \mathbf{x}_k, t_k + \text{tof}(\bar{\mathbf{x}}))$$
where $L_e$ is the light source emission function, $W_e$ is the sensor sensitivity function dependent on the total time-of-flight, and $\mathfrak{T}$ is the light throughput [S1].

The light throughput $\mathfrak{T}(\bar{\mathbf{x}}, \mathbf{t})$ is defined as [S1]:
$$\mathfrak{T}(\bar{\mathbf{x}}, \mathbf{t}) = \left[ \prod_{i=1}^{k-1} \rho(\mathbf{x}_i, t_i) \right] \left[ \prod_{i=0}^{k-1} G(\mathbf{x}_i \leftrightarrow \mathbf{x}_{i+1}) V(\mathbf{x}_i \leftrightarrow \mathbf{x}_{i+1}) \right]$$
where $\rho$ is the scattering function, $G$ is the geometric function, and $V$ is the visibility function [S1].

The total time-of-flight $\text{tof}(\bar{\mathbf{x}})$ is calculated as [S1]:
$$\text{tof}(\bar{\mathbf{x}}) = c^{-1} \sum_{j=0}^{k-1} \|\mathbf{x}_{j+1} - \mathbf{x}_j\| \eta_j + \sum_{i=0}^{k-1} t_i$$
where $c$ is the speed of light, $\eta_j$ is the refractive index of the medium between vertices $\mathbf{x}_j$ and $\mathbf{x}_{j+1}$, and $t_i$ are the temporal delays [S1]. (Note: The source notation originally used index $i=0$ for the distance term $\|\mathbf{x}_i - \mathbf{x}_{i-1}\|$, which is undefined for $i=0$; the formula above corrects this to iterate over the $k$ segments connecting $k+1$ vertices [S1].)

**Parameters**
*   $c$: Speed of light [S1].
*   $\eta_i$: Refractive index of the medium between vertices $\mathbf{x}_i$ and $\mathbf{x}_{i+1}$ [S1].

**Pseudocode**
The sources do not provide pseudocode for evaluating the transient path integral [S1].

**Edge Cases and Pitfalls**
*   **Discontinuities:** The integrand contains discontinuities due to visibility changes or edge crossings, which require specialized sampling techniques such as edge sampling or reparameterization [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Accurately models time-resolved light transport and enables the simulation of ultrafast phenomena and time-of-flight imaging [S1].
*   **Limitations:** The integrand contains discontinuities that complicate sampling and require specialized techniques like edge sampling or reparameterization [S1].

## Background
The transient path integral was introduced by Jarabo et al. [2014] as an extension of the path integral formulation [Veach 1997] to include the temporal domain [S1]. It generalizes the standard assumption that emission and sensor response are orders of magnitude larger than light propagation time [S1]. Recent work has extended this formulation to differentiable rendering, allowing for gradient-based optimization in time-resolved scenes [S1]. Discontinuity handling in the integral was initially addressed via edge sampling, later improved by reparameterization on differentiable renderers and combined edge-area sampling for robustness [S1].

## Sources
[S1] Differentiable transient rendering, https://doi.org/10.1145/3478513.3480498, fetched 2026-10-28
