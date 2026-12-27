# Adaptive Time Integration (Steady/Particle)
Also called: Adaptive RK Integration, Adaptive Step Size Control for ODEs

## Overview
Adaptive Time Integration is a numerical method for integrating particle trajectories that dynamically adjusts the integration step size to maintain a constant local truncation error [S1, unofficial]. It distinguishes itself from fixed-step methods by using error estimation to lengthen steps when accuracy is sufficient and shorten them when error exceeds a threshold [S1, unofficial].

## How it works
**Inputs:**
- Current particle position $P_n$ at time $t_n$ [S1, unofficial].
- Current step size $dt$ [S1, unofficial].
- Desired error tolerance $E$ [S1, unofficial].
- Velocity field function $\mathbf{v}(\mathbf{P})$ [S1, unofficial].

**Outputs:**
- Next particle position $P_{n+1}$ [S1, unofficial].
- Updated step size $dt$ for the next iteration [S1, unofficial].

**Data Structures:**
- Positions $P$ and velocities $V$ are 3D vectors [G].
- Scalars $dt$, $E$, and $error$ are floats [G].

**Parameters:**
- **SHRINK**: Exponent for reducing $dt$ when error $> E$. Value is $1/2$ for second-order Runge-Kutta (RK2), $1/4$ for fourth-order Runge-Kutta (RK4) [S1, unofficial].
- **GROW**: Exponent for increasing $dt$ when error $\le E$. Value is $1/3$ for RK2, $1/5$ for RK4 [S1, unofficial].
- **Conservative Factor**: $0.9$ applied to the step size change to keep updates conservative [S1, unofficial].

**Algorithm:**
The method uses 11 function evaluations per step rather than the 8 evaluations required if one simply compared two half-steps [S1, unofficial]. The core logic estimates the error by comparing a full step result with a composite half-step result [S1, unofficial].
1. Evaluate velocity at current position: $V = \mathbf{v}(P_n)$ [S1, unofficial].
2. Compute an intermediate position using a half-step: $P_{n+1, mid} = \text{RungeKutta}(P_n, 0.5 \cdot dt)$ [S1, unofficial].
3. Compute a tentative next position using a full step: $P_{n+1, full} = \text{RungeKutta}(P_n, dt)$ [S1, unofficial].
4. Evaluate velocity at the intermediate position: $V_{mid} = \mathbf{v}(P_{n+1, mid})$ [S1, unofficial].
5. Refine the next position using the intermediate velocity and a final half-step: $P_{n+1} = \text{RungeKutta}(P_{n+1, mid}, 0.5 \cdot dt, V_{mid})$ [S1, unofficial].
6. Calculate the local error: $error = |P_{n+1} - P_{n+1, full}|$ [S1, unofficial].
7. Update step size $dt$:
   - If $error > E$:
     $$dt = 0.9 \cdot dt \cdot \left(\frac{E}{error}\right)^{\text{SHRINK}}$$
   - Else:
     $$dt = 0.9 \cdot dt \cdot \left(\frac{error}{E}\right)^{\text{GROW}}$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_integration_step(Pn, dt, E, velocity_func, order):
    # Determine exponents based on RK order
    if order == 2:
        shrink_exp = 0.5
        grow_exp = 1.0 / 3.0
    elif order == 4:
        shrink_exp = 0.25
        grow_exp = 0.2
    else:
        raise ValueError("Only 2nd or 4th order RK supported")

    # 1. Evaluate velocity at current position
    Vn = velocity_func(Pn)

    # 2. Compute intermediate position using half-step
    Pn_mid = runge_kutta_step(Pn, 0.5 * dt, velocity_func)

    # 3. Compute tentative next position using full step
    Pn_full = runge_kutta_step(Pn, dt, velocity_func)

    # 4. Evaluate velocity at intermediate position
    V_mid = velocity_func(Pn_mid)

    # 5. Refine next position using intermediate velocity and final half-step
    Pn_next = runge_kutta_step(Pn_mid, 0.5 * dt, velocity_func, V_mid)

    # 6. Calculate error
    error = abs(Pn_next - Pn_full)

    # 7. Update step size
    if error > E:
        dt = 0.9 * dt * (E / error) ** shrink_exp
    else:
        dt = 0.9 * dt * (error / E) ** grow_exp

    return Pn_next, dt

def runge_kutta_step(P, dt, velocity_func, V0=None):
    """Standard 4th-order Runge-Kutta step. [G]"""
    if V0 is None:
        k1 = velocity_func(P)
    else:
        k1 = V0
    k2 = velocity_func(P + 0.5 * dt * k1)
    k3 = velocity_func(P + 0.5 * dt * k2)
    k4 = velocity_func(P + dt * k3)
    return P + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
```
*Note: The pseudocode implements the exact sequence from the source, which the author states requires 11 function evaluations per step [S1, unofficial].*

**Edge Cases and Pitfalls:**
- **Precision**: Floating-point errors in the error calculation can cause oscillation in $dt$. The conservative factor $0.9$ mitigates this [S1, unofficial].
- **Tolerance Tuning**: If $E$ is extremely small, $dt$ may become too small, causing performance degradation. If $E$ is large, $dt$ may grow too large, missing flow features [G].
- **Boundary Conditions**: If $P_n$ is near a domain boundary, $dt$ reduction may be necessary to prevent out-of-bounds velocity lookups [G].

## Subtopics

### [Stability-constrained Integration Step](23807-stability-constrained-integration-step.md)
A condition for setting the integration step length small enough to ensure numerical stability when updating ray positions in a tensor field. It prevents large changes in any given time step by bounding the step size using local eigenvalue magnitudes and grid line lengths. Choose this when numerical stability is more critical than error tolerance control.

## Operating characteristics
- **Time Complexity**: The method requires 11 function evaluations per step, compared to 8 if one simply performed two half-steps for error estimation [S1, unofficial]. This makes it more expensive per step than fixed-step methods but can reduce the total number of steps required for a given accuracy [G].
- **Memory Complexity**: $O(1)$ additional memory per particle, storing only current position, velocity, and intermediate states [G].
- **Measured Performance**: The method improves results for 4th order RK schemes by adapting to local flow complexity [S1, unofficial].
- **Strengths**: Maintains constant error tolerance; efficient in smooth regions (larger steps); accurate in complex regions (smaller steps) [G].
- **Limitations**: Higher per-step cost; requires careful tuning of $E$ and the conservative factor [G].
- **When to Use**: When flow fields have varying complexity and a consistent error bound is required [G].
- **When Not to Use**: When computational budget is extremely tight and approximate results are acceptable, or when the velocity field is very smooth and fixed-step methods are sufficient [G].

## Background
The method is described in Press et al. [12] (cited in [S1, unofficial]). The source discusses its application in rendering flow volumes where vertices may have color and opacity assigned to independent scalar quantities, and notes that smoke may be combined with solid geometry [S1, unofficial].

## Sources
[S1] Unsteady flow volumes, https://digital.library.unt.edu/ark:/67531/metadc628169/?q=flow visualization volume rendering, fetched 2026-10-29 (unofficial)
