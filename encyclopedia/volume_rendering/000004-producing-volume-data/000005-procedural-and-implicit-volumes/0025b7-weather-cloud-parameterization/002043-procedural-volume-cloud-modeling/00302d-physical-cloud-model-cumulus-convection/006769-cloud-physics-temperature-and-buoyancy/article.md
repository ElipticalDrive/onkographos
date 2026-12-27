# Cloud Physics: Temperature and Buoyancy

Also called: Buoyancy Force Calculation, Virtual Temperature and Buoyancy

## Overview
This method computes the buoyant force per unit mass acting on an air parcel by comparing its virtual potential temperature to that of the surrounding atmosphere [S1]. It determines whether the parcel will accelerate upward or downward based on thermodynamic differences [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $T$ (parcel temperature), $P$ (parcel pressure), $P_0$ (reference pressure), $\omega$ (parcel specific humidity), $T_{air}$, $P_{air}$, $\omega_{air}$ (ambient atmospheric temperature, pressure, and specific humidity), $g$ (gravitational acceleration) [S1].
*   **Outputs:** $f_{bouy}$ (buoyant force per unit mass) [S1].

**Data Structures:**
The method operates on scalar thermodynamic fields for temperature, pressure, and specific humidity at each parcel or grid cell [S1].

**Algorithm Steps:**
1. Compute the parcel's potential temperature $\Theta_{parcel}$ using its temperature $T$ and pressure $P$ [S1].
2. Compute the ambient potential temperature $\Theta_{air}$ using the ambient temperature $T_{air}$ and pressure $P_{air}$ [S1].
3. Compute the parcel's virtual potential temperature $\Theta_{v,parcel}$ using $\Theta_{parcel}$ and specific humidity $\omega$ [S1].
4. Compute the ambient virtual potential temperature $\Theta_{v,air}$ using $\Theta_{air}$ and ambient specific humidity $\omega_{air}$ [S1].
5. Compute the buoyant force per unit mass $f_{bouy}$ using the difference between $\Theta_{v,parcel}$ and $\Theta_{v,air}$ scaled by gravity [S1].

**Formulas and Definitions:**
1. **Potential Temperature ($\Theta$):** Accounts for pressure variation [S1].
   $$ \Theta = T \left( \frac{P}{P_0} \right)^{0.286} $$
   *   $T$: Temperature.
   *   $P$: Pressure.
   *   $P_0$: Reference pressure.
   *   $0.286$: Empirical exponent for dry air [S1].
2. **Virtual Temperature ($T_v$):** Accounts for moisture variation [S1].
   $$ T_v = T (1 + 0.61\omega) $$
   *   $\omega$: Specific humidity.
   *   $0.61$: Empirical moisture factor [S1].
3. **Virtual Potential Temperature ($\Theta_v$):** Combines pressure and moisture effects [S1].
   $$ \Theta_v = \Theta (1 + 0.61\omega) $$
4. **Buoyant Force ($f_{bouy}$):** Vertical acceleration per unit mass [S1].
   $$ f_{bouy} \approx \frac{\Theta_{v,parcel} - \Theta_{v,air}}{\Theta_{v,air}} g $$

**Parameters:**
*   Exponent for potential temperature: 0.286 [S1].
*   Moisture factor: 0.61 [S1].
*   $P_0$: Not given in the sources.
*   $g$: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $\Theta_{v,air}$ is zero or near-zero, the buoyancy calculation becomes unstable; a guard returning zero or a small epsilon is required [G].
*   **Lapse Rates:** The rate of temperature change with altitude updates $\Theta$ during vertical motion, with dry and moist rates differing due to latent heat release [S1, S2].
*   **Saturation:** Saturated parcels release latent heat during condensation, which alters the cooling rate and requires tracking water mass ratio changes [S2].

## Subtopics

### Feedback Control Method for Cumuliform Clouds
A framework for animating clouds surrounding the earth as seen from space, controlled by physics including thermodynamics and Coriolis force [S1]. It allows user specification of desired cloud shape via a pressure map or contour [S1]. The method controls cloud motion using physics based on Navier-Stokes equations, cloud thermodynamics, and the Coriolis force [S1]. Input is a pressure map supplied by the user, specifying regions of high and low atmospheric pressure on the planet’s surface [S1]. The physics is based on parcels rising, cooling, and phase transition from vapor to liquid water together with grid-based equations [S1]. The cloud shape is guided by projecting the user-specified contour in the simulation domain and determining its difference from the current cloud formation [S1]. This difference, in addition to an artificial geometric potential force, is fed back into the system to influence the parameters that control cloud growth [S1].

### Aerology Validation
This refers to the validation of single-parcel kinematics against aerology diagrams [S2]. Air parcels that get saturated as they rise cool at a smaller rate than the dry adiabatic lapse rate due to the heat released by the condensation of water vapor [S2]. In the case of no mixing with the atmosphere, the parcel reaches a maximum altitude and comes to an equilibrium height after a series of damping oscillations [S2]. The maximum altitude lies close to the point where parcel temperature intersects the atmospheric temperature profile [S2]. The parcel continues moving further up till its velocity is reversed by the negative buoyancy force [S2]. The dry adiabatic lapse rate is around $-10$ °C/km, and the moist adiabatic lapse rate is about $-5$ °C/km [S2].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per parcel per time step, as it involves a constant number of arithmetic operations [G].
*   **Memory Complexity:** $O(1)$ per parcel, storing only scalar thermodynamic variables [G].
*   **Strengths:** Provides a physically grounded mechanism for convective instability in parcel-based cloud animation [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When simulating cumulus clouds driven by convection and thermodynamic parcel dynamics [S1].
*   **When not to use:** Not given in the sources.

## Background
Atmospheric scientists introduced potential temperature, virtual temperature, and virtual potential temperature to account for pressure and moisture variations in atmospheric stability analysis [S1]. The buoyancy force formula is a standard result in atmospheric thermodynamics [S1]. In computer graphics, Dobashi and Yamamoto pioneered the application of these principles to animate clouds surrounding the earth, incorporating cloud thermodynamics and the Coriolis force into a Navier-Stokes framework [S1]. Later work extended these principles to real-time landscape-size convective cloud simulation, verifying single-parcel kinematics against aerology diagrams [S2].

## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S2] Real-time Landscape-size Convective Clouds Simulation and Rendering, https://doi.org/10.2312/vriphys.20171078, fetched 2026-10-26
