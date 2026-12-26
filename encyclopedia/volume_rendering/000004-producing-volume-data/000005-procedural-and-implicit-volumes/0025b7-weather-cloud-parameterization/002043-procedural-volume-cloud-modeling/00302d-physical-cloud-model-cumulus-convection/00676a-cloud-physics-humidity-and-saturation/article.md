# Cloud Physics: Humidity and Saturation

Also called: Absolute Humidity, Humidity and Saturation, Relative Humidity, Saturation

## Overview
This method computes the saturation state of water vapor in an air parcel to determine condensation thresholds [S1]. It identifies when water vapor transitions into liquid water, which is a prerequisite for cloud formation and precipitation in physical cloud models [S1]. It differs from [Cloud Physics: Temperature and Buoyancy](19845-cloud-physics-temperature-and-buoyancy.md) by focusing on mass concentration ratios rather than thermal energy and vertical forces, and from [Hybrid Physics-Driven Procedural Model](19848-hybrid-physics-driven-procedural-model.md) by providing the fundamental physical constraints rather than procedural noise generation [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Atmospheric pressure ($P$), saturated vapor pressure ($e_s$), current absolute humidity (mass of water vapor per mass of dry air) [S1].
*   **Outputs:** Saturated mixing ratio ($\omega_s$), relative humidity status (saturated/unsaturated), and excess vapor mass [S1].

**Formulas and Definitions:**
1.  **Absolute Humidity:** The concentration of water vapor in the air, measured by the mass of water vapor divided by the mass of dry air in a volume at a given temperature [S1].
2.  **Relative Humidity:** The ratio of the current absolute humidity to the highest possible maximum humidity [S1].
3.  **Saturation Threshold:** At 100% relative humidity, the air is saturated [S1]. The saturated mixing ratio ($\omega_s$) defines the threshold beyond which excess vapor condenses into liquid water [S1].
4.  **Saturated Mixing Ratio Formula:**
    $$ \omega_s = 621.97 \left( \frac{e_s}{P - e_s} \right) $$
    Where:
    *   $\omega_s$ is the saturated mixing ratio [S1].
    *   $e_s$ is the saturated vapor pressure [S1].
    *   $P$ is the atmospheric pressure [S1].

**Algorithm:**
1.  Calculate the saturated vapor pressure ($e_s$) from the air parcel temperature [G].
2.  Retrieve the local atmospheric pressure ($P$) [S1].
3.  Compute the saturated mixing ratio $\omega_s$ using the formula above [S1].
4.  Compare the current absolute humidity ($\omega$) against $\omega_s$ [S1].
5.  If $\omega > \omega_s$, the air is supersaturated and the excess vapor condenses into liquid water [S1].
6.  If $\omega \le \omega_s$, the air is unsaturated or exactly saturated, and no excess vapor condenses [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_saturation_state(atmospheric_pressure, saturated_vapor_pressure, current_absolute_humidity):
    """
    Determines if air is saturated and calculates the saturation threshold.
    """
    if atmospheric_pressure <= saturated_vapor_pressure:
        return {
            "saturated_mixing_ratio": float('inf'),
            "is_saturated": True,
            "excess_vapor": 0.0
        }
    saturated_mixing_ratio = 621.97 * (saturated_vapor_pressure / (atmospheric_pressure - saturated_vapor_pressure))
    is_saturated = current_absolute_humidity >= saturated_mixing_ratio
    excess_vapor = max(0.0, current_absolute_humidity - saturated_mixing_ratio)
    return {
        "saturated_mixing_ratio": saturated_mixing_ratio,
        "is_saturated": is_saturated,
        "excess_vapor": excess_vapor
    }
```

## Subtopics

### Cloud Physics: Thermodynamics
This variant extends the humidity model by accounting for the energy changes during phase transitions [S1]. Water vapor releases latent heat of condensation ($L_c$) upon condensing to liquid water and absorbs latent heat of evaporation ($L_e$) during evaporation [S1]. The specific heat of air ($C_p$) is defined as the energy required to raise the temperature of air by one degree Celsius [S1]. These parameters are required to compute the evaporation/condensation of water content inside the parcel and the change in its temperature [S1].

## Operating characteristics
**Time and Memory Complexity:**
The calculation is $O(1)$ time and $O(1)$ memory per air parcel, as it involves only basic arithmetic operations on scalar values [G].

**Strengths and Limitations:**
The method provides a physically accurate threshold for condensation [S1]. It operates independently of thermal dynamics, requiring the companion Thermodynamics model to account for latent heat effects on temperature [S1].

**When to Use:**
Use this method when implementing the mass conservation aspect of a physical cloud simulation to determine when water vapor should be converted to liquid water content [S1].

## Background
Absolute humidity, relative humidity, and the saturated mixing ratio are standard meteorological definitions used to model cloud physics [S1]. The specific formula for saturated mixing ratio using the constant $621.97$ is provided in atmospheric physics literature referenced by the survey [S1]. These definitions form the basis for determining condensation thresholds in physical cloud simulations [S1].

## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
