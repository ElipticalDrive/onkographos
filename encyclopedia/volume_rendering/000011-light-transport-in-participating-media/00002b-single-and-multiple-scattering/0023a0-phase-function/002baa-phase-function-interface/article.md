# Phase Function Interface

Also called: pbrt PhaseFunction

## Overview
The Phase Function Interface defines the abstract contract for phase functions in the pbrt rendering system, requiring implementations to evaluate the scattering probability density and sample new scattering directions [S1]. It distinguishes itself from sibling implementations by enforcing a specific direction convention where both incident and outgoing vectors point away from the scattering point, differing from standard scattering literature [S1].

## How it works
**Inputs and Outputs:**
The interface operates on unit direction vectors $\omega_o$ (outgoing) and $\omega_i$ (incident) and 2D uniform random variables $u$ [S1]. It outputs a scalar probability density value or a sampled direction [S1].

**Data Structures:**
The core data structure is the abstract base class `PhaseFunction` [S1]. It contains two pure virtual methods:
1. `p(const Vector3f &wo, const Vector3f &wi)`: Returns the phase function value $p(\omega_o, \omega_i)$ for the given pair of directions [S1].
2. `Sample_p(const Vector3f &wo, Vector3f *wi, const Point2f &u)`: Samples a new incident direction $\omega_i$ given an outgoing direction $\omega_o$ and 2D uniform random numbers $u$, returning the probability density of the sampled direction [S1].

**Direction Convention:**
pbrt uses the convention that both $\omega_o$ and $\omega_i$ point away from the scattering point $x$ [S1]. This is the same convention used for BSDFs in pbrt but differs from the scattering literature, where the incident direction typically points toward the scattering point [S1]. Implementers must account for this sign flip when adapting formulas from standard texts [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class PhaseFunction:
    """Abstract base class for phase functions in pbrt."""
    def p(self, wo: Vector3f, wi: Vector3f) -> float:
        """Evaluate the phase function value p(wo, wi)."""
        raise NotImplementedError

    def Sample_p(self, wo: Vector3f, wi: Vector3f, u: Point2f) -> float:
        """
        Sample a new incident direction.
        Args:
            wo: Outgoing direction (unit vector, pointing away from scattering point).
            wi: Output buffer for the sampled incident direction (unit vector, pointing away).
            u: 2D uniform random variable [0,1]^2.
        Returns:
            The probability density of the sampled direction with respect to solid angle.
        """
        raise NotImplementedError
```

**Edge Cases and Pitfalls:**
*   **Direction Convention:** As noted, the sign of the incident direction differs from standard literature [S1]. Using standard formulas directly without flipping the incident vector will result in incorrect scattering angles [S1].
*   **Normalization:** Phase functions are normalized [S1].

## Subtopics

### Ice Phase Function
The Ice Phase Function models light scattering by ice crystals in cirrus clouds, using data from Hess and Wiegner’s Cirrus Optical Properties system [S2]. It is characterized by distinct peaks at 22 and 46 degrees, which create halos when the sun penetrates optically thin cirrus clouds [S2]. These peaks exhibit wavelength dependence, resulting in chromatic halos [S2].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Strengths and Limitations:** Not given in the sources.
**When to Use:** Use this interface when implementing custom phase functions within the pbrt framework [S1].

## Background
The Phase Function Interface was introduced in the pbrt rendering system as part of its volume scattering module [S1]. It is documented in "Physically Based Rendering: From Theory to Implementation" (3rd edition), specifically in Chapter 11 on Volume Scattering [S1]. The interface design reflects pbrt's consistent use of outgoing-direction conventions for all transport quantities [S1].

## Sources
[S1] 11.2 Phase Functions - pbr-book.org, https://pbr-book.org/3ed-2018/Volume_Scattering/Phase_Functions, fetched 2026-10-27
[S2] Efficient Rendering of Atmospheric Phenomena, https://doi.org/10.2312/egwr/egsr04/375-386, fetched 2026-10-26
