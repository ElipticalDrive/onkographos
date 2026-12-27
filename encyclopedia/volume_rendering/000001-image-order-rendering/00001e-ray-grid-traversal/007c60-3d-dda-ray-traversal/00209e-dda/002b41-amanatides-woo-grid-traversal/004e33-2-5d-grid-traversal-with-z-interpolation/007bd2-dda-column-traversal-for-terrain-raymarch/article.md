# DDA column traversal for terrain raymarch

Also called: DDA column traversal

## Overview
This method replaces fixed-step raymarching with a 2D Digital Differential Analyzer (DDA) that steps the ray boundary-to-boundary across integer heightfield columns, performing one height lookup per column instead of hundreds of tiny fixed steps [S1, unofficial]. It solves the performance bottleneck of terrain raycasting by leveraging the discrete, blocky nature of heightfield grids, where the sampled column only changes at cell boundaries [S1, unofficial]. It sets itself apart from its siblings by combining the Amanatides–Woo grid traversal logic with specific hit-testing for vertical walls (entering a taller column below its top) and flat tops (descending ray crossing the column height), ensuring exact hits for blocky geometry [S1, unofficial].

## How it works
**Inputs and outputs:**
- **Inputs:** Camera position $(camx, camy, camz)$, normalized ray direction $(dx, dy, dz)$, maximum traversal distance $maxDist$, and a heightfield interface providing $heightAt(ix, iz)$ which returns the integer height of the column at grid indices $(ix, iz)$ [S1, unofficial].
- **Outputs:** A boolean `hit` indicating if the terrain was intersected, the height of the hit column `hcol`, and the intersection point $(px, py, pz)$ [S1, unofficial].

**Data structures:**
- Integer indices `ix`, `iz`: Current column coordinates [S1, unofficial].
- Floats `tMaxX`, `tDeltaX`, `tMaxZ`, `tDeltaZ`: Time to next boundary and time to cross one cell in X and Z axes [S1, unofficial].
- Float `t`: Current ray parameter (distance along ray) [S1, unofficial].
- Floats `cacheH`, integers `cacheIx`, `cacheIz`: Cache for the last retrieved height to avoid redundant lookups [S1, unofficial].

**Numbered steps:**
1. **Initialization:**
   - Set current column indices: $ix = \lfloor camx \rfloor$, $iz = \lfloor camz \rfloor$ [S1, unofficial].
   - Determine step directions: $stepX = 1$ if $dx > 0$ else $-1$; $stepZ = 1$ if $dz > 0$ else $-1$ [S1, unofficial].
   - Calculate $tMaxX$ and $tDeltaX$: If $|dx| > 10^{-9}$, let $nextX = ix + 1$ if $dx > 0$ else $ix$. Then $tMaxX = (nextX - camx) / dx$ and $tDeltaX = |1 / dx|$. Else, $tMaxX = \infty$, $tDeltaX = \infty$ [S1, unofficial].
   - Calculate $tMaxZ$ and $tDeltaZ$: If $|dz| > 10^{-9}$, let $nextZ = iz + 1$ if $dz > 0$ else $iz$. Then $tMaxZ = (nextZ - camz) / dz$ and $tDeltaZ = |1 / dz|$. Else, $tMaxZ = \infty$, $tDeltaZ = \infty$ [S1, unofficial].
   - Initialize traversal state: $t = 0$, $hit = false$, $hcol = 0$ [S1, unofficial].
   - Initialize cache: $cacheIx = \text{Integer.MIN\_VALUE}$, $cacheIz = \text{Integer.MIN\_VALUE}$, $cacheH = 0$ [S1, unofficial].

2. **Traversal Loop:**
   - While $t < maxDist$:
     - Calculate current ray position: $px = camx + dx \cdot t$, $py = camy + dy \cdot t$, $pz = camz + dz \cdot t$ [S1, unofficial].
     - Determine current column: $ix = \lfloor px \rfloor$, $iz = \lfloor pz \rfloor$ [S1, unofficial].
     - Retrieve height: If $ix \neq cacheIx$ or $iz \neq cacheIz$, set $cacheH = heightAt(ix, iz)$, $cacheIx = ix$, $cacheIz = iz$ [S1, unofficial]. Let $h = cacheH$.
     - Determine exit time from current column: $tExit = \min(tMaxX, tMaxZ)$ [S1, unofficial].
     - Determine end time for this step: $tEnd = \min(tExit, maxDist)$ [S1, unofficial].
     - **Vertical-Face Hit Check:** Calculate entry Y: $pyEnter = camy + dy \cdot t$. If $pyEnter < h$, the ray entered the column below its surface. Set $hcol = h$, $hit = true$, $px = camx + dx \cdot t$, $py = pyEnter$, $pz = camz + dz \cdot t$, and break [S1, unofficial].
     - **Flat-Top Hit Check:** If $dy < 0$, calculate intersection time with column height: $tc = (h - camy) / dy$. If $t \le tc \le tEnd$, the ray descends to the flat top. Set $hcol = h$, $hit = true$, $t = tc$, $px = camx + dx \cdot t$, $py = camy + dy \cdot t$, $pz = camz + dz \cdot t$, and break [S1, unofficial].
     - **Current Position Check:** Set $hcol = cacheH$. If $py < hcol$, set $hit = true$ and break [S1, unofficial].
     - **Advance:** Set $t = tExit$. If $t \ge maxDist$, break [S1, unofficial].
     - **Update Indices:** If $tMaxX < tMaxZ$, increment $ix$ by $stepX$ and add $tDeltaX$ to $tMaxX$. Else, increment $iz$ by $stepZ$ and add $tDeltaZ$ to $tMaxZ$ [S1, unofficial].

**Parameters:**
- $maxDist$: Maximum distance the ray travels [S1, unofficial].
- $dx, dy, dz$: Normalized ray direction components [S1, unofficial].

**Edge cases and pitfalls:**
- **Zero Direction Components:** If $dx$ or $dz$ is zero, division by zero occurs in $tDelta$ calculation. This is handled by checking if $|dx| > 10^{-9}$ (or similar epsilon). If the component is effectively zero, $tMax$ and $tDelta$ are set to positive infinity, preventing traversal in that axis [S1, unofficial].
- **Precision:** The method relies on integer grid boundaries. The source explicitly notes that this is an algorithmic change rather than a pixel-identical replacement for the previous fixed-step method [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dda_column_traversal(camx, camy, camz, dx, dy, dz, maxDist, heightAt):
    # 1. Initialization
    ix = int(math.floor(camx))
    iz = int(math.floor(camz))
    
    stepX = 1 if dx > 0 else -1
    stepZ = 1 if dz > 0 else -1
    
    # Calculate tMaxX and tDeltaX
    if abs(dx) > 1e-9:
        nextX = (ix + 1) if dx > 0 else ix
        tMaxX = (nextX - camx) / dx
        tDeltaX = abs(1.0 / dx)
    else:
        tMaxX = float('inf')
        tDeltaX = float('inf')
        
    # Calculate tMaxZ and tDeltaZ
    if abs(dz) > 1e-9:
        nextZ = (iz + 1) if dz > 0 else iz
        tMaxZ = (nextZ - camz) / dz
        tDeltaZ = abs(1.0 / dz)
    else:
        tMaxZ = float('inf')
        tDeltaZ = float('inf')
        
    t = 0.0
    hit = False
    hcol = 0
    px = 0.0
    py = 0.0
    pz = 0.0
    
    # Cache initialization (matches Integer.MIN_VALUE from source)
    cacheIx = float('-inf')
    cacheIz = float('-inf')
    cacheH = 0
    
    # 2. Traversal Loop
    while t < maxDist:
        # Current ray position
        px = camx + dx * t
        py = camy + dy * t
        pz = camz + dz * t
        
        # Current column indices
        ix = int(math.floor(px))
        iz = int(math.floor(pz))
        
        # Retrieve height with caching
        if ix != cacheIx or iz != cacheIz:
            cacheH = heightAt(ix, iz)
            cacheIx = ix
            cacheIz = iz
        h = cacheH
        
        # Determine exit time from current column
        tExit = min(tMaxX, tMaxZ)
        tEnd = min(tExit, maxDist)
        
        # Vertical-Face Hit Check
        pyEnter = camy + dy * t
        if pyEnter < h:
            hcol = h
            hit = True
            px = camx + dx * t
            py = pyEnter
            pz = camz + dz * t
            break
            
        # Flat-Top Hit Check
        if dy < 0:
            tc = (h - camy) / dy
            if t <= tc <= tEnd:
                hcol = h
                hit = True
                t = tc
                px = camx + dx * t
                py = camy + dy * t
                pz = camz + dz * t
                break
                
        # Current Position Check
        hcol = cacheH
        if py < hcol:
            hit = True
            break
            
        # Advance to next column
        t = tExit
        if t >= maxDist:
            break
            
        # Update indices and tMax values
        if tMaxX < tMaxZ:
            ix += stepX
            tMaxX += tDeltaX
        else:
            iz += stepZ
            tMaxZ += tDeltaZ
            
    return hit, hcol, px, py, pz
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On a 110x55 grid across 8 cores, the previous fixed-step method took ~80ms/frame (~9 FPS), while the blit operation took ~32ms. The DDA method reduces the raymarch cost by replacing hundreds of iterations with a few dozen boundary steps [S1, unofficial].
- **Strengths:** Exact hits for blocky heightfields; minimal height lookups (one per column); efficient boundary-to-boundary stepping [S1, unofficial].
- **Limitations:** Only suitable for integer-column heightfields; not suitable for smooth, continuous heightfields without discretization [S1, unofficial].
- **When to use:** Terrain rendering with blocky, integer-based heightmaps where performance is critical [S1, unofficial].
- **When not to use:** Smooth terrain, non-integer grid structures, or when sub-column precision is required without additional interpolation [S1, unofficial].

## Background
This method was introduced in a commit to the DotEngine repository by Kolya2010228 on July 1, 2026 [S1, unofficial]. It addresses the performance bottleneck of a software renderer where raymarching dominated frame time. The approach adapts the Amanatides–Woo grid traversal algorithm to the specific constraints of a heightfield, optimizing for the discrete nature of the terrain geometry [S1, unofficial].

## Sources
[S1] Replace fixed-step terrain raymarch with DDA column traversal, https://github.com/Kolya2010228/DotEngine/pull/4/commits/9a636bf761341e3097538aef03bc24e8e4595f75, fetched 2026-11-08 (unofficial)
