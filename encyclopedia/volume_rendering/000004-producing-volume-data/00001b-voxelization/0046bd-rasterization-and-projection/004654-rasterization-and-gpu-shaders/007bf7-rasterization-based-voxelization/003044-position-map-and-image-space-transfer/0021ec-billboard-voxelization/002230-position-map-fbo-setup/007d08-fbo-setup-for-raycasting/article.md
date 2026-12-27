# FBO Setup for Raycasting

Also called: Off-screen FBO Initialization, OpenGL FBO Setup for Raycasting

## Overview
Creates off-screen rendering targets for raycasting by binding a 2D texture and a depth renderbuffer to a framebuffer object [S1, unofficial].

## How it works
**Inputs:** `w` and `h`: width and height of the FBO in pixels [S1, unofficial].

**Outputs:** A framebuffer ID, a 2D texture ID, and a renderbuffer ID [S1, unofficial].

**Data Structures:** The FBO structure consists of 1×2D texture (`GL_RGB32F`, $w \times h$), 1×renderbuffer (`GL_DEPTH_COMPONENT32`, $w \times h$), and 1×framebuffer ID, attached to `GL_COLOR_ATTACHMENT0` and `GL_DEPTH_ATTACHMENT` respectively [S1, unofficial].

**Steps:**
1. Generate texture, renderbuffer, and framebuffer IDs [S1, unofficial].
2. Bind texture, set wrap/filter parameters, and allocate storage with `GL_RGB32F` [S1, unofficial].
3. Bind renderbuffer and allocate storage with `GL_DEPTH_COMPONENT32` [S1, unofficial].
4. Bind FBO, attach texture to `GL_COLOR_ATTACHMENT0` and renderbuffer to `GL_DEPTH_ATTACHMENT` [S1, unofficial].
5. Check completeness [S1, unofficial].

**Pitfalls:** Framebuffer completeness must be verified after attachment; otherwise rendering will silently fail [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_fbo_for_raycasting(w, h):
    tex_id = glGenTextures(1)
    rb_id = glGenRenderbuffers(1)
    fbo_id = glGenFramebuffers(1)

    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, w, h, 0, GL_RGB, GL_FLOAT, None)

    glBindRenderbuffer(GL_RENDERBUFFER, rb_id)
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32, w, h)

    glBindFramebuffer(GL_FRAMEBUFFER, fbo_id)
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_id, 0)
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb_id)

    status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
    if status != GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("Framebuffer incomplete")

    glBindFramebuffer(GL_FRAMEBUFFER, 0)
    return fbo_id, tex_id, rb_id
```

## Operating characteristics
- Time complexity: Not given in the sources. [S1, unofficial]
- Memory complexity: Not given in the sources. [S1, unofficial]
- Strengths: Not given in the sources. [S1, unofficial]
- Limitations: Not given in the sources. [S1, unofficial]
- When to use: Not given in the sources. [S1, unofficial]
- When not to use: Not given in the sources. [S1, unofficial]

## Background
Part of the rasterization-based voxelization pipeline in the VolRen project [S1, unofficial].

## Sources
[S1] chrisyeshi/VolRen, https://github.com/chrisyeshi/VolRen, fetched 2026-12-26 (unofficial)
