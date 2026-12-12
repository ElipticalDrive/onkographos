# 2D Full-Color LED Array Rotational Display

Also called: Berlin 1979 system, LED Array Volumetric Display, Multivox Volumometric Display System, Rotating LED Array Volumetric Display, Rotational Volumetric Display, Schipper design

## Overview
A volumetric 3D display that generates images within the volume swept by a rotating 2D full-color LED array [S3, unofficial]. It updates multiple display images per rotation to create the volumetric image without requiring synchronization with external devices like electron beams or lasers [S3, unofficial]. It sets itself apart from [Rotating Volumetric Display](22105-rotating-volumetric-display.md) by using a rigid planar LED array rather than a single line or point source, and from [Multi-planar volumetric 3D display](8515-multi-planar-volumetric-3d-display.md) by relying on motion blur persistence rather than discrete stacked planes [S2, unofficial].

## How it works
**Inputs:** A voxel buffer representing the 3D scene; rotation speed; LED panel configuration.
**Outputs:** Light emitted from the rotating LED array, forming a volumetric image.

**Data Structures:**
*   **Voxel Buffer:** A 3D array of color values. The driver creates this in shared memory [S1, unofficial].
*   **LED Panel Layout:** Defined in `src/driver/gadgets/gadget_<name>.h` [S1, unofficial]. Uses HUB75 panels with either ABCDE addressing or ABC shift register addressing [S1, unofficial].
*   **Rotation Sync:** A single GPIO input (e.g., photodiode) providing a high signal for 180° and low for 180° [S1, unofficial].

**Parameters:**
*   **Images per rotation:** 512 [S3, unofficial].
*   **Resolution:** Determined by the number and density of LEDs on the rotating planar array, the speed of rotation, and the rate at which the LED can be pulsed [S2, unofficial].
*   **GPIO Base Address:** `BCM_BASE` sets the base address for memory-mapped GPIO access [S1, unofficial].

**Steps:**
1.  Initialize the GPIO memory-mapped access using `BCM_BASE` [S1, unofficial].
2.  Read the rotation sync signal from the GPIO pin [S1, unofficial].
3.  Calculate the current angular position of the rotating panel based on the sync signal and rotation speed [S2, unofficial].
4.  Map the 3D voxel data to the 2D LED array coordinates for the current angular position [S2, unofficial].
5.  Update the LED panel with the calculated 2D image [S2, unofficial].
6.  Repeat steps 3-5 for 512 images per rotation [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for driving the LED array
# Note: This is a simplified representation based on the described architecture.
# Actual implementation requires specific hardware abstraction for HUB75 panels.

def main():
    # Initialize GPIO for rotation sync
    sync_pin = setup_gpio_sync_pin()
    
    # Initialize LED panels
    led_panels = init_hub75_panels()
    
    # Get voxel buffer from shared memory
    voxel_buffer = get_shared_memory_voxel_buffer()
    
    # Rotation parameters
    images_per_rotation = 512
    rotation_speed = get_rotation_speed() # RPM or rad/s
    
    while True:
        # Read rotation sync
        sync_state = read_gpio(sync_pin)
        
        # Calculate angle based on sync and speed
        # This is a simplified assumption; precise timing requires encoder or high-frequency sampling
        angle = calculate_angle(sync_state, rotation_speed)
        
        # Determine which slice of the voxel buffer to display
        # Assuming uniform distribution of 512 images over 360 degrees
        slice_index = int((angle / 360.0) * images_per_rotation) % images_per_rotation
        
        # Map voxel slice to 2D LED coordinates
        # This step involves transforming 3D voxel data to 2D panel coordinates
        # based on the current rotation angle
        led_data = map_voxel_to_led(voxel_buffer, slice_index, angle)
        
        # Update LED panels
        update_led_panels(led_panels, led_data)
        
        # Small delay to maintain frame rate
        sleep(1.0 / (rotation_speed * images_per_rotation / 60.0))

def map_voxel_to_led(voxel_buffer, slice_index, angle):
    # Placeholder for the complex geometric transformation
    # The actual mapping depends on the specific LED panel layout and rotation axis
    # This function should return the color values for each LED on the panel
    pass

def setup_gpio_sync_pin():
    # Initialize GPIO pin for reading rotation sync signal
    # Returns pin number or handle
    pass

def init_hub75_panels():
    # Initialize HUB75 LED panels
    # Returns panel handles or configuration
    pass

def get_shared_memory_voxel_buffer():
    # Access shared memory to get voxel buffer
    # Returns voxel buffer data structure
    pass

def get_rotation_speed():
    # Get current rotation speed
    # Returns speed in RPM or rad/s
    pass

def calculate_angle(sync_state, rotation_speed):
    # Calculate current angle based on sync state and rotation speed
    # This is a simplified calculation; precise timing requires more sophisticated logic
    # Returns angle in degrees
    pass

def update_led_panels(led_panels, led_data):
    # Update LED panels with new data
    # This function should handle the specific protocol for HUB75 panels
    pass
```

**Edge Cases and Pitfalls:**
*   **GPIO Memory-Mapped Access:** Assumes Raspberry Pi 4; different Pi models require changing `BCM_BASE` and are untested [S1, unofficial].
*   **Synchronization:** Requires precise synchronization between rotation and LED updates to avoid image distortion [S2, unofficial].

## Subtopics

### [Spinning Volumetric Display Control Pipeline](20579-spinning-volumetric-display-control-pipeline.md)
This pipeline converts text-based volumetric patterns into polar coordinates, packs them into a serial data stream, and transmits them to an Arduino to drive a spinning 3D LED volumetric display. It builds on [2D Full-Color LED Array Rotational Display](7246-2d-full-color-led-array-rotational-display.md) by pre-computing static patterns optimized for low-bandwidth serial transmission to embedded controllers.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** A prototype was built with 500 mm screen diameter capable of displaying 3D images with 150 million voxels [S2, unofficial].
*   **Scaling:** Resolution scales with LED density, rotation speed, and pulse rate [S2, unofficial].
*   **Strengths:** No external synchronization required; full-color capability; relatively simple hardware [S3, unofficial].
*   **Limitations:** Resolution limited by LED density and rotation speed; potential motion blur; requires precise mechanical synchronization [S2, unofficial].
*   **When to use:** When a simple, self-contained volumetric display is needed without external synchronization [S3, unofficial].
*   **When not to use:** When high resolution or large volume is required without significant hardware complexity [S2, unofficial].

## Background
One of the earliest volumetric 3D displays was designed by Schipper [119, S2, unofficial]. It consists of a rotating electroluminescent panel with an embedded high-speed light emitter array [S2, unofficial]. In 1979, Berlin [120] developed an innovative approach to solving the high-bandwidth data transmission problem of this design using an optical link and replaced the light emitters with a high-speed LED matrix [S2, unofficial]. This system uses LED arrays that are rotated to sweep out a 3D volume [S2, unofficial].

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S3] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
