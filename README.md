# 🛠️ Agricultural Drone Simulation Project

**Author:** [Your Name]  
**Last Updated:** March 31, 2025

---

## 📌 Project Summary

This Unity simulation project focuses on a drone navigating a virtual agricultural environment using waypoints and capturing images at designated points. It is designed to help test AI vision algorithms, flight path planning, and autonomous surveillance in a farming scenario.

---

## ✅ Implemented Features

### 🚁 Drone System (`drone orange Variant`)
- The drone is placed in the scene and structured with the following components:
  - `TopDownCamera`: Used for overhead/bird's eye view.
  - `FrontCamera`: Forward-facing, simulates what the drone sees.
  - `SnapshotCamera`: Dedicated camera for capturing high-res screenshots.
- It includes placeholder parts like `Fans`, `Eye`, `stand`, and `Logo` for visual details.

---

### 📍 Waypoint Navigation
- Implemented via `Waypoint.cs` and `WaypointMover.cs` scripts.
- The drone:
  - Initializes at the first waypoint.
  - Moves sequentially through all waypoints.
  - Loops back to the start after completing the cycle.
- Movement is triggered by pressing **`P` key**.
- Drone's orientation adjusts to look at the next waypoint using `transform.LookAt()`.

---

### 📸 Image Capture
- Attached to `SnapshotCamera`, the `SnapshotCamera.cs` script:
  - Press **`G` key** to capture a screenshot.
  - Resolution set to **1280 x 720** pixels.
  - Screenshots are saved under:  
    **`Assets/Snapshots/screen_[resolution]_[timestamp].png`**
- Debug messages confirm successful screenshot saves in the Console.

---

### 🎥 Camera View Handling
- Multiple cameras are available:
  - Only **one** camera should be active with the `MainCamera` tag at a time.
- To switch views:
  - Enable desired camera in the Hierarchy.
  - Disable others or untag `MainCamera`.
- **Tip:** Enable "Maximize on Play" to see a full drone view.

---

### 🌾 Scene Structure

| GameObject              | Purpose |
|-------------------------|---------|
| `LowPolyFarmLite_Demo`  | Main scene |
| `drone orange Variant`  | Drone with camera setup |
| `Waypoints`             | Contains waypoint markers |
| `Scene > Terrain`       | The agricultural terrain |
| `Canvas` / `minimapCamera` | UI elements (minimap overlay) |
| `Snapshots`             | Stores auto-captured screenshots |

---

## 🧪 How to Use

1. Open the scene: `LowPolyFarmLite_Demo`.
2. Press `P` to start waypoint navigation.
3. Press `G` anytime to take a snapshot using the `SnapshotCamera`.
4. View the images in the **Snapshots** folder or `Assets/Snapshots`.

---

## 🔄 Future Improvements

- [ ] Auto-trigger image capture when reaching each waypoint.
- [ ] Camera toggle system (switch view between TopDown and Front).
- [ ] Add UI dashboard to show drone status (altitude, speed, current view).
- [ ] Integrate depth or NDVI shader simulation for research use.
- [ ] Implement obstacle detection and collision logging.

---

## 📂 File Organization (Project Panel)

- `Assets/Drone`: Drone scripts and prefabs.
- `Assets/Snapshots`: Saved image captures.
- `Assets/Cartoon_Farm_Crops`: Terrain, vegetation models.
- `Assets/Scenes`: Contains `SampleScene.unity`.
- `Assets/Scripts`: (If exists) for organizing custom scripts like WaypointMover.

---

Let me know if you need help customizing this further, or exporting this directly into a `README.md` file in your Unity project!
