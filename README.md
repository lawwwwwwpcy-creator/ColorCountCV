# ColorCount CV — Real-Time Color-Based Object Detection and Counting

**Course:** CSC 126 - Computer Vision  
**Project type:** Classical OpenCV  
**Input:** Live webcam  
**Detected colors:** Red, green, and blue

## 1. Project overview

ColorCount CV is a beginner-friendly computer vision application that detects visible red, green, and blue regions in a live webcam feed. It draws bounding boxes around detected regions, labels each region, and displays a count for each color and the total number of detected regions.

The project demonstrates a simple real-world use case: sorting or counting color-coded objects on a table. It uses classical image processing and does not require a trained AI model.

## 2. OpenCV topics demonstrated

1. **Image Operations** — frame resizing, Gaussian blur, BGR-to-HSV color conversion, and drawing overlays.
2. **Image Segmentation** — `cv2.inRange()` creates masks for the selected HSV color ranges; morphological opening and closing clean up the masks.
3. **Image Analysis and Transformation** — `cv2.findContours()`, `cv2.contourArea()`, and `cv2.boundingRect()` locate and measure separate colored regions, then produce bounding boxes and counts.

These map to the classical computer vision topic list in the CSC 126 midterm rubric. Explain the exact operations you implemented during your demo.

## 3. Requirements

- Python 3.9 or later
- A webcam (built-in or USB)
- VS Code or another Python editor
- `opencv-python`
- `numpy`

## 4. Setup in VS Code

1. Create or open a folder named `ColorCount_CV`.
2. Put `colorcount_cv.py`, `requirements.txt`, and this README in that folder.
3. Open the folder in VS Code.
4. Open **Terminal → New Terminal**.
5. (Recommended) Create a virtual environment:

   **Windows PowerShell**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, you can skip activation and use `python -m pip` commands below.

6. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
7. Run:
   ```powershell
   python colorcount_cv.py
   ```
8. Click the camera window and press **Q** to exit.

## 5. How to demonstrate it

- Put a red, green, and blue object on a plain white or light-colored background.
- Start with one object, then add more objects.
- Show that the boxes, labels, per-color counts, and total count update.
- Explain the color masks and contours.
- Test a difficult case, such as dim lighting or objects touching, and explain the limitation.
- Press `Q` to close the application.

Small bottle caps, colored paper circles, or markers with large colored bodies are suitable. Use objects with clearly different colors and leave space between them.

## 6. Troubleshooting

### Webcam will not open
- Close other apps using the camera.
- Check Windows **Settings → Privacy & security → Camera** and allow desktop apps to access it.
- If your USB camera is not camera index 0, change `CAMERA_INDEX = 0` to `1` in `colorcount_cv.py`.

### No objects are detected
- Improve lighting and use a plain, light background.
- Move objects closer to the camera.
- Use bright, clearly red/green/blue objects.
- Check that the object is not too small. If needed, reduce `MIN_CONTOUR_AREA` from `500` to `250`.
- HSV thresholds are starting values and may need adjustment for your camera and lighting.

### Two touching objects count as one
The current method counts connected colored regions. Separate objects that touch or overlap can form one contour. Space the objects apart for the main demonstration.

## 7. Limitations and future improvements

This program detects colors, not object identities. A red book and a red bottle may both be labelled RED. Lighting, reflections, shadows, background colors, object size, and touching objects can affect the results. Possible improvements include HSV trackbars for threshold tuning, saving detection logs, counting objects crossing a line, or adding a separate AI model if object-name recognition is required.

## 8. Repository contents

- `colorcount_cv.py` — commented application source code
- `requirements.txt` — Python dependencies
- `README.md` — setup and usage instructions
- `documentation_outline.md` — 2–4 page report content guide
- `screenshots/` — add screenshots captured while your application is running

## 9. Academic honesty and results

Run and test the program on your own computer. Capture your own screenshots and write down what actually happens in your test. Do not claim perfect accuracy; report observed successes and failures from your own demo.
