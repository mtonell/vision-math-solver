<div align="center">
  <img src="frontend/public/favicon.svg" alt="Vision Math Solver Icon" width="120" />
  <h1>Vision Math Solver </h1>
  
  <p>
    <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python Version" />
    <img src="https://img.shields.io/badge/OpenCV-4.x-green.svg" alt="OpenCV" />
    <img src="https://img.shields.io/badge/PyTorch-CNN-EE4C2C.svg" alt="PyTorch" />
    <img src="https://img.shields.io/badge/React-Vite-61DAFB.svg" alt="React" />
    <img src="https://img.shields.io/badge/Docker-Supported-2496ED.svg" alt="Docker" />
  </p>

  <p><b>An interactive, real-time Computer Vision application that lets you draw and solve math equations in the air</b></p>
  
  <h3><a href="https://mtonell.github.io/vision-math-solver/">TRY IT!</a></h3>

  <br/>
  
  ![Vision Math Solver Demo](demo/app_fast.webp)
</div>

<br/>

Vision Math Solver allows you to draw mathematical equations in the air using your hand, parse them using a CNN, and solve them instantly on your screen.

## Features
* **Air Drawing:** Hold your index finger up to draw math equations directly onto your camera feed.
* **Spatial Parsing & CNN Inference:** A custom-trained CNN categorizes your hand-drawn digits and mathematical symbols, intelligently grouping them using 2D spatial bounding box algorithms.
* **Pinch-to-Drag:** Grab parsed numbers with your thumb and index finger to move them around the virtual canvas!
* **Full-Stack Architecture:** 
  * **Frontend:** React (Vite) interface running on a highly optimized Nginx web server.
  * **Backend:** FastAPI handling real-time WebSockets, OpenCV image processing, and SymPy math evaluation.

---

## AI Vision Mode

Want to see exactly how the AI interprets your hand-drawn math? 

Toggle the **👁️ AI Vision** button in the web UI to instantly reveal the underlying Neural Network bounding boxes, confidence score percentages, and the 3D MediaPipe hand tracking skeleton layered directly over the camera feed.

![AI Vision Mode](demo/ai_vision_fast.webp)

---

## Gestures
* **Right Index Finger (👆):** Draw ink on the canvas.
* **Right Thumbs Up (👍):** Save the current equation to your history sidebar (Hold for 1 second).
* **Right Pinch (🤏):** Grab a parsed bounding box and drag it around.
* **Left Index Finger (👆):** Precision Eraser.
* **Left Closed Fist (✊):** Large Area Eraser.
* **Left Hand Swipe (👋):** Clear the entire canvas.
* **Open Hand (🖐️):** Neutral position (No drawing/erasing).

---

## Tech Stack
* **Computer Vision:** OpenCV, MediaPipe (Hand Tracking)
* **AI / Deep Learning:** ONNX Runtime, PyTorch (Custom CNN Model)
* **Backend:** Python, FastAPI, Uvicorn, WebSockets, SymPy
* **Frontend:** React, JavaScript, Vite, CSS
* **Deployment:** Docker, Docker Compose, Nginx (Multi-Stage Builds)

---

## Quick Start (Docker)
The easiest way to run the application is using the provided Docker containers. The backend has been optimized for CPU-only ONNX inference, and the frontend uses an ultra-lightweight multi-stage Nginx build.

1. Ensure you have Docker Desktop installed.
2. Clone this repository.
3. Run the following command in the root directory:
```bash
docker compose up --build
```
4. Open your browser and navigate to `http://localhost:5173`.

---

## Manual Setup (Standalone OpenCV Demo)
If you prefer not to use Docker or React, you can run the standalone OpenCV native demo script (`main.py`) which draws the UI natively over your webcam feed.

```bash
# 1. Create a virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Standalone Demo
python main.py
```
*(Press `q` to quit the OpenCV window)*

---

## Future Works
While the current version of Vision Math Solver is highly capable, there are several exciting avenues planned for future development:
* **Advanced Neural Architecture:** Upgrade the custom CNN to a deeper, more robust architecture for improved handwriting generalization.
* **Expanded Symbol Library:** Add support for complex mathematical symbols such as parentheses `()`, equals `=`, exponents `^`, and square roots `√`.
* **Complex Equations:** Enhance the 2D spatial parser to understand multi-line equations, fractions, and variables.
* **Vision Transformers (ViT):** Transition from a character-by-character bounding box approach to an end-to-end Vision Transformer (ViT) capable of reading entire mathematical formulas directly into LaTeX.
