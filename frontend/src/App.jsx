import React, { useEffect, useRef, useState } from 'react';
import LandingPage from './components/LandingPage';
import HistorySidebar from './components/HistorySidebar';
import HelpTooltip from './components/HelpTooltip';
import './App.css';

import * as math from 'mathjs';
import { HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web';

const CLASSES = ['0','1','2','3','4','5','6','7','8','9','+','-','*','/'];
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]
];

function App() {
  const [isAppStarted, setIsAppStarted] = useState(false);
  const [formula, setFormula] = useState("");
  const [history, setHistory] = useState([]);
  const [isVisionSelected, setIsVisionSelected] = useState(false);
  const [showSavedToast, setShowSavedToast] = useState(false);
  const [modelStatus, setModelStatus] = useState("Loading AI Engine...");
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const drawingCanvasRef = useRef(null);
  
  const landmarkerRef = useRef(null);
  const onnxSessionRef = useRef(null);
  const isStreamingRef = useRef(false);
  const lastVideoTimeRef = useRef(-1);
  const prevPosRef = useRef(null);
  const prevErasePosRef = useRef(null);
  
  // Bugfix: React closures trap state, so we need a ref for the continuous requestAnimationFrame loop!
  const isVisionSelectedRef = useRef(false);
  
  const thumbsUpStartRef = useRef(null);
  const lastSavedTimeRef = useRef(0);
  const formulaRef = useRef("");
  const pointEraserStartRef = useRef(null);
  const drawingStartRef = useRef(null);
  
  // Drag and Drop state
  const grabStateRef = useRef({ active: false, box: null, imgData: null, lastX: 0, lastY: 0 });
  
  const leftXHistoryRef = useRef([]);
  
  // Performance Tracking
  const fpsRef = useRef(0);
  const framesCountRef = useRef(0);
  const lastFpsTimeRef = useRef(performance.now());

  useEffect(() => {
    const initWebAssemblyModels = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm");
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU" 
          },
          runningMode: "VIDEO",
          numHands: 2
        });
        
        try {
          ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";
          onnxSessionRef.current = await ort.InferenceSession.create('cnn_model.onnx', { executionProviders: ['wasm'] });
          setModelStatus("✅ AI Models Ready!");
          setTimeout(() => setModelStatus(""), 3000);
        } catch (e) {
          setModelStatus(`❌ Error: ${e.message || e}`);
        }
      } catch (err) {
        setModelStatus("❌ Failed to load MediaPipe.");
      }
    };
    initWebAssemblyModels();
  }, []);

  const handleStart = async () => {
    setIsAppStarted(true);
    isStreamingRef.current = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play();
          requestAnimationFrame(processFrame);
        };
      }
    } catch (err) {
      alert("Could not access webcam.");
    }
  };

  const handleStop = () => {
    setIsAppStarted(false);
    isStreamingRef.current = false;
    window.lastBoxes = null;
    window.lastPredictions = null;
    setFormula("");
    const ctx = drawingCanvasRef.current?.getContext('2d');
    if (ctx) ctx.clearRect(0,0,640,480);
    
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach(track => track.stop());
    }
  };

  const toggleVision = () => {
    isVisionSelectedRef.current = !isVisionSelectedRef.current;
    setIsVisionSelected(isVisionSelectedRef.current);
  };

  const processFrame = async () => {
    if (!isStreamingRef.current || !videoRef.current || !landmarkerRef.current) return;
    
    const video = videoRef.current;
    if (video.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      try {
        const results = landmarkerRef.current.detectForVideo(video, performance.now());
        await renderAI(results);
      } catch (e) {
        console.error("Frame dropped to prevent freeze:", e);
      }
    }
    // Guaranteed to queue the next frame even if the current frame crashed!
    requestAnimationFrame(processFrame);
  };

  const findBoundingBoxes = (imgData, width, height) => {
    const data = imgData.data;
    const visited = new Uint8Array(width * height);
    const boxes = [];
    
    for (let y = 0; y < height; y += 2) {
      for (let x = 0; x < width; x += 2) {
        const idx = y * width + x;
        if (visited[idx]) continue;
        
        const alpha = data[(idx * 4) + 3];
        if (alpha > 50) {
          let minX = x, maxX = x, minY = y, maxY = y;
          const queue = [[x, y]];
          visited[idx] = 1;
          let count = 0;
          
          while (queue.length > 0) {
            const [cx, cy] = queue.pop(); 
            count++;
            if (cx < minX) minX = cx;
            if (cx > maxX) maxX = cx;
            if (cy < minY) minY = cy;
            if (cy > maxY) maxY = cy;
            
            const neighbors = [
              [cx+2, cy], [cx-2, cy], [cx, cy+2], [cx, cy-2], 
              [cx+2, cy+2], [cx-2, cy-2], [cx+2, cy-2], [cx-2, cy+2]
            ];
            for (let [nx, ny] of neighbors) {
              if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const nIdx = ny * width + nx;
                if (!visited[nIdx]) {
                  visited[nIdx] = 1;
                  if (data[(nIdx * 4) + 3] > 50) {
                    queue.push([nx, ny]);
                  }
                }
              }
            }
          }
          
          if (count > 5 && (maxX - minX > 5 || maxY - minY > 5)) {
             boxes.push({x: minX, y: minY, w: maxX - minX, h: maxY - minY});
          }
        }
      }
    }
    
    let merged = true;
    while(merged) {
      merged = false;
      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          let b1 = boxes[i], b2 = boxes[j];
          const margin = 8;
          if (!(b2.x > b1.x + b1.w + margin || b2.x + b2.w + margin < b1.x || 
                b2.y > b1.y + b1.h + margin || b2.y + b2.h + margin < b1.y)) {
             const nx = Math.min(b1.x, b2.x);
             const ny = Math.min(b1.y, b2.y);
             const nw = Math.max(b1.x + b1.w, b2.x + b2.w) - nx;
             const nh = Math.max(b1.y + b1.h, b2.y + b2.h) - ny;
             boxes[i] = {x: nx, y: ny, w: nw, h: nh};
             boxes.splice(j, 1);
             merged = true;
             break;
          }
        }
        if (merged) break;
      }
    }
    return boxes;
  };

  const runONNXInference = async (boxes, drawCanvas) => {
    if (!onnxSessionRef.current || boxes.length === 0) return [];
    
    const predictions = [];
    for (const box of boxes) {
      if (Math.max(box.w, box.h) < 15) continue; 

      const tempCanvas = document.createElement('canvas');
      const pad = Math.max(box.w, box.h) / 4;
      const size = Math.max(box.w, box.h) + pad * 2;
      tempCanvas.width = size;
      tempCanvas.height = size;
      const tCtx = tempCanvas.getContext('2d');
      
      tCtx.fillStyle = "black";
      tCtx.fillRect(0, 0, size, size);
      
      tCtx.drawImage(drawCanvas, -box.x + (size - box.w) / 2, -box.y + (size - box.h) / 2);
      
      const smallCanvas = document.createElement('canvas');
      smallCanvas.width = 28;
      smallCanvas.height = 28;
      const sCtx = smallCanvas.getContext('2d');
      sCtx.drawImage(tempCanvas, 0, 0, 28, 28);
      
      const imgData = sCtx.getImageData(0,0,28,28).data;
      const tensorData = new Float32Array(28 * 28);
      for(let i=0; i<28*28; i++) {
         const g = imgData[(i*4) + 1]; 
         let val = g / 255.0;
         tensorData[i] = (val - 0.5) / 0.5; 
      }
      
      const inputName = onnxSessionRef.current.inputNames[0];
      const feeds = {};
      feeds[inputName] = new ort.Tensor('float32', tensorData, [1, 1, 28, 28]);
      
      try {
        const output = await onnxSessionRef.current.run(feeds);
        const logits = output[onnxSessionRef.current.outputNames[0]].data;
        
        let maxVal = -Infinity;
        let maxIdx = -1;
        for(let i=0; i<14; i++) {
          if (logits[i] > maxVal) { maxVal = logits[i]; maxIdx = i; }
        }
        
        const expSum = logits.reduce((a, b) => a + Math.exp(b), 0);
        const confidence = Math.exp(maxVal) / expSum;
        
        let label = confidence < 0.60 ? "?" : CLASSES[maxIdx];
        predictions.push({ box, label, confidence });
        
        // YIELD TO BROWSER: This is the secret sauce to stop the freezing!
        // We pause the heavy math for 1 frame so the webcam video can stay buttery smooth.
        await new Promise(resolve => requestAnimationFrame(resolve));
        
      } catch (e) {
        console.error("ONNX Error", e);
      }
    }
    return predictions;
  };

  const renderAI = async (results) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    ctx.save();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    ctx.restore();

    const drawCanvas = drawingCanvasRef.current;
    if (drawCanvas && drawCanvas.width !== canvas.width) {
      drawCanvas.width = canvas.width;
      drawCanvas.height = canvas.height;
    }
    const drawCtx = drawCanvas?.getContext('2d', { willReadFrequently: true });
    
    let isDrawingNow = false;
    let isThumbsUpNow = false;
    let leftHandDetectedThisFrame = false;
    let isAnyDrawingThisFrame = false;
    let isAnyErasingThisFrame = false;

    if (results.landmarks && results.landmarks.length > 0) {
      for (let i = 0; i < results.landmarks.length; i++) {
        const landmarks = results.landmarks[i];
        // Safely extract handedness
        const handedness = (results.handednesses && results.handednesses[i] && results.handednesses[i][0]) 
                            ? results.handednesses[i][0].categoryName 
                            : "Right";
        
        const screenX = canvas.width - (landmarks[8].x * canvas.width);
        const screenY = landmarks[8].y * canvas.height;
        const centerScreenX = canvas.width - (landmarks[9].x * canvas.width);
        const centerScreenY = landmarks[9].y * canvas.height;
        
        const isIndexDown = landmarks[8].y > landmarks[6].y;
        const isMiddleDown = landmarks[12].y > landmarks[10].y;
        const isRingDown = landmarks[16].y > landmarks[14].y;
        const isPinkyDown = landmarks[20].y > landmarks[18].y;
        const isIndexUp = !isIndexDown;
        
        // Thumbs up requires fist closed but thumb high up
        const isThumbsUp = isIndexDown && isMiddleDown && isRingDown && isPinkyDown && (landmarks[4].y < landmarks[5].y - 0.05);
        
        // Fist check: Measure 2D pixel distance from fingertip to wrist, vs knuckle to wrist.
        // This is angle-agnostic, making fist detection dramatically more reliable!
        const dist2D = (p1, p2) => Math.hypot(p1.x - p2.x, p1.y - p2.y);
        const isIndexClosed = dist2D(landmarks[8], landmarks[0]) < dist2D(landmarks[5], landmarks[0]) * 1.2;
        const isMiddleClosed = dist2D(landmarks[12], landmarks[0]) < dist2D(landmarks[9], landmarks[0]) * 1.2;
        const isRingClosed = dist2D(landmarks[16], landmarks[0]) < dist2D(landmarks[13], landmarks[0]) * 1.2;
        
        const isFist = isIndexClosed && isMiddleClosed && isRingClosed && !isThumbsUp;
        
        // Pinch (Drag and Drop!)
        const thumbScreenX = canvas.width - (landmarks[4].x * canvas.width);
        const thumbScreenY = landmarks[4].y * canvas.height;
        const pinchDist = Math.hypot(screenX - thumbScreenX, screenY - thumbScreenY);
        const isPinch = pinchDist < 30 && !isMiddleDown; // Middle must be up to drag cleanly

        if (handedness === "Left") { // Physical Right Hand (Draw / Drag)
          if (isThumbsUp) {
            isThumbsUpNow = true;
          }

          if (!isIndexDown && isMiddleDown && !isPinch) {
            const now = performance.now();
            if (!drawingStartRef.current) drawingStartRef.current = now;
            
            if (now - drawingStartRef.current > 250) {
              isDrawingNow = true;
              isAnyDrawingThisFrame = true;
              ctx.fillStyle = "#00ff00";
              ctx.beginPath();
              ctx.arc(screenX, screenY, 10, 0, 2 * Math.PI);
              ctx.fill();

              if (drawCtx) {
                drawCtx.globalCompositeOperation = "source-over";
                if (prevPosRef.current) {
                  drawCtx.beginPath();
                  drawCtx.moveTo(prevPosRef.current.x, prevPosRef.current.y);
                  drawCtx.lineTo(screenX, screenY);
                  drawCtx.strokeStyle = "#00ff00";
                  drawCtx.lineWidth = 10;
                  drawCtx.lineCap = "round";
                  drawCtx.stroke();
                }
                prevPosRef.current = { x: screenX, y: screenY };
              }
            } else {
              // Charging indicator
              ctx.fillStyle = "yellow";
              ctx.beginPath();
              ctx.arc(screenX, screenY, 10, 0, 2 * Math.PI);
              ctx.fill();
              prevPosRef.current = null;
            }
          } else {
            drawingStartRef.current = null;
            prevPosRef.current = null;
            if (!isPinch) {
              ctx.fillStyle = "#ffff00";
              ctx.beginPath();
              ctx.arc(screenX, screenY, 10, 0, 2 * Math.PI);
              ctx.fill();
            }
          }
          
          // DRAG AND DROP LOGIC
          if (isPinch) {
            // Draw pinch indicator
            ctx.fillStyle = "cyan";
            ctx.beginPath();
            ctx.arc((screenX + thumbScreenX)/2, (screenY + thumbScreenY)/2, 12, 0, 2 * Math.PI);
            ctx.fill();
            
            if (!grabStateRef.current.active && window.lastBoxes) {
              const px = (screenX + thumbScreenX)/2;
              const py = (screenY + thumbScreenY)/2;
              // Add margin to grab zone
              const box = window.lastBoxes.find(b => px > b.x - 20 && px < b.x + b.w + 20 && py > b.y - 20 && py < b.y + b.h + 20);
              
              if (box && drawCtx) {
                 // Add robust padding to the extracted image so we don't leave floating ghost pixels!
                 const pad = 15;
                 const gx = Math.max(0, box.x - pad);
                 const gy = Math.max(0, box.y - pad);
                 const gw = box.w + pad*2;
                 const gh = box.h + pad*2;
                 
                 grabStateRef.current.active = true;
                 grabStateRef.current.box = { x: gx, y: gy, w: gw, h: gh };
                 // Extract padded pixels
                 grabStateRef.current.imgData = drawCtx.getImageData(gx, gy, gw, gh);
                 grabStateRef.current.lastX = px;
                 grabStateRef.current.lastY = py;
                 // Erase perfectly
                 drawCtx.clearRect(gx, gy, gw, gh);
              }
            } else if (grabStateRef.current.active && drawCtx) {
              const px = (screenX + thumbScreenX)/2;
              const py = (screenY + thumbScreenY)/2;
              const dx = px - grabStateRef.current.lastX;
              const dy = py - grabStateRef.current.lastY;
              grabStateRef.current.box.x += dx;
              grabStateRef.current.box.y += dy;
              grabStateRef.current.lastX = px;
              grabStateRef.current.lastY = py;
              
              // Render floating image data on the visible context
              const tempCanvas = document.createElement('canvas');
              tempCanvas.width = grabStateRef.current.box.w;
              tempCanvas.height = grabStateRef.current.box.h;
              tempCanvas.getContext('2d').putImageData(grabStateRef.current.imgData, 0, 0);
              
              ctx.save();
              // Add a "lifted" drop shadow to make it feel tactile
              ctx.shadowColor = "rgba(0, 255, 204, 0.6)";
              ctx.shadowBlur = 15;
              ctx.shadowOffsetX = 0;
              ctx.shadowOffsetY = 10;
              ctx.drawImage(tempCanvas, grabStateRef.current.box.x, grabStateRef.current.box.y);
              
              // Add a crisp border around the grabbed piece
              ctx.strokeStyle = "white";
              ctx.lineWidth = 2;
              ctx.strokeRect(grabStateRef.current.box.x, grabStateRef.current.box.y, grabStateRef.current.box.w, grabStateRef.current.box.h);
              ctx.restore();
            }
          } else {
            if (grabStateRef.current.active && drawCtx) {
               // Drop! Stamp it permanently back to drawCanvas
               drawCtx.putImageData(grabStateRef.current.imgData, grabStateRef.current.box.x, grabStateRef.current.box.y);
               grabStateRef.current.active = false;
               window.forceInference = true;
            }
          }

        } else if (handedness === "Right") { // Physical Left Hand (Eraser)
          leftHandDetectedThisFrame = true;
          
          // Swipe Clear (Open Hand)
          if (!isIndexDown && !isMiddleDown && !isRingDown) {
             const hScreenX = canvas.width - (landmarks[0].x * canvas.width);
             leftXHistoryRef.current.push(hScreenX);
             
             if (leftXHistoryRef.current.length > 20) {
                const min = Math.min(...leftXHistoryRef.current);
                const max = Math.max(...leftXHistoryRef.current);
                if (max - min > 150 && drawCtx) {
                   drawCtx.clearRect(0, 0, canvas.width, canvas.height); 
                   leftXHistoryRef.current = [];
                   window.forceInference = true;
                }
                leftXHistoryRef.current.shift();
             }
          } else {
             leftXHistoryRef.current = [];
          }
          
          if (isFist) {
             // Area Erase (Fist)
             isDrawingNow = true;
             isAnyErasingThisFrame = true;
             ctx.fillStyle = "red";
             ctx.beginPath();
             ctx.arc(centerScreenX, centerScreenY, 60, 0, 2 * Math.PI);
             ctx.fill();
             
             if (drawCtx) {
               drawCtx.globalCompositeOperation = "destination-out";
               drawCtx.beginPath();
               drawCtx.arc(centerScreenX, centerScreenY, 60, 0, 2 * Math.PI);
               drawCtx.fill();
             }
          } else if (!isIndexDown && isMiddleDown) {
            // Precise Point Eraser
            const now = performance.now();
            if (!pointEraserStartRef.current) pointEraserStartRef.current = now;
            
            if (now - pointEraserStartRef.current > 250) {
              isDrawingNow = true;
              isAnyErasingThisFrame = true;
              ctx.fillStyle = "red";
              ctx.beginPath();
              ctx.arc(screenX, screenY, 20, 0, 2 * Math.PI);
              ctx.fill();
              
              if (drawCtx) {
                drawCtx.globalCompositeOperation = "destination-out"; 
                if (prevErasePosRef.current) {
                  drawCtx.beginPath();
                  drawCtx.moveTo(prevErasePosRef.current.x, prevErasePosRef.current.y);
                  drawCtx.lineTo(screenX, screenY);
                  drawCtx.lineWidth = 40;
                  drawCtx.lineCap = "round";
                  drawCtx.stroke();
                }
                prevErasePosRef.current = { x: screenX, y: screenY };
              }
            } else {
               // Show a yellow "charging" indicator while waiting
               ctx.fillStyle = "yellow";
               ctx.beginPath();
               ctx.arc(screenX, screenY, 15, 0, 2 * Math.PI);
               ctx.fill();
               prevErasePosRef.current = null;
            }
          } else {
             pointEraserStartRef.current = null;
          }
        }

        
        if (isVisionSelectedRef.current) {
           ctx.strokeStyle = "#00FF00";
           ctx.lineWidth = 3;
           HAND_CONNECTIONS.forEach(([startIdx, endIdx]) => {
              const p1 = landmarks[startIdx];
              const p2 = landmarks[endIdx];
              ctx.beginPath();
              ctx.moveTo(canvas.width - (p1.x * canvas.width), p1.y * canvas.height);
              ctx.lineTo(canvas.width - (p2.x * canvas.width), p2.y * canvas.height);
              ctx.stroke();
           });
           ctx.fillStyle = "#FF0000";
           landmarks.forEach(p => {
              ctx.beginPath();
              ctx.arc(canvas.width - (p.x * canvas.width), p.y * canvas.height, 4, 0, 2*Math.PI);
              ctx.fill();
           });
        }
      }
    }
    
    // Safety nullification: only wipe the drawing state if absolutely NO hand was drawing this frame!
    if (!isAnyDrawingThisFrame) prevPosRef.current = null;
    if (!isAnyErasingThisFrame) prevErasePosRef.current = null;
    
    if (!leftHandDetectedThisFrame) {
      leftXHistoryRef.current = [];
    }

    if (drawCanvas) ctx.drawImage(drawCanvas, 0, 0);

    const now = performance.now();
    if (isThumbsUpNow) {
      if (!thumbsUpStartRef.current) thumbsUpStartRef.current = now;
      if (now - thumbsUpStartRef.current > 500 && !window.hasSavedThisGesture) {
        window.hasSavedThisGesture = true; // Lock it! Must drop thumb to reset.
        
        const currentEq = formulaRef.current;
        if (currentEq && !currentEq.includes("?")) {
           setHistory(h => [...h, currentEq]);
           setShowSavedToast(true);
           setTimeout(() => setShowSavedToast(false), 2000);
        }
      }
    } else {
      thumbsUpStartRef.current = null;
      window.hasSavedThisGesture = false; // Reset lock when thumb drops
    }

    if (isDrawingNow) {
      window.lastDrawTime = now;
      window.needsInference = true;
    }
    
    if (drawCtx && (now - (window.lastDrawTime || 0) > 400 || window.forceInference)) {
      if (window.needsInference || window.forceInference) {
        window.needsInference = false;
        window.forceInference = false;
        
        const imgData = drawCtx.getImageData(0, 0, canvas.width, canvas.height);
        const boxes = findBoundingBoxes(imgData, canvas.width, canvas.height);
        window.lastBoxes = boxes; 
        
        runONNXInference(boxes, drawCanvas).then(predictions => {
          predictions.sort((a, b) => a.box.x - b.box.x);
          window.lastPredictions = predictions;
          
          let currentFormula = "";
          predictions.forEach(p => { currentFormula += p.label; });

          let displayStr = currentFormula;
          
          if (currentFormula && !currentFormula.includes("?")) {
            try {
              const cleanEq = currentFormula.replace(/x/g, '*');
              const res = math.evaluate(cleanEq);
              if (Number.isFinite(res)) displayStr += ` = ${math.round(res, 2)}`;
            } catch(e) { }
          }
          setFormula(displayStr);
          formulaRef.current = displayStr;
        });
      }
    }

    if (window.lastBoxes && isVisionSelectedRef.current) {
      window.lastBoxes.forEach(box => {
        ctx.strokeStyle = "rgba(0, 255, 0, 0.3)";
        ctx.lineWidth = 1;
        ctx.strokeRect(box.x, box.y, box.w, box.h);
      });
    }

    if (window.lastPredictions) {
      window.lastPredictions.forEach(p => {
        if (isVisionSelectedRef.current) {
          ctx.strokeStyle = p.label === "?" ? "red" : (['+','-','*','/'].includes(p.label) ? "orange" : "yellow");
          // Thicker bounding box
          ctx.lineWidth = 4;
          ctx.strokeRect(p.box.x - 5, p.box.y - 5, p.box.w + 10, p.box.h + 10);
          
          ctx.fillStyle = ctx.strokeStyle;
          ctx.font = "bold 24px Arial";
          // Render the label AND the confidence percentage!
          const confStr = Math.round(p.confidence * 100);
          ctx.fillText(`${p.label === "*" ? "x" : p.label} (${confStr}%)`, p.box.x, p.box.y - 10);
        }
      });
    }
  };

  return (
    <div className={`app-container ${isAppStarted ? 'demo-mode' : ''}`}>
      {!isAppStarted ? (
        <LandingPage isConnected={true} onStart={handleStart} />
      ) : (
        <div className="demo-container fade-in">
          {modelStatus && (
            <div style={{ position: 'absolute', top: 0, width: '100%', background: 'rgba(0,0,0,0.8)', color: 'white', textAlign: 'center', padding: '10px', zIndex: 1000, fontWeight: 'bold' }}>
              {modelStatus}
            </div>
          )}
          
          <div className="top-controls-container" style={{ position: 'absolute', top: '50px', left: '20px', zIndex: 100, display: 'flex', gap: '15px' }}>
            <button className="btn back-btn" onClick={handleStop}>←</button>
            <button className={`btn debug-btn ${isVisionSelected ? 'expanded' : 'icon-only'}`} onClick={toggleVision}>
              <span>👁️</span>{isVisionSelected && <span style={{ marginLeft: '8px' }}>AI Vision</span>}
            </button>
            <HelpTooltip />
          </div>
          
          <div className="video-wrapper">
            <video ref={videoRef} className="hidden-webcam" playsInline muted></video>
            <canvas ref={drawingCanvasRef} style={{ display: 'none' }}></canvas>
            <canvas ref={canvasRef} width={640} height={480} className="video-feed-full" style={{ display: 'block' }}></canvas>
            
            {formula && (
              <div className="formula-bar-full">
                {formula.replace(/\*/g, 'x')}
              </div>
            )}
          </div>

          <HistorySidebar history={history} onClearBoard={() => { 
             setHistory([]); 
          }} />
          
          {showSavedToast && (
            <div style={{ position: 'absolute', bottom: '20px', right: '30px', background: '#00c853', color: 'white', padding: '12px 24px', borderRadius: '12px', fontWeight: 'bold' }}>
              ✓ Saved!
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
