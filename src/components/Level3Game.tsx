import { useState, useRef, useEffect, useCallback } from "react";
import { GameButton } from "./GameButton";
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { toast } from "sonner";
import * as tf from '@tensorflow/tfjs';

interface Level3GameProps {
  onGameComplete: (score: number, stars: number) => void;
  onBackToDashboard: () => void;
}

const alphabet = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'];
const modelAlphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"; // EMNIST balanced model classes

export const Level3Game = ({ onGameComplete, onBackToDashboard }: Level3GameProps) => {
  const [currentLetter, setCurrentLetter] = useState(0);
  const [score, setScore] = useState(0);
  const [isDrawing, setIsDrawing] = useState(false);
  const [gameComplete, setGameComplete] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [model, setModel] = useState<tf.LayersModel | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [loadingProgress, setLoadingProgress] = useState(0);

  useEffect(() => {
    async function loadModel() {
      try {
        const modelUrl = 'https://storage.googleapis.com/tfjs-models/tfjs/emnist-balanced-cnn/model.json';
        const loadedModel = await tf.loadLayersModel(modelUrl, {
          onProgress: (fraction) => {
            setLoadingProgress(fraction * 100);
          }
        });
        setModel(loadedModel);
        setModelReady(true);
        toast.success("Handwriting recognition model is ready!");
      } catch (error) {
        console.error("Error loading model:", error);
        toast.error("Could not load the handwriting model.", {
          description: "Please check your internet connection. Using a fallback for now.",
        });
      }
    }
    loadModel();
  }, []);

  const getEventCoordinates = useCallback((e: React.MouseEvent<HTMLCanvasElement> | React.TouchEvent<HTMLCanvasElement>) => {
    const canvas = e.currentTarget as HTMLCanvasElement;
    const rect = canvas.getBoundingClientRect();
    const touch = 'touches' in e ? e.touches[0] : null;

    return {
      x: touch ? touch.clientX - rect.left : (e as React.MouseEvent).clientX - rect.left,
      y: touch ? touch.clientY - rect.top : (e as React.MouseEvent).clientY - rect.top,
    };
  }, []);

  const startDrawing = useCallback((e: React.MouseEvent<HTMLCanvasElement> | React.TouchEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    const { x, y } = getEventCoordinates(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.strokeStyle = 'hsl(var(--canvas-stroke))';
    ctx.lineWidth = 12;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    setIsDrawing(true);
  }, [getEventCoordinates]);

  const draw = useCallback((e: React.MouseEvent<HTMLCanvasElement> | React.TouchEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (!isDrawing) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    const { x, y } = getEventCoordinates(e);
    ctx.lineTo(x, y);
    ctx.stroke();
  }, [isDrawing, getEventCoordinates]);

  const stopDrawing = useCallback(() => {
    setIsDrawing(false);
  }, []);

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  };

  const evaluateDrawing = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const pixels = imageData.data;
    let isEmpty = true;
    for (let i = 3; i < pixels.length; i += 4) {
      if (pixels[i] !== 0) {
        isEmpty = false;
        break;
      }
    }

    if (isEmpty) {
      toast.error("Canvas is empty", {
        description: "Please draw the letter before checking.",
      });
      return;
    }

    let correct = false;

    if (model) {
      const image = tf.tidy(() => {
        let img = tf.browser.fromPixels(imageData, 1);
        img = tf.image.resizeBilinear(img, [28, 28]).toFloat();
        img = img.div(255.0);
        img = img.expandDims(0);
        return img;
      });
      
      const prediction = model.predict(image) as tf.Tensor;
      const predictedIndex = (await prediction.argMax(1).data())[0];
      const predictedLetter = modelAlphabet[predictedIndex];
      
      console.log(`Model predicts: ${predictedLetter}`);

      if (predictedLetter.toUpperCase() === alphabet[currentLetter]) {
        correct = true;
        setScore(prev => prev + 100);
        toast.success("Excellent!", {
          description: `You drew the letter ${alphabet[currentLetter]} correctly!`,
        });
      } else {
        toast.error("Not quite", {
          description: `That looks more like a ${predictedLetter}. Try again!`,
        });
      }
      tf.dispose([image, prediction]);
    } else {
      toast.info("Using fallback evaluation as model is not ready.");
      const coverage = pixels.filter((p, i) => (i + 1) % 4 === 0 && p !== 0).length / (canvas.width * canvas.height);
      if (coverage > 0.05) {
        correct = true;
        setScore(prev => prev + 50);
        toast.success("Great drawing!", {
          description: `You drew letter ${alphabet[currentLetter]} beautifully!`,
        });
      } else {
        toast.error("Keep trying!", {
          description: "Draw the letter a bit larger on the canvas.",
        });
      }
    }
    
    if (correct) {
      if (currentLetter < alphabet.length - 1) {
        setTimeout(() => {
          setCurrentLetter(prev => prev + 1);
          clearCanvas();
        }, 2000);
      } else {
        const finalScore = score + (model ? 100 : 50);
        setGameComplete(true);
        const stars = Math.floor(finalScore / 300) + 1;
        setTimeout(() => {
          onGameComplete(finalScore, Math.min(stars, 3));
        }, 2000);
      }
    }
  };

  useEffect(() => {
    clearCanvas();
  }, [currentLetter]);

  if (gameComplete) {
    const stars = Math.floor(score / 300) + 1;
    return (
      <div className="min-h-screen bg-gradient-game flex items-center justify-center p-4">
        <Card className="w-full max-w-md p-8 text-center shadow-game animate-bounce-in">
          <h2 className="text-3xl font-bold text-primary mb-4">Level 3 Complete! 🎉</h2>
          <div className="mb-6">
            <p className="text-xl mb-2">Final Score: {score}</p>
            <div className="flex justify-center gap-1 mb-4">
              {[...Array(3)].map((_, i) => (
                <span key={i} className={`text-2xl ${i < Math.min(stars, 3) ? 'text-warning' : 'text-muted'}`}>
                  ⭐
                </span>
              ))}
            </div>
            <p className="text-muted-foreground">
              You've practiced writing {alphabet.length} letters!
            </p>
          </div>
          <GameButton
            variant="primary"
            size="lg"
            onClick={onBackToDashboard}
            className="w-full"
          >
            Back to Dashboard 🏠
          </GameButton>
        </Card>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-game p-4">
      <div className="max-w-4xl mx-auto">
        <div className="flex justify-between items-center mb-6">
          <GameButton variant="secondary" onClick={onBackToDashboard}>
            ← Back
          </GameButton>
          <div className="text-center">
            <h1 className="text-2xl font-bold text-primary">Level 3: Write Letters</h1>
            <p className="text-muted-foreground">Draw the letter with your mouse or finger</p>
          </div>
          <div className="text-right">
            <p className="text-lg font-semibold">Score: {score}</p>
          </div>
        </div>
        <div className="mb-6">
          <div className="flex justify-between mb-2">
            <span className="text-sm font-medium">Progress</span>
            <span className="text-sm text-muted-foreground">
              {currentLetter + 1} / {alphabet.length}
            </span>
          </div>
          <Progress value={((currentLetter + 1) / alphabet.length) * 100} className="w-full" />
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Card className="p-8 text-center shadow-game">
            <h2 className="text-lg font-semibold mb-4 text-muted-foreground">Draw this letter:</h2>
            <div className="text-9xl font-bold text-game-level3 mb-4 font-mono">
              {alphabet[currentLetter]}
            </div>
            <p className="text-muted-foreground">
              Trace the letter {alphabet[currentLetter]} on the canvas
            </p>
          </Card>
          <Card className="p-6 shadow-game">
            <div className="text-center mb-4">
              <h3 className="text-lg font-semibold mb-2">Drawing Canvas</h3>
              <p className="text-sm text-muted-foreground mb-4">
                Use your mouse or finger to draw the letter
              </p>
            </div>
            <div className="border-2 border-dashed bg-canvas-bg border-muted rounded-lg p-2 mb-4 touch-none">
              <canvas
                ref={canvasRef}
                width={300}
                height={300}
                className="w-full h-64 rounded cursor-crosshair border"
                onMouseDown={startDrawing}
                onMouseMove={draw}
                onMouseUp={stopDrawing}
                onMouseLeave={stopDrawing}
                onTouchStart={startDrawing}
                onTouchMove={draw}
                onTouchEnd={stopDrawing}
              />
            </div>
            <div className="flex flex-col gap-2">
              <div className="flex gap-2">
                  <GameButton variant="secondary" size="sm" onClick={clearCanvas} className="flex-1">
                    Clear ✏️
                  </GameButton>
                  <GameButton variant="success" size="sm" onClick={evaluateDrawing} className="flex-1" disabled={!modelReady && model !== null}>
                    {modelReady ? 'Check ✓' : 'Loading Model...'}
                  </GameButton>
              </div>
              {!modelReady && (
                <div>
                  <Progress value={loadingProgress} className="w-full h-2" />
                  <p className="text-xs text-center text-muted-foreground mt-1">Loading recognition model...</p>
                </div>
              )}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};