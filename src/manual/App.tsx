import React, { useState, useRef, useEffect } from 'react';
import { Upload, MousePointer2, BarChart3, Loader2, Info } from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from 'recharts';

// --- Utility Functions for Image Processing ---

// Convert RGB to HSV
function rgbToHsv(r: number, g: number, b: number) {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  let h = 0, s, v = max;
  const d = max - min;
  s = max === 0 ? 0 : d / max;
  if (max === min) {
    h = 0; // achromatic
  } else {
    switch (max) {
      case r: h = (g - b) / d + (g < b ? 6 : 0); break;
      case g: h = (b - r) / d + 2; break;
      case b: h = (r - g) / d + 4; break;
    }
    h /= 6;
  }
  return [h * 360, s * 100, v * 100];
}

// Categorize color based on Hue
function getColorCategory(h: number, s: number, v: number) {
  if (v < 20 || s < 20) return 'background'; // Too dark or too gray
  if (h >= 170 && h <= 260) return 'blue';
  if (h >= 70 && h < 170) return 'green';
  if ((h >= 0 && h < 70) || (h > 320 && h <= 360)) return 'red_orange';
  return 'other';
}

export default function App() {
  const [imageSrc, setImageSrc] = useState<string | null>(null);
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [selection, setSelection] = useState<{ x: number, y: number, r: number } | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState<{ x: number, y: number } | null>(null);
  
  const [results, setResults] = useState<any>(null);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);

  // Handle Image Upload
  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (event) => {
        setImageSrc(event.target?.result as string);
        setSelection(null);
        setResults(null);
      };
      reader.readAsDataURL(file);
    }
  };

  // Draw image and selection on canvas
  useEffect(() => {
    if (loadedSrc === imageSrc && imageSrc && canvasRef.current && imageRef.current) {
      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const img = imageRef.current;
      
      // Calculate scale to fit canvas width (max 600px)
      const maxWidth = 600;
      const scale = Math.min(1, maxWidth / img.width);
      const width = img.width * scale;
      const height = img.height * scale;

      canvas.width = width;
      canvas.height = height;

      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(img, 0, 0, width, height);

      // Draw selection circle
      if (selection) {
        ctx.beginPath();
        ctx.arc(selection.x, selection.y, selection.r, 0, 2 * Math.PI);
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = 'rgba(0, 255, 0, 0.1)';
        ctx.fill();
      }
    }
  }, [imageSrc, loadedSrc, selection]);

  // Mouse events for selection
  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const x = (e.clientX - rect.left) * e.currentTarget.width / rect.width;
    const y = (e.clientY - rect.top) * e.currentTarget.height / rect.height;
    setIsDragging(true);
    setDragStart({ x, y });
    setSelection({ x, y, r: 0 });
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDragging || !dragStart) return;
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const x = (e.clientX - rect.left) * e.currentTarget.width / rect.width;
    const y = (e.clientY - rect.top) * e.currentTarget.height / rect.height;
    const r = Math.sqrt(Math.pow(x - dragStart.x, 2) + Math.pow(y - dragStart.y, 2));
    setSelection({ x: dragStart.x, y: dragStart.y, r });
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  // The core analysis function
  const analyzeDroplet = () => {
    if (!selection || !canvasRef.current) return;
    setIsAnalyzing(true);

    // Use setTimeout to allow UI to update to loading state
    setTimeout(() => {
      const canvas = canvasRef.current!;
      const source = document.createElement('canvas');
      source.width = canvas.width;
      source.height = canvas.height;
      const ctx = source.getContext('2d', { willReadFrequently: true });
      if (!ctx || !imageRef.current) {
        setIsAnalyzing(false);
        return;
      }
      ctx.drawImage(imageRef.current, 0, 0, source.width, source.height);

      const { x: cx, y: cy, r } = selection;
      
      // Bounding box for the circle
      const startX = Math.max(0, Math.floor(cx - r));
      const startY = Math.max(0, Math.floor(cy - r));
      const endX = Math.min(canvas.width, Math.ceil(cx + r));
      const endY = Math.min(canvas.height, Math.ceil(cy + r));
      const width = endX - startX;
      const height = endY - startY;

      if (width <= 0 || height <= 0) {
        setIsAnalyzing(false);
        return;
      }

      const imageData = ctx.getImageData(startX, startY, width, height);
      const data = imageData.data;

      // 2D array to store color categories
      const grid: string[][] = Array(height).fill(null).map(() => Array(width).fill('background'));

      // 1. Color Segmentation
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          // Check if inside circle
          const globalX = startX + x;
          const globalY = startY + y;
          if (Math.pow(globalX - cx, 2) + Math.pow(globalY - cy, 2) <= r * r) {
            const i = (y * width + x) * 4;
            const [h, s, v] = rgbToHsv(data[i], data[i+1], data[i+2]);
            grid[y][x] = getColorCategory(h, s, v);
          }
        }
      }

      // 2. Connected Component Analysis (BFS)
      const visited = Array(height).fill(null).map(() => Array(width).fill(false));
      const domains: { color: string, size: number }[] = [];

      const directions = [[0, 1], [1, 0], [0, -1], [-1, 0]];

      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const color = grid[y][x];
          if (!visited[y][x] && color !== 'background' && color !== 'other') {
            // Start BFS
            let size = 0;
            const queue = [[x, y]];
            visited[y][x] = true;

            while (queue.length > 0) {
              const [qx, qy] = queue.shift()!;
              size++;

              for (const [dx, dy] of directions) {
                const nx = qx + dx;
                const ny = qy + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                  if (!visited[ny][nx] && grid[ny][nx] === color) {
                    visited[ny][nx] = true;
                    queue.push([nx, ny]);
                  }
                }
              }
            }
            
            // Filter out tiny noise (e.g., < 5 pixels)
            if (size > 5) {
              domains.push({ color, size });
            }
          }
        }
      }

      // 3. Process Results for Histograms
      const processColor = (colorName: string) => {
        const sizes = domains.filter(d => d.color === colorName).map(d => d.size);
        if (sizes.length === 0) return { data: [], avg: 0, count: 0 };
        
        const avg = sizes.reduce((a, b) => a + b, 0) / sizes.length;
        
        // Create bins for histogram
        const bins = [0, 20, 50, 100, 200, 500, 1000];
        const histData = bins.slice(0, -1).map((min, i) => {
          const max = bins[i+1];
          const count = sizes.filter(s => s >= min && s < max).length;
          return { range: `${min}-${max}`, count };
        });
        // Add > max bin
        const overflow = sizes.filter(s => s >= bins[bins.length-1]).length;
        histData.push({ range: `>${bins[bins.length-1]}`, count: overflow });

        return { data: histData, avg: Math.round(avg), count: sizes.length };
      };

      setResults({
        blue: processColor('blue'),
        green: processColor('green'),
        red_orange: processColor('red_orange')
      });

      setIsAnalyzing(false);
    }, 100);
  };

  return (
    <div className="min-h-screen bg-gray-50 p-6 font-sans">
      <div className="max-w-6xl mx-auto space-y-6">
        
        <header className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
          <h1 className="text-2xl font-bold text-gray-900 flex items-center gap-2">
            <BarChart3 className="text-blue-600" />
            Liquid Crystal Domain Analyzer
          </h1>
          <p className="text-gray-500 mt-2">
            Upload a POM image, select a droplet, and quantitatively analyze the domain size distribution of different BP textures.
          </p>
        <a href="./index.html" className="text-sm text-blue-700 underline">Batch analyser</a>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          
          {/* Left Column: Image & Controls */}
          <div className="space-y-4">
            <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
              <h2 className="text-lg font-semibold mb-4 flex items-center gap-2">
                <Upload size={20} /> 1. Upload & Select
              </h2>
              
              <input 
                type="file" 
                accept="image/*" 
                onChange={handleImageUpload}
                className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 mb-4"
              />

              {imageSrc && (
                <div className="space-y-4">
                  <div className="bg-blue-50 text-blue-800 p-3 rounded-md text-sm flex items-start gap-2">
                    <Info size={16} className="mt-0.5 shrink-0" />
                    <p>Click and drag on the image below to draw a circle around a single droplet.</p>
                  </div>
                  
                  <div className="relative border border-gray-200 rounded-lg overflow-hidden bg-gray-100 flex justify-center cursor-crosshair">
                    <img 
                      ref={imageRef} 
                      src={imageSrc} 
                      alt="Hidden source" 
                      className="hidden" 
                      onLoad={() => setLoadedSrc(imageSrc)}
                    />
                    <canvas
                      ref={canvasRef}
                      onMouseDown={handleMouseDown}
                      onMouseMove={handleMouseMove}
                      onMouseUp={handleMouseUp}
                      onMouseLeave={handleMouseUp}
                      className="max-w-full h-auto"
                    />
                  </div>

                  <button
                    onClick={analyzeDroplet}
                    disabled={!selection || isAnalyzing}
                    className={`w-full py-3 rounded-lg font-medium flex items-center justify-center gap-2 transition-colors ${
                      !selection 
                        ? 'bg-gray-200 text-gray-400 cursor-not-allowed' 
                        : 'bg-blue-600 text-white hover:bg-blue-700 shadow-md'
                    }`}
                  >
                    {isAnalyzing ? (
                      <><Loader2 className="animate-spin" size={20} /> Analyzing Domains...</>
                    ) : (
                      <><MousePointer2 size={20} /> Analyze Selected Droplet</>
                    )}
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Results */}
          <div className="space-y-4">
            <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100 h-full">
              <h2 className="text-lg font-semibold mb-4 flex items-center gap-2">
                <BarChart3 size={20} /> 2. Quantitative Results
              </h2>
              
              {!results && !isAnalyzing && (
                <div className="h-64 flex items-center justify-center text-gray-400 border-2 border-dashed border-gray-200 rounded-lg">
                  Select a droplet and click Analyze to see results.
                </div>
              )}

              {isAnalyzing && (
                <div className="h-64 flex flex-col items-center justify-center text-blue-600 space-y-4">
                  <Loader2 className="animate-spin" size={40} />
                  <p>Running Color Segmentation & Connected Components...</p>
                </div>
              )}

              {results && !isAnalyzing && (
                <div className="space-y-8 overflow-y-auto max-h-[600px] pr-2">
                  
                  {/* Blue Domains */}
                  <div className="space-y-2">
                    <div className="flex justify-between items-end">
                      <h3 className="font-medium text-blue-600 flex items-center gap-2">
                        <div className="w-3 h-3 rounded-full bg-blue-500"></div>
                        Blue Domains
                      </h3>
                      <span className="text-xs text-gray-500">
                        Count: {results.blue.count} | Avg Size: {results.blue.avg} px²
                      </span>
                    </div>
                    <div className="h-48 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={results.blue.data} margin={{ top: 5, right: 5, left: -20, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#eee" />
                          <XAxis dataKey="range" tick={{fontSize: 10}} />
                          <YAxis tick={{fontSize: 10}} />
                          <Tooltip cursor={{fill: '#f3f4f6'}} />
                          <Bar dataKey="count" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Green Domains */}
                  <div className="space-y-2">
                    <div className="flex justify-between items-end">
                      <h3 className="font-medium text-green-600 flex items-center gap-2">
                        <div className="w-3 h-3 rounded-full bg-green-500"></div>
                        Green Domains
                      </h3>
                      <span className="text-xs text-gray-500">
                        Count: {results.green.count} | Avg Size: {results.green.avg} px²
                      </span>
                    </div>
                    <div className="h-48 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={results.green.data} margin={{ top: 5, right: 5, left: -20, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#eee" />
                          <XAxis dataKey="range" tick={{fontSize: 10}} />
                          <YAxis tick={{fontSize: 10}} />
                          <Tooltip cursor={{fill: '#f3f4f6'}} />
                          <Bar dataKey="count" fill="#22c55e" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Red/Orange Domains */}
                  <div className="space-y-2">
                    <div className="flex justify-between items-end">
                      <h3 className="font-medium text-orange-600 flex items-center gap-2">
                        <div className="w-3 h-3 rounded-full bg-orange-500"></div>
                        Red/Orange Domains
                      </h3>
                      <span className="text-xs text-gray-500">
                        Count: {results.red_orange.count} | Avg Size: {results.red_orange.avg} px²
                      </span>
                    </div>
                    <div className="h-48 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={results.red_orange.data} margin={{ top: 5, right: 5, left: -20, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#eee" />
                          <XAxis dataKey="range" tick={{fontSize: 10}} />
                          <YAxis tick={{fontSize: 10}} />
                          <Tooltip cursor={{fill: '#f3f4f6'}} />
                          <Bar dataKey="count" fill="#f97316" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                </div>
              )}
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}
