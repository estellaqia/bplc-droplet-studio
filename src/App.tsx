import React, { useState, useMemo, useEffect } from 'react';
import { Upload, Settings, BarChart2, Image as ImageIcon, Layers, RefreshCw, Server, Cpu, Download, CheckCircle, Circle, AlertCircle, FileSpreadsheet, ImagePlus, Code2 } from 'lucide-react';
import { ScatterChart, Scatter, XAxis, YAxis, ZAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, BarChart, Bar } from 'recharts';
import { processImage, DomainFeature } from './lib/imageProcessing';
import PYTHON_SCRIPT_CODE from '../droplet_analyzer.py?raw';

interface ImageRecord {
  id: string;
  width?: number;
  height?: number;
  file: File;
  src: string;
  name: string;
  features: DomainFeature[] | null;
  segmentedSrc: string | null;
  status: 'idle' | 'processing' | 'done' | 'error';
}

export default function App() {
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [activeIndex, setActiveIndex] = useState<number>(-1);
  
  const [isProcessingBatch, setIsProcessingBatch] = useState(false);
  
  // Mode toggle
  const [useSamBackend, setUseSamBackend] = useState(false);
  const [apiUrl, setApiUrl] = useState('');
  
  const [viewMode, setViewMode] = useState<'single' | 'global'>('single');
  
  // Local settings
  const [colorThreshold, setColorThreshold] = useState(20);
  const [minArea, setMinArea] = useState(20);
  const [minCircularity, setMinCircularity] = useState(0.2);
  const [circularMaskRatio, setCircularMaskRatio] = useState(0.96);
  const [useKMeans, setUseKMeans] = useState(false);
  const [kClusters, setKClusters] = useState(6);
  const [pxPerUmInput, setPxPerUmInput] = useState<string>('2');
  const pxPerUm = parseFloat(pxPerUmInput) > 0 ? parseFloat(pxPerUmInput) : 1.0;
  const [showPythonModal, setShowPythonModal] = useState(false);

  const activeImage = activeIndex >= 0 && activeIndex < images.length ? images[activeIndex] : null;

  // Automatically select the first image when uploaded
  useEffect(() => {
    if (images.length > 0 && activeIndex === -1) {
      setActiveIndex(0);
    }
  }, [images.length, activeIndex]);

  const handleImageUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    const fileArray = Array.from(files);
    
    const readPromises = fileArray.map(file => {
      return new Promise<ImageRecord>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = (event) => {
          resolve({
            id: Math.random().toString(36).substring(2, 9),
            file,
            src: event.target?.result as string,
            name: file.name,
            features: null,
            segmentedSrc: null,
            status: 'idle'
          });
        };
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
    });

    try {
      const newRecords = await Promise.all(readPromises);
      setImages(prev => [...prev, ...newRecords]);
    } catch (error) {
      console.error("Error reading files:", error);
      alert("Error reading some files.");
    }
    
    // Reset input
    e.target.value = '';
  };

  const processSingleImage = async (record: ImageRecord): Promise<Partial<ImageRecord>> => {
    if (useSamBackend) {
      if (!apiUrl) throw new Error("API URL missing");
      const formData = new FormData();
      formData.append('file', record.file);
      
      const endpoint = `${apiUrl.replace(/\/$/, '')}/analyze`;
      const response = await fetch(endpoint, {
        method: 'POST',
        body: formData,
        headers: { 'Bypass-Tunnel-Reminder': 'true' }
      });
      
      if (!response.ok) throw new Error(`Server error: ${response.status}`);
      const data = await response.json();
      return { features: data.features, segmentedSrc: data.segmentedImageBase64, status: 'done' };
    } else {
      // Local processing using hidden canvas
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = async () => {
          try {
            const canvas = document.createElement('canvas');
            // Higher resolution for publication (up to 1024px)
            const MAX_WIDTH = 1024;
            let width = img.width;
            let height = img.height;
            if (width > MAX_WIDTH) {
              height = Math.floor(height * (MAX_WIDTH / width));
              width = MAX_WIDTH;
            }
            canvas.width = width;
            canvas.height = height;
            
            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            if (!ctx) throw new Error("Canvas context failed");
            ctx.drawImage(img, 0, 0, width, height);
            
            const imageData = ctx.getImageData(0, 0, width, height);
            const { features, segmentedImageData } = await processImage(
              imageData, colorThreshold, minArea, minCircularity, circularMaskRatio, useKMeans, kClusters
            );
            
            const segCanvas = document.createElement('canvas');
            segCanvas.width = width;
            segCanvas.height = height;
            segCanvas.getContext('2d')!.putImageData(segmentedImageData, 0, 0);
            
            resolve({ width, height, features, segmentedSrc: segCanvas.toDataURL(), status: 'done' });
          } catch (err) {
            reject(err);
          }
        };
        img.onerror = reject;
        img.src = record.src;
      });
    }
  };

  const runAnalysisOnActive = async () => {
    if (!activeImage || activeImage.status === 'processing') return;
    
    if (useSamBackend && !apiUrl) {
      alert("Please enter the Colab API URL.");
      return;
    }

    updateImageRecord(activeImage.id, { status: 'processing' });
    
    try {
      const result = await processSingleImage(activeImage);
      updateImageRecord(activeImage.id, result);
    } catch (error) {
      console.error("Processing error:", error);
      updateImageRecord(activeImage.id, { status: 'error' });
      if (useSamBackend) alert("Failed to connect to the Colab backend.");
    }
  };

  const runBatchAnalysis = async () => {
    if (useSamBackend && !apiUrl) {
      alert("Please enter the Colab API URL.");
      return;
    }

    setIsProcessingBatch(true);
    
    for (let i = 0; i < images.length; i++) {
      const img = images[i];
      if (img.status === 'done') continue; // Skip already processed
      
      updateImageRecord(img.id, { status: 'processing' });
      setActiveIndex(i); // Auto-switch view to currently processing image
      
      try {
        const result = await processSingleImage(img);
        updateImageRecord(img.id, result);
      } catch (error) {
        console.error(`Error processing ${img.name}:`, error);
        updateImageRecord(img.id, { status: 'error' });
      }
    }
    
    setIsProcessingBatch(false);
  };

  const updateImageRecord = (id: string, updates: Partial<ImageRecord>) => {
    setImages(prev => prev.map(img => img.id === id ? { ...img, ...updates } : img));
  };

  const removeImage = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setImages(prev => {
      const filtered = prev.filter(img => img.id !== id);
      if (filtered.length === 0) setActiveIndex(-1);
      else if (activeIndex >= filtered.length) setActiveIndex(filtered.length - 1);
      return filtered;
    });
  };

  // --- EXPORT FUNCTIONS FOR PUBLICATION ---

  const exportCSV = (record: ImageRecord) => {
    if (!record.features || record.features.length === 0) return;
    
    const headers = "Domain_ID,Area_px,Area_um2,Perimeter_px,Circularity,Avg_Hue,Avg_Saturation,Avg_Value,Color_Category,Center_X,Center_Y,Color_Hex\n";
    const rows = record.features.map(f => {
      // Convert rgb(r,g,b) to hex for easier use in Origin/Prism
      const rgbMatch = f.color.match(/\d+/g);
      let hex = f.color;
      if (rgbMatch && rgbMatch.length === 3) {
        hex = "#" + rgbMatch.map(x => parseInt(x).toString(16).padStart(2, '0')).join('');
      }
      const areaUm2 = f.area / (pxPerUm * pxPerUm);
      return `${f.id},${f.area},${areaUm2.toFixed(2)},${f.perimeter},${(f.circularity || 0).toFixed(3)},${f.avgHue.toFixed(2)},${f.avgSaturation.toFixed(2)},${f.avgValue.toFixed(2)},${f.colorCategory || 'Other'},${f.centerX.toFixed(2)},${f.centerY.toFixed(2)},${hex}`;
    }).join("\n");
    
    const blob = new Blob([headers + rows], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", `${record.name.replace(/\.[^/.]+$/, "")}_domains.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const exportBatchCSV = () => {
    const processedImages = images.filter(img => img.status === 'done' && img.features);
    if (processedImages.length === 0) return;

    const headers = "Image_Name,Domain_ID,Area_px,Area_um2,Perimeter_px,Circularity,Avg_Hue,Avg_Saturation,Avg_Value,Color_Category\n";
    let rows = "";
    
    processedImages.forEach(img => {
      img.features!.forEach(f => {
        const areaUm2 = f.area / (pxPerUm * pxPerUm);
        rows += `"${img.name}",${f.id},${f.area},${areaUm2.toFixed(2)},${f.perimeter},${(f.circularity || 0).toFixed(3)},${f.avgHue.toFixed(2)},${f.avgSaturation.toFixed(2)},${f.avgValue.toFixed(2)},${f.colorCategory || 'Other'}\n`;
      });
    });

    const blob = new Blob([headers + rows], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", `batch_analysis_results.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const exportChartAsSVG = (chartId: string, filename: string) => {
    const svgElement = document.querySelector(`#${chartId} svg`);
    if (!svgElement) return;
    
    // Clone to modify for export without affecting UI
    const clone = svgElement.cloneNode(true) as SVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    
    const serializer = new XMLSerializer();
    let source = serializer.serializeToString(clone);
    
    // Add xml declaration
    source = '<?xml version="1.0" standalone="no"?>\r\n' + source;
    
    const blob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${filename}.svg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const downloadPythonScript = () => {
    const blob = new Blob([PYTHON_SCRIPT_CODE], { type: 'text/x-python;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "droplet_analyzer.py";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Prepare features with um2 conversion and jitter for swarm plot
  const displayFeatures = useMemo(() => {
    if (!activeImage || !activeImage.features) return [];
    
    return activeImage.features.map(f => {
      const areaUm2 = f.area / (pxPerUm * pxPerUm);
      // Create a jittered X value for the swarm/violin plot
      const catIndex = ['Red', 'Yellow', 'Green', 'Blue', 'Other'].indexOf(f.colorCategory || 'Other');
      const jitter = catIndex !== -1 ? catIndex + (Math.random() - 0.5) * 0.4 : 4 + (Math.random() - 0.5) * 0.4;
      
      return {
        ...f,
        areaUm2,
        categoryJitter: jitter
      };
    });
  }, [activeImage?.features, pxPerUm]);

  // Prepare data for global drift plot
  const globalFeatures = useMemo(() => {
    const processed = images.filter(img => img.status === 'done' && img.features && img.features.length > 0);
    if (processed.length === 0) return [];
    
    const allFeatures: any[] = [];
    
    processed.forEach(img => {
      const match = img.name.match(/(\d+)E7/i);
      let e7Count = match ? parseInt(match[1]) : 0;
      
      // Add a slight jitter to E7 count for scatter visualization
      const e7Jitter = e7Count + (Math.random() - 0.5) * 0.2;
      
      img.features!.forEach(f => {
        const hRad = f.avgHue * (Math.PI / 180);
        // Using average saturation * length as rough proxy for a* b* color space distance from center
        const aStar = (f.avgSaturation || 1) * Math.cos(hRad) * 100;
        const bStar = (f.avgSaturation || 1) * Math.sin(hRad) * 100;

        allFeatures.push({
          ...f,
          imageName: img.name,
          e7Count,
          e7Jitter,
          aStar,
          bStar,
          areaUm2: f.area / (pxPerUm * pxPerUm)
        });
      });
    });
    
    // Sort by E7
    allFeatures.sort((a, b) => a.e7Count - b.e7Count);
    
    return allFeatures;
  }, [images, pxPerUm]);

  return (
    <div className="min-h-screen bg-gray-50 text-gray-900 font-sans flex flex-col">
      <header className="bg-white border-b border-gray-200 px-6 py-4 shrink-0">
        <div className="max-w-[1600px] mx-auto flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="bg-blue-600 p-2 rounded-lg">
              <Layers className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-semibold tracking-tight">Blue Phase Droplet Analyzer</h1>
              <p className="text-xs text-gray-500">Batch Processing & Publication Export</p>
            </div>
          </div>
          <div className="flex space-x-3">
            <div className="flex bg-gray-100 p-1 rounded-lg mr-2">
              <button
                onClick={() => setViewMode('single')}
                className={`px-4 py-1.5 text-sm font-medium rounded-md transition-colors ${viewMode === 'single' ? 'bg-white shadow-sm text-blue-600' : 'text-gray-500 hover:text-gray-700'}`}
              >
                Single Image
              </button>
              <button
                onClick={() => setViewMode('global')}
                className={`px-4 py-1.5 text-sm font-medium rounded-md transition-colors ${viewMode === 'global' ? 'bg-white shadow-sm text-blue-600' : 'text-gray-500 hover:text-gray-700'}`}
              >
                Global Drift
              </button>
            </div>
            <button
              onClick={() => setShowPythonModal(true)}
              className="flex items-center px-3 py-2 bg-indigo-50 text-indigo-700 border border-indigo-200 rounded-md text-sm font-medium hover:bg-indigo-100 transition-colors"
              title="Download local Python script and execution instructions"
            >
              <Code2 className="w-4 h-4 mr-2" />
              Python Script (Local)
            </button>
            <a href="./manual.html" className="text-sm text-blue-700 underline">Manual ROI</a>
            {images.filter(img => img.status === 'done').length > 0 && (
              <button 
                onClick={exportBatchCSV}
                className="flex items-center px-3 py-2 bg-green-50 text-green-700 border border-green-200 rounded-md text-sm font-medium hover:bg-green-100 transition-colors"
              >
                <FileSpreadsheet className="w-4 h-4 mr-2" />
                Export Batch CSV
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1600px] w-full mx-auto p-6 flex gap-6 overflow-hidden">
        
        {/* Left Sidebar: Batch Management & Settings */}
        <div className="w-80 shrink-0 flex flex-col gap-6 overflow-y-auto pb-6 pr-2 custom-scrollbar">
          
          {/* Upload Area */}
          <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5">
            <label className="flex flex-col items-center justify-center w-full h-24 border-2 border-blue-300 border-dashed rounded-lg cursor-pointer bg-blue-50 hover:bg-blue-100 transition-colors">
              <div className="flex flex-col items-center justify-center">
                <ImagePlus className="w-6 h-6 mb-2 text-blue-500" />
                <p className="text-sm text-blue-700 font-medium">Add Images (Batch)</p>
              </div>
              <input type="file" className="hidden" accept="image/*" multiple onChange={handleImageUpload} />
            </label>
          </div>

          {/* Image Queue */}
          {images.length > 0 && (
            <div className="bg-white rounded-xl shadow-sm border border-gray-200 overflow-hidden flex flex-col max-h-[40vh]">
              <div className="px-4 py-3 border-b border-gray-200 bg-gray-50 flex justify-between items-center shrink-0">
                <h3 className="font-medium text-sm text-gray-700">Image Queue ({images.length})</h3>
                <button 
                  onClick={runBatchAnalysis}
                  disabled={isProcessingBatch || images.every(img => img.status === 'done')}
                  className="text-xs bg-blue-600 text-white px-2 py-1 rounded hover:bg-blue-700 disabled:opacity-50 flex items-center"
                >
                  {isProcessingBatch ? <RefreshCw className="w-3 h-3 mr-1 animate-spin" /> : <Layers className="w-3 h-3 mr-1" />}
                  Process All
                </button>
              </div>
              <div className="overflow-y-auto p-2 space-y-1">
                {images.map((img, idx) => (
                  <div 
                    key={img.id}
                    onClick={() => setActiveIndex(idx)}
                    className={`flex items-center justify-between p-2 rounded-md cursor-pointer transition-colors ${activeIndex === idx ? 'bg-blue-50 border border-blue-200' : 'hover:bg-gray-50 border border-transparent'}`}
                  >
                    <div className="flex items-center overflow-hidden">
                      <img src={img.src} className="w-8 h-8 object-cover rounded mr-3 shrink-0 border border-gray-200" alt="thumb" />
                      <span className="text-sm truncate max-w-[120px]" title={img.name}>{img.name}</span>
                    </div>
                    <div className="flex items-center shrink-0 ml-2">
                      {img.status === 'done' && <CheckCircle className="w-4 h-4 text-green-500" />}
                      {img.status === 'processing' && <RefreshCw className="w-4 h-4 text-blue-500 animate-spin" />}
                      {img.status === 'idle' && <Circle className="w-4 h-4 text-gray-300" />}
                      {img.status === 'error' && <AlertCircle className="w-4 h-4 text-red-500" />}
                      <button onClick={(e) => removeImage(img.id, e)} className="ml-2 text-gray-400 hover:text-red-500 text-lg leading-none">&times;</button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Settings Card */}
          <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5">
            <h2 className="text-sm font-medium mb-4 text-gray-700 uppercase tracking-wider">Engine Settings</h2>
            
            <div className="space-y-5">
              <div className="flex bg-gray-100 p-1 rounded-lg">
                <button
                  onClick={() => setUseSamBackend(false)}
                  className={`flex-1 flex items-center justify-center py-1.5 text-xs font-medium rounded-md transition-colors ${!useSamBackend ? 'bg-white shadow-sm text-blue-600' : 'text-gray-500 hover:text-gray-700'}`}
                >
                  <Cpu className="w-3 h-3 mr-1" /> Local
                </button>
                <button
                  onClick={() => setUseSamBackend(true)}
                  className={`flex-1 flex items-center justify-center py-1.5 text-xs font-medium rounded-md transition-colors ${useSamBackend ? 'bg-white shadow-sm text-blue-600' : 'text-gray-500 hover:text-gray-700'}`}
                >
                  <Server className="w-3 h-3 mr-1" /> SAM (AI)
                </button>
              </div>

              {useSamBackend ? (
                <div className="space-y-2 p-3 bg-blue-50 border border-blue-100 rounded-lg">
                  <label className="block text-xs font-medium text-blue-900">Colab API Endpoint</label>
                  <input 
                    type="text" 
                    placeholder="https://xxxx.ngrok.app"
                    value={apiUrl}
                    onChange={(e) => setApiUrl(e.target.value)}
                    className="w-full px-2 py-1.5 border border-blue-200 rounded text-xs focus:ring-blue-500 focus:border-blue-500"
                  />
                </div>
              ) : (
                <div className="space-y-4">
                  <div>
                    <div className="flex justify-between mb-1">
                      <label className="text-xs font-medium text-gray-700">Color Tolerance</label>
                      <span className="text-xs text-gray-500">{colorThreshold}°</span>
                    </div>
                    <input 
                      type="range" min="5" max="60" value={colorThreshold} 
                      onChange={(e) => setColorThreshold(Number(e.target.value))}
                      className="w-full h-1.5 bg-gray-200 rounded-lg appearance-none cursor-pointer"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between mb-1">
                      <label className="text-xs font-medium text-gray-700">Min Area</label>
                      <span className="text-xs text-gray-500">{minArea} px</span>
                    </div>
                    <input 
                      type="range" min="5" max="200" value={minArea} 
                      onChange={(e) => setMinArea(Number(e.target.value))}
                      className="w-full h-1.5 bg-gray-200 rounded-lg appearance-none cursor-pointer"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between mb-1">
                      <label className="text-xs font-medium text-gray-700">Min Circularity</label>
                      <span className="text-xs text-gray-500">{minCircularity.toFixed(2)}</span>
                    </div>
                    <input 
                      type="range" min="0" max="1" step="0.05" value={minCircularity} 
                      onChange={(e) => setMinCircularity(Number(e.target.value))}
                      className="w-full h-1.5 bg-gray-200 rounded-lg appearance-none cursor-pointer"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between mb-1">
                      <label className="text-xs font-medium text-gray-700">Droplet Boundary Crop</label>
                      <span className="text-xs text-gray-500">{Math.round((1 - circularMaskRatio) * 100)}%</span>
                    </div>
                    <input 
                      type="range" min="0.80" max="1.0" step="0.01" value={circularMaskRatio} 
                      onChange={(e) => setCircularMaskRatio(Number(e.target.value))}
                      className="w-full h-1.5 bg-gray-200 rounded-lg appearance-none cursor-pointer"
                    />
                  </div>
                  
                  <div className="pt-2 border-t border-gray-100 mt-2">
                    <label className="flex items-center space-x-2 cursor-pointer mb-3">
                      <input 
                        type="checkbox" 
                        checked={useKMeans} 
                        onChange={(e) => setUseKMeans(e.target.checked)}
                        className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                      />
                      <span className="text-xs font-medium text-gray-700 hover:text-gray-900 transition-colors">
                        Use K-Means Color Quantization (Fixes distinct blue/green regions)
                      </span>
                    </label>
                    
                    {useKMeans && (
                      <div className="pl-6 animate-in slide-in-from-top-2 duration-200">
                        <div className="flex justify-between mb-1">
                          <label className="text-xs font-medium text-gray-600">Expected Distinct Colors</label>
                          <span className="text-xs text-gray-500">{kClusters}</span>
                        </div>
                        <input 
                          type="range" min="2" max="12" step="1" value={kClusters} 
                          onChange={(e) => setKClusters(Number(e.target.value))}
                          className="w-full h-1.5 bg-gray-200 rounded-lg appearance-none cursor-pointer"
                        />
                      </div>
                    )}
                  </div>
                </div>
              )}

              <div className="pt-2 border-t border-gray-200">
                <div className="flex justify-between mb-1">
                  <label className="text-xs font-medium text-gray-700">Processed image scale (px/μm)</label>
                  <span className="text-xs text-gray-500">Demo scale: 2</span>
                </div>
                <input 
                  type="number" min="0.0001" step="any" value={pxPerUmInput} 
                  onChange={(e) => setPxPerUmInput(e.target.value)}
                  className="w-full px-2 py-1.5 border border-gray-200 rounded text-xs focus:ring-blue-500 focus:border-blue-500"
                />
              </div>

              <button 
                onClick={runAnalysisOnActive}
                disabled={!activeImage || activeImage.status === 'processing' || isProcessingBatch}
                className="w-full py-2 bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium rounded-lg transition-colors disabled:opacity-50 flex items-center justify-center"
              >
                {activeImage?.status === 'processing' ? (
                  <><RefreshCw className="w-4 h-4 mr-2 animate-spin" /> Processing...</>
                ) : (
                  <><BarChart2 className="w-4 h-4 mr-2" /> Analyze Current</>
                )}
              </button>
            </div>
          </div>
        </div>

        {/* Right Content Area: Results & Visualization */}
        <div className="flex-1 flex flex-col gap-6 overflow-y-auto pb-6 custom-scrollbar">
          {!activeImage && images.length === 0 ? (
            <div className="bg-white rounded-xl shadow-sm border border-gray-200 flex-1 flex flex-col items-center justify-center text-center p-12">
              <div className="bg-blue-50 p-6 rounded-full mb-6">
                <ImagePlus className="w-12 h-12 text-blue-400" />
              </div>
              <h2 className="text-2xl font-semibold text-gray-800 mb-2">No Images Uploaded</h2>
              <p className="text-gray-500 max-w-md mb-6">
                Upload one or multiple blue phase droplet images to begin batch processing and analysis.
              </p>
              <label className="cursor-pointer px-6 py-3 bg-blue-600 text-white rounded-lg font-medium hover:bg-blue-700 transition-colors shadow-sm">
                Select Images
                <input type="file" className="hidden" accept="image/*" multiple onChange={handleImageUpload} />
              </label>
            </div>
          ) : viewMode === 'global' ? (
            <div className="flex-1 flex flex-col gap-6">
              <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5">
                <h3 className="font-medium text-lg flex items-center mb-2">
                  <BarChart2 className="w-5 h-5 mr-2 text-blue-600" />
                  Global Drift Analysis (Across E7 Series)
                </h3>
                <p className="text-sm text-gray-500 mb-4">
                  Aggregated statistics across all processed images. The X-axis represents E7 concentration extracted from the filename.
                </p>
                {globalFeatures.length === 0 ? (
                  <div className="flex items-center justify-center h-64 text-gray-400">
                    Process some images first to see global trends.
                  </div>
                ) : (
                  <div className="grid grid-cols-2 gap-6">
                    {/* CIE Color Space Drift */}
                    <div className="bg-gray-50 rounded-lg p-4 border border-gray-100 flex flex-col">
                      <div className="flex justify-between items-center mb-4">
                        <h4 className="text-sm font-medium text-gray-800">CIE 1931 Color Space Scatter</h4>
                        <button 
                          onClick={() => exportChartAsSVG('cie-chart', `global_cie_drift`)}
                          className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium"
                        >
                          <Download className="w-3 h-3 mr-1" /> SVG
                        </button>
                      </div>
                      <div className="flex-1 min-h-[300px]" id="cie-chart">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 15 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                            <XAxis type="number" dataKey="cieX" name="CIE x" domain={[0, 0.8]} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'CIE x', position: 'insideBottom', offset: -15, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <XAxis xAxisId="top" orientation="top" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis type="number" dataKey="cieY" name="CIE y" domain={[0, 0.9]} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'CIE y', angle: -90, position: 'insideLeft', offset: 20, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis yAxisId="right" orientation="right" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <ZAxis type="number" dataKey="e7Count" range={[50, 100]} name="E7" />
                            <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                const data = payload[0].payload;
                                return (
                                  <div className="bg-white p-2 border border-gray-200 shadow-md rounded text-sm">
                                    <p className="font-medium">{data.imageName}</p>
                                    <p>E7: {data.e7Count}</p>
                                    <p>CIE: ({data.cieX.toFixed(3)}, {data.cieY.toFixed(3)})</p>
                                    <div className="w-full h-3 rounded mt-1" style={{ backgroundColor: data.color }}></div>
                                  </div>
                                );
                              }
                              return null;
                            }} />
                            <Scatter data={globalFeatures} name="Domains">
                              {globalFeatures.map((entry, index) => (
                                <Cell key={`cell-${index}`} fill={entry.color} fillOpacity={0.8} stroke="#000" strokeWidth={0.5} />
                              ))}
                            </Scatter>
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                    
                    {/* Hue Drift Scatter */}
                    <div className="bg-gray-50 rounded-lg p-4 border border-gray-100 flex flex-col">
                      <div className="flex justify-between items-center mb-4">
                        <h4 className="text-sm font-medium text-gray-800">Hue Drift vs E7 Concentration</h4>
                        <button 
                          onClick={() => exportChartAsSVG('hue-drift-chart', `global_hue_drift`)}
                          className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium"
                        >
                          <Download className="w-3 h-3 mr-1" /> SVG
                        </button>
                      </div>
                      <div className="flex-1 min-h-[300px]" id="hue-drift-chart">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 15 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                            <XAxis type="number" dataKey="e7Jitter" name="E7 Count" domain={['dataMin - 1', 'dataMax + 1']} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'E7 Concentration', position: 'insideBottom', offset: -15, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <XAxis xAxisId="top" orientation="top" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis type="number" dataKey="avgHue" name="Hue" domain={[0, 360]} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'Average Hue (°)', angle: -90, position: 'insideLeft', offset: 20, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis yAxisId="right" orientation="right" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <ZAxis type="number" dataKey="areaUm2" range={[20, 150]} name="Area" />
                            <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                const data = payload[0].payload;
                                return (
                                  <div className="bg-white p-2 border border-gray-200 shadow-md rounded text-sm">
                                    <p className="font-medium">{data.imageName}</p>
                                    <p>E7: {data.e7Count}</p>
                                    <p>Hue: {Math.round(data.avgHue)}°</p>
                                    <div className="w-full h-3 rounded mt-1" style={{ backgroundColor: data.color }}></div>
                                  </div>
                                );
                              }
                              return null;
                            }} />
                            <Scatter data={globalFeatures} name="Domains">
                              {globalFeatures.map((entry, index) => (
                                <Cell key={`cell-${index}`} fill={entry.color} fillOpacity={0.8} stroke="#000" strokeWidth={0.5} />
                              ))}
                            </Scatter>
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <>
              {/* Image Previews */}
              {activeImage && (
                <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5">
                  <div className="flex justify-between items-center mb-4">
                    <h3 className="font-medium text-lg flex items-center">
                      <ImageIcon className="w-5 h-5 mr-2 text-blue-600" />
                      {activeImage.name}
                    </h3>
                    {activeImage.status === 'done' && (
                      <span className="px-3 py-1 bg-green-100 text-green-800 text-xs font-medium rounded-full flex items-center">
                        <CheckCircle className="w-3 h-3 mr-1" /> Analysis Complete
                      </span>
                    )}
                  </div>
                  
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <div className="flex justify-between items-center mb-2">
                        <p className="text-xs font-medium text-gray-500 uppercase tracking-wider">Original Image</p>
                        <a 
                          href={activeImage.src} 
                          download={`original_${activeImage.name}`}
                          className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium cursor-pointer"
                        >
                          <Download className="w-3 h-3 mr-1" /> Image
                        </a>
                      </div>
                      <div className="bg-black rounded-lg overflow-hidden flex justify-center items-center h-[300px]">
                        <img src={activeImage.src} alt="Original" className="max-w-full max-h-full object-contain" />
                      </div>
                    </div>
                    <div>
                      <div className="flex justify-between items-center mb-2">
                        <p className="text-xs font-medium text-gray-500 uppercase tracking-wider">Segmented Domains</p>
                        {activeImage.segmentedSrc && (
                          <a 
                            href={activeImage.segmentedSrc} 
                            download={`segmented_${activeImage.name}`}
                            className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium cursor-pointer"
                          >
                            <Download className="w-3 h-3 mr-1" /> Image
                          </a>
                        )}
                      </div>
                      <div className="bg-black rounded-lg overflow-hidden flex justify-center items-center h-[300px] relative">
                        {activeImage.segmentedSrc ? (
                          <img src={activeImage.segmentedSrc} alt="Segmented" className="max-w-full max-h-full object-contain" />
                        ) : (
                          <div className="text-gray-500 text-sm flex flex-col items-center">
                            {activeImage.status === 'processing' ? (
                              <><RefreshCw className="w-6 h-6 mb-2 animate-spin text-blue-500" /> Processing...</>
                            ) : (
                              "Run analysis to view mask"
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Results Section */}
              {activeImage && activeImage.status === 'done' && activeImage.features && (
                <>
                  {/* Stats & Export Row */}
                  <div className="flex justify-between items-center bg-white rounded-xl shadow-sm border border-gray-200 p-5">
                    <div className="flex space-x-8">
                      <div>
                        <p className="text-xs font-medium text-gray-500 mb-1 uppercase tracking-wider">Total Domains</p>
                        <p className="text-2xl font-semibold text-gray-900">{activeImage.features.length}</p>
                      </div>
                      <div>
                        <p className="text-xs font-medium text-gray-500 mb-1 uppercase tracking-wider">Avg Area</p>
                        <p className="text-2xl font-semibold text-gray-900">
                          {Math.round(displayFeatures.reduce((acc, f) => acc + f.areaUm2, 0) / displayFeatures.length)} <span className="text-sm font-normal text-gray-500">μm²</span>
                        </p>
                      </div>
                      <div>
                        <p className="text-xs font-medium text-gray-500 mb-1 uppercase tracking-wider">Avg Circularity</p>
                        <p className="text-2xl font-semibold text-gray-900">
                          {(displayFeatures.reduce((acc, f) => acc + (f.circularity || 0), 0) / displayFeatures.length).toFixed(2)}
                        </p>
                      </div>
                    </div>
                    
                    <button 
                      onClick={() => exportCSV(activeImage)}
                      className="flex items-center px-4 py-2 bg-white border border-gray-300 rounded-md text-sm font-medium text-gray-700 hover:bg-gray-50 shadow-sm transition-colors"
                    >
                      <Download className="w-4 h-4 mr-2" />
                      Export Data (CSV)
                    </button>
                  </div>

                  {/* Charts Grid */}
                  <div className="grid grid-cols-2 gap-6">
                    {/* Bubble Chart */}
                    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 flex flex-col">
                      <div className="flex justify-between items-center mb-4">
                        <h3 className="text-base font-medium text-gray-800">Bubble: Hue vs Area</h3>
                        <button 
                          onClick={() => exportChartAsSVG('bubble-chart', `${activeImage.name}_bubble`)}
                          className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium"
                          title="Export as SVG for publications"
                        >
                          <Download className="w-3 h-3 mr-1" /> SVG
                        </button>
                      </div>
                      <div className="flex-1 min-h-[300px]" id="bubble-chart">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 15 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                            <XAxis type="number" dataKey="avgHue" name="Hue" unit="°" domain={[0, 360]} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'Color Hue (0-360°)', position: 'insideBottom', offset: -15, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <XAxis xAxisId="top" orientation="top" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis type="number" dataKey="areaUm2" name="Area" unit=" μm²" tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'Domain Area (μm²)', angle: -90, position: 'insideLeft', offset: 20, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis yAxisId="right" orientation="right" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <ZAxis type="number" dataKey="areaUm2" range={[20, 400]} name="Area" />
                            <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                const data = payload[0].payload;
                                return (
                                  <div className="bg-white p-2 border border-gray-200 shadow-md rounded text-sm">
                                    <div className="flex items-center mb-1">
                                      <div className="w-3 h-3 rounded-full mr-2 border border-gray-200" style={{ backgroundColor: data.color }}></div>
                                      <span className="font-medium">ID: {data.id}</span>
                                    </div>
                                    <p>Area: {data.areaUm2.toFixed(2)} μm²</p>
                                    <p>Hue: {Math.round(data.avgHue)}°</p>
                                    <p>Circularity: {(data.circularity || 0).toFixed(2)}</p>
                                  </div>
                                );
                              }
                              return null;
                            }} />
                            <Scatter data={displayFeatures} name="Domains">
                              {displayFeatures.map((entry, index) => (
                                <Cell key={`cell-${index}`} fill={entry.color} fillOpacity={0.7} stroke="#000" strokeWidth={0.5} />
                              ))}
                            </Scatter>
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    {/* Swarm/Violin Plot */}
                    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 flex flex-col">
                      <div className="flex justify-between items-center mb-4">
                        <h3 className="text-base font-medium text-gray-800">Violin: Size by Color</h3>
                        <button 
                          onClick={() => exportChartAsSVG('violin-chart', `${activeImage.name}_violin`)}
                          className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium"
                          title="Export as SVG for publications"
                        >
                          <Download className="w-3 h-3 mr-1" /> SVG
                        </button>
                      </div>
                      <div className="flex-1 min-h-[300px]" id="violin-chart">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 15 }}>
                            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e7eb" />
                            <XAxis 
                              type="number" 
                              dataKey="categoryJitter" 
                              domain={[-0.5, 4.5]} 
                              ticks={[0, 1, 2, 3, 4]} 
                              tickFormatter={(val) => ['Red', 'Yellow', 'Green', 'Blue', 'Other'][val] || ''}
                              tick={{ fill: '#000', fontSize: 14 }} 
                              axisLine={{stroke: '#000', strokeWidth: 1.5}} 
                              tickLine={{stroke: '#000', strokeWidth: 1.5}}
                            />
                            <XAxis xAxisId="top" orientation="top" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis type="number" dataKey="areaUm2" name="Area" unit=" μm²" tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'Domain Area (μm²)', angle: -90, position: 'insideLeft', offset: 20, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <YAxis yAxisId="right" orientation="right" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                            <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                const data = payload[0].payload;
                                return (
                                  <div className="bg-white p-2 border border-gray-200 shadow-md rounded text-sm">
                                    <div className="flex items-center mb-1">
                                      <div className="w-3 h-3 rounded-full mr-2 border border-gray-200" style={{ backgroundColor: data.color }}></div>
                                      <span className="font-medium">{data.colorCategory || 'Other'}</span>
                                    </div>
                                    <p>Area: {data.areaUm2.toFixed(2)} μm²</p>
                                  </div>
                                );
                              }
                              return null;
                            }} />
                            <Scatter data={displayFeatures} name="Domains">
                              {displayFeatures.map((entry, index) => (
                                <Cell key={`cell-${index}`} fill={entry.color} fillOpacity={0.6} stroke="#000" strokeWidth={0.5} />
                              ))}
                            </Scatter>
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                    
                    {/* Spatial Distribution */}
                    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 flex flex-col col-span-2">
                      <div className="flex justify-between items-center mb-4">
                        <h3 className="text-base font-medium text-gray-800">Spatial Distribution</h3>
                        <button 
                          onClick={() => exportChartAsSVG('spatial-chart', `${activeImage.name}_spatial`)}
                          className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium"
                          title="Export as SVG for publications"
                        >
                          <Download className="w-3 h-3 mr-1" /> SVG
                        </button>
                      </div>
                      <div className="flex-1 min-h-[400px] flex justify-center items-center" id="spatial-chart">
                        <div className="w-full max-w-[500px] aspect-square">
                          <ResponsiveContainer width="100%" height="100%">
                            <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 15 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                              <XAxis type="number" dataKey="centerX" name="X" domain={[0, activeImage?.width || 1000]} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'X Coordinate (px)', position: 'insideBottom', offset: -15, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                              <XAxis xAxisId="top" orientation="top" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                              <YAxis type="number" dataKey="centerY" name="Y" domain={[0, activeImage?.height || 1000]} reversed={true} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'Y Coordinate (px)', angle: -90, position: 'insideLeft', offset: 20, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                              <YAxis yAxisId="right" orientation="right" type="number" reversed={true} hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                              <ZAxis type="number" dataKey="areaUm2" range={[10, 300]} />
                              <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                                if (active && payload && payload.length) {
                                  const data = payload[0].payload;
                                  return (
                                    <div className="bg-white p-2 border border-gray-200 shadow-md rounded text-sm">
                                      <div className="flex items-center mb-1">
                                        <div className="w-3 h-3 rounded-full mr-2 border border-gray-200" style={{ backgroundColor: data.color }}></div>
                                        <span className="font-medium">ID: {data.id}</span>
                                      </div>
                                      <p>Pos: ({Math.round(data.centerX)}, {Math.round(data.centerY)})</p>
                                      <p>Area: {data.areaUm2.toFixed(2)} μm²</p>
                                    </div>
                                  );
                                }
                                return null;
                              }} />
                              <Scatter data={displayFeatures} name="Domains">
                                {displayFeatures.map((entry, index) => (
                                  <Cell key={`cell-${index}`} fill={entry.color} fillOpacity={0.8} stroke="#000" strokeWidth={0.5} />
                                ))}
                              </Scatter>
                            </ScatterChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    </div>
                  </div>
                  
                  {globalFeatures.length > 0 && globalFeatures.some(f => f.e7Count > 0) && (
                    <div className="mt-8 border-t border-gray-200 pt-8">
                      <div className="flex items-center justify-between mb-6">
                        <div>
                          <h2 className="text-xl font-bold text-gray-900">Batch Trend Analysis</h2>
                          <p className="text-sm text-gray-500 mt-1">
                            Systematic color shift analysis across all processed images. The CIE proxy plots a* vs b* space representing Hue and Saturation.
                          </p>
                        </div>
                      </div>

                      <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 flex flex-col mb-6">
                        <div className="flex justify-between items-center mb-4">
                          <h3 className="text-base font-medium text-gray-800">CIE Color Space Distribution vs E7 Count</h3>
                          <button 
                            onClick={() => exportChartAsSVG('cie-trend-chart', 'cie_trend')}
                            className="text-xs flex items-center text-blue-600 hover:text-blue-800 font-medium"
                          >
                            <Download className="w-3 h-3 mr-1" /> SVG
                          </button>
                        </div>
                        <div className="flex-1 min-h-[500px] flex justify-center items-center" id="cie-trend-chart">
                          <div className="w-full max-w-[600px] aspect-square">
                            <ResponsiveContainer width="100%" height="100%">
                              <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                                <XAxis type="number" dataKey="aStar" name="a*" domain={[-100, 100]} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'a* (Green → Red)', position: 'insideBottom', offset: -15, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                                <XAxis xAxisId="top" orientation="top" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                                <YAxis type="number" dataKey="bStar" name="b*" domain={[-100, 100]} tick={{ fill: '#000', fontSize: 14 }} label={{ value: 'b* (Blue → Yellow)', angle: -90, position: 'insideLeft', offset: 25, fill: '#000', fontSize: 16, fontWeight: 500 }} axisLine={{stroke: '#000', strokeWidth: 1.5}} tickLine={{stroke: '#000', strokeWidth: 1.5}} />
                                <YAxis yAxisId="right" orientation="right" type="number" hide={false} tick={false} axisLine={{stroke: '#000', strokeWidth: 1.5}} />
                                <ZAxis type="number" dataKey="e7Count" range={[10, 200]} />
                                <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                                  if (active && payload && payload.length) {
                                    const data = payload[0].payload;
                                    return (
                                      <div className="bg-white p-2 border border-gray-200 shadow-md rounded text-sm">
                                        <div className="flex items-center mb-1">
                                          <div className="w-3 h-3 rounded-full mr-2 border border-gray-200" style={{ backgroundColor: data.color }}></div>
                                          <span className="font-medium">{data.imageName} (E7: {data.e7Count})</span>
                                        </div>
                                        <p>Area: {data.areaUm2.toFixed(2)} μm²</p>
                                      </div>
                                    );
                                  }
                                  return null;
                                }} />
                                <Scatter data={globalFeatures} name="Domains">
                                  {globalFeatures.map((entry, index) => (
                                    <Cell key={`cell-${index}`} fill={entry.color} fillOpacity={0.8} stroke="#000" strokeWidth={0.5} />
                                  ))}
                                </Scatter>
                              </ScatterChart>
                            </ResponsiveContainer>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </div>
      </main>

      {/* Python Local Run Modal */}
      {showPythonModal && (
        <div className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto shadow-2xl border border-gray-100 flex flex-col">
            <div className="px-6 py-4 border-b border-gray-200 flex items-center justify-between bg-gray-50 rounded-t-2xl">
              <div className="flex items-center space-x-2">
                <div className="p-2 bg-indigo-100 text-indigo-700 rounded-lg">
                  <Code2 className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="font-semibold text-gray-900">Python 本地离线处理脚本 (droplet_analyzer.py)</h3>
                  <p className="text-xs text-gray-500">与网页端 1:1 完全对齐的算法实现，支持本地海量显微图像批处理</p>
                </div>
              </div>
              <button 
                onClick={() => setShowPythonModal(false)}
                className="text-gray-400 hover:text-gray-600 text-2xl font-light leading-none"
              >
                &times;
              </button>
            </div>

            <div className="p-6 space-y-5 text-sm">
              <div className="flex items-center justify-between p-4 bg-indigo-50 border border-indigo-100 rounded-xl">
                <div>
                  <div className="font-medium text-indigo-900">下载完整 Python 脚本文件</div>
                  <div className="text-xs text-indigo-700 mt-0.5">包含完整 K-Means、连通域生长、CIE 色度学及学术期刊绘图逻辑</div>
                </div>
                <button
                  onClick={downloadPythonScript}
                  className="px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white font-medium rounded-lg text-xs flex items-center shadow-sm transition-colors"
                >
                  <Download className="w-4 h-4 mr-1.5" />
                  下载 droplet_analyzer.py
                </button>
              </div>

              <div>
                <h4 className="font-semibold text-gray-800 mb-2">1. 安装依赖环境</h4>
                <div className="bg-gray-900 text-gray-100 p-3 rounded-lg font-mono text-xs overflow-x-auto">
                  pip install numpy opencv-python matplotlib pillow pandas
                </div>
              </div>

              <div>
                <h4 className="font-semibold text-gray-800 mb-2">2. 运行分析命令</h4>
                <p className="text-xs text-gray-600 mb-2">支持单张图像或整个图像文件夹（自动从文件名识别诸如 <code>10E7_sample.png</code> 的 E7 浓度值）：</p>
                <div className="space-y-2">
                  <div className="bg-gray-900 text-gray-100 p-3 rounded-lg font-mono text-xs overflow-x-auto">
                    <span className="text-gray-400"># 批量处理整个文件夹并生成期刊 300 DPI 图表</span><br/>
                    python droplet_analyzer.py -i ./images_folder/ -o ./output --plots --px-per-um {pxPerUm}
                  </div>
                  <div className="bg-gray-900 text-gray-100 p-3 rounded-lg font-mono text-xs overflow-x-auto">
                    <span className="text-gray-400"># 处理单张图像</span><br/>
                    python droplet_analyzer.py -i ./sample_10E7.png -o ./output --plots
                  </div>
                </div>
              </div>

              <div>
                <h4 className="font-semibold text-gray-800 mb-2">3. 输出成果</h4>
                <ul className="list-disc pl-5 space-y-1 text-xs text-gray-600">
                  <li><strong className="text-gray-800">*_segmented.png</strong>: 边界白线勾勒 + 畴内均值填色的分割结果图</li>
                  <li><strong className="text-gray-800">*_domains.csv</strong>: 包含面积(px/μm²)、周长、圆度、HSV、CIE xy、a*、b* 等参数表</li>
                  <li><strong className="text-gray-800">batch_analysis_results.csv</strong>: 所有图像汇总的总览数据表</li>
                  <li><strong className="text-gray-800">batch_cie_drift_plot.png</strong>: 对应学术期刊规范的 a*-b* 颜色空间漂移散点图</li>
                </ul>
              </div>
            </div>

            <div className="px-6 py-3 bg-gray-50 border-t border-gray-200 flex justify-end rounded-b-2xl">
              <button
                onClick={() => setShowPythonModal(false)}
                className="px-4 py-2 bg-gray-200 hover:bg-gray-300 text-gray-700 font-medium rounded-lg text-xs transition-colors"
              >
                关闭
              </button>
            </div>
          </div>
        </div>
      )}
      
      {/* Global styles for custom scrollbar to keep UI clean */}
      <style dangerouslySetInnerHTML={{__html: `
        .custom-scrollbar::-webkit-scrollbar { width: 6px; }
        .custom-scrollbar::-webkit-scrollbar-track { background: transparent; }
        .custom-scrollbar::-webkit-scrollbar-thumb { background-color: #cbd5e1; border-radius: 10px; }
        .custom-scrollbar::-webkit-scrollbar-thumb:hover { background-color: #94a3b8; }
      `}} />
    </div>
  );
}
