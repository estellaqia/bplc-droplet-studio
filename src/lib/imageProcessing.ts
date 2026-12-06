export interface DomainFeature {
  id: number;
  area: number;
  perimeter: number;
  circularity: number;
  avgHue: number;
  avgSaturation: number;
  avgValue: number;
  cieX: number;
  cieY: number;
  color: string;
  colorCategory: string;
  centerX: number;
  centerY: number;
}

// Convert RGB to CIE 1931 xy
export function rgbToCieXy(r: number, g: number, b: number): [number, number] {
  let rs = r / 255.0;
  let gs = g / 255.0;
  let bs = b / 255.0;

  rs = rs > 0.04045 ? Math.pow(((rs + 0.055) / 1.055), 2.4) : (rs / 12.92);
  gs = gs > 0.04045 ? Math.pow(((gs + 0.055) / 1.055), 2.4) : (gs / 12.92);
  bs = bs > 0.04045 ? Math.pow(((bs + 0.055) / 1.055), 2.4) : (bs / 12.92);

  const x = rs * 0.4124564 + gs * 0.3575761 + bs * 0.1804375;
  const y = rs * 0.2126729 + gs * 0.7151522 + bs * 0.0721750;
  const z = rs * 0.0193339 + gs * 0.1191920 + bs * 0.9503041;

  const sum = x + y + z;
  if (sum === 0) return [0.3127, 0.3290]; // white point D65
  
  return [x / sum, y / sum];
}

// Convert RGB to HSV
export function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  let h = 0, s = 0, v = max;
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

// Convert HSV to RGB
export function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  let r = 0, g = 0, b = 0;
  h /= 360; s /= 100; v /= 100;
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    case 5: r = v; g = p; b = q; break;
  }
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

export async function processImage(
  imageData: ImageData,
  colorThreshold: number = 30,
  minArea: number = 10,
  minCircularity: number = 0.2,
  circularMaskRatio: number = 0.96, // To remove outer droplet boundary
  useKMeans: boolean = true,        // Toggle ML clustering
  kClusters: number = 5             // Number of color clusters
): Promise<{ features: DomainFeature[], segmentedImageData: ImageData }> {
  const { width, height, data } = imageData;
  const pixelCount = width * height;
  
  // 0. Circular mask setup to remove the dark droplet boundary edge
  const centerX = width / 2;
  const centerY = height / 2;
  const maxRadius = Math.min(centerX, centerY) * circularMaskRatio;
  const maxRadiusSq = maxRadius * maxRadius;

  // 1. Create a mask for the droplet
  const mask = new Uint8Array(pixelCount);
  const hsvData = new Float32Array(pixelCount * 3);
  
  for (let i = 0; i < pixelCount; i++) {
    const x = i % width;
    const y = Math.floor(i / width);
    const distSq = (x - centerX) * (x - centerX) + (y - centerY) * (y - centerY);
    
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    
    const [h, s, v] = rgbToHsv(r, g, b);
    hsvData[i * 3] = h;
    hsvData[i * 3 + 1] = s;
    hsvData[i * 3 + 2] = v;
    
    // Ignore outside circular mask OR very dark background (often seen at droplet edges)
    if (distSq <= maxRadiusSq && v > 20) {
      mask[i] = 1;
    }
  }

  // Optional: K-Means ML clustering for initial color quantization
  const clusteredLabels = new Int32Array(pixelCount).fill(-1);
  if (useKMeans) {
    // 1. Find ML centroids using a random subset of valid pixels (for speed)
    const validPixels: number[] = [];
    for (let i = 0; i < pixelCount; i++) if (mask[i] === 1) validPixels.push(i);
    
    if (validPixels.length > 0) {
      // Init centroids randomly from valid pixels
      const centroids: [number, number, number][] = [];
      for (let k = 0; k < kClusters; k++) {
        const randIdx = validPixels[Math.floor(Math.random() * validPixels.length)];
        centroids.push([data[randIdx * 4], data[randIdx * 4 + 1], data[randIdx * 4 + 2]]);
      }
      
      // K-Means iterations
      for (let iter = 0; iter < 5; iter++) { // 5 iterations is usually enough for colors
        const clusterSums = Array(kClusters).fill(0).map(() => [0, 0, 0, 0]); // r, g, b, count
        
        for (let i = 0; i < validPixels.length; i+=4) { // Subsample for speed during iteration
          const pIdx = validPixels[i];
          const r = data[pIdx * 4];
          const g = data[pIdx * 4 + 1];
          const b = data[pIdx * 4 + 2];
          
          let minD = Infinity;
          let bestK = 0;
          for (let k = 0; k < kClusters; k++) {
            const dr = r - centroids[k][0];
            const dg = g - centroids[k][1];
            const db = b - centroids[k][2];
            const dSq = dr*dr + dg*dg + db*db;
            if (dSq < minD) {
              minD = dSq;
              bestK = k;
            }
          }
          
          clusterSums[bestK][0] += r;
          clusterSums[bestK][1] += g;
          clusterSums[bestK][2] += b;
          clusterSums[bestK][3] += 1;
        }
        
        // Update centroids
        for (let k = 0; k < kClusters; k++) {
          if (clusterSums[k][3] > 0) {
            centroids[k][0] = clusterSums[k][0] / clusterSums[k][3];
            centroids[k][1] = clusterSums[k][1] / clusterSums[k][3];
            centroids[k][2] = clusterSums[k][2] / clusterSums[k][3];
          }
        }
      }
      
      // Assign all pixels to final ML clusters
      for (let i = 0; i < pixelCount; i++) {
        if (mask[i] === 1) {
          const r = data[i * 4];
          const g = data[i * 4 + 1];
          const b = data[i * 4 + 2];
          let minD = Infinity;
          let bestK = 0;
          for (let k = 0; k < kClusters; k++) {
            const dr = r - centroids[k][0];
            const dg = g - centroids[k][1];
            const db = b - centroids[k][2];
            const dSq = dr*dr + dg*dg + db*db;
            if (dSq < minD) {
              minD = dSq;
              bestK = k;
            }
          }
          clusteredLabels[i] = bestK;
        }
      }
    }
  }
  
  // 2. Connected Component Labeling based on color similarity
  const labels = new Int32Array(pixelCount).fill(-1);
  let currentLabel = 0;
  
  const features: DomainFeature[] = [];
  
  // To avoid deep recursion, use an iterative approach with a stack
  const stack: number[] = [];
  
  for (let i = 0; i < pixelCount; i++) {
    if (mask[i] === 1 && labels[i] === -1) {
      // Start a new component
      stack.push(i);
      labels[i] = currentLabel;
      
      let area = 0;
      let sumH = 0;
      let sumS = 0;
      let sumV = 0;
      let sumX = 0;
      let sumY = 0;
      
      const componentPixels: number[] = [];
      const startR = data[i * 4];
      const startG = data[i * 4 + 1];
      const startB = data[i * 4 + 2];
      
      while (stack.length > 0) {
        const curr = stack.pop()!;
        area++;
        componentPixels.push(curr);
        
        const cy = Math.floor(curr / width);
        const cx = curr % width;
        
        sumH += hsvData[curr * 3];
        sumS += hsvData[curr * 3 + 1];
        sumV += hsvData[curr * 3 + 2];
        sumX += cx;
        sumY += cy;
        
        // Check 4 neighbors
        const neighbors = [
          curr - width, // top
          curr + width, // bottom
          curr - 1,     // left
          curr + 1      // right
        ];
        
        for (const n of neighbors) {
          if (n >= 0 && n < pixelCount && mask[n] === 1 && labels[n] === -1) {
            
            let shouldConnect = false;
            if (useKMeans) {
               // Use ML assigned clusters
               shouldConnect = clusteredLabels[curr] === clusteredLabels[n];
            } else {
               // Fallback: Check color similarity against region start color (Euclidean RGB distance)
               // This prevents gradual drift across a gradient
               const nR = data[n * 4];
               const nG = data[n * 4 + 1];
               const nB = data[n * 4 + 2];
               
               const dist = Math.sqrt((startR-nR)*(startR-nR) + (startG-nG)*(startG-nG) + (startB-nB)*(startB-nB));
               // colorThreshold is default 20. RGB dist can be up to 440. Multiplying threshold by a small factor to make it comparable to Hue differences.
               if (dist < colorThreshold * 1.5) shouldConnect = true;
            }
            
            if (shouldConnect) {
              labels[n] = currentLabel;
              stack.push(n);
            }
          }
        }
      }
      
      if (area >= minArea) {
        let perimeter = 0;
        for (let j = 0; j < componentPixels.length; j++) {
          const pIdx = componentPixels[j];
          const px = pIdx % width;
          const py = Math.floor(pIdx / width);
          let isBoundary = false;
          if (px === 0 || px === width - 1 || py === 0 || py === height - 1) {
            isBoundary = true;
          } else {
            if (labels[pIdx - 1] !== currentLabel || 
                labels[pIdx + 1] !== currentLabel || 
                labels[pIdx - width] !== currentLabel || 
                labels[pIdx + width] !== currentLabel) {
              isBoundary = true;
            }
          }
          if (isBoundary) perimeter++;
        }
        
        const circularity = perimeter > 0 ? (4 * Math.PI * area) / (perimeter * perimeter) : 0;
        
        if (circularity >= minCircularity) {
          const avgH = sumH / area;
          const avgS = sumS / area;
          const avgV = sumV / area;
          const [r, g, b] = hsvToRgb(avgH, avgS, avgV);
          const [cieX, cieY] = rgbToCieXy(r, g, b);
          
          let colorCategory = 'Other';
          if (avgH >= 330 || avgH < 30) colorCategory = 'Red';
          else if (avgH >= 30 && avgH < 90) colorCategory = 'Yellow';
          else if (avgH >= 90 && avgH < 170) colorCategory = 'Green';
          else if (avgH >= 170 && avgH < 270) colorCategory = 'Blue';
          
          features.push({
            id: currentLabel,
            area,
            perimeter,
            circularity,
            avgHue: avgH,
            avgSaturation: avgS,
            avgValue: avgV,
            cieX,
            cieY,
            color: `rgb(${r},${g},${b})`,
            colorCategory,
            centerX: sumX / area,
            centerY: sumY / area
          });
        }
        currentLabel++;
      } else {
        // If too small, we could reset labels, but for simplicity we just ignore it in features
        // and let it be part of a "junk" label.
        currentLabel++;
      }
    }
  }
  
  // 3. Create segmented image visualization
  const segmentedData = new Uint8ClampedArray(pixelCount * 4);
  
  // Map labels to feature colors
  const labelToColor = new Map<number, [number, number, number]>();
  for (const f of features) {
    const [r, g, b] = hsvToRgb(f.avgHue, f.avgSaturation, f.avgValue);
    labelToColor.set(f.id, [r, g, b]);
  }
  
  for (let i = 0; i < pixelCount; i++) {
    const label = labels[i];
    if (label !== -1 && labelToColor.has(label)) {
      const [r, g, b] = labelToColor.get(label)!;
      // Draw boundaries
      let isBoundary = false;
      const cy = Math.floor(i / width);
      const cx = i % width;
      
      if (cx > 0 && labels[i - 1] !== label) isBoundary = true;
      if (cx < width - 1 && labels[i + 1] !== label) isBoundary = true;
      if (cy > 0 && labels[i - width] !== label) isBoundary = true;
      if (cy < height - 1 && labels[i + width] !== label) isBoundary = true;
      
      if (isBoundary) {
        segmentedData[i * 4] = 255;
        segmentedData[i * 4 + 1] = 255;
        segmentedData[i * 4 + 2] = 255;
        segmentedData[i * 4 + 3] = 255;
      } else {
        segmentedData[i * 4] = r;
        segmentedData[i * 4 + 1] = g;
        segmentedData[i * 4 + 2] = b;
        segmentedData[i * 4 + 3] = 255; // Alpha
      }
    } else {
      // Background or ignored small regions
      segmentedData[i * 4] = 0;
      segmentedData[i * 4 + 1] = 0;
      segmentedData[i * 4 + 2] = 0;
      segmentedData[i * 4 + 3] = 255;
    }
  }
  
  return {
    features,
    segmentedImageData: new ImageData(segmentedData, width, height)
  };
}
