# BPLC Droplet Studio

Explore coloured textures in polarised-light images of blue-phase liquid-crystal droplets. Compare the original image with a segmentation, inspect the size and colour of individual regions, and export measurements for further analysis. This repository packages two interfaces originally developed in Google AI Studio, plus the standalone Python analyser from the batch export.

![Synthetic input and output of the Python analyser](docs/analysis-preview.png)

## Run the browser app

With Node.js 22.12 or later, run these commands in the repository directory.

```sh
npm ci
npm run dev
```

Open the local address printed by Vite. Choose **Add Images (Batch)**, select [the synthetic droplet](examples/synthetic_0E7.png) and click **Analyze Current**. **Process All** analyses a queue. **Export Batch CSV** saves one row per retained region, including image name, pixel area, calibrated area, perimeter, circularity and colour.

- **Batch analyser** applies a centred circular mask and excludes dark pixels. The default browser method grows connected regions by RGB distance from a seed. Optional k-means groups colours before connected-component extraction. Area and circularity filters are adjustable.
- **Manual ROI** opens the original single-image interface. Drag from the centre of a droplet to its edge, then click **Analyze Selected Droplet**. The plots show counts and size distributions by colour in displayed-image pixels.
- **Python Script (Local)** downloads the Python source included below. Local browser processing needs no key or server. The optional remote mode sends the selected image to the analysis endpoint you enter and requires a separately operated compatible service.

## Run the Python analyser

Using Python 3.12 in the repository directory:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python droplet_analyzer.py -i examples/synthetic_0E7.png -o results --px-per-um 2 --plots
```

Pass a folder to `-i` to process a batch. The Python CLI defaults to OpenCV k-means. Use `--no-kmeans` for the RGB region-growing method. `--help` lists thresholds and mask settings. Outputs include a segmented PNG and, for accepted regions, per-image and pooled CSV files. The optional plots summarise colour and area.

## Reading the measurements

The sample is a generated colour mosaic in a circular mask. The example scale of **2 px/µm** is illustrative. For real images enter the scale measured from your microscope or scale bar. The browser batch view resizes inputs wider than 1024 px. Enter calibration in **processed-image** pixels per micrometre (original calibration × processed width / original width). Apply one batch calibration only to images with the same processed scale. The Python CLI uses source-image pixels. The manual view works at up to 600 px wide.

The batch analyser expects a centred droplet. Inspect the overlay for merged or fragmented regions. Image-derived colour coordinates depend on the camera and illumination. The hue–saturation projection labelled a*/b* is an HSV proxy. Random initialisation, processing resolution and implementation differ across methods and can change region counts.

## Companion project

[Droplet Texture Analysis](https://github.com/estellaqia/droplet-texture-analysis) detects the droplet boundary and groups SLIC superpixels using local colour and boundary strength.
