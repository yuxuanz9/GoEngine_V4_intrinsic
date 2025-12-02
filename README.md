V4-INTRINSIC: Intrinsic Image → CNN Features → V4 Response Prediction

A computational model of reflectance vs shading encoding in macaque V4
Author: Yuxuan Zhu (CMU MSCB)

———————————————————————————————————————————————————————————————————————————————

🔍 Overview

This project studies whether macaque V4 neural responses can be predicted from  
**intrinsic image features**: **reflectance** and **shading**.

We:

1. Decompose natural images into **reflect** and **shading** using a multi-scale Retinex-like model (Go).
2. Extract **hand-crafted features** from each intrinsic channel (Go).
3. Align features with two-photon V4 responses (MATLAB + CSV).
4. Train **ridge regression** models to predict V4 response from reflect/shading features (Go).
5. Run a full **parameter sweep** over regularization λ and summarize best λ per FOV (Go).
6. Visualize the results (Go + gonum/plot).
7. Build a **Shiny demo** to upload real images and run the full pipeline (Go + R).


———————————————————————————————————————————————————————————————————————————————

📁 Project Structure
V4-INTRINSIC/
│
├── README.md
│
├── data/
│   ├── stimuli.csv
│   ├── stimuli_images
│   └── stimuli_index.csv
│
├── features/
│   ├── feats_reflect.csv
│   ├── feats_shading.csv
│   ├── feats_reflect_z.csv
│   └── feats_shading_z.csv
│
├── models/
│   ├── MkC_reflect_model.json
│   └── MkC_shading_model.json
│
├── summary/
│   ├── summary_MkB_best.csv
│   ├── summary_MkC_best.csv
│
├── results/
│   ├── combined/
│   │   ├──big_diff_hist.png
│   │   ├──big_reflect_vs_shading_scatter.png
│   ├── mkB/
│   │   ├──results/mkB/big_MkB_bars.png
│   │   ├──results/mkB/lines_MkB.png
│   ├── mkC/
│   │   ├──results/mkC/big_MkC_bars.png
│   └── └──results/mkC/lines_MkC.png
│
├── go-engine/
│   ├── cmd/
│   │   ├── decompose/
│   │   ├── feat/
│   │   ├── zscorefeats/
│   │   ├── ridgefit/
│   │   ├── ridgepredict/
│   │   ├── ridgebatch/
│   │   └── plotsummary_pro/
│   └── internal/
│       ├── imutil
│       ├── intrinsic
│       └── metrics
│
├── shiny-app/
│   └── app.R
│
├── shiny_tmp/
│
├── test_images/
│
├── archive/   ← drafts
│
├── go.mod
└── go.sum

———————————————————————————————————————————————————————————————————————————————

🚀 Pipeline

1. Intrinsic Image Decomposition

go run ./go-engine/cmd/decompose \
  -indir data/stimuli_images \
  -out out \
  -sigmas 15,80,250 \
  -weights 0.33,0.33,0.34

Outputs:
	•	*_reflect.png
	•	*_shading.png

2. Feature Extraction (Go)

Extract basic statistics from reflect / shading images
(mean, std, gradient-based features, LBP histograms, etc.) using feat.

mkdir -p features

go run ./go-engine/cmd/feat \
  -indir out \
  -suffix "_reflect.png" \
  -out features/feats_reflect.csv

go run ./go-engine/cmd/feat \
  -indir out \
  -suffix "_shading.png" \
  -out features/feats_shading.csv

Outputs:
features/feats_reflect.csv
features/feats_shading.csv

3. Feature Normalization (Z-score)

go run ./go-engine/cmd/zscorefeats \
  -in features/feats_reflect.csv \
  -out features/feats_reflect_z.csv

go run ./go-engine/cmd/zscorefeats \
  -in features/feats_shading.csv \
  -out features/feats_shading_z.csv

4. Ridge Regression Training (best λ from grid search)

Example (MkC):
go run ./go-engine/cmd/ridgefit \
  -feats features/feats_reflect_z.csv \
  -stim data/stimuli.csv \
  -lambda 100 \
  -out models/MkC_reflect_model.json

5. Predict V4 Response for New Image

go run ./go-engine/cmd/ridgepredict \
  -model models/MkC_reflect_model.json \
  -feat shiny_tmp/feats_reflect_one.csv

6.Visualizations

go run ./go-engine/cmd/plotsummary_pro \
  -mkb summary/summary_mkB_best.csv \
  -mkc summary/summary_MkC_best.csv \
  -out_prefix results/

Generates:
	•	histograms
	•	scatter plots
	•	per-FOV line charts
	•	reflect–shading comparisons

7. Shiny Interactive Demo

shiny::runApp(".")

Features:
	•	Upload image → Retinex decomposition
	•	Extract CNN features (reflect/shading)
	•	Use ridge model to predict V4 responses
	•	Plot reflect vs shading contribution
	•	Download feature CSVs and prediction results

———————————————————————————————————————————————————————————————————————————————

📊 Key Scientific Findings
	•	V4 shows heterogeneous sensitivity to reflectance vs shading.
	•	MkB vs MkC animals show different patterns.
	•	Paired tests indicate weak population-level shading bias (MkC > MkB).
	•	Several FOVs are strong outliers, indicating domain specialization.
	•	VGG features + ridge regression capture real V4 variance patterns.

———————————————————————————————————————————————————————————————————————————————

🔧 Installation

Install Go: brew install go
Clone Repo: git clone https://github.com/<yourname>/V4-INTRINSIC
            cd V4-INTRINSIC
Install R packages: install.packages(c("shiny", "ggplot2", "png"))

———————————————————————————————————————————————————————————————————————————————

🌈 Figures

Place images in results/ and GitHub will auto-render:
results/scatter_reflect_vs_shading.png
results/big_diff_hist.png
results/lines_MkB.png
results/lines_MkC.png

———————————————————————————————————————————————————————————————————————————————

📦 Tech Stack
	•	Go (main computation backend)
	•	Shiny + R (interactive front-end)
	•	VGG-19 (PyTorch pretrained)
	•	OpenCV
	•	ggplot2
	•	Custom Go math utilities

———————————————————————————————————————————————————————————————————————————————

🧭 Future Work
	•	Add texture flow & surface normal cues
	•	Replace VGG with ResNet / ViT / DINOv2
	•	Add comparison vs neural manifold geometry
	•	Deploy as a web service

———————————————————————————————————————————————————————————————————————————————

📚 Citation (References)

[1]
Jiang, D., Wang, T., Tang, S., & Lee, T.-S.
Computational constraints underlying the emergence of functional domains in the topological map of macaque V4.
bioRxiv, 2024.11.30.626117 (2024).
https://doi.org/10.1101/2024.11.30.626117

[2]
Wang, T., Lee, T.-S., Yao, H., et al.
Large-scale calcium imaging reveals a systematic V4 map for encoding natural scenes.
Nature Communications, 15, 6401 (2024).
https://doi.org/10.1038/s41467-024-50821-z

[3] Neural Data (Dataset)
Two-photon calcium imaging dataset of macaque V4.
Zenodo: https://doi.org/10.5281/zenodo.10972034

[4]ChatGPT helps generating the framework of README.md file and some comments in v4-intrinsic/go-engine/cmd

———————————————————————————————————————————————————————————————————————————————

🎥 Code demonstration
