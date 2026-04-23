
# Deep Learning and Remote Sensing for Landslide Risk Prediction

A multimodal deep learning and remote sensing framework for landslide 
susceptibility prediction using Digital Elevation Model (DEM) , Soil moisture(SM), and Normalized Difference Vegetation Index (NDVI)  
— using weather-independent data sources that work through clouds and rain.

## Overview

Existing landslide detection methods rely on optical sensors that fail 
during cloudy and rainy conditions — exactly when landslides occur. 
LandSight addresses this by combining active radar imagery with passive 
microwave radiometry and deep learning to predict landslide risk in 
all weather conditions.
## Study Area

- **Region:** Northern Vietnam 
- **Event:** Major landslide event, August 5, 2023
- **Ground truth:** NASA Global Landslide Catalog (21,853 landslide pixels)


## Data Sources

| Modality | Source | Resolution | Description |
|----------|--------|------------|-------------|
| DEM | SRTM | 30m | Elevation, slope, aspect, curvature, TRI, TPI |
| SMAP | NASA SMAP | ~9km | 8 daily soil moisture timesteps (3-hourly aggregates) |
| NDVI | MODIS | 250m | 2 pre-event vegetation index timesteps |

All data acquired via NASA's `earthaccess` API.
## Models
 
### Random Forest Baseline
 
Tabular model using flattened features from all three modalities.
 
- **Features:** 6 terrain derivatives + averaged SMAP + averaged NDVI
- **Config:** `n_estimators=100`, `class_weight='balanced'`

### Gated Fusion Model
 
Three-branch deep learning architecture with learned per-sample modality weighting.
 
**Branch architectures:**
 
- **DEM CNN:** 3 conv blocks (32→64→128 filters, BatchNorm, ReLU, MaxPool) → Linear(2048→128) → 128-dim embedding
- **SMAP CNN-LSTM (light):** Conv2d(1→16) + BatchNorm → Dropout → LSTM(16→32, 1 layer) → Dropout → Linear(32→64) → 64-dim embedding
- **NDVI CNN-LSTM:** 2 conv blocks (1→16→32) → LSTM(32→64, 2 layers) → Linear(64→64) → 64-dim embedding
**Fusion mechanism:**
 
```
Three branch embeddings (DEM 128-dim, SMAP 64-dim, NDVI 64-dim)
        ↓
LayerNorm per modality (equalizes embedding scales)
        ↓
Concatenate → 256-dim
        ↓
Gate Network (256→64→3 + Softmax)
        ↓
Three gate weights: g_DEM, g_SMAP, g_NDVI (sum to 1.0)
        ↓
Scale each branch embedding by its gate weight
        ↓
Re-concatenate scaled embeddings → 256-dim
        ↓
Fusion MLP (256→128→64→1)
        ↓
Landslide Probability
```
 
**Training setup:**
 
- Loss: BCEWithLogitsLoss with pos_weight=28.25
- Optimizer: Adam, lr=1e-3
- Scheduler: ReduceLROnPlateau 
- Early stopping: patience=15
- Batch size: 128


## Results

### Test Set Performance (Land Cover Class 8 — Unseen Geography)

 Model | ROC-AUC | Precision (t=0.3) | Recall (t=0.3) | F1 (t=0.3) |
|-------|---------|-------------------|----------------|------------|
| Random Forest | 0.95| 0.79 | 0.49 | 0.60 |
| Gated Fusion | 0.97 | 0.96 | 0.83 | 0.89 |

### Key Finding — Learned Modality Contributions
 
The gate network automatically discovered the physical mechanism of landslide prediction:
 
| Sample Type | DEM (Terrain) | SMAP (Moisture) | NDVI (Vegetation) |
|-------------|---------------|-----------------|-------------------|
| Non-landslide | **0.946** | 0.015 | 0.039 |
| Landslide | 0.148 | **0.740** | 0.112 |
 
- **Safe locations:** Model relies on terrain (94.6%) — flat slopes rule out risk
- **Landslide locations:** Model switches to soil moisture (74%) — saturation triggers failure
- This behavior was not programmed — it emerged from the data

## Methodology Notes
 
- **Spatial leakage prevention:** Land cover class-based geographic split ensures no spatial overlap between train and test patches
- **Input normalization:** Per-channel/per-timestep z-score normalization applied before each branch
- **Embedding normalization:** LayerNorm equalizes embedding scales before fusion 
- **Exclusion mask:** Water bodies and specific land cover classes removed during sample generation

## Requirements
 
```
torch>=2.0
numpy
scikit-learn
geopandas
rasterio
matplotlib
scipy
tqdm
```
