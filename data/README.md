# Data

Raw and large processed files are not stored in this repository (about 2.65 GB in total).
Download them from the official sources and verify them against `../checksums.txt`
(SHA-256, 14 files).

| Dataset | Source | Used for |
|---|---|---|
| Sentinel-2 L2A (July 2025) | Copernicus Data Space Ecosystem | spectral bands and indices |
| ESA WorldCover 2021 v200 | ESA WorldCover | label proxy (after QA/QC) |
| Copernicus DEM GLO-30 | Copernicus | elevation, Slope, Topo_Tex_21 |
| OpenStreetMap extract | Geofabrik | study-area support layers |

Expected layout (see `configs/config.yaml`):

```
data/raw/        # downloaded rasters and vectors
data/interim/    # reclassified WorldCover, reference polygons, valid pixels
data/processed/  # class table, metadata, texture features
```

Verify a file: `sha256sum -c` against the matching line of `checksums.txt`.
