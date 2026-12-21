\# Study Area — Tehran Boundary



\## File

`tehran\_boundary.gpkg`



\## Source

\- \*\*Tool:\*\* Overpass Turbo (https://overpass-turbo.eu/)

\- \*\*Query date:\*\* 2026-08-31

\- \*\*License:\*\* ODbL (OpenStreetMap contributors)

\- \*\*Extraction method:\*\* OSM administrative boundary query for Tehran



\## Processing

\- Original CRS: EPSG:4326 (WGS 84)

\- Reprojected to: \*\*EPSG:32639\*\* (UTM Zone 39N)

\- File format: GeoPackage



\## Extent (WGS 84)

\- West:  51.0892219

\- South: 35.5682071

\- East:  51.6063007

\- North: 35.8284702



\## Usage

This polygon defines the official Study Area boundary for all project operations:



\- Sentinel-2 scene selection (T02 v1.1 Section 3.1)

\- WorldCover clipping (T05)

\- Spatial block construction (T03 / T09)

\- Final prediction extent (T12)



\## Reproducibility



To regenerate this boundary:



1\. Open Overpass Turbo (https://overpass-turbo.eu/)

2\. Run the following query:

[out:json][timeout:60];
rel["name"="Tehran"]["admin_level"="4"];
out geom;


3. Export as GeoJSON
4. Reproject to EPSG:32639 in QGIS
5. Save as GeoPackage with layer name `tehran_boundary`

## Notes
- This boundary represents Tehran administrative boundary as mapped in OpenStreetMap.
- Coverage and completeness may vary; the boundary is used for spatial extent definition only and not as a source of land-cover labels.
- The `.gpkg` file is committed to GitHub (small size ~876 KB).
- SHA-256 checksum is recorded in `checksums.txt` at project root.


