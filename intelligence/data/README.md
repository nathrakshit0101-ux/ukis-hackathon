# VanDrishti AI — Data Directory

This directory stores datasets used by the AI/ML intelligence layer.

## Folder Structure

- `raw/` — Original datasets downloaded from trusted sources. Keep these unchanged.
- `interim/` — Temporary files created during extraction, cleaning, and transformation.
- `processed/` — Cleaned datasets ready for feature engineering and model training.

## Initial Data Sources

1. **NASA FIRMS** — Satellite active-fire observations.
2. **Sentinel-2 / Copernicus** — Satellite imagery for vegetation and forest-condition analysis.
3. **ERA5-Land** — Weather and environmental variables.
4. **NASA SRTM** — Terrain and elevation data.

## Important Data Handling Rules

- Preserve the original downloaded files.
- Record each dataset's source, observation date, and download date.
- Filter geographic data to Uttarakhand.
- Remove invalid coordinates and duplicate records.
- Do not treat an absence of satellite hotspot detections as proof that no fire occurred.
- Treat satellite hotspots as potential fire observations, not automatically verified forest fires.