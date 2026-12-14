# VanDrishti AI — Location Screening Data Contract

**Dataset:** `location_fire_weather_screening_2026_v2.csv`  
**Version:** 2.0  
**Evaluation period:** 1 January 2026 – 25 November 2026  
**Baseline period:** 1 March 2023 – 31 December 2025  
**Purpose:** Frontend and backend integration

---

## 1. Dataset overview

The dataset contains one summary record for each of 78 requested weather sampling locations.

| Property | Verified value |
|---|---:|
| Location records | 78 |
| Distinct returned ERA5 grid cells | 65 |
| Shared ERA5 grid cells | 12 |
| Evaluation records behind summaries | 25,662 |
| Valid evaluation days per location | 329 |
| Missing location coordinates | 0 |

**Important:** The 78 location IDs do not represent 78 independent ERA5 grid cells. Multiple locations can share the same returned ERA5 coordinates.

## 2. Coordinate conventions

The dataset contains two coordinate pairs.

| Field | Meaning |
|---|---|
| `requested_latitude` | Latitude of the requested sampling point |
| `requested_longitude` | Longitude of the requested sampling point |
| `returned_latitude` | Actual latitude returned by the ERA5 weather service |
| `returned_longitude` | Actual longitude returned by the ERA5 weather service |
| `era5_grid_cell_id` | Identifier shared by locations with identical returned coordinates |

All coordinates use geographic latitude and longitude in decimal degrees.

For map markers, use the requested coordinates when showing the 78 sampling locations.

For weather-grid coverage displays and deduplication, use the returned coordinates and `era5_grid_cell_id`.

Do not interpret a sampling location as a weather station or exact fire location.

## 3. Field dictionary

### Location identification and ranking

| Field | Type | Description |
|---|---|---|
| `screening_rank` | Integer | Ordering by descending 2026 mean index |
| `location_id` | String | Unique sampling-location identifier |
| `era5_grid_cell_id` | String | Shared returned ERA5 grid-cell identifier |

The screening rank is an ordering of the exported mean index. It is not an official fire-danger rank.

### Evaluation coverage

| Field | Type | Description |
|---|---|---|
| `valid_days` | Integer | Number of valid daily index records |
| `first_evaluation_date` | Date | First valid evaluation date |
| `last_evaluation_date` | Date | Last valid evaluation date |
| `evaluation_period` | String | Declared evaluation period |

Expected current values are 329 valid days per location.

### Screening index and environmental components

| Field | Type | Description |
|---|---|---|
| `mean_index` | Number | Mean daily relative environmental screening index |
| `median_index` | Number | Median daily relative environmental screening index |
| `mean_heat` | Number | Mean heat component |
| `mean_atmospheric_dryness` | Number | Mean atmospheric dryness component |
| `mean_fuel_dryness` | Number | Mean recent fuel-dryness component |
| `mean_wind` | Number | Mean wind component |

The component and index values are on a relative 0–100 scale.

### Daily category counts

| Field | Type | Description |
|---|---|---|
| `low_relative_days` | Integer | Days classified LOW_RELATIVE |
| `moderate_relative_days` | Integer | Days classified MODERATE_RELATIVE |
| `elevated_relative_days` | Integer | Days classified ELEVATED_RELATIVE |
| `high_relative_days` | Integer | Days classified HIGH_RELATIVE |
| `very_high_relative_days` | Integer | Days classified VERY_HIGH_RELATIVE |
| `very_high_relative_pct` | Number | Very-high-relative days divided by valid days, multiplied by 100 |

The five category counts must sum to `valid_days`.

These are daily relative environmental categories, not confirmed fire occurrence categories.

### Coordinates

| Field | Type | Description |
|---|---|---|
| `requested_latitude` | Number | Requested sampling latitude |
| `requested_longitude` | Number | Requested sampling longitude |
| `returned_latitude` | Number | Returned ERA5 latitude |
| `returned_longitude` | Number | Returned ERA5 longitude |

### Interpretation and provenance

| Field | Type | Description |
|---|---|---|
| `screening_method` | String | Fixed historical location-season baseline method |
| `interpretation` | String | Interpretation and limitation statement |

## 4. Recommended frontend display

### Location marker popup

Display:

- Location ID
- Mean relative index
- Median relative index
- Very-high-relative days
- Very-high-relative percentage
- Heat, atmospheric dryness, fuel dryness and wind component means
- Valid evaluation days
- ERA5 grid-cell ID

Show the returned ERA5 coordinate separately from the requested marker coordinate where weather-grid provenance is relevant.

### Recommended labels

Use:

- **Relative environmental screening index**
- **Mean relative index**
- **Very-high-relative days**
- **ERA5 grid cell**
- **Evaluation coverage**

Avoid:

- Predicted fire probability
- Confirmed fire danger
- Active fire location
- Confirmed forest threat

## 5. Recommended backend handling

1. Load the V2 CSV as the location screening summary.
2. Treat `location_id` as the unique record identifier.
3. Preserve `era5_grid_cell_id` when storing or serving records.
4. Do not count shared grid-cell locations as independent weather observations.
5. Preserve both requested and returned coordinates.
6. Return category counts as integers and percentages as numeric values.
7. Retain the evaluation and baseline period metadata.
8. Do not combine this dataset with FIRMS detection records as if they were the same type of evidence.

The V2 CSV is a summary dataset. It does not contain the full daily time series.

## 6. Suggested API response structure

The backend may expose the data in a response structure such as:

```json
{
  "dataset": "location_fire_weather_screening",
  "version": "2.0",
  "evaluation_period": {
    "start": "2026-01-01",
    "end": "2026-11-25"
  },
  "baseline_period": {
    "start": "2023-03-01",
    "end": "2025-12-31"
  },
  "coverage": {
    "sampling_locations": 78,
    "distinct_era5_grid_cells": 65,
    "shared_grid_cells": 12
  },
  "interpretation": "Relative environmental screening; not calibrated fire probability",
  "locations": []
}
```

Each item in `locations` should contain one complete CSV record. This is a suggested integration structure, not an existing deployed API endpoint.

## 7. Scientific and operational limitations

- ERA5 values are model-derived weather estimates, not direct station observations.
- Multiple requested locations can share one returned ERA5 grid cell.
- The index is a relative environmental screening measure, not calibrated fire probability.
- Very-high-relative days are not confirmed fire days.
- FIRMS thermal anomalies are a separate evidence source and are not automatically verified fire incidents.
- No detection does not establish that an area was fire-free.
- The 2026 evaluation is retrospective, not a live forecast.
- The dataset does not establish causation between weather conditions and individual fire events.

## 8. Source files and validation

**Source dataset:**

`intelligence/data/processed/location_fire_weather_screening_2026_v2.csv`

**Validation report:**

`intelligence/reports/location_fire_weather_screening_2026_v2_validation.json`

The V2 build passed nine checks, including:

- 78 unique locations
- Requested and returned coordinates present
- 65 distinct returned ERA5 grid cells
- 12 shared grid cells
- 329 valid days per location
- Category counts consistent with valid-day totals
- Index means within 0–100

**Integration status:** Data export validated. Backend endpoint and frontend integration remain separate implementation tasks.
