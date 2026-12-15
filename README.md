# FloodReach dataset build

**Status: partial.** The build sandbox could only reach GitHub. 15 of 16 listed URLs were unreachable (DNS/egress blocked), so the workbook has real data only for ward/zone boundaries from datameet. All other sheets are schema-only (0 rows). Nothing was fabricated.

**This is NOT a supervised-training dataset.** There are no road-closure, flood-depth, ambulance or facility-capability labels.

## Reproduce
```
pip install pandas openpyxl
python scripts/00_probe.py              # reachability check
python scripts/01_build_workbook.py     # builds the xlsx from raw/datameet_chennai
python scripts/02_download_blocked_sources.py   # run on an open network to fetch the rest
```
## Load
```python
import pandas as pd
sheets = pd.read_excel("FloodReach_Model_Training_Dataset.xlsx", sheet_name=None)
wards = sheets["Origin_Demand_Data"]
```
## Notes
- Origin_Demand_Data holds two ward layouts (2011-era `Wards.geojson`, 201 rows; `Wards-2008.geojson`, 155 rows). Do not mix them as contemporaneous.
- Centroids and areas are computed from original CRS84 lon/lat (areas approximate). Population is empty.
- Licence: datameet Chennai data is CC BY-SA 2.5 India (credit Transparent Chennai).
- Files still needed: flood polygons (HDX 2015, OpenCity), OSM roads, facility lists (UPHC/UCHC, CEmONC), census/WorldPop, DEM, CHIRPS, JRC water (Earth Engine needs an account). Ground truth for a real model: observed road closures/inundation depth with dates, ambulance trip logs, verified facility capability.
