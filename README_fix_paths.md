Detected issue: `uhi_model.py` uses hardcoded OneDrive paths that do not match the workspace files.

Files in workspace:
- building_footprints.csv
- Training_data_uhi_index 2025-02-04.csv
- weather_data.csv

Make sure to upload each file separately in .csv format/ 

Suggested fix: update `uhi_model.py` to use relative paths and optionally rename or select the correct UHI dataset file.
