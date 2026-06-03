# RADSNAP Gallery

RADSNAP Gallery is a FastAPI image review app for generated radiation plan frame galleries.

## Setup

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Configure the data directory at runtime:

```bash
export RADSNAP_DATA_DIR="<gallery-data-root>"
export RADSNAP_PHASE=PHASE_8.completed
export RADSNAP_ID_SALT="$(openssl rand -hex 32)"
uvicorn gallery_app:app --host localhost --port 8000
```

`RADSNAP_ID_SALT` controls the opaque case and image IDs returned to the browser. Use a stable private value per deployment if you want flag IDs to remain stable across restarts.

## Privacy Notes

The app does not return direct patient identifiers, raw DICOM identifiers, raw data paths, or exact treatment dates through its API. Image files are served through opaque IDs, and flags are written to `gallery_flags.csv` with opaque case IDs only.
