import csv
import difflib
import glob
import hashlib
import hmac
import os
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel


app = FastAPI()

BASE_DIR = Path(os.environ.get("RADSNAP_DATA_DIR", Path.cwd() / "data")).expanduser().resolve()
PHASE_NAME = os.environ.get("RADSNAP_PHASE", "PHASE_8.completed")
PHASE_DIR = (BASE_DIR / PHASE_NAME).resolve()
FLAG_LOG_FILE = Path(
    os.environ.get("RADSNAP_FLAG_LOG_FILE", BASE_DIR / "gallery_flags.csv")
).expanduser()
ID_SALT = os.environ.get("RADSNAP_ID_SALT", "radsnap-local-dev-salt").encode("utf-8")

templates = Jinja2Templates(directory="templates")

IMAGE_CACHE = []
CASE_INDEX = {}
FILE_INDEX = {}
CACHE_LOCK = threading.Lock()
IS_SCANNING = False


def _opaque_id(kind: str, raw_value: str) -> str:
    digest = hmac.new(ID_SALT, f"{kind}:{raw_value}".encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()[:24]


def _load_flags() -> dict:
    if not FLAG_LOG_FILE.exists():
        return {}

    flags = {}
    try:
        with FLAG_LOG_FILE.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                case_id = row.get("Case ID", "").strip()
                reason = row.get("Reason", "").strip()
                if case_id and reason:
                    flags[case_id] = reason
    except Exception as exc:
        print(f"Error reading flag log: {exc}")
    return flags


def _read_disease_assignment(csv_path: Path) -> tuple[str, str]:
    category = "Other"
    disease_site = "Unknown"

    if not csv_path.exists():
        return category, disease_site

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("WindowLevelSite"):
                    category = row["WindowLevelSite"]
                if row.get("DiseaseSite"):
                    disease_site = row["DiseaseSite"]
                if category != "Other" or disease_site != "Unknown":
                    break
    except Exception:
        pass

    return category, disease_site


def _read_treatment_year(case_dir: Path) -> str:
    years = []
    for filename in ("SOT.csv", "EOT.csv"):
        path = case_dir / filename
        if not path.exists():
            continue
        try:
            raw = path.read_text(encoding="utf-8").strip()
            if len(raw) == 8 and raw.isdigit():
                years.append(raw[:4])
        except Exception:
            pass

    unique_years = sorted(set(years))
    if not unique_years:
        return "Unknown"
    if len(unique_years) == 1:
        return unique_years[0]
    return f"{unique_years[0]}-{unique_years[-1]}"


def _read_rtdose_max(case_dir: Path) -> float | None:
    rtdose_dir = case_dir / "RTDOSE"
    if not rtdose_dir.is_dir():
        return None

    dcm_files = sorted(rtdose_dir.glob("*.dcm"))
    if not dcm_files:
        return None

    try:
        ds = pydicom.dcmread(dcm_files[0])
        if "DoseGridScaling" in ds:
            return float(np.max(ds.pixel_array * ds.DoseGridScaling))
    except Exception:
        pass
    return None


def _read_prescription(case_dir: Path) -> tuple[str, str, str, str]:
    targets_csv_path = case_dir / "Targets.csv"
    if not targets_csv_path.exists():
        return "Unknown", "Unknown", "Unknown", "0"

    max_dose = -1.0
    max_fx = -1
    valid_targets_count = 0

    try:
        max_rx = -1.0
        max_d_max = -1.0
        max_d_del = -1.0
        max_fx_rx = -1
        max_fx_del = -1
        parsed_rows = []

        with targets_csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("Targets", "").strip()
                if not name:
                    continue

                rx_raw = row.get("PrescriptionDose", "").strip()
                normalized_name = name.lower()
                is_invalid = False

                if (
                    ("body" in normalized_name or "external" in normalized_name or "patient" in normalized_name or normalized_name == "ext")
                    and not rx_raw
                ):
                    is_invalid = True

                resolved = row.get("ResolvedFromRTSTRUCT", "").strip()
                original = row.get("TargetsOriginal", "").strip()
                if resolved == "1" and original:
                    ratio = difflib.SequenceMatcher(None, normalized_name, original.lower()).ratio()
                    if ratio < 0.6:
                        is_invalid = True

                parsed_rows.append(
                    {
                        "name": normalized_name,
                        "rx_raw": rx_raw,
                        "is_invalid": is_invalid,
                        "resolved": resolved,
                        "max_raw": row.get("DeliveryMaximumDose", "").strip(),
                        "del_raw": row.get("DeliveredDose", "").strip(),
                        "fx_rx_raw": row.get("PrescriptionFx", "").strip(),
                        "fx_del_raw": row.get("DeliveredFx", "").strip(),
                    }
                )

        name_counts = Counter(r["name"] for r in parsed_rows)

        for row in parsed_rows:
            if row["resolved"] != "1" and not row["rx_raw"]:
                pass
            elif not row["is_invalid"] or (row["rx_raw"] and name_counts[row["name"]] == 1):
                valid_targets_count += 1

            rx_raw = row["rx_raw"]
            max_raw = row["max_raw"]
            del_raw = row["del_raw"]
            fx_rx_raw = row["fx_rx_raw"]
            fx_del_raw = row["fx_del_raw"]

            if row["is_invalid"]:
                if del_raw:
                    try:
                        max_rx = max(max_rx, float(del_raw))
                        max_d_del = max(max_d_del, float(del_raw))
                    except Exception:
                        pass
                if fx_del_raw:
                    try:
                        parsed_fx = int(round(float(fx_del_raw)))
                        max_fx_rx = max(max_fx_rx, parsed_fx)
                        max_fx_del = max(max_fx_del, parsed_fx)
                    except Exception:
                        pass
                if max_raw:
                    try:
                        max_d_max = max(max_d_max, float(max_raw))
                    except Exception:
                        pass
            else:
                if rx_raw:
                    try:
                        max_rx = max(max_rx, float(rx_raw))
                    except Exception:
                        pass
                if max_raw:
                    try:
                        max_d_max = max(max_d_max, float(max_raw))
                    except Exception:
                        pass
                if del_raw:
                    try:
                        max_d_del = max(max_d_del, float(del_raw))
                    except Exception:
                        pass
                if fx_rx_raw:
                    try:
                        max_fx_rx = max(max_fx_rx, int(round(float(fx_rx_raw))))
                    except Exception:
                        pass
                if fx_del_raw:
                    try:
                        max_fx_del = max(max_fx_del, int(round(float(fx_del_raw))))
                    except Exception:
                        pass

        max_dose = max_rx if max_rx >= 0 else (max_d_del if max_d_del >= 0 else max_d_max)
        max_fx = max_fx_rx if max_fx_rx >= 0 else max_fx_del

        if valid_targets_count == 0:
            rtdose_max = _read_rtdose_max(case_dir)
            if rtdose_max is not None:
                limit = rtdose_max * 1.25
                fallback_doses = []
                fallback_fxs = []
                for row in parsed_rows:
                    del_raw = row["del_raw"]
                    fx_raw = row["fx_del_raw"]
                    if del_raw:
                        dose = float(del_raw)
                        if dose <= limit:
                            fallback_doses.append(dose)
                            if fx_raw:
                                fallback_fxs.append(int(round(float(fx_raw))))
                if fallback_doses:
                    max_dose = max(fallback_doses)
                if fallback_fxs:
                    max_fx = max(fallback_fxs)
    except Exception:
        pass

    prescription_dose = "Unknown"
    exact_dose = "Unknown"
    if max_dose >= 0:
        exact_dose = f"{int(round(max_dose))} Gy"
        if max_dose == 0:
            prescription_dose = "0 Gy"
        else:
            lower = int((max_dose - 0.0001) // 10 * 10) + 1
            upper = int(lower + 9)
            prescription_dose = f"{lower}-{upper} Gy"

    prescription_fx = str(max_fx) if max_fx >= 0 else "Unknown"
    return prescription_dose, prescription_fx, exact_dose, str(valid_targets_count)


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


def scan_directory():
    global IMAGE_CACHE, CASE_INDEX, FILE_INDEX, IS_SCANNING

    if IS_SCANNING:
        return
    IS_SCANNING = True

    print(f"Starting background scan of {PHASE_NAME}...")
    try:
        if not PHASE_DIR.is_dir():
            print(f"Data phase directory not found. Set RADSNAP_DATA_DIR and RADSNAP_PHASE.")
            with CACHE_LOCK:
                IMAGE_CACHE = []
                CASE_INDEX = {}
                FILE_INDEX = {}
            return

        image_paths = sorted(
            PHASE_DIR.glob("*/Output/isoSlice/frame_*.png"),
            key=lambda path: path.stat().st_ctime,
        )
        flagged_data = _load_flags()
        results = []
        case_index = {}
        file_index = {}

        for img_path in image_paths:
            try:
                relative_parts = img_path.relative_to(PHASE_DIR).parts
            except ValueError:
                continue
            if len(relative_parts) < 4:
                continue

            uid_dir = relative_parts[0]
            case_dir = PHASE_DIR / uid_dir
            case_id = _opaque_id("case", uid_dir)
            image_id = _opaque_id("image", img_path.relative_to(PHASE_DIR).as_posix())
            file_index[image_id] = img_path.resolve()
            case_index[case_id] = uid_dir

            category, disease_site = _read_disease_assignment(case_dir / "Output" / "disease_site_assignment.csv")
            prescription_dose, prescription_fx, exact_dose, target_count = _read_prescription(case_dir)
            treatment_year = _read_treatment_year(case_dir)

            is_flagged = case_id in flagged_data
            flag_reason = flagged_data.get(case_id, "")

            results.append(
                {
                    "url": f"/api/files/{image_id}",
                    "case_id": case_id,
                    "case_label": f"Case {case_id[:8]}",
                    "category": str(category),
                    "disease_site": str(disease_site),
                    "prescription_dose": str(prescription_dose),
                    "prescription_fx": str(prescription_fx),
                    "exact_dose": exact_dose,
                    "treatment_year": treatment_year,
                    "target_count": target_count,
                    "is_flagged": is_flagged,
                    "flag_reason": str(flag_reason),
                }
            )

        with CACHE_LOCK:
            IMAGE_CACHE = results
            CASE_INDEX = case_index
            FILE_INDEX = file_index
        print(f"Scan complete. Loaded {len(IMAGE_CACHE)} images into cache.")
    except Exception as exc:
        print(f"Error during directory scan: {exc}")
    finally:
        IS_SCANNING = False


@app.on_event("startup")
def startup_event():
    t = threading.Thread(target=scan_directory, daemon=True)
    t.start()


@app.get("/api/images")
async def get_images():
    with CACHE_LOCK:
        return IMAGE_CACHE


@app.post("/api/scan")
async def trigger_scan():
    if IS_SCANNING:
        return {"error": "scanning in progress"}

    scan_directory()

    with CACHE_LOCK:
        return IMAGE_CACHE


@app.get("/api/files/{image_id}")
async def get_image_file(image_id: str):
    with CACHE_LOCK:
        path = FILE_INDEX.get(image_id)

    if not path or not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path)


@app.get("/api/images/{case_id}/temp_pngs")
async def get_temp_pngs(case_id: str):
    with CACHE_LOCK:
        uid_dir = CASE_INDEX.get(case_id)

    if not uid_dir:
        raise HTTPException(status_code=404, detail="Case not found")

    temp_images = sorted((PHASE_DIR / uid_dir / "Output" / "temp_pngs").glob("frame_*.png"))
    results = []
    new_files = {}
    for img_path in temp_images:
        image_id = _opaque_id("image", img_path.relative_to(PHASE_DIR).as_posix())
        new_files[image_id] = img_path.resolve()
        results.append(f"/api/files/{image_id}")

    with CACHE_LOCK:
        FILE_INDEX.update(new_files)

    return results


class FlagRequest(BaseModel):
    case_id: str
    reason: str


@app.post("/api/flag")
async def flag_image(req: FlagRequest):
    with CACHE_LOCK:
        known_case = req.case_id in CASE_INDEX or any(img["case_id"] == req.case_id for img in IMAGE_CACHE)

    if not known_case:
        return {"status": "error", "message": "Unknown case"}

    try:
        FLAG_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_exists = FLAG_LOG_FILE.is_file()
        with FLAG_LOG_FILE.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Case ID", "Reason"])
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), req.case_id, req.reason])

        with CACHE_LOCK:
            for img in IMAGE_CACHE:
                if img["case_id"] == req.case_id:
                    img["is_flagged"] = True
                    img["flag_reason"] = req.reason
        return {"status": "success"}
    except Exception as exc:
        print(f"Error flagging image: {exc}")
        return {"status": "error", "message": str(exc)}


class UnflagRequest(BaseModel):
    case_id: str


@app.post("/api/unflag")
async def unflag_image(req: UnflagRequest):
    if not FLAG_LOG_FILE.exists():
        return {"status": "success"}

    try:
        rows_to_keep = []
        with FLAG_LOG_FILE.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            headers = next(reader, None)
            if headers:
                rows_to_keep.append(headers)
                case_id_idx = headers.index("Case ID") if "Case ID" in headers else 1
                for row in reader:
                    if len(row) > case_id_idx and row[case_id_idx] != req.case_id:
                        rows_to_keep.append(row)

        with FLAG_LOG_FILE.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows_to_keep)

        with CACHE_LOCK:
            for img in IMAGE_CACHE:
                if img["case_id"] == req.case_id:
                    img["is_flagged"] = False
                    img["flag_reason"] = ""
        return {"status": "success"}
    except Exception as exc:
        print(f"Error unflagging image: {exc}")
        return {"status": "error", "message": str(exc)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("RADSNAP_HOST", "localhost"),
        port=int(os.environ.get("RADSNAP_PORT", "8000")),
    )
