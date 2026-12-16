from pathlib import Path
import sys, urllib.request, zipfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trackvision.dataset import prepare_pennfudan

DATA = ROOT / "data"
ZIP = DATA / "PennFudanPed.zip"
EXTRACT = DATA / "raw"
URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"

DATA.mkdir(parents=True, exist_ok=True)
if not ZIP.exists():
    print("Downloading Penn-Fudan Pedestrian dataset (~51 MB)...")
    urllib.request.urlretrieve(URL, ZIP)
if not (EXTRACT / "PennFudanPed" / "PNGImages").exists():
    print("Extracting dataset...")
    EXTRACT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as zf:
        zf.extractall(EXTRACT)
count = prepare_pennfudan(EXTRACT / "PennFudanPed", DATA / "pennfudan")
print(f"Prepared {count} image/mask pairs.")
print(f"Fixed split manifest: {DATA / 'pennfudan' / 'splits_seed42.csv'}")
