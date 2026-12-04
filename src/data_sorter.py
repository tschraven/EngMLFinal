import shutil
import urllib.request
from pathlib import Path
import patoolib

from src.config import (
    BEARING_CLASS_MAP,
    DATA_RAW_DIR,
    DEFAULT_TEST_BEARINGS,
    PADERBORN_BASE_URL,
)


def infer_bearing_code(path: Path) -> str | None:
    stem = path.stem.upper()
    for code in BEARING_CLASS_MAP:
        if code in stem:
            return code
    return None


def download_test_subset(download_dir: Path, bearings: list[str] | None = None) -> list[Path]:
    download_dir.mkdir(parents=True, exist_ok=True)
    targets = bearings or DEFAULT_TEST_BEARINGS
    downloaded = []
    for code in targets:
        dest = download_dir / f"{code}.rar"
        if not dest.exists():
            urllib.request.urlretrieve(f"{PADERBORN_BASE_URL}{code}.rar", dest)
        downloaded.append(dest)
    return downloaded


def sort_downloaded_data(
    download_dir: str | Path,
    output_dir: str | Path = DATA_RAW_DIR,
    bearings: list[str] | None = None,
    move_files: bool = False,
) -> dict[str, int]:
    """Pulls .rar archives or .mat files from download_dir and sorts them by fault class."""
    src_dir = Path(download_dir).expanduser().resolve()
    dst_root = Path(output_dir).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    allowed = set(b.upper() for b in bearings) if bearings else None

    counts = {cls: 0 for cls in set(BEARING_CLASS_MAP.values())}

    for rar_file in sorted(src_dir.glob("*.rar")):
        code = infer_bearing_code(rar_file)
        if not code or (allowed and code not in allowed):
            continue
        fault_cls = BEARING_CLASS_MAP[code]
        target_dir = dst_root / fault_cls.replace(" ", "_") / code
        target_dir.mkdir(parents=True, exist_ok=True)
        if not list(target_dir.rglob("*.mat")):
            patoolib.extract_archive(str(rar_file), outdir=str(target_dir), verbosity=-1)

    for mat_file in sorted(src_dir.rglob("*.mat")):
        code = infer_bearing_code(mat_file) or infer_bearing_code(mat_file.parent)
        if not code or (allowed and code not in allowed):
            continue
        fault_cls = BEARING_CLASS_MAP[code]
        target_dir = dst_root / fault_cls.replace(" ", "_") / code
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_file = target_dir / mat_file.name
        if not dest_file.exists():
            if move_files:
                shutil.move(str(mat_file), str(dest_file))
            else:
                shutil.copy2(str(mat_file), str(dest_file))

    for fault_cls in counts:
        cls_dir = dst_root / fault_cls.replace(" ", "_")
        if cls_dir.exists():
            counts[fault_cls] = len(list(cls_dir.rglob("*.mat")))

    return counts
