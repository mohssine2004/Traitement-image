"""
Download the FER-2013 dataset.

To get the dataset without Kaggle API:
  Option A (Google Drive direct link):
      python main.py download --gdrive <FILE_ID>
  Option B (direct HTTP/HTTPS URL to fer2013.csv or a zip containing it):
      python main.py download --url https://...
  Option C (already have the CSV):
      Copy fer2013.csv into the data/ folder manually — no download needed.
"""

import os
import sys
import zipfile
import tarfile
import shutil

import requests
from tqdm import tqdm


def _download_http(url: str, dest: str, chunk_size: int = 8192) -> None:
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as fh, tqdm(
        desc=os.path.basename(dest),
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            fh.write(chunk)
            bar.update(len(chunk))


def _download_gdrive(file_id: str, dest: str) -> None:
    try:
        import gdown
    except ImportError:
        sys.exit("gdown not installed — run: pip install gdown")
    gdown.download(id=file_id, output=dest, quiet=False)


def _find_csv(search_root: str) -> str | None:
    for dirpath, _, files in os.walk(search_root):
        for f in files:
            if f == "fer2013.csv":
                return os.path.join(dirpath, f)
    return None


def _extract(archive_path: str, dest_dir: str) -> None:
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif archive_path.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


def download_fer2013(
    url: str | None = None,
    gdrive_id: str | None = None,
    data_dir: str = "data",
) -> str:
    """
    Download (or locate) fer2013.csv and return its path.

    Parameters
    ----------
    url       : direct HTTP(S) link to fer2013.csv or an archive containing it
    gdrive_id : Google Drive file ID (the part after /d/ in the share URL)
    data_dir  : local folder to store the data
    """
    os.makedirs(data_dir, exist_ok=True)
    final_csv = os.path.join(data_dir, "fer2013.csv")

    if os.path.exists(final_csv):
        print(f"[INFO] Dataset already present at {final_csv}")
        return final_csv

    if gdrive_id:
        archive_name = "fer2013.zip"
        dest = os.path.join(data_dir, archive_name)
        print(f"[INFO] Downloading from Google Drive (id={gdrive_id}) ...")
        _download_gdrive(gdrive_id, dest)
    elif url:
        filename = url.split("?")[0].split("/")[-1] or "fer2013_download"
        dest = os.path.join(data_dir, filename)
        print(f"[INFO] Downloading from URL: {url}")
        _download_http(url, dest)
    else:
        sys.exit(
            "[ERROR] Provide either --url or --gdrive.\n"
            "        Or copy fer2013.csv into the data/ folder manually."
        )

    # If the download is already the CSV itself
    if dest.endswith(".csv"):
        shutil.move(dest, final_csv)
        print(f"[INFO] Dataset saved to {final_csv}")
        return final_csv

    # Otherwise extract the archive
    print("[INFO] Extracting archive ...")
    _extract(dest, data_dir)

    found = _find_csv(data_dir)
    if found is None:
        sys.exit(
            "[ERROR] fer2013.csv not found inside the archive. "
            "Check that the URL points to the correct file."
        )

    if found != final_csv:
        shutil.move(found, final_csv)

    print(f"[INFO] Dataset ready at {final_csv}")
    return final_csv
