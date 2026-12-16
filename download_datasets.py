"""Download the project datasets from Google Drive and extract them.

Without arguments, every dataset is extracted under ``data/`` and the
downloaded archives are deleted.
"""

import argparse
import shutil
from pathlib import Path

import gdown

URLS = {
    "tokyo_xs": "https://drive.google.com/file/d/15QB3VNKj93027UAQWv7pzFQO1JDCdZj2/view?usp=share_link",
    "sf_xs": "https://drive.google.com/file/d/1tQqEyt3go3vMh4fj_LZrRcahoTbzzH-y/view?usp=share_link",
    "gsv_xs": "https://drive.google.com/file/d/1q7usSe9_5xV5zTfN-1In4DlmF5ReyU_A/view?usp=share_link",
    "svox": "https://drive.google.com/file/d/16iuk8voW65GaywNUQlWAbDt6HZzAJ_t9/view?usp=drive_link"
}


def download_zip(dataset_name, zip_path):
    """Download the archive of one dataset to ``zip_path`` and return its path."""
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    result = gdown.download(URLS[dataset_name], str(zip_path), fuzzy=True)
    if result is None or not zip_path.is_file():
        raise RuntimeError(f"Could not download {dataset_name} from {URLS[dataset_name]}")
    return zip_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Download and extract the project datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data"),
        help="folder where the archives are downloaded and extracted",
    )
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="keep the downloaded archives in the destination folder",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)
    for dataset_name in URLS:
        print(f"Downloading {dataset_name}")
        zip_path = download_zip(dataset_name, args.dest / f"{dataset_name}.zip")
        shutil.unpack_archive(zip_path, extract_dir=args.dest)
        if not args.keep_zips:
            zip_path.unlink()


if __name__ == "__main__":
    main()
