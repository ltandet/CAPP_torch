"""Download the official GTSRB training and test archives.

Does not extract into the package by itself. After extraction, gtsrb_prepare.py
expects:
  <data_root>/GTSRB/Training/<class>/GT-*.csv and images
  <data_root>/GT-final_test.csv
  <data_root>/GTSRB/Final_Test/Images/
"""
from __future__ import annotations

import argparse
import os
import urllib.request

TRAIN_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip"
TEST_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip"
TEST_GT_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip"

_HERE = os.path.dirname(os.path.abspath(__file__))


def default_dest() -> str:
    return os.path.join(os.path.dirname(_HERE), "data_files", "gtsrb_zips")


def fetch(url: str, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    name = url.rstrip("/").split("/")[-1]
    path = os.path.join(dest_dir, name)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        print(f"exists {path}")
        return path
    print(f"GET {url}")
    urllib.request.urlretrieve(url, path)
    print(f"wrote {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GTSRB zip archives.")
    parser.add_argument("--dest", default=default_dest())
    parser.add_argument("--download", action="store_true", help="Fetch the archives. Without this flag, only print the URLs.")
    args = parser.parse_args()
    for url in (TRAIN_URL, TEST_URL, TEST_GT_URL):
        print(url)
    if args.download:
        for url in (TRAIN_URL, TEST_URL, TEST_GT_URL):
            fetch(url, args.dest)
        print("Extract the zips into data_files/gtsrb before running gtsrb_prepare.py.")


if __name__ == "__main__":
    main()
