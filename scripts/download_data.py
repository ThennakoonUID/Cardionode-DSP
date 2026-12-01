"""Download public datasets into data/raw/. Usage: python scripts/download_data.py mitbih|cinc2017|ptbxl-sample"""
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def mitbih():
    import wfdb
    wfdb.dl_database("mitdb", str(RAW / "mitdb"))


def cinc2017():
    import wfdb
    # ~8,500 single-lead recordings, 300 Hz. Labels in REFERENCE.csv. Large download (~1 GB).
    wfdb.dl_database("challenge-2017/1.0.0", str(RAW / "cinc2017"))


def ptbxl_sample():
    print("PTB-XL: download manually from https://physionet.org/content/ptb-xl/ and unzip into data/raw/ptbxl/")


if __name__ == "__main__":
    {"mitbih": mitbih, "cinc2017": cinc2017, "ptbxl-sample": ptbxl_sample}[sys.argv[1]]()
