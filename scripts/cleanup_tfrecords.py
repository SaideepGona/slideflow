"""Remove TFRecords not listed in an extraction report CSV.

Compares *.tfrecords files in a directory against the 'slide' column
of the corresponding extraction_report.csv and deletes (or lists, in
dry-run mode) any TFRecords whose slide name is not present in the
report.

Usage
-----
    # Dry run (default) — only prints what would be deleted:
    python cleanup_tfrecords.py /path/to/tfrecords_dir

    # Actually delete:
    python cleanup_tfrecords.py /path/to/tfrecords_dir --delete

    # Custom CSV path:
    python cleanup_tfrecords.py /path/to/tfrecords_dir --csv /other/report.csv
"""

import argparse
import os
import sys
from glob import glob

import pandas as pd


def get_reported_slides(csv_path: str) -> set:
    """Return the set of slide names listed in an extraction report CSV."""
    df = pd.read_csv(csv_path)
    if 'slide' not in df.columns:
        print(f"Error: CSV at {csv_path} has no 'slide' column.")
        print(f"  Columns found: {list(df.columns)}")
        sys.exit(1)
    return set(df['slide'].astype(str))


def path_to_name(path: str) -> str:
    """Return the slide name (filename without extension) from a path."""
    base = os.path.basename(path)
    parts = base.split('.')
    if len(parts) == 1:
        return base
    return '.'.join(parts[:-1])


def main():
    parser = argparse.ArgumentParser(
        description="Remove TFRecords not listed in an extraction report CSV."
    )
    parser.add_argument(
        "tfrecords_dir",
        help="Directory containing *.tfrecords files and extraction_report.csv"
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to the extraction report CSV. "
             "Defaults to <tfrecords_dir>/extraction_report.csv"
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete the files. Without this flag, only a dry run "
             "is performed."
    )
    args = parser.parse_args()

    tfrecords_dir = os.path.abspath(args.tfrecords_dir)
    csv_path = args.csv or os.path.join(tfrecords_dir, "extraction_report.csv")

    if not os.path.isdir(tfrecords_dir):
        print(f"Error: {tfrecords_dir} is not a directory.")
        sys.exit(1)
    if not os.path.isfile(csv_path):
        print(f"Error: extraction report not found at {csv_path}")
        sys.exit(1)

    reported_slides = get_reported_slides(csv_path)
    tfrecord_files = sorted(glob(os.path.join(tfrecords_dir, "*.tfrecords")))

    if not tfrecord_files:
        print(f"No *.tfrecords files found in {tfrecords_dir}")
        sys.exit(0)

    to_delete = []
    to_keep = []
    for tfr in tfrecord_files:
        name = path_to_name(tfr)
        if name not in reported_slides:
            to_delete.append(tfr)
        else:
            to_keep.append(tfr)

    print(f"Extraction report : {csv_path}")
    print(f"TFRecords dir     : {tfrecords_dir}")
    print(f"Slides in report  : {len(reported_slides)}")
    print(f"TFRecords found   : {len(tfrecord_files)}")
    print(f"TFRecords to keep : {len(to_keep)}")
    print(f"TFRecords to delete: {len(to_delete)}")
    print()

    if not to_delete:
        print("Nothing to delete — all TFRecords are listed in the report.")
        sys.exit(0)

    mode = "DELETING" if args.delete else "Would delete (dry run)"
    for tfr in to_delete:
        size_mb = os.path.getsize(tfr) / (1024 * 1024)
        print(f"  {mode}: {os.path.basename(tfr)}  ({size_mb:.1f} MB)")
        if args.delete:
            os.remove(tfr)

    total_size = sum(os.path.getsize(f) for f in to_delete if os.path.exists(f))
    total_mb = total_size / (1024 * 1024)

    print()
    if args.delete:
        print(f"Deleted {len(to_delete)} TFRecord(s).")
    else:
        print(
            f"Dry run complete. {len(to_delete)} TFRecord(s) "
            f"({total_mb:.1f} MB) would be deleted."
        )
        print("Re-run with --delete to remove them.")


if __name__ == "__main__":
    main()
