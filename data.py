"""Prepare the observed randomized exposures from the KuaiRand-Pure release."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ARCHIVE_NAME = "KuaiRand-Pure.tar.gz"
ARCHIVE_URL = f"https://zenodo.org/records/10439422/files/{ARCHIVE_NAME}"
ARCHIVE_MD5 = "0820331067a3784d9691136f772b35a7"
ARCHIVE_SHA256 = "c814bf6f3624c0cfae83c57de3df26b2ed206e5c57bab4c4dcbfabbabe20cbf0"
RANDOM_LOG = "KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv"
RAW_FIELDS = ("user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_rand", "tab")
OUTPUT_FIELDS = ("user_id", "video_id", "date", "hourmin", "timestamp", "clicked", "tab")
REPORTING_ZONE = timezone(timedelta(hours=8))
FIRST_DATE = 20220422
LAST_DATE = 20220508
FIRST_TIMESTAMP = int(datetime(2022, 4, 22, tzinfo=REPORTING_ZONE).timestamp() * 1000)
END_TIMESTAMP = int(datetime(2022, 5, 9, tzinfo=REPORTING_ZONE).timestamp() * 1000)


def verify_archive(path):
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as archive:
        for block in iter(lambda: archive.read(1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
    if sha256.hexdigest() != ARCHIVE_SHA256 or md5.hexdigest() != ARCHIVE_MD5:
        raise ValueError(f"Unexpected archive checksum for {path}. A fresh copy is required.")


def get_archive(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ARCHIVE_NAME
    if path.exists():
        verify_archive(path)
        return path

    with NamedTemporaryFile(dir=cache, delete=False) as download:
        pending = Path(download.name)
    try:
        with urlopen(ARCHIVE_URL, timeout=120) as response, pending.open("wb") as target:
            shutil.copyfileobj(response, target)
        verify_archive(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def prepare_exposures(archive_path, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp_file:
        pending = Path(temp_file.name)

    exclusions = 0
    date_disagreements = 0
    hour_disagreements = 0
    dates = Counter()
    outcomes = Counter()
    tabs = Counter()
    users = set()
    videos = set()
    min_timestamp = END_TIMESTAMP
    max_timestamp = FIRST_TIMESTAMP
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            member = archive.getmember(RANDOM_LOG)
            if not member.isfile():
                raise ValueError(f"Expected a CSV file at {RANDOM_LOG}")
            with (
                io.TextIOWrapper(archive.extractfile(member), encoding="utf-8", newline="") as source,
                pending.open("wb") as destination,
                gzip.GzipFile(filename="", mode="wb", fileobj=destination, compresslevel=3, mtime=0) as compressed,
                io.TextIOWrapper(compressed, encoding="utf-8", newline="") as target,
            ):
                reader = csv.reader(source)
                header = next(reader)
                indices = [header.index(field) for field in RAW_FIELDS]
                writer = csv.writer(target, lineterminator="\n")
                writer.writerow(OUTPUT_FIELDS)
                for row in reader:
                    try:
                        if len(row) != len(header):
                            raise ValueError("Wrong number of fields")
                        user, video, date, hourmin, timestamp, clicked, randomized, tab = (
                            int(row[index]) for index in indices
                        )
                        if min(user, video) < 0 or not 0 <= tab <= 14:
                            raise ValueError("Invalid identity or tab")
                        if clicked not in (0, 1) or randomized not in (0, 1):
                            raise ValueError("Expected a binary outcome and randomization flag")
                        hour, minute = divmod(hourmin, 100)
                        date_in_release = (
                            FIRST_DATE <= date <= 20220430 or 20220501 <= date <= LAST_DATE
                        )
                        if not date_in_release or not 0 <= hour <= 23 or minute != 0:
                            raise ValueError("Invalid released date or hour bucket")
                        if not FIRST_TIMESTAMP <= timestamp < END_TIMESTAMP:
                            raise ValueError("Epoch timestamp outside the release interval")
                    except ValueError as exc:
                        raise ValueError(f"{RANDOM_LOG} line {reader.line_num}: {exc}") from exc

                    if not randomized:
                        exclusions += 1
                        continue

                    # The released date and hour buckets can differ from the event clock.
                    local = datetime.fromtimestamp(timestamp // 1000, tz=REPORTING_ZONE)
                    event_date = local.year * 10000 + local.month * 100 + local.day
                    date_disagreements += date != event_date
                    hour_disagreements += hour != local.hour
                    min_timestamp = min(min_timestamp, timestamp)
                    max_timestamp = max(max_timestamp, timestamp)
                    dates[date] += 1
                    outcomes[clicked] += 1
                    tabs[tab] += 1
                    users.add(user)
                    videos.add(video)
                    writer.writerow((user, video, date, hourmin, timestamp, clicked, tab))

        if len(outcomes) != 2:
            raise ValueError("Expected randomized exposures with both observed outcomes")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)

    return {
        "source_url": ARCHIVE_URL,
        "source_sha256": ARCHIVE_SHA256,
        "source_md5": ARCHIVE_MD5,
        "source_member": RANDOM_LOG,
        "source_rows": sum(outcomes.values()) + exclusions,
        "excluded_is_rand_zero": exclusions,
        "exposure_rows": sum(outcomes.values()),
        "is_click_counts": dict(outcomes),
        "native_tab_counts": dict(tabs),
        "native_date_counts": dict(dates),
        "native_date_vs_utc_plus_8_mismatches": date_disagreements,
        "native_hour_vs_utc_plus_8_mismatches": hour_disagreements,
        "timestamp_min_ms": min_timestamp,
        "timestamp_max_ms": max_timestamp,
        "users": len(users),
        "videos": len(videos),
        "outcome": "Native is_click, indicating a click or valid play depending on the interface.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory for the verified archive")
    parser.add_argument("--output", type=Path, required=True, help="Output path for the gzipped CSV")
    parser.add_argument("--profile", type=Path, help="Optional output path for the aggregate JSON profile")
    args = parser.parse_args()
    try:
        paths = [(args.cache / ARCHIVE_NAME).resolve(), args.output.resolve()]
        if args.profile is not None:
            paths.append(args.profile.resolve())
        if len(paths) != len(set(paths)):
            raise ValueError("Archive, CSV and profile paths must differ")
        stats = prepare_exposures(get_archive(args.cache), args.output)
        report = json.dumps(stats, indent=2, sort_keys=True)
        if args.profile is not None:
            args.profile.parent.mkdir(parents=True, exist_ok=True)
            args.profile.write_text(report + "\n", encoding="utf-8")
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Data preparation failed: {exc}\n")
    print(report)


if __name__ == "__main__":
    main()
