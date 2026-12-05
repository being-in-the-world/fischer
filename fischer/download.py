"""Download one month of rated standard games from the Lichess open database.

  python -m fischer.download --month 2026-10 --dest data

The file is large (tens of GB). If the download stops, run the same command
again and it carries on where it left off. When it finishes, the file is
checked against the checksums Lichess publishes.
"""

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request

BASE_URL = "https://database.lichess.org/standard/"
CHECKSUMS_URL = BASE_URL + "sha256sums.txt"
USER_AGENT = "fischer-week1/0.1"
CHUNK = 8 * 1024 * 1024


def file_name(month):
    return f"lichess_db_standard_rated_{month}.pgn.zst"


def _request(url, start=0):
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers))


def download(url, target):
    part = target + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    with _request(url, have) as resp:
        if have and resp.status != 206:
            have = 0  # the server ignored the resume request; start again
        total = have + int(resp.headers.get("Content-Length", 0))
        print(f"Downloading {url}\n  size {total / 1e9:,.1f} GB, already have {have / 1e9:,.1f} GB")
        started, last = time.time(), 0.0
        with open(part, "ab" if have else "wb") as out:
            done = have
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last > 5:
                    speed = (done - have) / max(1e-9, now - started) / 1e6
                    print(f"  {done / 1e9:,.2f} of {total / 1e9:,.1f} GB ({speed:,.1f} MB/s)", file=sys.stderr)
                    last = now
    os.replace(part, target)


def expected_checksum(name):
    try:
        with _request(CHECKSUMS_URL) as resp:
            for line in resp.read().decode("utf-8", "replace").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip("*") == name:
                    return parts[0].lower()
    except urllib.error.URLError as exc:
        print(f"Could not fetch the checksum list ({exc}); skipping the check.")
    return None


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM, e.g. 2026-10")
    ap.add_argument("--dest", default="data", help="folder to save into (default: data)")
    ap.add_argument("--no-verify", action="store_true", help="skip the checksum check")
    args = ap.parse_args(argv)

    os.makedirs(args.dest, exist_ok=True)
    name = file_name(args.month)
    target = os.path.join(args.dest, name)
    if os.path.exists(target):
        print(f"Already downloaded: {target}")
    else:
        download(BASE_URL + name, target)

    if not args.no_verify:
        want = expected_checksum(name)
        if want:
            print("Checking the file against Lichess's checksum (this takes a few minutes)...")
            got = sha256_of(target)
            if got != want:
                raise SystemExit(f"Checksum mismatch for {target}: delete it and download again.")
            print("Checksum OK.")
        else:
            print("No published checksum found for this month; the file was not checked.")
    print(f"Saved: {target}")


if __name__ == "__main__":
    main()
