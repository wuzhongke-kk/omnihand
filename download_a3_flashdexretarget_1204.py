#!/usr/bin/env python3
"""Download all 1204 A3 FlashDexRetarget checkpoints with resume and SHA-256 verification."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
import hashlib
import json
from pathlib import Path
from pathlib import PurePosixPath
import shutil
import socket
import time

from modelscope.hub.api import HubApi
from modelscope.hub.api import ModelScopeConfig
import requests
from urllib3.util import connection

# Avoid the local IPv6 route suffering severe loss; applies only to this downloader.
connection.allowed_gai_family = lambda: socket.AF_INET

REPOSITORY = "liyixuan2026/a3_pi05_humanoid"



def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verified(path, entry):
    return path.is_file() and path.stat().st_size == entry["Size"] and digest(path) == entry["Sha256"]


def file_size(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    remote = "flashdexretarget_real_pi05_ckpts_15k_filtered_rp005_yaw020_1204"
    root = Path(__file__).resolve().parents[1] / "checkpoint/a3_pi05_humanoid" / remote
    manifest_path = root / "remote_manifest.json"
    if not manifest_path.exists():
        if args.verify_only:
            raise SystemExit(f"Missing manifest: {manifest_path}")
        api = HubApi()
        manifest, page = [], 1
        while True:
            batch = api.get_dataset_files(REPOSITORY, root_path=remote, recursive=True,
                                          page_number=page, page_size=100)
            manifest.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        if not manifest or not any(entry["Type"] == "blob" for entry in manifest):
            raise SystemExit(f"No checkpoint files found: {remote}")
        if len({entry["Path"] for entry in manifest}) != len(manifest):
            raise SystemExit("Duplicate paths in remote manifest")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest = json.loads(manifest_path.read_text())
    entries = []
    for entry in manifest:
        if entry["Type"] != "blob":
            continue
        relative = PurePosixPath(entry["Path"]).relative_to(remote)
        if ".." in relative.parts or not entry["Sha256"]:
            raise ValueError("Invalid remote manifest")
        if args.metadata_only and entry["Size"] > 1024**2:
            continue
        entries.append((entry, root / relative))
    if not entries:
        raise ValueError("Empty remote manifest")
    total = sum(entry["Size"] for entry, _ in entries)
    pending = [(e, p) for e, p in entries if not verified(p, e)]
    print(f"selected={len(entries)} pending={len(pending)} total_GiB={total / 2**30:.3f}", flush=True)
    if args.verify_only:
        print(json.dumps({"valid": not pending, "invalid": [str(p) for _, p in pending]}), flush=True)
        return int(bool(pending))
    if shutil.disk_usage(root).free < sum(e["Size"] for e, _ in pending) + 2**30:
        raise SystemExit("Insufficient disk space")
    api = HubApi()

    def fetch(item):
        entry, path = item
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with requests.Session() as session:
            session.cookies.update(ModelScopeConfig.get_cookies() or {})
            session.headers.update({"User-Agent": ModelScopeConfig.get_user_agent(), "Accept-Encoding": "identity"})
            for attempt in range(4):
                try:
                    if verified(partial, entry):
                        partial.replace(path)
                        return
                    offset = partial.stat().st_size if partial.exists() else 0
                    if offset >= entry["Size"]:
                        offset = 0
                    url = api.get_dataset_file_url(entry["Path"], "a3_pi05_humanoid", "liyixuan2026",
                                                   revision=entry["Revision"]).replace("https://modelscope.cn/", "https://www.modelscope.cn/")
                    headers = {"Range": f"bytes={offset}-"} if offset else {}
                    with session.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
                        response.raise_for_status()
                        append = offset > 0 and response.status_code == 206
                        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("Unexpected resume range")
                        with partial.open("ab" if append else "wb") as stream:
                            for chunk in response.iter_content(256 * 1024):
                                stream.write(chunk)
                    if not verified(partial, entry):
                        raise ValueError("Size or SHA-256 mismatch")
                    partial.replace(path)
                    print("VERIFIED " + str(path.relative_to(root)), flush=True)
                    return
                except (requests.RequestException, ValueError) as error:
                    print(f"retry={attempt + 1} file={path.name} error={type(error).__name__}", flush=True)
                    if attempt == 3:
                        raise RuntimeError(f"Download failed: {entry['Path']}") from None
                    time.sleep(2)

    started = time.monotonic()
    # Fetch deployment assets first so inference setup can proceed during the large transfers.
    small = [item for item in pending if item[0]["Size"] <= 1024**2]
    large = [item for item in pending if item[0]["Size"] > 1024**2]
    with ThreadPoolExecutor(max_workers=64) as pool:
        for group in (small, large):
            futures = [pool.submit(fetch, item) for item in group]
            running = set(futures)
            while running:
                _, running = wait(running, timeout=15)
                received = 0
                for entry, path in entries:
                    partial = path.with_name(path.name + ".part")
                    received += min(entry["Size"], max(
                        (file_size(p) for p in (path, partial)), default=0))
                status = {"bytes_received": received, "bytes_total": total,
                          "percent": round(100 * received / total, 2),
                          "elapsed_s": round(time.monotonic() - started)}
                (root / "download_status.json").write_text(json.dumps(status, indent=2) + "\n")
                print(json.dumps(status), flush=True)
            for future in futures:
                future.result()
    receipt = {"repository": REPOSITORY, "remote_path": remote,
               "revisions": sorted({e["Revision"] for e, _ in entries}),
               "files_verified": len(entries), "bytes_verified": total,
               "sha256_verified": True, "checkpoint_complete": not args.metadata_only}
    (root / ("metadata_verified.json" if args.metadata_only else "sha256_verified.json")).write_text(
        json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
