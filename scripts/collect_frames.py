#!/usr/bin/env python3
"""
Wait for the frame upload to finish, then collect the loose frame_*.jpg files
from the workspace root into internal_frame3/.

Completion is decided by the upload going quiet -- file count AND total bytes
unchanged for a continuous settle window -- rather than by a fixed timer, so we
never move a file that is still being written.
"""

import argparse
import glob
import os
import shutil
import sys
import time


def snapshot(pattern):
    files = glob.glob(pattern)
    total = 0
    for path in files:
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    return len(files), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/ubuntu/berfin_workspace")
    ap.add_argument("--dest", default="/home/ubuntu/berfin_workspace/internal_frame3")
    ap.add_argument("--pattern", default="frame_*.jpg")
    ap.add_argument("--settle", type=int, default=120,
                    help="seconds of no change before declaring the upload done")
    ap.add_argument("--poll", type=int, default=15)
    ap.add_argument("--min-expected", type=int, default=900,
                    help="do not declare done below this count")
    ap.add_argument("--max-wait", type=int, default=5400)
    args = ap.parse_args()

    pattern = os.path.join(args.src, args.pattern)
    started = time.time()
    last = None
    quiet_since = None

    print(f"Watching {pattern}", flush=True)
    print(f"Settle window: {args.settle}s of no change; "
          f"expecting at least {args.min_expected} frames.\n", flush=True)

    while True:
        count, total = snapshot(pattern)
        now = time.time()

        if last == (count, total):
            quiet = now - quiet_since
        else:
            quiet_since, quiet = now, 0.0
            last = (count, total)

        print(f"  [{time.strftime('%H:%M:%S')}] {count:>5} frames  "
              f"{total/1e6:>7.1f} MB  quiet {quiet:>4.0f}s", flush=True)

        if count >= args.min_expected and quiet >= args.settle:
            print(f"\nUpload settled: {count} frames, {total/1e6:.1f} MB, "
                  f"no change for {quiet:.0f}s.", flush=True)
            break

        if now - started > args.max_wait:
            print(f"\nTimed out after {args.max_wait}s with {count} frames "
                  f"(quiet {quiet:.0f}s). Not moving anything.", flush=True)
            sys.exit(1)

        time.sleep(args.poll)

    os.makedirs(args.dest, exist_ok=True)
    moved = 0
    for path in sorted(glob.glob(pattern)):
        target = os.path.join(args.dest, os.path.basename(path))
        if os.path.exists(target):
            continue
        shutil.move(path, target)
        moved += 1

    remaining = len(glob.glob(pattern))
    final = len(glob.glob(os.path.join(args.dest, "*.jpg")))
    print(f"\nMoved {moved} frames into {args.dest}", flush=True)
    print(f"{args.dest} now holds {final} frames; "
          f"{remaining} frame files left in the root.", flush=True)


if __name__ == "__main__":
    main()
