"""Install the exact offline pilot into a fresh work directory."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from .prepare import digest

PILOT_SHA256 = "642b5c320f10cc105968966e6338de1a84a57431cbc04bc30910ec63d60dd00e"


def unpack(path, base, checkpoints=True):
    if digest(path) != PILOT_SHA256:
        raise ValueError("Wrong file or incomplete upload. Use the original S2S-Pilot-160.zip.")
    with ZipFile(path) as z:
        for member in z.namelist():
            if member.startswith("data/"):
                dest = base / member
            elif checkpoints and member in ("asr.pt", "tts.pt"):
                dest = base / "runs" / member
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if dest.suffix != ".pt" and dest.read_bytes() != z.read(member):
                    raise FileExistsError(
                        f"Existing data differs at {dest}. Use a fresh directory."
                    )
                continue
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(z.read(member))
            tmp.replace(dest)
    print("Pilot ready. Existing checkpoints preserved.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip", type=Path)
    p.add_argument("--data-only", action="store_true")
    args = p.parse_args()
    unpack(args.zip, Path.cwd(), not args.data_only)
