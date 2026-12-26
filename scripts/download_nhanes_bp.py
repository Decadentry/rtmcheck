"""Download the NHANES 2013-2014 blood-pressure (BPX_H) and demographics (DEMO_H) files.

Source: US CDC National Center for Health Statistics, https://wwwn.cdc.gov/nchs/nhanes/.
NHANES public-use data are in the public domain (US federal government work); please
cite NCHS. The files are saved to data/ and are not part of the repository.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/"
FILES = ["BPX_H.xpt", "DEMO_H.xpt"]


def main(out: str = "data") -> int:
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        target = d / f
        if target.exists() and target.stat().st_size > 0:
            print(f"have {target}")
            continue
        print(f"downloading {BASE + f}")
        with urllib.request.urlopen(BASE + f, timeout=120) as r:
            target.write_bytes(r.read())
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
