"""Put the three datasets and the code in one zip file for publication.

Example:  python make_zip.py
"""

import zipfile
from pathlib import Path

from settings import OUT

ROOT = "SynElecTh"             # name of the folder in the zip file


def main():
    paths = [OUT / name for name in ("README.md", "LICENSE", "CITATION.cff")]
    for part in ("metadata", "sources", "code"):
        paths += [path for path in sorted((OUT / part).rglob("*"))
                  if path.is_file() and path.suffix != ".pyc"
                  and not path.name.startswith(".")]

    upload = OUT.parent / "SynElecTh_upload"
    upload.mkdir(exist_ok=True)
    target = upload / f"{ROOT}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, Path(ROOT) / path.relative_to(OUT))
    with zipfile.ZipFile(target) as archive:
        if archive.testzip():
            raise SystemExit("The zip file is damaged.")
    print(target, round(target.stat().st_size / 1e9, 2), "GB")


if __name__ == "__main__":
    main()
