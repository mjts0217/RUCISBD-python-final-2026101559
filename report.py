"""Export the final, user-edited Chinese Word paper as PDF without rebuilding its layout."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import fitz

ROOT = Path(__file__).resolve().parent
NAME = "李泽涵"
STUDENT_ID = "2026101559"
GITHUB = "https://github.com/mjts0217/RUCISBD-python-final-2026101559"
STEM = f"{NAME}{STUDENT_ID}期末大作业"

def validate_word(path: Path) -> None:
    """Check that the report is a real DOCX and contains the expected project identity."""
    if not path.is_file():
        raise FileNotFoundError(f"Word report not found: {path}")
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    text = "".join(root.itertext())
    compact = "".join(text.split())
    for item in (NAME, STUDENT_ID, GITHUB):
        if item not in compact:
            raise ValueError(f"Word report is missing required information: {item}")

def export_pdf(docx: Path, output: Path, office: str | None = None) -> Path:
    """Convert via LibreOffice in a separate temporary profile; validate before copying."""
    docx, output = docx.resolve(), output.resolve()
    validate_word(docx)
    executable = office or shutil.which("soffice") or shutil.which("libreoffice")
    if not executable:
        raise RuntimeError("LibreOffice not found. Open the DOCX with Word/WPS and export to PDF.")
    if output.suffix.lower() != ".pdf":
        raise ValueError("Output file must use the .pdf extension.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bike-report-") as td:
        tmp = Path(td)
        profile = (tmp / "lo-profile").as_uri()
        command = [executable, f"-env:UserInstallation={profile}", "--headless",
                   "--convert-to", "pdf:writer_pdf_Export", "--outdir", str(tmp), str(docx)]
        proc = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        result = tmp / f"{docx.stem}.pdf"
        if not result.is_file():
            raise RuntimeError(f"PDF conversion did not produce a file. {proc.stderr.strip()}")
        with fitz.open(result) as pdf:
            if not 1 <= len(pdf) <= 15:
                raise ValueError(f"Report has {len(pdf)} pages; the course limit is 15.")
            text = "".join("".join(p.get_text() for p in pdf).split())
            for item in (NAME, STUDENT_ID, GITHUB):
                if item not in text:
                    raise ValueError(f"Generated PDF is missing required information: {item}")
            pages = len(pdf)
        shutil.copyfile(result, output)
    print(f"Generated {output} ({pages} pages).")
    return output

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", type=Path, default=ROOT / f"{STEM}.docx")
    parser.add_argument("--output", type=Path, default=ROOT / f"{STEM}.pdf")
    parser.add_argument("--office", help="Optional full path to soffice/libreoffice executable.")
    args = parser.parse_args()
    try:
        export_pdf(args.docx, args.output, args.office)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as exc:
        print(f"Report export failed: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
