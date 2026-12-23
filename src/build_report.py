"""Raporu PDF'e çevirir: ``reports/rapor.html`` → ``reports/rapor.pdf``.

Kullanım (repo kökünden):  python -m src.build_report

Neden tarayıcı? HTML/CSS'i en doğru basan araç tarayıcının kendisi; Edge ya da Chrome zaten kurulu
olduğu için ek Python paketi gerekmez. Tarayıcı görünmeden (headless) açılır, dosyayı yazıp kapanır.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.config import REPORTS_DIR

HTML_PATH = REPORTS_DIR / "rapor.html"
PDF_PATH = REPORTS_DIR / "rapor.pdf"
BROWSER_NAMES = ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser", "microsoft-edge")
WINDOWS_SUFFIXES = ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")


def find_browser() -> str:
    """Kurulu ilk Chromium tabanlı tarayıcı: önce PATH, sonra Windows'un program klasörleri."""
    for name in BROWSER_NAMES:
        if path := shutil.which(name):
            return path
    for variable in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for suffix in WINDOWS_SUFFIXES:
            if (root := os.environ.get(variable)) and (candidate := Path(root) / suffix).exists():
                return str(candidate)
    raise FileNotFoundError("Edge ya da Chrome bulunamadı; reports/rapor.html'i tarayıcıdan PDF olarak yazdırın")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe harfler
    PDF_PATH.unlink(missing_ok=True)  # eski dosya kalırsa başarısız bir baskı fark edilmezdi
    # Ayrı profil: açık olan tarayıcı oturumuna bağlanmasın
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([find_browser(), "--headless", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", f"--print-to-pdf={PDF_PATH}", HTML_PATH.as_uri()],
                       check=True, timeout=120, capture_output=True)
    if not PDF_PATH.exists():
        raise RuntimeError("PDF oluşmadı")
    print(f"Yazıldı: {PDF_PATH.name} ({PDF_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
