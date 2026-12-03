"""A webalkalmazás közzététele Hugging Face Spaces-en, egy lépésben.

A Docker Space fizetős, ezért ingyenes Gradio SDK-s Space-et használunk: a
deploy/space/app.py indító tölti le a modelleket és indítja el a Streamlit appot.

Előfeltétel (egyszer): ingyenes HF fiók, majd bejelentkezés egy írási jogú tokennel:
    .venv\Scripts\hf auth login

Használat:
    python scripts/deploy_space.py FELHASZNALO/music-emotion-ai

Lépések:
1. az Android APK újraépítése a Space nyilvános címével (mobile/android/build_apk.ps1),
   így a telefonos app a felhőben futó szervert nyitja meg, és az APK a weboldalról letölthető;
2. a Space létrehozása, ha még nincs (Gradio SDK, nyilvános);
3. a futtatáshoz szükséges fájlok feltöltése (kód, app, betanított modellek, a deploy/space
   tartalma) – a dataset és a próbafájlok nem kerülnek fel.
A Space ezután felépül (kb. 10–15 perc), utána elérhető a címen.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SPACE_FILES = ROOT / "deploy" / "space"  # app.py, requirements.txt, packages.txt, README.md
INCLUDE = ["src", "app", ".streamlit", "models"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "static")


def space_url(space_id: str) -> str:
    """A Space közvetlen címe: https://felhasznalo-nev.hf.space"""
    owner, name = space_id.split("/")
    return f"https://{owner}-{name}".lower().replace("_", "-").replace(".", "-") + ".hf.space"


def build_apk(url: str) -> None:
    script = ROOT / "mobile" / "android" / "build_apk.ps1"
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-ServerUrl", url],
        check=True,
    )


def stage(target: Path) -> None:
    for item in INCLUDE:
        shutil.copytree(ROOT / item, target / item, ignore=SKIP)
    for file in SPACE_FILES.iterdir():
        shutil.copy2(file, target / file.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("space", help="FELHASZNALO/space-nev, pl. kovacs/music-emotion-ai")
    parser.add_argument("--skip-apk", action="store_true", help="az APK újraépítése nélkül")
    args = parser.parse_args()
    if args.space.count("/") != 1:
        sys.exit("A Space azonosítója FELHASZNALO/NEV alakú legyen.")

    url = space_url(args.space)
    if not args.skip_apk:
        build_apk(url)
    if not (ROOT / "models" / "meta.json").exists():
        sys.exit("Hiányzik a models/ mappa tartalma – előbb: python scripts/export_models.py")

    api = HfApi()
    # Nyilvános kell legyen: a telefonos app és a látogatók bejelentkezés nélkül nyitják meg
    api.create_repo(args.space, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(
            repo_id=args.space, repo_type="space", folder_path=tmp,
            commit_message="App frissítése", delete_patterns=["src/**", "app/**", "models/**"],
        )
    print(f"Feltöltve. Építés állapota: https://huggingface.co/spaces/{args.space}")
    print(f"Az app címe (ezt nyitja meg a telefonos app is): {url}")


if __name__ == "__main__":
    main()
