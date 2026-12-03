"""Build a self-contained Kaggle notebook from the locally reviewed labels.

Usage: py tools/make_kaggle_notebook.py round0
The notebook fetches the original public dataset at a pinned source commit.
It embeds the reviewed labels, so it does not require publishing local changes first.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'https://github.com/VinUni-AI20k/K5-L2L3-Lab-Day19-ActiveLearning-Pipeline/archive/2e0c323.zip'


def build(round_name):
    files = {}
    for path in [ROOT / 'labels/test.xml', ROOT / 'labels/test.sha256']:
        files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding='utf-8')
    for index in range(int(round_name[-1]) + 1):
        for folder, suffix in [('labels', '.xml'), ('selections', '.txt')]:
            path = ROOT / folder / f'round{index}{suffix}'
            files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding='utf-8')
    cells = []
    def cell(kind, source):
        item = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True)}
        if kind == 'code':
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    cell('markdown', '# Day 19 — Active Learning on Kaggle GPU\n\n'
         f'Run: **{round_name}**, YOLO26n, 50 epochs, 640 px, freeze=23. '
         'Original lab images are fetched from a pinned public source. Test and training '
         'annotations were prepared with AI assistance and visually inspected before training. '
         'No model predictions are used to create test labels.\n\n'
         'Run this version once per round. Download the results ZIP, review the next batch '
         'locally, then build and upload the next version. Evaluation metrics are computed by '
         'the original lab code. The test set is never used for training or selecting checkpoints.')
    cell('code', 'import subprocess, sys\n'
         'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.215"], check=True)\n'
         'import torch, ultralytics\n'
         'print("Torch:", torch.__version__, "Ultralytics:", ultralytics.__version__)\n'
         'assert torch.cuda.is_available(), "Enable a GPU accelerator in Kaggle settings."\n'
         'print("GPU:", torch.cuda.get_device_name(0))\n')
    cell('code', 'from pathlib import Path\nimport io, json, shutil, zipfile, urllib.request, os\n'
         f'SOURCE_URL = {SOURCE!r}\n'
         'ROOT = Path("/kaggle/working/day19")\n'
         'ROOT.mkdir(parents=True, exist_ok=True)\n'
         'with urllib.request.urlopen(SOURCE_URL) as response:\n'
         '    archive_bytes = response.read()\n'
         'with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:\n'
         '    prefix = archive.namelist()[0].split("/")[0] + "/"\n'
         '    for member in archive.infolist():\n'
         '        relative = Path(member.filename.removeprefix(prefix))\n'
         '        if member.is_dir() or not relative.parts or ".." in relative.parts or relative.is_absolute():\n'
         '            continue\n'
         '        target = ROOT / relative\n'
         '        target.parent.mkdir(parents=True, exist_ok=True)\n'
         '        target.write_bytes(archive.read(member))\n'
         f'REVIEWED_FILES = {files!r}\n'
         'for relative, content in REVIEWED_FILES.items():\n'
         '    path = ROOT / relative\n'
         '    path.parent.mkdir(parents=True, exist_ok=True)\n'
         '    path.write_bytes(content.encode("utf-8"))\n'
         'os.chdir(ROOT)\nsys.path.insert(0, str(ROOT / "tools"))\n'
         'from core import frozen_test\n'
         'truth, digest = frozen_test()\nprint("Frozen test:", len(truth), digest)\n')
    cell('code', f'ROUND = {round_name!r}\nWEIGHTS = "yolo26n.pt"\n'
         'subprocess.run([sys.executable, "tools/train.py", ROUND, "--weights", WEIGHTS], check=True)\n'
         'artifact = ROOT / "out" / f"{ROUND}_results.zip"\n'
         'destination = Path("/kaggle/working") / artifact.name\n'
         'shutil.copy2(artifact, destination)\n'
         'print("Completed:", destination, destination.stat().st_size, "bytes")\n'
         'from IPython.display import FileLink, display\ndisplay(FileLink(str(destination)))\n')
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11'}}, 'nbformat': 4, 'nbformat_minor': 5}
    target = ROOT / 'notebooks/Day19_Kaggle.ipynb'
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', choices=['round0', 'round1', 'round2'])
    print(build(parser.parse_args().round))
