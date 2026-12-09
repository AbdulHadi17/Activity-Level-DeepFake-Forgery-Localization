import json
from pathlib import Path

patch = Path('patches/m5_btoa_training.patch').read_text(encoding='utf-8')
config = Path('configs/m5_btoa_tadiff.yaml').read_text(encoding='utf-8')

setup = """from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import importlib.util, json, os, shutil, subprocess, sys
import torch

original = Path('/content/activityforensics')
worktree = Path('/content/activityforensics-m5')
drive_dir = Path('/content/drive/MyDrive/GI-Forensics')
protocol_dir = drive_dir / 'm5-btoa'
revision = '8717fdbe20ef973c9ef079542a027cf15ef9773a'
assert original.is_dir(), 'Run the M2 checkout cell first.'
assert (drive_dir / 'feat.zip').is_file(), 'Persistent feature ZIP missing.'
assert (protocol_dir / 'split_manifest.json').is_file(), 'Run 04_m5_source_split.ipynb first.'
assert torch.cuda.is_available(), 'Select a Colab GPU runtime.'
assert subprocess.check_output(['git', '-C', str(original), 'rev-parse', 'HEAD'], text=True).strip() == revision
manifest = json.loads((protocol_dir / 'split_manifest.json').read_text(encoding='utf-8'))
assert manifest['protocol'] == 'm5-btoa-v1'
assert manifest['source_train_val_overlap'] == manifest['source_train_target_overlap'] == manifest['source_val_target_overlap'] == 0

if not worktree.exists():
    subprocess.run(['git', '-C', str(original), 'worktree', 'add', '--detach', str(worktree), revision], check=True)
assert subprocess.check_output(['git', '-C', str(worktree), 'rev-parse', 'HEAD'], text=True).strip() == revision
patch_text = PATCH_PLACEHOLDER
check = subprocess.run(['git', 'apply', '--check', '-'], input=patch_text, text=True, cwd=worktree, capture_output=True)
if check.returncode == 0:
    subprocess.run(['git', 'apply', '-'], input=patch_text, text=True, cwd=worktree, check=True)
else:
    subprocess.run(['git', 'apply', '--reverse', '--check', '-'], input=patch_text, text=True, cwd=worktree, check=True)
config_text = CONFIG_PLACEHOLDER
config_path = worktree / 'configs/m5_btoa_tadiff.yaml'
if config_path.exists():
    assert config_path.read_text(encoding='utf-8') == config_text, 'Existing run config differs.'
else:
    config_path.write_text(config_text, encoding='utf-8')
build_dir = original / 'libs/utils'
subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'], cwd=build_dir, check=True)
if importlib.util.find_spec('terminaltables') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'terminaltables'], check=True)
print('Pinned revision:', revision)
print('Source-only split counts:', manifest['counts'])
print('No target test split is listed in the training config.')
"""
setup = setup.replace('PATCH_PLACEHOLDER', repr(patch)).replace('CONFIG_PLACEHOLDER', repr(config))

stage = """assert 'manifest' in globals() and 'protocol_dir' in globals(), 'Run setup cell first.'
staged = Path('/content/m5-btoa-data')
annot = staged / 'annot'
feat = staged / 'feat/01a.2a_L14'
annot.mkdir(parents=True, exist_ok=True)
feat.mkdir(parents=True, exist_ok=True)
split_names = ('train@fcvg', 'train@ltx', 'val@fcvg', 'val@ltx')
rows = []
for name in split_names:
    source = protocol_dir / 'annot' / f'{name}.txt'
    assert source.is_file(), source
    destination = annot / source.name
    if destination.exists():
        assert destination.read_bytes() == source.read_bytes(), f'Staged annotation differs: {destination}'
    else:
        shutil.copyfile(source, destination)
    split_rows = source.read_text(encoding='utf-8').splitlines()
    assert len(split_rows) == manifest['counts'][name]
    rows.extend(split_rows)
assert len(rows) == 1704, 'Unexpected source training + validation size.'
filenames = {row.split()[0].removesuffix('.mp4') + '.npy' for row in rows}
assert len(filenames) == len(rows), 'Duplicate source feature filename.'
free_gb = shutil.disk_usage('/content').free / 1024**3
assert free_gb >= 5, f'Only {free_gb:.2f} GB free in /content.'
copied = skipped = 0
with ZipFile(drive_dir / 'feat.zip') as archive:
    members = {PurePosixPath(n).name: n for n in archive.namelist()
               if PurePosixPath(n).parent.name == '01a.2a_L14' and n.endswith('.npy')}
    missing = filenames - members.keys()
    assert not missing, f'Missing official features: {list(missing)[:3]}'
    for filename in sorted(filenames):
        member = members[filename]
        destination = feat / filename
        if destination.is_file() and destination.stat().st_size == archive.getinfo(member).file_size:
            skipped += 1
            continue
        with archive.open(member) as source, destination.open('wb') as target:
            shutil.copyfileobj(source, target)
        copied += 1
link = Path('/home/users/xxx/scratch/dataset/vidf/m5-btoa')
link.parent.mkdir(parents=True, exist_ok=True)
if link.is_symlink():
    assert link.resolve() == annot.resolve(), 'Dataset link points to another directory.'
else:
    assert not link.exists(), f'Unexpected dataset path: {link}'
    link.symlink_to(annot, target_is_directory=True)
print('Features staged from persistent Drive ZIP:', copied, 'copied,', skipped, 'already present')
print('Local temporary dataset:', staged)
print('Checkpoints will be saved separately to Drive; /content staging disappears when Colab ends.')
"""

train = """RUN_35_EPOCHS = False  # Change to True only after explicit approval for the long baseline run.
assert RUN_35_EPOCHS, 'Training is intentionally disabled until the 35-epoch run is approved.'
assert 'link' in globals() and link.is_symlink(), 'Run setup and staging cells first.'
output = protocol_dir / 'tadiff'
output.mkdir(parents=True, exist_ok=True)
command = [sys.executable, 'train.py', '--config', str(config_path), '--output', str(output)]
latest = output / 'last.pt'
if latest.is_file():
    command += ['--resume', str(latest)]
env = os.environ.copy()
env['PYTHONPATH'] = str(build_dir) + os.pathsep + env.get('PYTHONPATH', '')
print('Training source FCVG/LTX; selecting only on held-out source validation.')
print('Persistent checkpoints:', output)
subprocess.run(command, cwd=worktree, env=env, check=True)
assert (output / 'best_source.pt').is_file() and latest.is_file()
saved = torch.load(latest, map_location='cpu', weights_only=False)
print('Finished epoch:', saved['epoch'], 'best source validation AP:', saved['best_source_ap'])
print('Target test has NOT been evaluated or used for selection.')
"""

def markdown(value):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': value.splitlines(keepends=True)}

def code(value):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {},
            'outputs': [], 'source': value.splitlines(keepends=True)}

notebook = {
    'cells': [
        markdown('# M5 — Full B→A TADiff baseline (prepared, not started)\n'
                 'The pinned upstream trainer is patched only in a separate Colab worktree to save/resume checkpoints and select on source-only validation. '
                 'The original checkout stays clean. Run setup and staging first; the training cell remains disabled until explicit approval.\n'),
        code(setup),
        markdown('## Stage source features\n'
                 'Copy only the 1,704 FCVG/LTX source-train and source-validation features from the already-downloaded Drive ZIP to temporary Colab storage. '
                 'No new large download. On a fresh Colab session this must be repeated; the ZIP and checkpoints remain in Drive.\n'),
        code(stage),
        markdown('## Long training — approval gate\n'
                 'This uses the released TADiff model, 30 training epochs plus 5 warm-up epochs, batch size 32 and seed 0. '
                 'Source validation (91 FCVG + 80 LTX) is evaluated each epoch; best and last checkpoints are saved to Drive. '
                 'Wan/SciFi/VACE target test data are not loaded here.\n'),
        code(train),
    ],
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                 'language_info': {'name': 'python'}},
    'nbformat': 4,
    'nbformat_minor': 5,
}
Path('notebooks/06_m5_tadiff_btoa.ipynb').write_text(
    json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print('Wrote notebooks/06_m5_tadiff_btoa.ipynb')
