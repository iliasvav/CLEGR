#!/usr/bin/env python3
"""Read-only export of exact CLEGR source files needed for Qwen3.5 integration.

Run from the CLEGR/CLEGR directory. Writes a small zip containing ONLY source
code and a manifest. No datasets, secrets, weights, or checkpoints are read.
"""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path.cwd().resolve()
OUT = ROOT / 'clegr_qwen35_integration_sources.zip'
PATHS = [
    'src/models/llm/llm_wrapper.py',
    'src/models/glm/base.py',
    'src/models/glm/teaglm.py',
    'src/pretrain/tea_glm.py',
    'src/pretrain/_teaglm/get_pc.py',
    'src/pretrain/base_trainer.py',
    'src/utils.py',
    'pretrain.py',
    'training.py',
    'src/data/compact_clegr.py',
]

def main():
    if not (ROOT / 'training.py').is_file():
        raise SystemExit('Run from CLEGR/CLEGR, where training.py is present.')
    manifest = {'source_root': 'CLEGR/CLEGR', 'files': {}, 'missing': []}
    with zipfile.ZipFile(OUT, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in PATHS:
            path = (ROOT / rel).resolve()
            if not path.is_relative_to(ROOT):
                raise RuntimeError(f'Unsafe path: {rel}')
            if not path.is_file():
                manifest['missing'].append(rel)
                print(f'MISSING {rel}')
                continue
            contents = path.read_bytes()
            digest = hashlib.sha256(contents).hexdigest()
            manifest['files'][rel] = {'sha256': digest, 'bytes': len(contents)}
            zf.writestr(rel, contents)
            print(f'ADDED {rel} ({len(contents)} bytes, SHA256 {digest[:12]})')
        zf.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(f'\nCreated {OUT} ({OUT.stat().st_size} bytes)')
    print('No source files were changed. No dataset or model files were added.')
    print('Upload the zip file here for an exact, minimal integration patch.')

if __name__ == '__main__':
    main()
