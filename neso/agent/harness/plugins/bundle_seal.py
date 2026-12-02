"""Verify an assembled native plugin without importing any capability runtime."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
GENERATED={'runtime_manifest.json','package_receipt.json','.agents/plugins/marketplace.json'}


def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')
def build(root=ROOT):
    files={}
    for file in sorted(root.rglob('*')):
        if any(x in {'__pycache__','.git','.venv','.ipynb_checkpoints'} for x in file.parts):continue
        rel=file.relative_to(root).as_posix()
        if file.is_symlink():raise ValueError('Bundle contains a symlink: '+rel)
        if file.is_file() and file.suffix not in {'.pyc','.pyo'} and rel not in GENERATED:files[rel]=sha(file.read_bytes())
    name=json.loads((root/'.codex-plugin/plugin.json').read_text())['name']
    return {'schema':'neso-capability-bundle-v1','runtime_sha256':sha(json.dumps(files,sort_keys=True,separators=(',',':')).encode()),'files':files,'python':'3.12','plugin':name}
def seal(root=ROOT):
    runtime=build(root);marketplace='plugin-runtime-'+runtime['runtime_sha256'][:16]
    name=runtime['plugin']
    catalog={'name':marketplace,'interface':{'displayName':'Episode plugins'},'plugins':[{'name':name,'source':{'source':'local','path':'./'},'category':'Productivity','policy':{'installation':'AVAILABLE','authentication':'ON_INSTALL'}}]}
    write(root/'.agents/plugins/marketplace.json',catalog)
    receipt={'name':name,'selector':name+'@'+marketplace,'runtime_sha256':runtime['runtime_sha256'],'marketplace_sha256':sha((root/'.agents/plugins/marketplace.json').read_bytes()),'skill_paths':{path.parent.name:path.relative_to(root).as_posix() for path in (root/'skills').glob('*/SKILL.md')}}
    write(root/'runtime_manifest.json',runtime);write(root/'package_receipt.json',receipt)
    return runtime
def check(root=ROOT):
    value=build(root);stored=json.loads((root/'runtime_manifest.json').read_text());receipt=json.loads((root/'package_receipt.json').read_text())
    if value!=stored or receipt['runtime_sha256']!=value['runtime_sha256']:raise ValueError('Assembled capability bundle changed')
    if receipt['marketplace_sha256']!=sha((root/'.agents/plugins/marketplace.json').read_bytes()):raise ValueError('Marketplace receipt mismatch')
    return value
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    print((check() if parser.parse_args().check else seal())['runtime_sha256'])
