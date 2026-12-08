#!/usr/bin/env python3
"""Verify the seven downloaded TRVB volumes and attach original archives to a GitHub DRAFT release.
Requires Python 3.10+ and an authenticated GitHub CLI (gh auth login).
Does not publish the draft, overwrite mismatched remote assets, or upload the manuscript.
"""
import argparse, hashlib, json, pathlib, shutil, subprocess, tempfile, zipfile

P=pathlib.Path
TAG='trvb-r12-evidence-20261208'
VOLUMES=('01_R12_core','02_R12_supporting','03_SIM01_and_GZ','04_CG01A','05_CG01B_to_D','06_CG01E_to_F','07_CG01G_to_MO')

def run(*cmd,capture=False):
    return subprocess.run(cmd,check=True,text=True,capture_output=capture).stdout

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',default='MeucoMei/TRVB-GZ01')
    ap.add_argument('--directory',type=P,default=P(__file__).resolve().parent)
    ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args(); d=args.directory.resolve()
    manifest_path=d/'TRVB_R12_upload_manifest.json'; m=json.loads(manifest_path.read_text(encoding='utf-8'))
    expected={r['name']:r for r in m['assets']}
    missing=[str(d/f'TRVB_R12_{v}.zip') for v in VOLUMES if not (d/f'TRVB_R12_{v}.zip').is_file()]
    if missing: raise SystemExit('Missing volumes:\n'+'\n'.join(missing))
    with tempfile.TemporaryDirectory(prefix='trvb-r12-') as tmp:
        t=P(tmp); actual={}
        for v in VOLUMES:
            with zipfile.ZipFile(d/f'TRVB_R12_{v}.zip') as z:
                for i in z.infolist():
                    if not i.filename.startswith('assets/') or i.is_dir():continue
                    name=i.filename.removeprefix('assets/')
                    if name not in expected or '/' in name or '\\' in name or name in actual:raise RuntimeError(f'Unexpected or duplicate entry: {name}')
                    p=t/name
                    with z.open(i) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
                    r=expected[name]
                    if p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:raise RuntimeError(f'SHA-256 mismatch: {name}')
                    actual[name]=p
        if set(actual)!=set(expected):raise RuntimeError('Missing assets: '+str(set(expected)-set(actual)))
        print(f'Verified {len(actual)} assets, {sum(p.stat().st_size for p in actual.values())} bytes.',flush=True)
        if args.verify_only:return
        if not shutil.which('gh'):raise SystemExit('Install GitHub CLI first: https://cli.github.com/')
        run('gh','auth','status')
        # A public repository draft release remains unpublished until deliberately released.
        try:
            info=json.loads(run('gh','release','view',TAG,'--repo',args.repo,'--json','isDraft,assets,url',capture=True))
        except subprocess.CalledProcessError:
            run('gh','release','create',TAG,'--repo',args.repo,'--draft','--title','TRVB R12 reproducibility evidence','--notes','Recovered original evidence archives and SHA-256 manifest. Includes failed runs; availability of every historical upstream source is not certified. Review anonymization before publication.')
            info=json.loads(run('gh','release','view',TAG,'--repo',args.repo,'--json','isDraft,assets,url',capture=True))
        if not info['isDraft']:raise SystemExit('Existing release is published; refusing automatic modification.')
        for name in ('TRVB_R12_upload_manifest.json','TRVB_R12_SHA256SUMS.txt'):
            p=d/name
            if not p.is_file():raise SystemExit(f'Missing {name}')
            actual[name]=p
        existing={a['name']:a for a in info.get('assets',[])}
        for name,p in actual.items():
            if name in existing:
                with tempfile.TemporaryDirectory() as verify:
                    run('gh','release','download',TAG,'--repo',args.repo,'--pattern',name,'--dir',verify)
                    if sha(P(verify)/name)!=sha(p):raise RuntimeError(f'Existing remote asset differs: {name}; no overwrite performed.')
                print('Already verified:',name,flush=True)
            else:
                run('gh','release','upload',TAG,str(p),'--repo',args.repo)
        # Full byte-level verification from GitHub after upload (not just asset size).
        for name,p in actual.items():
            with tempfile.TemporaryDirectory() as verify:
                run('gh','release','download',TAG,'--repo',args.repo,'--pattern',name,'--dir',verify)
                if sha(P(verify)/name)!=sha(p):raise RuntimeError(f'Remote verification failed: {name}')
        print(f'All {len(actual)} release assets uploaded and verified. DRAFT ONLY: {info["url"]}')

if __name__=='__main__':main()
