"""Read-only Stage 2 audit and preservation manifest; also checks independent loading."""
import os,json,hashlib,subprocess,sys,collections
from pathlib import Path
from common import ROOT,save,sha,tokens

def manifest(base):
    return {str(p.relative_to(base)):sha(p) for p in sorted(base.rglob('*')) if p.is_file() and not {'runtime','__pycache__'}&set(p.relative_to(base).parts)}

def main():
    base=Path(os.environ.get('STAGE2_ROOT',str(ROOT.parent/'task6_spl_stage2'))).resolve()
    dest=ROOT/'audit_stage2'; dest.mkdir(exist_ok=True)
    path=dest/'original_manifest.json'
    current=manifest(base)
    if path.exists(): assert json.loads(path.read_text())==current,'Stage 2 changed'
    else: path.write_text(json.dumps(current,indent=2))
    splits={s:[json.loads(x) for x in (base/f'data/{s}.jsonl').read_text().splitlines()] for s in ['train','validation','test']}
    keys={s:{json.dumps(r['ir'],separators=(',',':')) for r in rows} for s,rows in splits.items()}
    normalize=lambda t:' '.join(tokens(t))
    pairs=[('train','validation'),('train','test'),('validation','test')]
    overlap={a+'/'+b:dict(semantics=len(keys[a]&keys[b]),exact_spl=len({r['spl'] for r in splits[a]}&{r['spl'] for r in splits[b]}),normalized_spl=len({normalize(r['spl']) for r in splits[a]}&{normalize(r['spl']) for r in splits[b]})) for a,b in pairs}
    code='import model,keras; from translate import Translator; t=Translator(); print(t.model.count_params()); print(t.to_batch(["Set the value to 4, add 3, then print it."])); print(t.from_batch([__import__("common").shell("You are a big big hero. You are the sum of yourself and the sum of a hero and a big hero. Open your heart.")]))'
    # Disallow .pyc writes into the historical directory.
    proc=subprocess.run([sys.executable,'-B','-c',code],cwd=base,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True,timeout=150)
    result=dict(overlap=overlap,independent_process=dict(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr),file_count=len(current),model_sha256=current['models/spl_translator_stage2.keras'])
    save('audit_stage2/audit_results.json',result)
    assert proc.returncode==0,result
    assert manifest(base)==current,'Read-only audit changed Stage 2'
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
