"""One formal evaluation per comparator, frozen artifacts and common judge."""
import json,sys,time,collections,multiprocessing,os
from concurrent.futures import ProcessPoolExecutor
from common import ROOT,sha,load,save,trajectory,configure
import evaluate as e
from experiment31 import BASE,read,write
def freeze():
    f=load('models/freeze.json'); assert f['model_sha256']==sha(ROOT/'models/spl_translator_stage3_1.keras')
    for p,h in load('datasets/seal.json')['hashes'].items(): assert sha(ROOT/p)==h,p
    files=list(ROOT.glob('*.py'))+list((ROOT/'tools_packages').rglob('*.py'))+[ROOT/'protocol.md',ROOT/'PROTOCOL_STAGE3_1.md',ROOT/'configs/experiment.json',ROOT/'vocab.json',ROOT/'datasets/seal.json',ROOT/'models/spl_translator_stage3_1.keras']+list((ROOT/'datasets').glob('*.jsonl'))
    baseline_files=list(BASE.glob('*.py'))+list((BASE/'tools_packages').rglob('*.py'))+[BASE/'vocab.json',BASE/'configs/experiment.json',BASE/'models/spl_translator_stage3.keras',BASE/'datasets/sealed.jsonl']
    save('models/final_freeze.json',dict(unix=time.time(),hashes={str(p.relative_to(ROOT)):sha(p) for p in files},baseline_hashes={str(p.relative_to(BASE)):sha(p) for p in baseline_files},baseline_model_sha256=sha(BASE/'models/spl_translator_stage3.keras'),baseline_vocab_sha256=sha(BASE/'vocab.json'),selection='validation loss only; test not predicted'))
def evaluate(tag,score_saved=False):
    freeze_record=load('models/final_freeze.json')
    for p,h in freeze_record['hashes'].items(): assert sha(ROOT/p)==h,p
    assert sha(BASE/'models/spl_translator_stage3.keras')==freeze_record['baseline_model_sha256']
    for p,h in freeze_record['baseline_hashes'].items(): assert sha(BASE/p)==h,p
    lock=ROOT/f'logs/formal_{tag}.lock'
    if score_saved:
        assert tag=='stage3' and lock.exists() and not (ROOT/f'logs/{tag}_results.jsonl').exists()
    else: lock.open('x').write(str(time.time()))
    start=time.monotonic(); rs=[]
    names=['sealed'] if tag in ['random','disabled'] else ['sealed','historical_continuous','historical_challenge','historical_arithmetic','historical_constants','historical_free40','old_sealed']
    for name in names:
        pp=BASE/'datasets/sealed.jsonl' if name=='old_sealed' else ROOT/f'datasets/{name}.jsonl'
        for i,r in enumerate(read(pp)):
            r=dict(r,original_id=r['id'],id=f'{name}/{i:05d}',dataset=name)
            if 'input' in r: r.update(spl=r['input'],ir=None,english=None,group='historical_numeric_only')
            else: r['group']=r.get('group',r.get('kind',name))
            rs.append(r)
    source_cache=ROOT/'logs/formal_source_execution.json'
    if source_cache.exists(): source=json.loads(source_cache.read_text())
    else: source={}
    missing=[r for r in rs if r['id'] not in source]
    if missing:
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=e.pool_init) as pool:
            for r,ex in zip(missing,pool.map(e.observe,[r['spl'] for r in missing],chunksize=16)): source[r['id']]=dict(spl_sha256=__import__('hashlib').sha256(r['spl'].encode()).hexdigest(),execution=ex)
        save('logs/formal_source_execution.json',source)
    for r in rs:
        ex=source[r['id']]['execution']; expected=trajectory(r['ir']) if r['ir'] else None
        assert source[r['id']]['spl_sha256']==__import__('hashlib').sha256(r['spl'].encode()).hexdigest()
        assert ex['success'] and ex['stdout']==str(expected[-1] if expected else r['expected']),r['id']
        if expected: assert ex['trace']==expected,r['id']
    print('Source execution verified',tag,len(rs),flush=True)
    if score_saved:
        expected_requests=[dict(id=r['id'],direction=d,text=r[f]) for r in rs for d,f in [('to-spl','english'),('from-spl','spl')] if r[f] is not None]
        assert json.loads((ROOT/'runtime/baseline_requests.json').read_text())==expected_requests
        frozen_predictions=ROOT/'runtime/baseline_predictions.json'
        assert sha(frozen_predictions)==load('reports/evaluation_serialization_amendment.json')['saved_predictions_sha256']
        raw=json.loads(frozen_predictions.read_text()); pred={(r['id'],r['direction']):r for r in raw}
        assert set(pred)=={(r['id'],r['direction']) for r in expected_requests}
    else: pred=e.predict(rs,'stage2' if tag=='stage3' else 'stage3' if tag=='stage3_1' else tag,BASE)
    for v in pred.values():
        v.setdefault('raw_neural',v.get('output','')); v.setdefault('output',''); v.setdefault('eos',False)
    # Persist raw first outputs BEFORE scoring so exceptions cannot erase predictions.
    write(ROOT/f'logs/{tag}_raw_predictions.jsonl',[{**v,'id':i,'direction':d} for (i,d),v in pred.items()])
    results=e.score(rs,pred,tag)
    for r in results: r['source_execution']=source[r['id']]['execution']
    write(ROOT/f'logs/{tag}_results.jsonl',results)
    groups={}
    for r in results:
        for g in [r['dataset'],r['dataset']+'/'+r['group']]: groups.setdefault(g,[]).append(r)
    metrics={}
    for g,rr in groups.items():
        m=e.metrics(rr)
        m['forward_eos']=sum(r['forward'].get('eos',False) for r in rr); m['reverse_eos']=sum(r['reverse'].get('eos',False) for r in rr)
        for d in ['forward','reverse']: m[d+'_rejected']=len(rr)-m[d+'_accepted']
        metrics[g]=m
    save(f'logs/{tag}_metrics.json',dict(groups=metrics,seconds=time.monotonic()-start,resumed_scoring_from_saved_first_predictions=score_saved,freeze_sha256=sha(ROOT/'models/final_freeze.json')))
    print(tag,'complete',len(results),'seconds',time.monotonic()-start,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze': freeze()
    else: evaluate(sys.argv[1],score_saved='--score-saved' in sys.argv)
