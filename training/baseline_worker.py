"""Isolated original Stage 2 inference. Input contains only IDs and source texts."""
import sys,os,json
from pathlib import Path
base=Path(sys.argv[1]).resolve(); request=Path(sys.argv[2]); output=Path(sys.argv[3])
sys.path=[str(base)]+[p for p in sys.path if Path(p or '.').resolve()!=Path(__file__).resolve().parent]
os.chdir(base)
from translate import Translator
from scope import check
t=Translator(); requests=json.loads(request.read_text()); result=[]
for direction in ['to-spl','from-spl']:
    pending=[]
    for r in requests:
        if r['direction']!=direction: continue
        try: check(direction,r['text'],t.spec); pending.append(r)
        except Exception as e: result.append(dict(id=r['id'],direction=direction,accepted=False,error=str(e)))
    for i in range(0,len(pending),32):
        batch=pending[i:i+32]
        try:
            outputs=(t.to_batch if direction=='to-spl' else t.from_batch)([r['text'] for r in batch])
            for r,o,e in zip(batch,outputs,t.last_eos):
                raw=o.split('Romeo:\n',1)[1].rsplit('\n\n[Exeunt]',1)[0] if direction=='to-spl' else o
                result.append(dict(id=r['id'],direction=direction,accepted=True,output=o,eos=e,raw_neural=raw))
        except Exception as e:
            result += [dict(id=r['id'],direction=direction,accepted=True,error=str(e),output='',eos=False) for r in batch]
output.write_text(json.dumps(result))
print('Original Stage 2 predictions',len(result))
