import json,random,time,itertools,collections,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from common import ROOT,load,save,sha,tokens,canonical,trajectory
from data_design import row
from execution import validate_label,pool_init

# 旧 Stage 3 数据准备脚本，非 Stage 3.1 当前配方（后者见 experiment31.py）。
# read/write 读写每行一条 JSON；key 为完整有序 IR 提供稳定比较形式。
def read(p): return [json.loads(s) for s in p.read_text().splitlines()]
def write(p,rows): p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def key(ir): return json.dumps(ir,separators=(',',':'))

# 输入旧 Stage 2 数据和实验配置，输出扩展标签、词表、交集审计与 seal。
# 已封存就拒绝覆盖；本次注释发布不运行它、不重建任何正式数据。
def main():
    if (ROOT/'datasets/seal.json').exists(): raise RuntimeError('Already sealed; refusing overwrite')
    cfg=load('configs/experiment.json'); rng=random.Random(cfg['seed']); start=time.monotonic()
    base=Path(os.environ.get('STAGE2_ROOT',str(ROOT.parent/'task6_spl_stage2')))
    old={s:read(base/f'data/{s}.jsonl') for s in ['train','validation','test']}
    forbidden={r['key'] for s in ['validation','test'] for r in old[s]}
    train=[dict(r,id='old_'+r['id'],group='train_old') for r in old['train']]
    # Preserve all original training rows; reserve old validation/test semantics from training.
    seen={key(r['ir']) for r in train}
    # 抽取 count 条1..3步更新的 IR，排除 avoid 中语义；限制单步数量保持组合覆盖。
    # avoid 会原地增加已选语义，以便后续验证/开发/测试继续避开。
    def fresh(count,avoid):
        result=[]; one_count=0
        while len(result)<count:
            updates=rng.choice([1,2,3])
            if updates==1 and one_count>=40: continue
            ir=[['SET',rng.randint(-16,16)]]+[[rng.choice(['ADD','SUB']),rng.randint(-16,16)] for _ in range(updates)]
            if key(ir) in avoid: continue
            avoid.add(key(ir)); result.append(ir); one_count+=updates==1
        return result
    newirs=fresh(cfg['new_state_train'],seen|forbidden)
    train += [row(ir,rng,'train_new',i) for i,ir in enumerate(newirs)]
    scalars=[n for n in range(-16,17) if key([['P',n,None]]) not in forbidden]
    for i in range(cfg['scalar_train']): train.append(row([['P',scalars[i%len(scalars)],None]],rng,'train_scalar',i))
    trainkeys={key(r['ir']) for r in train}
    avoid=trainkeys|forbidden
    validirs=fresh(cfg['new_validation'],avoid)
    valid=[row(ir,rng,'validation_new',i) for i,ir in enumerate(validirs)]
    valid += [dict(r,id='old_'+r['id'],group='validation_old') for r in old['validation']]
    dev=[row(ir,rng,'development',i) for i,ir in enumerate(fresh(cfg['development'],avoid))]
    # Fixed disjoint structures: role 3 + stage 4/5 combinations never appear in training.
    # Family 8/9 nested root combinations also never appear in training.
    final=[]; n=cfg['sealed_per_group']
    for group in ['seen_semantics_new_syntax','unseen_semantics_new_syntax','new_constant_trees','roles_stage','ood_nested']:
        source=newirs[:n] if group=='seen_semantics_new_syntax' else fresh(n,avoid)
        for i,ir in enumerate(source):
            if group=='new_constant_trees': ir=[['P',i%33-16,None]]
            fs=[8,9] if group in ['new_constant_trees','ood_nested'] else list(range(8))
            r=row(ir,rng,group,i,fs,role=3 if group!='new_constant_trees' else 0,stage=0 if group=='new_constant_trees' else 4 if group!='ood_nested' else 5,flip=False if group=='new_constant_trees' else None)
            r['semantic_seen']=key(ir) in trainkeys; final.append(r)
    sets={'train':train,'validation':valid,'development':dev,'sealed':final}
    # Byte-identical inherited labels retain their audited interpreter provenance.
    # Every newly rendered label is executed in this run.
    allrows=[r for rs in sets.values() for r in rs]
    audit=load('audit_stage2/original_manifest.json')
    for f in ['data/train.jsonl','logs/label_execution.jsonl']:
        assert sha(base/f)==audit[f],f
    previous={r['id']:r for r in read(base/'logs/label_execution.jsonl')}
    original={r['id']:r for r in old['train']}
    # 继承训练标签对照旧字节和真实执行证据；新生成标签才需要本轮重新执行。
    reused=[]; freshrows=[]
    import hashlib
    for r in allrows:
        if r.get('group')!='train_old': freshrows.append(r); continue
        oldid=r['id'][4:]; label=previous[oldid]; oldrow=original[oldid]
        assert r['spl']==oldrow['spl'] and r['ir']==oldrow['ir']
        ex=label['execution']; states=trajectory(r['ir'])
        assert ex['success'] and ex['stdout']==str(states[-1]) and ex['trace']==states
        reused.append(dict(id=r['id'],key=r['key'],execution=ex,validation_source='Stage 2 audited byte-identical original label',source_sha256=hashlib.sha256(r['spl'].encode()).hexdigest()))
    with ProcessPoolExecutor(max_workers=4,initializer=pool_init) as pool,(ROOT/'logs/label_execution.jsonl').open('w') as out:
        for result in reused: out.write(json.dumps(result)+'\n')
        for i,(r,ex) in enumerate(zip(freshrows,pool.map(validate_label,freshrows,chunksize=32))):
            out.write(json.dumps(dict(id=r['id'],validation_source='Stage 3 current interpreter execution',**ex))+'\n')
            if i%1000==0: out.flush(); print('New interpreter labels',i,'/',len(freshrows),'inherited verified',len(reused),flush=True)
    save('logs/label_provenance.json',dict(inherited_byte_identical_verified=len(reused),executed_this_run=len(freshrows),total=len(allrows)))
    for name,rs in sets.items(): write(ROOT/f'datasets/{name}.jsonl',rs)
    # Historical files are copied byte-for-byte, never regenerated.
    import shutil
    for name,source in [('historical_continuous','data/test.jsonl'),('historical_challenge','data/challenge.jsonl'),('historical_arithmetic','data/regression.jsonl'),('historical_constants','tests/constant_tree_control.jsonl'),('historical_free40','data/stage1_spl.jsonl')]:
        shutil.copyfile(base/source,ROOT/f'datasets/{name}.jsonl')
    # 仅训练文本建立词表，随后检查其他分组未知词/长度；特殊 ID 固定从0开始。
    words={t for r in train for s in ['TO_SPL '+r['english'],r['body'],'FROM_SPL '+r['spl'],canonical(r['ir'])] for t in tokens(s)}
    spec=dict(token_to_id={t:i for i,t in enumerate(['<pad>','<bos>','<eos>','<unk>']+sorted(words))},max_src=cfg['max_src'],max_tgt=cfg['max_tgt'])
    save('vocab.json',spec)
    # norm 忽略空白/大小写等词法差异；skeleton 再合并角色和词汇同义形式，
    # 用于检查“文字不同但几乎同一模板”的近重复，不能等同语义独立。
    def norm(s): return ' '.join(tokens(s))
    def skeleton(s):
        s=norm(s)
        for a,b in [('lady macbeth','role'),('romeo','role'),('juliet','role'),('hamlet','role'),('ophelia','role'),('macbeth','role'),('othello','role'),('desdemona','role'),('flower','positive'),('hero','positive'),('coward','negative'),('pig','negative'),('small','adjective'),('big','adjective')]: s=s.replace(a,b)
        return s
    audit={}
    for a,b in itertools.combinations(sets,2):
        A,B=sets[a],sets[b]; ka={key(r['ir']) for r in A}; kb={key(r['ir']) for r in B}
        audit[a+'/'+b]=dict(exact_spl=len({r['spl'] for r in A}&{r['spl'] for r in B}),normalized_spl=len({norm(r['spl']) for r in A}&{norm(r['spl']) for r in B}),role_lexical_skeleton=len({skeleton(r['spl']) for r in A}&{skeleton(r['spl']) for r in B}),semantic_intersection=len(ka&kb),semantic_fraction_of_second=len(ka&kb)/len(kb),exact_english=len({r['english'] for r in A}&{r['english'] for r in B}))
    assert audit['train/validation']['semantic_intersection']==0
    assert audit['train/sealed']['exact_spl']==audit['train/sealed']['normalized_spl']==0
    save('datasets/overlap_audit.json',audit)
    lengths={name:dict(n=len(rs),max_src=max(len(tokens('FROM_SPL '+r['spl'])) for r in rs),unknown=sum(bool(set(tokens('FROM_SPL '+r['spl']))-set(spec['token_to_id'])) for r in rs)) for name,rs in sets.items()}
    assert all(v['max_src']<=cfg['max_src'] and v['unknown']==0 for v in lengths.values()),lengths
    files=[p for p in (ROOT/'datasets').glob('*.json*')]+list(ROOT.glob('*.py'))+[ROOT/'vocab.json',ROOT/'configs/experiment.json',ROOT/'run.sh',ROOT/'protocol.md']
    seal=dict(seed=cfg['seed'],lengths=lengths,hashes={str(p.relative_to(ROOT)):sha(p) for p in files},labels_verified=len(allrows),labels_executed_this_run=len(freshrows),inherited_verified=len(reused),seconds=time.monotonic()-start,limitation='Same generator implementation; family and role/stage composition holdouts are not external human blind tests')
    save('datasets/seal.json',seal); print(json.dumps(seal,indent=2))
if __name__=='__main__': main()
