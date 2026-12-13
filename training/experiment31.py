"""Stage 3.1 preparation and controlled diagnostics. Never imported by inference."""
import json,random,re,time,itertools,collections,subprocess,sys,os,hashlib,math,shutil
from pathlib import Path
from common import ROOT,save,load,sha,tokens,trajectory,canonical
from data_design import row,literal
from execution import validate_label
# 这是离线历史实验生成器，推理不导入它。本次仅加注释，不运行 diagnostic/prepare，
# 不生成新数据、不训练、不再次打开封存集评分；原始证据保留在 results/original。
BASE=Path(os.environ.get('STAGE3_ROOT',str(ROOT.parent/'task6_spl_stage3')))
# JSONL 每行一条记录；read 返回列表，write 写回记录；key 用紧凑 JSON 比较结构身份。
def read(p): return [json.loads(s) for s in Path(p).read_text().splitlines()]
def write(p,rs): Path(p).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
def key(x): return json.dumps(x,separators=(',',':'))
# 完整 SPL -> 各赋值的常量 AST 列表，使用真实解析器而非按文本猜测结构。
# visit 递归保留运算符/左右子树；对更新去掉外层 yourself 运算，只考察常量。
def asts(source):
    from shakespearelang import Shakespeare
    from shakespearelang._operation import Assignment
    from shakespearelang._expression import BinaryOperation,Nothing,PositiveNounPhrase,NegativeNounPhrase,SecondPersonValue
    def visit(e):
        if isinstance(e,BinaryOperation): return [e.ast_node.operation[1],visit(e.first_operand),visit(e.second_operand)]
        if isinstance(e,Nothing): return ['leaf',0]
        if isinstance(e,(PositiveNounPhrase,NegativeNounPhrase)): return ['leaf',e.cached_value]
        return ['state']
    es=[o.value for o in Shakespeare(source).play.operations if isinstance(o,Assignment)]
    return [visit(e.second_operand if i and isinstance(e,BinaryOperation) and isinstance(e.first_operand,SecondPersonValue) else e) for i,e in enumerate(es)]
# shape 忽略叶值（包括正负）保留运算符/拓扑；depth 计算最长边数，叶深度为0。
# 不同词面甚至不同数值都可能同形，因此拓扑隔离比“没有完全相同文本”更严格。
def shape(t): return 'L' if t[0]=='leaf' else [t[0],shape(t[1]),shape(t[2])] if len(t)==3 else t
def depth(t): return 0 if t[0]=='leaf' else 1+max(depth(t[1]),depth(t[2])) if len(t)==3 else 0
# 输入 AST，yield 根及全部子树的拓扑签名；用于防止测试常量根在旧数据子树中出现。
def subtrees(t):
    yield key(shape(t))
    if len(t)==3:
        yield from subtrees(t[1]); yield from subtrees(t[2])
# 输入样本字典，原地添加 AST、拓扑、带值结构、深度、长度/位置/符号并返回。
# 元数据只服务数据审计，不是提供给网络的额外特征。
def metadata(r):
    aa=asts(r['spl']); r['asts']=aa; r['topologies']=[key(shape(a)) for a in aa]; r['valued_asts']=[key(a) for a in aa]
    r['depths']=[depth(a) for a in aa]; r['token_length']=len(tokens('FROM_SPL '+r['spl']))
    r['constants']=[s[1] for s in r['ir']]; r['positions']=list(range(len(aa))); r['signs']=[(n>0)-(n<0) for n in r['constants']]
    return r
# Python 树（整数叶或 [op,left,right]）-> 整数；验证生成树保持目标值。
def val(t):
    if isinstance(t,int): return t
    op,a,b=t; a,b=val(a),val(b); return a+b if op=='sum' else a-b if op=='difference' else a*b
# 树 -> SPL 常量文本；叶子交给 literal 随机改写，内部递归渲染 sum/difference/product。
# 中缀外观下仍由前缀运算短语建立嵌套作用域，不能凭“最近两个数字”理解。
def text(t,rng):
    if isinstance(t,int): return literal(t,rng)
    op,a,b=t; return f'the {op} '+('between ' if op=='difference' else 'of ')+text(a,rng)+' and '+text(b,rng)
# 构造值恰为 n 的随机递归树；输入目标整数、随机数发生器、剩余深度参数。
# d=0 返回整数叶；否则反向分解：a+b=n、a-b=n 或 a*b=n，再递归扩展。
# 这种受约束分解增加训练结构覆盖，不是模型推理中使用的求解方法。
def tree(n,rng,d):
    if not d: return n
    op=rng.choice(['sum','difference','product'])
    if op=='product':
        pairs=[(a,b) for a in [-4,-2,-1,1,2,4] for b in range(-16,17) if a*b==n]
        a,b=rng.choice(pairs)
    elif op=='sum': a=rng.choice([a for a in range(-8,9) if abs(n-a)<=16]); b=n-a
    else: a=rng.choice([a for a in range(-8,9) if abs(a-n)<=16]); b=a-n
    # Controlled unequal branching; no new lexical tokens or model architecture.
    # 两支分配不等深度且随机交换，获得链状/不平衡结构；并非均匀抽样所有树。
    da=rng.randrange(d); db=d-1
    if rng.random()<.5: da,db=db,da
    return [op,tree(a,rng,da),tree(b,rng,db)]
# IR + 各操作数对应树 -> 完整监督记录；先核对树值，再替换 SPL 赋值表达式。
# 英文/规范 body 标签保留 IR 的含义，反向输入则可以有更复杂的常量写法。
def make(ir,trees,rng,group,i,role=0,stage=0):
    assert [val(t) for t in trees]==[s[1] for s in ir]
    r=row(ir,rng,group,i,[0],role=role,stage=stage,flip=False)
    replacements=[]
    for j,(step,t) in enumerate(zip(ir,trees)):
        e=text(t,rng)
        if j: e=('the sum of yourself and ' if step[0]=='ADD' else 'the difference between yourself and ')+e
        replacements.append('You are '+e+'.')
    it=iter(replacements); r['spl']=re.sub(r'You are [^.]+\.',lambda m:next(it),r['spl']); r['families']=['recursive_ast']*len(trees)
    r['token_length']=len(tokens('FROM_SPL '+r['spl']))
    return metadata(r) if r['token_length']<=350 else r
# 离线诊断：将样本送给旧 Stage 3 独立推理进程，返回按 id 索引的首次预测。
# 不为新模型提供旧答案，也不把旧封存失败样本用于追着错误定制新训练。
def predict_old(rs,name):
    # Interpreter jobs bound their own cumulative CPU; do not inherit that small
    # soft ceiling into TensorFlow's unrelated model-loading subprocess.
    import resource
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU); resource.setrlimit(resource.RLIMIT_CPU,(hard,hard))
    inputs=[dict(id=r['id'],direction='from-spl',text=r['spl']) for r in rs]
    req=ROOT/f'runtime/{name}_requests.json'; out=ROOT/f'runtime/{name}_predictions.json'; req.write_text(json.dumps(inputs))
    p=subprocess.run([sys.executable,'-B',str(ROOT/'baseline_worker.py'),str(BASE),str(req),str(out)],capture_output=True,text=True,timeout=1800)
    save(f'logs/{name}_process.json',dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)); assert p.returncode==0,p.stderr
    return {r['id']:r for r in json.loads(out.read_text())}
# job=(编号,IR,分组) -> 一条递归常量记录。独立种子便于多进程任务复现；
# 深度参数按 [2,3,3,2] 权重选0..3，超长/解析后过深的提案重采样。
def generate_row(job):
    i,ir,group=job; rng=random.Random(2026101731+i+(100000 if group.startswith('validation') else 0))
    while True:
        ts=[tree(s[1],rng,rng.choices([0,1,2,3],[2,3,3,2])[0]) for s in ir]
        r=make(ir,ts,rng,group,i,rng.randrange(4),rng.randrange(4))
        if r['token_length']<=350 and max(r['depths'])<=8: return r
# 历史受控诊断入口：改变嵌套个数/位置/符号/树深度/形式，真实执行后测旧模型。
# 输出逐例结果与统计，不训练；小型同源合成对照只支持有限推断，不证明唯一错误原因。
def diagnostic():
    assert not (ROOT/'logs/diagnostic_results.jsonl').exists()
    rng=random.Random(3101); rs=[]
    values=[-8,-5,-2,-1,0,1,2,5,8,13]
    for i,n in enumerate(values):
        ir=[['SET',n],['ADD',n],['SUB',n],['SUB',n]]
        nested=['difference',['sum',n,1],1]
        for k in [0,1,2,4]:
            r=make(ir,[nested if p<k else n for p in range(4)],rng,'A',len(rs)); r.update(pair=i,condition=f'nested_{k}'); rs.append(r)
        for pos in range(4):
            r=make(ir,[nested if p==pos else n for p in range(4)],rng,'B',len(rs)); r.update(pair=i,condition=f'position_{pos}'); rs.append(r)
        for label,t in [('positive',abs(n)),('negative',-abs(n)),('signed_difference',['difference',abs(n),-abs(n)]),('double_negation',['difference',0,['difference',0,n]]),('sub_negative',-abs(n))]:
            v=val(t)
            if abs(v)>16: continue
            ii=[['SET',3],['ADD',0],['SUB',v],['ADD',0]]
            r=make(ii,[3,0,t,0],rng,'C',len(rs)); r.update(pair=i,condition=label); rs.append(r)
        shallow=['sum',['sum',n,0],['sum',0,0]]
        deep=['sum',n,['sum',0,['sum',0,0]]]
        for label,t in [('balanced',shallow),('chain',deep),('short',n),('long_same_depth',tree(n,random.Random(i+33),2))]:
            r=make(ir,[t,n,n,n],rng,'D',len(rs)); r.update(pair=i,condition=label); rs.append(r)
        for label,t in [('literal',n),('sum',['sum',n,0]),('difference',['difference',n,0]),('product',['product',-1,-n]),('double_negation',['difference',0,['difference',0,n]])]:
            r=make(ir,[t,n,n,n],rng,'E',len(rs)); r.update(pair=i,condition=label); rs.append(r)
    # Original validation/development examples only, never old sealed failures.
    for s in ['validation','development']:
        for r in read(BASE/f'datasets/{s}.jsonl')[:60]:
            rr=metadata(dict(r,id=f'original_{s}_{r["id"]}',group='original_'+s,condition='original')); rs.append(rr)
    for r in rs: r['source_execution']=validate_label(r)['execution']
    write(ROOT/'datasets/diagnostic.jsonl',rs)
    preds=predict_old(rs,'diagnostic')
    from scope import english_ir
    for r in rs:
        p=preds[r['id']]; r['reverse']=p
        try: pi=english_ir(p.get('output',''))
        except Exception: pi=None
        r.update(predicted_ir=pi,predicted_trace=trajectory(pi) if pi else None,expected_trace=trajectory(r['ir']),success=bool(p.get('eos') and pi==r['ir']),failure_reason='input_rejected' if not p['accepted'] else 'missing_eos' if not p.get('eos') else 'invalid_output' if pi is None else 'wrong_ordered_operands' if pi!=r['ir'] else None)
    write(ROOT/'logs/diagnostic_results.jsonl',rs)
    stats={}
    for r in rs:
        k=r['group']+'/'+r['condition']; stats.setdefault(k,[0,0]); stats[k][0]+=r['success']; stats[k][1]+=1
    # Exact-length paired D comparison, same values/leaf count/operators; balance vs chain.
    pairs=[]
    for i in range(10):
        a=next(r for r in rs if r['group']=='D' and r['pair']==i and r['condition']=='balanced'); b=next(r for r in rs if r['group']=='D' and r['pair']==i and r['condition']=='chain')
        pairs.append(dict(pair=i,length_a=a['token_length'],length_b=b['token_length'],depth_a=a['depths'][0],depth_b=b['depths'][0],success_a=a['success'],success_b=b['success']))
    save('logs/diagnostic_statistics.json',dict(groups=stats,length_depth_pairs=pairs))
    report=['# Stage 3.1 受控诊断','来源：独立合成匹配实验及原验证/开发集；不读取旧封存失败程序。所有样本经过真实解释器核验。','| 条件 | 完整反向 IR 成功/总数 |','|---|---:|']+[f'|{k}|{a}/{b}|' for k,(a,b) in stats.items()]
    def result(k):
        a,b=stats[k]; return f'{a}/{b}'
    answers=[f'1. 深树是否主要因素：等长D对照 balanced={result("D/balanced")}，chain={result("D/chain")}。这里只匹配一类加零树；不足以证明深度是主要普遍原因。',f'2. 多嵌套：A 0/1/2/4个复杂常量分别为 '+', '.join(result('A/nested_'+str(k)) for k in [0,1,2,4])+ '。10组匹配、部分数值重复；有差异也不直接声称统计显著。',f'3. 位置：SET/更新1/更新2/更新3分别为 '+', '.join(result('B/position_'+str(k)) for k in range(4))+ '。描述差异及逐样本配对，不归因于唯一机制。',f'4. 负数：正/负对照为 {result("C/positive")}/{result("C/negative")}；SUB负数为 {result("C/sub_negative")}；双重否定为 {result("C/double_negation")}。样本小，表达形式交互，不能确认负数是独立错误因素。','5. 分布覆盖：原训练family0..7包含浅分解，但没有通用递归采样，受控同义变换中错误可支持覆盖不足假设；尚无单因素训练消融，不能确认为唯一主因。采用一次数据干预、保留架构以检验实际效果。']
    report+=['## 五个研究问题']+answers+['## 推断边界','A 保持完整 IR，逐步增加复杂表达式个数；B 保持表达式及数值，移动位置；D balanced/chain 使用同一叶子与运算次数，词长受名词随机化影响但 token 数相同。C signed_difference 数值可能变化，不是完全独立的符号因果实验；正负对照含词汇差异。每条件约10例，不能据此声称显著的独立负数效应。','递归结构和连续多表达式的覆盖不足是待数据干预验证的假设。长度、结构深度、运算符及词汇仍可能交互。保留架构，只扩展训练语法，不能把之后的提升解释成单一因素的因果证明。',json.dumps(pairs,indent=2)]
    (ROOT/'STAGE3_1_DIAGNOSTIC.md').write_text('\n\n'.join(report))
    print(json.dumps(stats,indent=2),flush=True)
# 保留全部旧训练记录，按配置增加12000条递归训练与600条验证记录。
# 输入旧 Stage 3 数据/配置，返回三组核心数据与所有常量子树拓扑集合 occupied。
# 新的完整验证 IR 避开训练/旧验证/开发，训练新增结构扩大递归分布覆盖。
def generate_core():
    assert (ROOT/'logs/diagnostic_results.jsonl').exists(), 'diagnose first'
    assert not (ROOT/'datasets/seal.json').exists()
    rng=random.Random(2026101731); cfg=load('configs/experiment.json')
    train=read(BASE/'datasets/train.jsonl'); valid=read(BASE/'datasets/validation.jsonl'); dev=read(BASE/'datasets/development.jsonl')
    # Preserve every Stage3 training row, original validation semantics, and historical tests.
    forbidden={r['key'] for r in valid+dev+read(BASE/'datasets/historical_continuous.jsonl')}
    alltrainkeys={r['key'] for r in train}; jobs=[]
    for i in range(cfg['extra_train']):
        while True:
            ir=[['SET',rng.randint(-16,16)]]+[[rng.choice(['ADD','SUB']),rng.randint(-16,16)] for _ in range(rng.choice([1,2,3]))]
            if key(ir) in forbidden: continue
            break
        jobs.append((i,ir,'train_recursive'))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        added=[]
        for r in pool.map(generate_row,jobs,chunksize=16):
            added.append(r)
            if len(added)%1000==0: print('Generated recursive train',len(added),flush=True)
    train+=added
    jobs=[]; existing={r['key'] for r in train+valid+dev}
    for i in range(600):
        while True:
            ir=[['SET',rng.randint(-16,16)]]+[[rng.choice(['ADD','SUB']),rng.randint(-16,16)] for _ in range(rng.choice([1,2,3]))]
            if key(ir) in existing: continue
            existing.add(key(ir)); break
        jobs.append((i,ir,'validation_recursive'))
    with ProcessPoolExecutor(max_workers=4) as pool: valid+=list(pool.map(generate_row,jobs,chunksize=16))
    sets={'train':train,'validation':valid,'development':dev}
    # Actual unsigned, unvalued official AST, across every constant position.
    # occupied 联合 train/validation/development 的全部子树，供新测试隔离。
    # 这不表示叶子、运算符或每个小子结构都必须互不重合。
    occupied=set(); full_train=set()
    for name,rs in sets.items():
        missing=[r for r in rs if 'asts' not in r]
        with ProcessPoolExecutor(max_workers=4) as pool:
            enriched=list(pool.map(metadata,missing,chunksize=32))
        it=iter(enriched); rs[:]=[r if 'asts' in r else next(it) for r in rs]
        for i,r in enumerate(rs):
            for t in r['asts']:
                occupied.update(subtrees(t))
                if name=='train': full_train.add(key(shape(t)))
            if i%10000==0: print('AST audit',name,i,flush=True)
    for name,rs in sets.items(): write(ROOT/f'runtime/core_{name}.jsonl',rs)
    save('runtime/core_manifest.json',dict(hashes={name:sha(ROOT/f'runtime/core_{name}.jsonl') for name in sets},generator_sha256=sha(ROOT/'experiment31.py'),seed=cfg['seed']))
    return sets,occupied
# 值为 n 的紧凑中性链：加0、减0/取负或乘±1，递归只延伸一侧，节省 token。
# 用于在输入长度上限内构造较深测试树，不是推理答案恢复规则。
def compact_tree(n,rng,d):
    if d==0: return n
    op=rng.choice(['sum','difference','product']); left=bool(rng.randrange(2))
    if op=='sum': a,b=(n,0) if left else (0,n)
    elif op=='difference': a,b=(n,0) if left else (0,-n)
    else: a=rng.choice([-1,1]); b=n*a; left=False
    return [op,compact_tree(a,rng,d-1) if left else a,b if left else compact_tree(b,rng,d-1)]
# 历史准备/封存入口：核心数据 -> 新颖常量池 -> 五组各100条测试 -> 核验/封存。
# 已有 seal 就拒绝覆盖；当前交付包不包含运行所有历史准备阶段所需的完整上游目录。
def prepare():
    assert not (ROOT/'datasets/seal.json').exists(), 'Refuse overwrite'
    cfg=load('configs/experiment.json'); rng=random.Random(2026101732)
    if (ROOT/'runtime/core_manifest.json').exists():
        manifest=load('runtime/core_manifest.json'); sets={name:read(ROOT/f'runtime/core_{name}.jsonl') for name,h in manifest['hashes'].items() if sha(ROOT/f'runtime/core_{name}.jsonl')==h}
        assert len(sets)==3
        occupied={s for rs in sets.values() for r in rs for a in r['asts'] for s in subtrees(a)}
        print('Resumed byte-hashed prepared core',flush=True)
    else: sets,occupied=generate_core()
    train,valid,dev=[sets[s] for s in ['train','validation','development']]
    added=[r for r in train if r['group']=='train_recursive']
    # 每个 -16..16 值挑12种不同的新颖根拓扑；候选60%紧凑链、40%一般分解，
    # 拒绝采样后比例不一定仍是60/40；共享候选池会使测试样本相关，不能忽略。
    pools={}; pool_audit=[]
    for n in range(-16,17):
        pool=[]; seen=set(); tries=0
        while len(pool)<12:
            tries+=1; assert tries<20000,('novel compact pool impossible',n)
            compact=rng.random()<.6; t=compact_tree(n,rng,rng.choice([3,4,5])) if compact else tree(n,rng,rng.choice([2,3,4]))
            e=text(t,random.Random(tries+n+1000))
            if len(tokens(e))>58: continue
            probe=make([['SET',n],['ADD',0]],[t,0],rng,'pool_probe',tries)
            sig=probe['topologies'][0]
            if sig in occupied or sig in seen or max(probe['depths'])>8: continue
            seen.add(sig); pool.append((t,'compact_neutral' if compact else 'general_recursive'))
        pools[n]=pool; pool_audit.append(dict(value=n,candidates=len(pool),attempts=tries,kinds=dict(collections.Counter(k for t,k in pool))))
        print('Novel constant pool',n,'attempts',tries,flush=True)
    save('logs/test_pool_generation.json',dict(seed=2026101732,max_constant_tokens=58,pool_size_per_value=12,proposals='60% compact neutral recursive chains,40% general recursive target decomposition. Accepted pool mixture may differ. All candidates actual official AST novel vs any core subtree. Value leaves -16..16; no copied old sealed failures.',values=pool_audit))
    # 新测试完整 IR 避开核心数据；指定复杂操作数的根拓扑连核心子树也不能出现。
    # multi_nested 使 SET 和三个更新的四个常量都新颖；其他组控制位置/舞台等组合。
    avoid={r['key'] for rs in sets.values() for r in rs}; test=[]
    for group in ['strict_tree','multi_nested','position_combinations','unseen_semantics_syntax','roles_stage_constants']:
        for i in range(100):
            attempts=0
            while True:
                attempts+=1
                assert attempts<3000,(group,i,'Cannot meet predeclared isolation')
                count=1 if group=='strict_tree' else 3 if group=='multi_nested' else rng.choice([1,2,3])
                ir=[['SET',rng.randint(-16,16)]]+[[rng.choice(['ADD','SUB']),rng.randint(-16,16)] for _ in range(count)]
                if key(ir) in avoid: continue
                pos=[i%len(ir)] if group in ['strict_tree','position_combinations'] else list(range(len(ir)))
                choices=[rng.choice(pools[s[1]]) if j in pos else (s[1],'simple_control') for j,s in enumerate(ir)]
                ts=[t for t,k in choices]
                r=make(ir,ts,rng,group,i,3 if group=='roles_stage_constants' else 0,4+i%2 if group=='roles_stage_constants' else 0)
                if r['token_length']>350 or max(r['depths'])>8: continue
                if any(r['topologies'][j] in occupied for j in pos): continue
                r.update(novel_positions=pos,semantic_seen=False,attempts=attempts,proposal_kinds=[k for t,k in choices]); break
            test.append(r); avoid.add(r['key'])
            if (i+1)%25==0: print('New test generation',group,i+1,flush=True)
    sets['sealed']=test
    from concurrent.futures import ProcessPoolExecutor
    # All new rows executed this run. Existing labels retain byte-identical audited provenance.
    # 所有新标签都由真实解释器检查 IR/全轨迹/最终输出，继承标签保留历史字节证据。
    fresh=added+[r for r in valid if r['group']=='validation_recursive']+test
    with ProcessPoolExecutor(max_workers=4) as pool,(ROOT/'logs/new_label_execution.jsonl').open('w') as out:
        for i,(r,ex) in enumerate(zip(fresh,pool.map(validate_label,fresh,chunksize=32))):
            out.write(json.dumps(dict(id=r['id'],**ex))+'\n')
            if i%1000==0: print('Interpreter validation',i,'/',len(fresh),flush=True); out.flush()
    for name,rs in sets.items(): write(ROOT/f'datasets/{name}.jsonl',rs)
    for p in (BASE/'datasets').glob('historical_*.jsonl'): shutil.copyfile(p,ROOT/'datasets'/p.name)
    shutil.copyfile(BASE/'logs/label_execution.jsonl',ROOT/'logs/inherited_stage3_label_execution.jsonl')
    shutil.copyfile(BASE/'datasets/seal.json',ROOT/'reports/inherited_stage3_seal.json')
    # 词表仅从训练文本建立；不利用封存预测来扩词或选模型。复杂树仍可能翻错，
    # 因为有限维 GRU/注意力和逐词损失并不保证学习严格递归求值或长序列无误。
    words={t for r in train for s in ['TO_SPL '+r['english'],r['body'],'FROM_SPL '+r['spl'],canonical(r['ir'])] for t in tokens(s)}
    save('vocab.json',dict(token_to_id={t:i for i,t in enumerate(['<pad>','<bos>','<eos>','<unk>']+sorted(words))},max_src=360,max_tgt=145))
    # 分层审计文本、token、语义 IR、无值拓扑和带值 AST 交集；不能以某一种隔离
    # 代称所有维度完全独立。同生成器测试也不等于独立人工编写的真实世界泛化证据。
    fields={'exact_spl':lambda r:r['spl'],'lexical':lambda r:key(tokens(r['spl'])),'english':lambda r:r['english'],'IR':lambda r:r['key'],'topology':lambda r:key(r['topologies']),'valued_AST':lambda r:key(r['valued_asts'])}
    audit={}
    for a,b in itertools.combinations(sets,2):
        audit[a+'/'+b]={f:len({fn(r) for r in sets[a]}&{fn(r) for r in sets[b]}) for f,fn in fields.items()}
        audit[a+'/'+b]['operand_topologies']=len({t for r in sets[a] for t in r['topologies']}&{t for r in sets[b] for t in r['topologies']})
    assert audit['train/validation']['IR']==0
    for a in ['train','validation','development']:
        assert audit[a+'/sealed']['exact_spl']==audit[a+'/sealed']['lexical']==audit[a+'/sealed']['IR']==0
    novelty={g:dict(n=sum(r['group']==g for r in test),designated_novel_expressions=sum(len(r['novel_positions']) for r in test if r['group']==g),overlap_with_any_train_valid_dev_subtree=sum(r['topologies'][j] in occupied for r in test if r['group']==g for j in r['novel_positions'])) for g in sorted({r['group'] for r in test})}
    assert all(v['overlap_with_any_train_valid_dev_subtree']==0 for v in novelty.values())
    lengths={n:dict(n=len(rs),max_tokens=max(r['token_length'] for r in rs),unknown=sum(bool(set(tokens('FROM_SPL '+r['spl']))-words) for r in rs)) for n,rs in sets.items()}
    assert all(v['unknown']==0 for v in lengths.values()), lengths
    save('datasets/overlap_audit.json',dict(pairwise=audit,strict_novelty=novelty,lengths=lengths,near_duplicate_definition='Unsigned constant AST, ignoring noun/adjective lexical alternatives and leaf values. Designated novel complete constants absent even as any subtree of train/validation/development. Common simple constants and substructures necessarily shared.',family_counts=dict(collections.Counter(str(f) for r in train for f in r.get('families',['historical'])))))
    protocol='''# Stage 3.1 pretraining protocol
One random-initialized candidate, unchanged Embedding96/GRU192/Attention/PersistentState.
All Stage3 train retained, plus 12000 independent recursive AST programs. 600 new validation programs. Validation loss alone selects minimum checkpoint; 90 epochs, 5400 seconds, patience14. No sealed predictions before model and source freeze.
500 new synthetic samples, five equal groups. Every complete IR disjoint from train/validation/development. Designated complex operands in every sample have actual unsigned unvalued official AST topology absent from ALL constant subtrees in train/validation/development. Simple control operands and small common subtrees may overlap. This is designated-operand topology isolation, not disjoint leaf/operator vocabularies or disjoint all subtrees. Multi_nested has four novel constants. Stage3 old sealed is public regression, never called blind.
Same bytes and common semantic judge, Stage3 original input gate/vocabulary and Stage3.1 original gate/vocabulary; acceptance/rejection reported separately. Stage3, Stage3.1, random, disabled all score ALL 500 samples, both directions. Historical corpus labels preserved, numeric-only free40 not scored for IR. First greedy output, strict EOS, no repair, no candidate selection from test. Final value never substitutes for full IR and trace. All failures remain in denominator. Wilson95 intervals and paired discordant counts; shared generator and correlated samples limit external validity. Synthetic generator is not independent human-authored evidence.
Freeze all model/config/vocab/inference/gate/judge/data/protocol SHA256 before one formal pass per comparator. Report irrespective of outcome. Historical state complete IR >=99% in both directions; otherwise keep Stage3 fallback. Do not start further stages.
'''
    (ROOT/'protocol.md').write_text(protocol); (ROOT/'PROTOCOL_STAGE3_1.md').write_text(protocol)
    files=list(ROOT.glob('*.py'))+[ROOT/'protocol.md',ROOT/'PROTOCOL_STAGE3_1.md',ROOT/'run.sh',ROOT/'vocab.json',ROOT/'configs/experiment.json']+list((ROOT/'datasets').glob('*.jsonl'))+[ROOT/'datasets/overlap_audit.json']
    save('datasets/seal.json',dict(seed=cfg['seed'],test_seed=2026101732,unix=time.time(),hashes={str(p.relative_to(ROOT)):sha(p) for p in files},lengths=lengths,strict_novelty=novelty,labels_executed_this_run=len(fresh),inherited_train=len(train)-len(added),generator_sha256=sha(ROOT/'experiment31.py'),test_predictions_seen=False))
    (ROOT/'DATASET_STAGE3_1.md').write_text('# 数据设计及预训练审计\n\n完整保留35884条 Stage3 train；新增12000条递归 AST。深度参数0..3，sum/difference/product，子值及叶值受界限约束。零、负数和乘法由目标值分解采样，四位置独立采样，保留20%简单常量抽样概率。不是均匀拓扑或均匀文本家族分布。\n\n新增全部逐条解释器执行并比较 IR/全部状态；继承标签保留原始执行记录及 seal。测试为同生成器独立合成，无独立人工程序。严格隔离指指定复杂常量根拓扑不在训练/验证/开发任何子树中，简单控制常量及小子结构共享。原始英文和IR、词法、整程序/操作数AST交集详见JSON。\n\n```json\n'+json.dumps(load('datasets/overlap_audit.json'),indent=2)+'\n```')
    with (ROOT/'DATASET_STAGE3_1.md').open('a') as f: f.write('\n\n测试采样在训练前作性能修订：先为每个值建立12个不同未见拓扑的候选池，再组合成程序。提案60%紧凑中性递归链、40%通用递归分解，接受比例见logs/test_pool_generation.json；复杂常量最多58tokens，完整输入最多350tokens。共享候选池导致测试间相关性；不称任意复杂AST的均匀样本。测试seed2026101732，与训练seed分离。原低效整程序拒绝采样未产生封存数据或模型预测，其源码日志保留。\n')
    print('SEALED',lengths,novelty,flush=True)
if __name__=='__main__': {'diagnostic':diagnostic,'prepare':prepare}[sys.argv[1]]()
