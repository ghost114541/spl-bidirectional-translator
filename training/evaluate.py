"""Frozen scoring. Neither labels nor judges are provided to neural inference."""
import argparse,json,os,time,collections,subprocess,sys,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from common import ROOT,load,save,sha,trajectory
from scope import check,spl_ir,english_ir
from execution import observe,pool_init

# 历史冻结评价器；本次只用既有语义单元测试，不再次运行完整封存测试。
# read 读取命名语料；parse 尝试解析预测，失败返回 None，不能用规则修复。
def read(name): return [json.loads(x) for x in (ROOT/f'datasets/{name}.jsonl').read_text().splitlines()]
def parse(text,fn):
    try: return fn(text)
    except Exception: return None

# 汇集开发、封存和历史回归记录并统一 id；free40 只有数字标签，没有完整 IR，
# 必须单独标记，不能把“最终数字正确”混报为“完整过程正确”。
def corpus():
    rows=[]
    for dataset in ['development','sealed','historical_continuous','historical_challenge','historical_arithmetic','historical_constants','historical_free40']:
        for i,r in enumerate(read(dataset)):
            r=dict(r,original_id=r['id'],id=f'{dataset}/{i:05d}',dataset=dataset)
            if 'input' in r:
                r['spl']=r['input']; r['ir']=None; r['english']=None
                r['group']='historical_free40_numeric_only'
            else: r['group']=r.get('group',r.get('kind',dataset))
            rows.append(r)
    return rows

# 输入评价行、模型标记、旧基线目录，返回以 (id,方向) 索引的首次预测字典。
# 模型只收到文本；IR/执行裁判不进入 Translator。random/disabled 用于对照。
def predict(rows,tag,baseline):
    inputs=[dict(id=r['id'],direction=d,text=r[f]) for r in rows for d,f in [('to-spl','english'),('from-spl','spl')] if r[f] is not None]
    if tag=='stage2':
        req=ROOT/'runtime/baseline_requests.json'; out=ROOT/'runtime/baseline_predictions.json'; req.write_text(json.dumps(inputs))
        p=subprocess.run([sys.executable,'-B',str(ROOT/'baseline_worker.py'),str(baseline),str(req),str(out)],capture_output=True,text=True,timeout=1800,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        save('logs/baseline_process.json',dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
        if p.returncode: raise RuntimeError(p.stderr)
        return {(r['id'],r['direction']):r for r in json.loads(out.read_text())}
    from common import configure
    configure()
    from translate import Translator
    if tag=='random':
        from model import build
        t=Translator(network=build(len(load('vocab.json')['token_to_id']),load('configs/experiment.json')['units']))
    elif tag=='disabled': t=None
    else: t=Translator()
    result={}; spec=load('vocab.json')
    # 先记录输入拒绝，再批量推理；拒绝、缺 EOS、异常均保留，不能删出总分母。
    for direction in ['to-spl','from-spl']:
        pending=[]
        for r in inputs:
            if r['direction']!=direction: continue
            try: check(direction,r['text'],spec); pending.append(r)
            except Exception as e: result[r['id'],direction]=dict(accepted=False,error=str(e),output='',eos=False)
        for i in range(0,len(pending),32):
            batch=pending[i:i+32]
            if t is None:
                for r in batch: result[r['id'],direction]=dict(accepted=True,output='',eos=False,error='Neural weights disabled; no rule fallback')
                continue
            try:
                outs=(t.to_batch if direction=='to-spl' else t.from_batch)([r['text'] for r in batch])
                for j,(r,o,e) in enumerate(zip(batch,outs,t.last_eos)):
                    result[r['id'],direction]=dict(accepted=True,output=o,eos=e,raw_neural=t.last_raw[j] if direction=='to-spl' else o)
            except Exception as e:
                for r in batch: result[r['id'],direction]=dict(accepted=True,error=str(e),output='',eos=False)
    return result

# 原记录 + 首次预测 -> 逐例分数。解释器用 spawn 新进程，避免 fork 活跃 GPU 上下文。
# 不训练也不回改预测；与 metrics 分开，便于测试“同结果不同过程”的评分逻辑。
def score(rows,pred,tag):
    sources=[pred.get((r['id'],'to-spl'),{}).get('output','') for r in rows]
    # Spawn interpreter-only workers; do not fork a live GPU context.
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=pool_init) as pool:
        executions=list(pool.map(observe,sources,chunksize=8))
    results=[]
    for r,ex in zip(rows,executions):
        r=dict(r,model=tag); ir=r['ir']; expected=trajectory(ir) if ir is not None else None
        f=pred.get((r['id'],'to-spl'),dict(accepted=False)); v=pred[r['id'],'from-spl']
        fi=parse(f.get('output',''),spl_ir); vi=parse(v.get('output',''),english_ir)
        final=expected[-1] if expected is not None else r['expected']
        r.update(expected_trace=expected,expected_final=final,forward=f,reverse=v,execution=ex,predicted_forward_ir=fi,predicted_reverse_ir=vi,predicted_reverse_trace=trajectory(vi) if vi else None)
        # final 只查最终数值，trace 要每步状态相同，exact 再要求完整有序 IR。
        # 反向则从预测英文重建状态；没有 EOS 不能计完整生成成功。
        r['f_final']=bool(f.get('eos') and ex['success'] and ex['stdout']==str(final))
        r['f_trace']=bool(r['f_final'] and expected is not None and ex['trace']==expected)
        r['f_exact']=bool(r['f_trace'] and fi==ir)
        r['r_final']=bool(v.get('eos') and vi and trajectory(vi)[-1]==final)
        r['r_trace']=bool(r['r_final'] and expected is not None and trajectory(vi)==expected)
        r['r_exact']=bool(r['r_trace'] and vi==ir)
        r['r_initial']=bool(vi and ir and vi[0][1]==ir[0][1])
        r['r_opcodes']=bool(vi and ir and [s[0] for s in vi]==[s[0] for s in ir])
        r['r_operands']=bool(vi and ir and [s[1:] for s in vi]==[s[1:] for s in ir])
        # Verification can reject only; its success never fixes a wrong output.
        r['postprocessed_verified']=r['f_exact'] and r['r_exact']
        errs=[]
        for prefix,output,pi in [('forward',f,fi),('reverse',v,vi)]:
            if prefix=='forward' and ir is None: continue
            if not output.get('accepted'): errs.append(prefix+'_input_rejected')
            elif not output.get('eos'): errs.append(prefix+'_missing_eos')
            elif pi is None: errs.append(prefix+'_invalid_output')
            elif not r['f_exact' if prefix=='forward' else 'r_exact'] and ir is not None: errs.append(prefix+'_wrong_operations')
        if ir is not None and f.get('accepted') and not ex['success']: errs.append('interpreter_failure')
        if r['f_final'] and not r['f_exact'] and ir is not None: errs.append('same_final_wrong_process')
        if ir is None and not r['r_final']: errs.append('reverse_numeric_error')
        r['errors']=errs; results.append(r)
    return results

# 逐例结果 -> 汇总。主指标的 total 是全部样本数，包含输入拒绝与生成失败；
# supported_exact 是另列的已接收子集指标，不能拿它替代全体准确率。
def metrics(rs):
    n=len(rs); out=dict(n=n)
    for field in ['f_final','f_trace','f_exact','r_final','r_trace','r_exact','r_initial','r_opcodes','r_operands']:
        count=sum(r[field] for r in rs); out[field]=dict(pass_count=count,total=n,percent=round(100*count/n,4) if n else 0)
    for direction,field in [('forward','f_exact'),('reverse','r_exact')]:
        accepted=sum(r[direction]['accepted'] for r in rs)
        out[direction+'_accepted']=accepted
        out[direction+'_supported_exact']=dict(pass_count=sum(r[field] for r in rs),total=accepted,percent=100*sum(r[field] for r in rs)/accepted if accepted else 0)
    out['syntax_pass']=sum(r['execution']['syntax'] for r in rs)
    out['execution_pass']=sum(r['execution']['success'] for r in rs)
    out['errors']=dict(collections.Counter(e for r in rs for e in r['errors']))
    return out

# 预设非法/越界/不支持结构 -> 拒绝记录；测试输入门，不为翻译生成正确答案。
def rejection_tests():
    from common import shell
    good=shell('You are a hero. You are the sum of yourself and a hero. Open your heart.')
    cases=[('to-spl','Print the number 17.'),('to-spl','Set the value to 1, add 1, add 2, add 3, add 4, then print it.'),('to-spl','Start with 1, multiply 2, then print it.'),('to-spl',''),('to-spl','Print the number 1. <pad>')]
    for body in ['You are a hero. Open your heart. Open your heart.','Remember a hero. Open your heart.','Listen to your heart. Open your heart.','You are the quotient between a hero and nothing. Open your heart.','You are a big big big big big hero. Open your heart.','You are a hero. You are a big hero. Open your heart.','Let us proceed to scene I.','You are a hero.\nJuliet:\nYou are the sum of yourself and a hero. Open your heart.']:
        cases.append(('from-spl',shell(body)))
    cases += [('from-spl',good.replace('modest','modest_unknown')),('from-spl',good.replace('[Enter Romeo and Juliet]','[Enter Romeo]')),('from-spl',good.replace('hero','heroж')),('from-spl',good+'extra')]
    result=[]
    for d,s in cases:
        try: check(d,s,load('vocab.json')); accepted=True; error=None
        except Exception as e: accepted=False; error=str(e)
        result.append(dict(direction=d,input=s,accepted=accepted,correct=not accepted,error=error))
    save('logs/rejection_tests.json',result)
    return dict(n=len(result),correct=sum(r['correct'] for r in result))

# 历史完整评价入口：先核验模型/封存文件哈希，再推理并写不可覆盖的逐例记录。
# 注释版发布不能改写历史 seal 来冒充原源码再次评分；完整实验需使用研究归档布局。
def main():
    p=argparse.ArgumentParser(); p.add_argument('--tag',choices=['stage2','stage3','random','disabled'],required=True); p.add_argument('--stage2',type=Path,default=ROOT.parent/'task6_spl_stage2'); a=p.parse_args()
    freeze=load('models/freeze.json'); assert sha(ROOT/'models/spl_translator_stage3_1.keras')==freeze['model_sha256']
    assert sha(ROOT/'datasets/seal.json')==freeze['seal_sha256']
    for f,h in load('datasets/seal.json')['hashes'].items(): assert sha(ROOT/f)==h,f
    dest=ROOT/f'logs/{a.tag}_results.jsonl'
    if dest.exists(): raise RuntimeError('Final evaluation already recorded; refusing overwrite')
    start=time.monotonic(); rs=corpus()
    if a.tag in ['random','disabled']: rs=[r for r in rs if r['dataset']=='sealed'][:24]
    source_path=ROOT/'logs/source_execution.json'
    if source_path.exists(): source_observations=json.loads(source_path.read_text())
    else:
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=pool_init) as pool:
            source_observations={r['id']:dict(source=r['spl'],execution=ex) for r,ex in zip(rs,pool.map(observe,[r['spl'] for r in rs],chunksize=8))}
        source_path.write_text(json.dumps(source_observations))
    for r in rs:
        record=source_observations[r['id']]; assert record['source']==r['spl']
        ex=record['execution']; expected=trajectory(r['ir']) if r['ir'] is not None else None
        assert ex['success'] and ex['stdout']==str(expected[-1] if expected is not None else r['expected']),r['id']
        if expected is not None: assert ex['trace']==expected,r['id']
    pred=predict(rs,a.tag,a.stage2); results=score(rs,pred,a.tag)
    for r in results: r['source_execution']=source_observations[r['id']]['execution']
    dest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
    grouped={}
    for r in results:
        for g in [r['dataset'],r['dataset']+'/'+r['group'],r['dataset']+'/updates_'+str(r.get('updates',0))]: grouped.setdefault(g,[]).append(r)
    save(f'logs/{a.tag}_metrics.json',dict(groups={g:metrics(v) for g,v in grouped.items()},seconds=time.monotonic()-start,model_sha256=freeze['model_sha256'] if a.tag=='stage3' else 'original Stage 2' if a.tag=='stage2' else a.tag,rejection=rejection_tests() if a.tag=='stage3' else None))
    print(a.tag,'completed',len(results),'samples in',time.monotonic()-start,'seconds',flush=True)
if __name__=='__main__': main()
