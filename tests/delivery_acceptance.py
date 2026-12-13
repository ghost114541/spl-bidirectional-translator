"""Execute actual frozen network and actual SPL interpreter; never fit or repair."""
import sys, os, json, argparse, hashlib, platform
from pathlib import Path
# 教师交付验收：载入实际权重、跑六组双向演示、执行真实 SPL、检查非法输入。
# 输入 --output 指定本次 JSON 记录位置；演示通过不等于独立封存集准确率。
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from common import configure,trajectory
keras,tf=configure()
import model
from translate import Translator
from scope import english_ir,spl_ir,check,Unsupported
from execution import execute
from verification import verify
import shakespearelang,tatsu,click,importlib.metadata
bundled={n:{'path':str(Path(m.__file__).resolve()),'version':importlib.metadata.version(n)} for n,m in [('shakespearelang',shakespearelang),('TatSu',tatsu),('click',click)]}
assert all(str(ROOT/'tools_packages') in v['path'] for v in bundled.values())

p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args()
# 检查当前提交版本的权重、词表和核心源码哈希。
identity=json.loads((ROOT/'results/release_identity.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ROOT/'models/spl_translator_stage3_1.keras')==identity['model']
assert sha(ROOT/'vocab.json')==identity['vocab']
assert all(sha(ROOT/r)==v for r,v in identity['core'].items())
# 真正反序列化 .keras 并确认参数数；不是仅检查文件存在或输出模板答案。
t=Translator(); assert t.model.count_params()==406765
cases=[('example1','Print the number 5.'),('example2','Print the sum of 4 and 3.'),('example3','Print the difference between 9 and 2.'),('example4','Set the value to 4, add 3, then print it.'),('example5','Set the value to 4, add 3, subtract 2, then print it.'),('example6','Set the value to 4, add 3, subtract 2, add 1, then print it.')]
results=[]
# 每例同时核验首次网络输出/EOS、有序操作、解释器轨迹与反向英文语义。
for name,text in cases:
    expected=english_ir(text); forward=t.to_batch([text])[0]; raw=t.last_raw[0]; eos=t.last_eos[0]
    ex=execute(forward); verify('to-spl',text,forward,execution=ex)
    assert eos and spl_ir(forward)==expected and ex['trace']==trajectory(expected)
    reverse=t.from_batch([forward])[0]; assert t.last_eos[0]; verify('from-spl',forward,reverse)
    assert english_ir(reverse)==expected
    rec={'id':name,'english':text,'spl':forward,'raw_neural':raw,'reverse':reverse,'expected_ir':expected,'expected_trace':trajectory(expected),'execution':ex,'verified':True,'purpose':'demonstration, not blind accuracy evidence'}
    results.append(rec)
    for ext,value in [('txt',text),('spl',forward),('reverse.txt',reverse),('json',json.dumps(rec,indent=2))]:
        dest=ROOT/'examples'/f'{name}.{ext}'; dest.parent.mkdir(exist_ok=True); dest.write_text(value)
# 保留原四类输入拒绝和无效 SPL 真执行；没有降低任何翻译/语义评分要求。
rejects=[]
for label,text in [('invalid','hello'),('unknown','Print the number banana.'),('oversized','Set the value to 4, '+('add 3, '*400)+'then print it.'),('reserved','Print <unk>.')]:
    try: check('to-spl',text,t.spec)
    except Unsupported as err: rejects.append({'case':label,'rejected':True,'message':str(err)})
    else: raise AssertionError(label)
bad=execute('Broken play.\n\nAct banana ??? [Enter'); assert not bad['success']
# core_bytes_unchanged 表示核心源码与当前版本的完整性清单一致。
record={'parameters':t.model.count_params(),'keras':keras.__version__,'tensorflow':tf.__version__,'python':platform.python_version(),'platform':platform.platform(),'bundled_packages':bundled,'gpu':str(tf.config.list_physical_devices('GPU')),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'model_sha256':identity['model'],'vocab_sha256':identity['vocab'],'core_bytes_unchanged':True,'examples':results,'rejected_inputs':rejects,'invalid_spl_interpreter':bad,'source_project_needed':False}
dest=ROOT/a.output; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(record,ensure_ascii=False,indent=2))
print(json.dumps({'parameters':record['parameters'],'successful_bidirectional_examples':len(results),'gpu':record['gpu'],'rejected_inputs':len(rejects),'invalid_spl_rejected':True}))
