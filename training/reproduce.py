"""Prepare a NEW training directory; inference package and original seal stay untouched."""
import argparse, pathlib, shutil, json, hashlib, sys, subprocess, os
# 命令行输入新目录和可选 --prepare-only；把交付目录中的 training/ 恢复为
# 训练所需的平铺布局。默认启动训练；--prepare-only 只准备并检查导入。
ROOT=pathlib.Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description='Подготовить новую копию для воспроизведения обучения.')
p.add_argument('--output',required=True); p.add_argument('--prepare-only',action='store_true'); a=p.parse_args()
# 禁止覆盖已有目录或在正式包内部创建训练输出，防止污染已交付权重与证据。
target=pathlib.Path(a.output).expanduser().resolve()
if target.exists() or target==ROOT or ROOT in target.parents: p.error('Укажите новый каталог вне пакета; перезапись запрещена.')
target.mkdir(parents=True)
# 复制推理依赖与固定数据；随后把 train/dataset/evaluate 移到新目录根，供旧导入使用。
for name in ['model.py','translate.py','common.py','scope.py','stage2_scope.py','execution.py','verification.py','reference.py','reload_check.py','vocab.json','run.sh','tools_packages','configs','datasets']:
    src=ROOT/name; dst=target/name
    if src.is_dir(): shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    else: shutil.copy2(src,dst)
for name in ['train.py','stage2_training.py','evaluate.py','protocol.md']:
    shutil.copy2(ROOT/'training'/name,target/name)
# Portability-only change in NEW training copy: nvidia-smi may be unavailable on CPU.
src=(target/'train.py').read_text()
old="subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],capture_output=True,text=True).stdout"
assert src.count(old)==1
src=src.replace(old,"(subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],capture_output=True,text=True).stdout if __import__('shutil').which('nvidia-smi') else 'nvidia-smi unavailable; CPU reproduction')")
(target/'train.py').write_text(src)
(target/'logs').mkdir(); (target/'models').mkdir()
seal=target/'datasets/seal.json'; shutil.copy2(seal,target/'datasets/original_seal.json')
# 原 seal 另存 original_seal.json；仅新训练目录更新 train.py 的执行前哈希。
# 新副本允许缺少 nvidia-smi；数据、词表和超参数仍按原哈希核验。
# 正式包 datasets/seal.json 和所有历史冻结记录不改动；新运行不再是新的盲测。
data=json.loads(seal.read_text()); original_hash=data['hashes']['train.py']
data['hashes']['train.py']=hashlib.sha256((target/'train.py').read_bytes()).hexdigest()
data['reproduction_note']='Public fixed data; new run, not a new blind test. Only optional GPU metadata collection changed.'
seal.write_text(json.dumps(data,indent=2))
(target/'reproduction_changes.json').write_text(json.dumps({'original_train_sha256':original_hash,'new_train_sha256':data['hashes']['train.py'],'change':'optional nvidia-smi metadata; architecture/optimizer/data unchanged','training_started':not a.prepare_only},indent=2))
sys.path.insert(0,str(target))
os.environ['PYTHONPATH']=str(target/'tools_packages')+os.pathsep+os.environ.get('PYTHONPATH','')
for f in ['datasets/train.jsonl','datasets/validation.jsonl','vocab.json','configs/experiment.json','train.py']:
    assert hashlib.sha256((target/f).read_bytes()).hexdigest()==data['hashes'][f],f
for f in target.glob('*.py'): compile(f.read_text(),str(f),'exec')
# 这里只编译/导入训练模块，不调用 main/fit；prepare-only 在此后结束。
check=subprocess.run([sys.executable,'-B','-c','import train; from stage2_training import dataset, Limits, Throughput, Monitor; print("training imports OK")'],cwd=target,env=os.environ.copy())
if check.returncode: sys.exit(check.returncode)
print('Подготовлен каталог:',target)
if not a.prepare_only:
    subprocess.run(['bash','run.sh','train.py'],cwd=target,env={**os.environ,'VENV':str(pathlib.Path(sys.executable).parent.parent)},check=True)
