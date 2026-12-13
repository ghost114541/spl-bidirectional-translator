from pathlib import Path
import shutil,json,hashlib,time
base=Path('/home/whmmsm4/projects'); dest=base/'task6_spl_stage3_1'
def manifest(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and 'runtime' not in p.parts}
assert not list(dest.iterdir()), 'Refuse to overwrite existing experiment'
for sub in ['logs','datasets','models','reports','runtime','examples','configs','scripts','tests']: (dest/sub).mkdir()
for stage in ['task6_spl_stage2','task6_spl_stage3']:
    (dest/'reports'/f'{stage}_preservation_before.json').write_text(json.dumps(manifest(base/stage),indent=2))
src=base/'task6_spl_stage3'
for p in list(src.glob('*.py'))+[src/'run.sh',src/'requirements.txt']:
    text=p.read_text().replace('spl_translator_stage3.keras','spl_translator_stage3_1.keras')
    if p.name=='train.py': text=text.replace('"spl_translator_stage3"','"spl_translator_stage3_1"')
    (dest/p.name).write_text(text)
for sub in ['tools_packages','tests']:
    shutil.copytree(src/sub,dest/sub,dirs_exist_ok=True)
shutil.copytree(src/'configs',dest/'configs',dirs_exist_ok=True)
cfg=json.loads((dest/'configs/experiment.json').read_text()); cfg.update(seed=2026101731,test_seed=2026101732,epochs=90,patience=14,max_seconds=5400,extra_train=12000,new_validation=600,sealed_per_group=100,stage='stage3_1',active_data_recipe='retain all Stage3 training +12000 recursive programs; +600 validation;500 sealed; legacy new_state_train/scalar_train are unused',initialization='random; no previous or external model weights')
(dest/'configs/experiment.json').write_text(json.dumps(cfg,indent=2))
for name in ['model.py','scope.py','verification.py','reference.py','execution.py','translate.py','raw_inference.py','data_design.py','prepare.py','train.py','evaluate.py','protocol.md','ERROR_ANALYSIS.md','DATASET_DESIGN.md','STAGE3_REPORT.md']:
    (dest/'reports'/('original_'+name.replace('/','_'))).write_bytes((src/name).read_bytes())
(dest/'reports/bootstrap.json').write_text(json.dumps(dict(unix=time.time(),source=str(src),note='Sources only; no weights or old freeze copied. Stage3 snapshot read only.'),indent=2))
print('Created',dest)
