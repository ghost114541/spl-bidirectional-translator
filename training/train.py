"""Random-initialized candidate, validation-only selection; test files never opened."""
import json,time,os,argparse,platform,subprocess
import numpy as np
from common import ROOT,configure,load,save,sha,canonical
keras,tf=configure()
from model import build
from stage2_training import dataset,Limits,Throughput,Monitor

# 这是 Stage 3.1 历史训练入口，需由 reproduce.py 在新目录恢复原来的平铺布局。
# 使用 training/reproduce.py 恢复训练目录后运行此入口。
# 输入来自固定配置与 train/validation；输出最佳 .keras、曲线日志和冻结记录。
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--resume',action='store_true'); args=parser.parse_args()
    # 配置控制种子、U=192、batch=64、初始学习率 .001、最多90轮等。
    # seal 是原实验的输入哈希，不应为发布版注释改写它。
    cfg=load('configs/experiment.json'); spec=load('vocab.json'); seal=load('datasets/seal.json')
    for f in ['datasets/train.jsonl','datasets/validation.jsonl','vocab.json','configs/experiment.json','train.py']:
        assert sha(ROOT/f)==seal['hashes'][f],f
    # 只读训练集和验证集，未读取封存测试样本；验证集用于选择权重。
    # 训练集提供梯度信号，验证集评估对未参与梯度更新样本的损失。
    read=lambda s:[json.loads(x) for x in (ROOT/f'datasets/{s}.jsonl').read_text().splitlines()]
    tr=read('train'); va=read('validation'); smoke=args.smoke
    if smoke: tr=tr[:2]; va=tr
    # dataset 为每条记录建立两种方向的监督对；n 是方向样本数而非原记录数。
    # batch size 是每次梯度更新处理的样本数；epoch 是遍历一遍训练数据。
    # Teacher Forcing 的右移目标和 PAD 权重在 stage2_training.dataset 内构造。
    tx,n=dataset(tr,spec,cfg['batch_size']); vx,_=dataset(va,spec,cfg['batch_size'],False)
    name='smoke' if smoke else 'candidate'; out=ROOT/f'models/{name}_best.keras'
    initial=ROOT/'logs/initialization.json'
    if args.resume:
        if smoke or not out.exists() or not initial.exists(): raise RuntimeError('No checkpoint from this random-init run')
        net=keras.models.load_model(out)
    else:
        if out.exists(): raise RuntimeError('Refusing to overwrite existing training run')
        # 固定 Python/NumPy/框架随机种子便于重复实验；不同硬件内核仍可能有细微差异。
        # build 从随机权重开始，没有加载旧模型或外部预训练权重。
        keras.utils.set_random_seed(cfg['seed']); net=build(len(spec['token_to_id']),cfg['units'])
        # compile 绑定优化器/损失/指标，本身不更新权重；fit 才执行反向传播。
        # Adam 利用梯度的一阶/二阶滑动统计调节更新；learning rate 控制步长，
        # clipnorm=1 限制梯度范数，减小循环网络梯度爆炸的风险。
        # 稀疏交叉熵：标签是 token ID，用负对数似然惩罚正确词分数不足。
        # from_logits=True 由损失函数处理数值稳定的归一化；Dense 本身没有 softmax。
        # weighted_metrics 会使用样本权重忽略 PAD；token_accuracy 不是整句翻译准确率。
        net.compile(keras.optimizers.Adam(cfg['learning_rate'],clipnorm=1.),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),weighted_metrics=[keras.metrics.SparseCategoricalAccuracy(name='token_accuracy')],jit_compile=False)
        if not smoke:
            import hashlib
            save('logs/initialization.json',dict(origin=cfg['initialization'],seed=cfg['seed'],initial_weights_sha256=hashlib.sha256(b''.join(w.tobytes() for w in net.get_weights())).hexdigest(),parameters=net.count_params(),keras=keras.__version__,tensorflow=tf.__version__,python=platform.python_version(),gpu=str(tf.config.list_physical_devices('GPU')),gpu_details=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],capture_output=True,text=True).stdout,config=cfg))
    start=time.monotonic()
    import threading
    monitor=Monitor(); thread=threading.Thread(target=monitor.run,daemon=True); thread.start()
    # 回调在训练事件发生时运行：Checkpoint 只保存 val_loss 创新低的完整模型；
    # CSVLogger 记曲线；EarlyStopping 连续 patience=14 轮未改善便停止，
    # 避免无意义续训，但不能保证绝不出现过拟合，也不自动证明泛化正确。
    # ReduceLROnPlateau 连续5轮无改善把学习率减半（最低1e-5），尝试更细更新。
    # Limits 控制耗时，Throughput 记吞吐，Monitor 后台记录 GPU 使用。
    cb=[keras.callbacks.ModelCheckpoint(str(out),monitor='val_loss',save_best_only=True),keras.callbacks.CSVLogger(str(ROOT/f'logs/{name}_history.csv'),append=args.resume),keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg['patience']),keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_lr=1e-5),Limits(240 if smoke else cfg['max_seconds']),Throughput(n,name)]
    # fit 使用 Teacher Forcing 计算各位置损失、反向传播和 Adam 更新；验证不更新权重。
    # 历史证据 results/original/logs/candidate_training.json：实际42轮，最佳第28轮；
    # 轮数由训练日志记录，不是训练循环的硬编码参数。
    try: h=net.fit(tx,validation_data=vx,epochs=180 if smoke else cfg['epochs'],callbacks=cb,verbose=2)
    finally: monitor.stop.set(); thread.join(timeout=5)
    # EarlyStopping 默认不恢复最佳权重，故显式重新载入最小验证损失 checkpoint，
    # 再保存正式 .keras；它保留结构、权重以及可供续训的训练配置/优化器状态。
    best=keras.models.load_model(out); final=ROOT/f'models/{"smoke" if smoke else "spl_translator_stage3_1"}.keras'; best.save(final)
    summary=dict(parameters=net.count_params(),pairs=n,train_rows=len(tr),validation_rows=len(va),seconds=time.monotonic()-start,epochs=len(h.history['loss']),best_epoch=int(np.argmin(h.history['val_loss']))+1,best_validation_loss=min(h.history['val_loss']),stop_reason='wall cap' if time.monotonic()-start>cfg['max_seconds'] else 'early stopping' if len(h.history['loss'])<(180 if smoke else cfg['epochs']) else 'epoch cap',history=h.history,model_sha256=sha(final),resumed=args.resume)
    save(f'logs/{name}_training.json',summary)
    from translate import Translator
    # 这些是训练/验证探针，检查序列化后能否推理；不是封存测试成绩。
    probe=tr[:2] if smoke else va[:8]
    t=Translator(path=str(final)); forward=t.to_batch([r['english'] for r in probe]); feos=t.last_eos[:]; reverse=t.from_batch([r['spl'] for r in probe]); reos=t.last_eos[:]
    from execution import execute
    from scope import english_ir,spl_ir
    observations=[]
    for r,f,v,e1,e2 in zip(probe,forward,reverse,feos,reos):
        ex=execute(f)
        try: exact=english_ir(v)==r['ir']
        except Exception: exact=False
        observations.append(dict(id=r['id'],input=r['english'],expected=r['ir'],forward=f,reverse=v,forward_eos=e1,reverse_eos=e2,execution=ex,reverse_exact=exact))
    save(f'logs/{name}_reload_probe.json',observations)
    if smoke:
        from common import trajectory
        assert all(o['forward_eos'] and o['reverse_eos'] and o['execution']['success'] and o['execution']['trace']==trajectory(o['expected']) and o['reverse_exact'] for o in observations),'Smoke did not overfit its two examples; inspect raw records'
        # Independent process proves registration and decoding survive process restart.
        proc=subprocess.run([os.sys.executable,'-B',str(ROOT/'reload_check.py'),'--model',str(final)],capture_output=True,text=True,timeout=120)
        save('logs/smoke_fresh_process.json',dict(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)); assert proc.returncode==0
    else:
        # Model is frozen BEFORE the evaluator can read sealed samples.
        # 先冻结权重再允许最终测试；若反复按测试结果挑权重/调参，测试便参与选择，
        # 会高估泛化，不能再称为独立封存测试。发布注释也不能重写这段历史证据。
        save('models/freeze.json',dict(model_sha256=sha(final),protocol_sha256=sha(ROOT/'protocol.md'),seal_sha256=sha(ROOT/'datasets/seal.json'),evaluation_sha256=sha(ROOT/'evaluate.py'),unix=time.time(),selection='validation loss only; no sealed scoring'))
    print(json.dumps({k:v for k,v in summary.items() if k!='history'},indent=2))
if __name__=='__main__': main()
