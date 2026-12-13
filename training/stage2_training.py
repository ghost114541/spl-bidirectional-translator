"""Random-init pilot followed by validation-gated continuation; test files never read."""
import json,time,threading,subprocess,os,argparse,math
import numpy as np
from common import ROOT,configure,load,save,tokens,canonical,trajectory,sha
keras,tf=configure()
from model import build
# 历史 Stage 2 读取 data/<split>.jsonl；Stage 3.1 只复用本文件的 dataset/回调，
# 它的 datasets/ 由 train.py 自己读取，不能混淆两套历史入口。
def rows(split): return [json.loads(x) for x in (ROOT/f'data/{split}.jsonl').read_text().splitlines()]
def dataset(items,spec,batch=64,shuffle=True):
    # 输入记录列表（english/spl/body/ir）、词表/长度配置及批大小。
    # 返回 tf.data 数据集和双向样本数；同一记录拆为英文->body、完整 SPL->规范英文。
    vv=spec['token_to_id']; pp=[]
    for r in items: pp.extend([('TO_SPL '+r['english'],r['body']),('FROM_SPL '+r['spl'],canonical(r['ir']))])
    # x: Encoder 输入 (N,S)；d: Decoder 输入 (N,T)；y: 应预测的目标 ID (N,T)。
    # 三者用 PAD=0 补齐；这里先用全局上限，后面按批次裁掉共同的补齐尾部。
    x=np.zeros((len(pp),spec['max_src']),np.int32); d=np.zeros((len(pp),spec['max_tgt']),np.int32); y=np.zeros_like(d)
    for i,(s,t) in enumerate(pp):
        ss=[vv[w] for w in tokens(s)]; tt=[vv[w] for w in tokens(t)]+[2]
        assert len(ss)<=x.shape[1] and len(tt)<=y.shape[1],(s,t)
        # Teacher Forcing：若目标词为 A B，则 y=[A,B,EOS]，d=[BOS,A,B]。
        # 位置 t 的输入只能包含之前的真实词，监督为下一词；错位避免直接复制当前标签。
        # 训练用真实前缀可稳定学习；推理用预测前缀，会累积错误，二者存在差距。
        x[i,:len(ss)]=ss; d[i,:len(tt)]=[1]+tt[:-1]; y[i,:len(tt)]=tt
    # Keras 三元组：(模型输入, 标签, 样本权重)。权重为 (N,T)，PAD=0、真实词=1，
    # 使补齐标签不贡献损失/加权指标；与 Embedding 的输入 mask 是不同层面的保护。
    ds=tf.data.Dataset.from_tensor_slices(((x,d),y,(y!=0).astype('float32')))
    if shuffle: ds=ds.shuffle(min(len(pp),16000),seed=20261017,reshuffle_each_iteration=True)
    # 输入一个批次，计算该批最长有效源/目标长度；只裁 PAD，保留所有真实 token。
    def trim(inputs,target,weights):
        src,tgt=inputs; a=tf.reduce_max(tf.reduce_sum(tf.cast(src!=0,tf.int32),axis=1)); b=tf.reduce_max(tf.reduce_sum(tf.cast(target!=0,tf.int32),axis=1))
        return (src[:,:a],tgt[:,:b]),target[:,:b],weights[:,:b]
    # shuffle 改变样本顺序；batch 集合梯度样本；prefetch 让下一批准备与计算重叠。
    return ds.batch(batch).map(trim,num_parallel_calls=2).prefetch(2),len(pp)
# 后台 GPU 监视器：输入系统查询，输出 JSONL 使用日志，不影响网络输出或模型选择。
class Monitor:
    def __init__(self): self.stop=threading.Event(); self.rows=[]
    # 循环直到 stop Event；查询失败被忽略，只缺少监控记录，不产生监督标签。
    def run(self):
        with (ROOT/'logs/gpu_usage.jsonl').open('a') as f:
            while not self.stop.is_set():
                try:
                    p=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4)
                    r=dict(time=time.time(),csv=p.stdout.strip()); self.rows.append(r); f.write(json.dumps(r)+'\n'); f.flush()
                except Exception: pass
                self.stop.wait(2)
# 时间保护回调：训练开始记时间，每批结束检查；超时请求 fit 停止，非强杀进程。
class Limits(keras.callbacks.Callback):
    def __init__(self,seconds): super().__init__(); self.start=None; self.seconds=seconds
    def on_train_begin(self,logs=None): self.start=time.monotonic()
    def on_train_batch_end(self,batch,logs=None):
        if time.monotonic()-self.start>=self.seconds: self.model.stop_training=True
# 统计回调：每轮起止计时并记录 examples/second，不是准确率评价。
class Throughput(keras.callbacks.Callback):
    def __init__(self,n,phase): super().__init__(); self.n=n; self.phase=phase
    def on_epoch_begin(self,epoch,logs=None): self.start=time.monotonic()
    def on_epoch_end(self,epoch,logs=None):
        sec=time.monotonic()-self.start
        with (ROOT/'logs/throughput.jsonl').open('a') as f: f.write(json.dumps(dict(phase=self.phase,epoch=epoch,seconds=sec,examples_per_second=self.n/sec,**{k:float(v) for k,v in (logs or {}).items()}))+'\n')
# Stage 2 验证探针：从验证记录按更新次数抽小子集，每5轮真实生成/执行一次。
# 此回调未放入 Stage 3.1 train.py 的 cb；不能说 Stage 3.1 用执行得分选 checkpoint。
class ExecutionValidation(keras.callbacks.Callback):
    def __init__(self,items,phase):
        super().__init__(); self.items=[]; self.phase=phase
        for k in range(4): self.items += [r for r in items if r['updates']==k][:8]
        self.translator=None
    # 输入当前轮号/日志，输出验证 JSON 记录；epoch 从0计数，未到5的倍数直接返回。
    def on_epoch_end(self,epoch,logs=None):
        if (epoch+1)%5: return
        from translate import Translator
        from execution import execute
        from scope import spl_ir
        from concurrent.futures import ThreadPoolExecutor
        if self.translator is None: self.translator=Translator(network=self.model)
        outputs=self.translator.to_batch([r['english'] for r in self.items]); record=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for r,out,ex in zip(self.items,outputs,pool.map(execute,outputs)):
                try: exact=spl_ir(out)==r['ir']
                except Exception: exact=False
                states=trajectory(r['ir']); record.append(dict(id=r['id'],generated=out,execution=ex,final_correct=ex['success'] and ex['stdout']==str(states[-1]),trace_correct=ex['success'] and ex['trace']==states,operation_exact=exact))
        save(f'logs/{self.phase}_execution_epoch_{epoch+1:03d}.json',record)
        print('Validation execution:',sum(r['final_correct'] for r in record),'/',len(record),'trace',sum(r['trace_correct'] for r in record),flush=True)
# 历史 Stage 2 的 pilot/full 入口；当前训练入口为 training/train.py。
# 先用四分之一训练记录试训；只有验证损失改善才续训，最终仍按验证损失选模型。
def main():
    spec=load('vocab.json'); seal=load('data/sealed_manifest.json')
    # Verify immutable training inputs without opening test/challenge data.
    for f in ['data/train.jsonl','data/validation.jsonl','vocab.json']: assert sha(ROOT/f)==seal['hashes'][f]
    tr=rows('train'); va=rows('validation'); tx,n=dataset(tr,spec); pilot_x,pilot_n=dataset(tr[::4],spec); vx,_=dataset(va,spec,shuffle=False)
    model=build(len(spec['token_to_id']),units=160)
    model.compile(keras.optimizers.Adam(.001,clipnorm=1.0),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),weighted_metrics=[keras.metrics.SparseCategoricalAccuracy(name='token_accuracy')],jit_compile=False)
    model.summary(); start=time.monotonic(); monitor=Monitor(); thread=threading.Thread(target=monitor.run,daemon=True); thread.start()
    histories={}; times={}; total_cap=120*60; pilot_cap=20*60
    try:
        for phase,maxepochs,cap in [('pilot',30,pilot_cap),('full',120,total_cap)]:
            if phase=='full':
                h=histories['pilot']
                improved=len(h['val_loss'])>=2 and min(h['val_loss'])<h['val_loss'][0]*.95 and all(math.isfinite(x) for x in h['loss'])
                save('logs/pilot_gate.json',dict(validation_improved=improved,first=h['val_loss'][0],best=min(h['val_loss']),rule='finite training loss and >5% validation loss improvement; no test observations'))
                if not improved: break
                # Resume only this run's random-initialized pilot checkpoint.
                model=keras.models.load_model(ROOT/'models/pilot_best.keras')
                cap=max(1,total_cap-(time.monotonic()-start))
            callbacks=[keras.callbacks.ModelCheckpoint(str(ROOT/f'models/{phase}_best.keras'),monitor='val_loss',save_best_only=True),keras.callbacks.CSVLogger(str(ROOT/f'logs/{phase}_history.csv')),keras.callbacks.EarlyStopping(monitor='val_loss',patience=12,restore_best_weights=False),keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_lr=1e-5),Limits(cap),Throughput(pilot_n if phase=='pilot' else n,phase),ExecutionValidation(va,phase)]
            t=time.monotonic(); history=model.fit(pilot_x if phase=='pilot' else tx,validation_data=vx,epochs=maxepochs,callbacks=callbacks,verbose=2); times[phase]=time.monotonic()-t
            histories[phase]={k:[float(x) for x in v] for k,v in history.history.items()}; save('logs/training_progress.json',dict(histories=histories,seconds=times))
        chosen=min(histories,key=lambda phase:min(histories[phase]['val_loss']))
        model=keras.models.load_model(ROOT/f'models/{chosen}_best.keras'); model.save(ROOT/'models/spl_translator_stage2.keras')
        save('logs/training.json',dict(initialization='random seed 20261017; no pretrained or MVP weights',keras=keras.__version__,tensorflow=tf.__version__,parameters=model.count_params(),training_pairs=n,train_rows=len(tr),validation_rows=len(va),seconds=times,total_training_seconds=sum(times.values()),pipeline_seconds=time.monotonic()-start,cap_seconds=total_cap,selected_phase=chosen,histories=histories,tf_gpu_memory=tf.config.experimental.get_memory_info('GPU:0'),model_sha256=sha(ROOT/'models/spl_translator_stage2.keras')))
    finally: monitor.stop.set(); thread.join(timeout=5)
if __name__=='__main__': main()
