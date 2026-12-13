"""English/SPL are passed as text to the trained network; no reference compiler."""
import argparse,re,json,time
import numpy as np
from common import ROOT,load,configure,tokens,shell
from scope import check,english_ir,spl_ir,Unsupported
keras,tf=configure()
import model
# 流程：原始文本 -> token ID -> 神经预测 -> 文本 -> CLI 语义验收。
# 范围解析得到的 IR 从不提供给 Decoder，也不作为错误答案的替代物。
class Translator:
    """Batch methods expose first neural outputs for audits; CLI additionally verifies fidelity."""
    def __init__(self,path='models/spl_translator_stage3_1.keras',network=None):
        # 输入模型路径或当前 network；后者供训练诊断复用同一套权重。
        # 词表必须与模型配套：vocab 编码词，inverse 把预测 ID 还原成词。
        self.spec=load('vocab.json'); self.vocab=self.spec['token_to_id']; self.inverse={i:t for t,i in self.vocab.items()}
        # .keras 保存结构、权重，可包含优化器状态；compile=False 仅跳过训练配置，
        # 不会重新训练或随机初始化已保存的权重。import model 注册了自定义层。
        self.model=network if network is not None else keras.models.load_model(ROOT/path,compile=False)
        self.emb=self.model.get_layer('embedding'); self.enc=self.model.get_layer('encoder'); self.dec=self.model.get_layer('decoder'); self.attn=self.model.get_layer('attention'); self.join=self.model.get_layer('join'); self.dense=self.model.get_layer('logits')
        # 上面取得的是已训练层；tf.function 把下面的生成循环追踪成计算图。
        self.generate=tf.function(self._generate,reduce_retracing=True)
        self.last_eos=[]
    # 输入 (B,S) 整数 ID，返回 (B,生成步数) 的 ID；采用自回归贪心解码。
    # 每步只选一个最大分数 token，不用 beam search、不从候选中按规则挑答案。
    def _generate(self,src):
        # enc=(B,S,U) 为全部源表示；state=(B,U) 会随 Decoder 迭代更新。
        # initial 固定保存源末状态，mask=(B,S) 排除 PAD 对 Attention 的影响。
        enc,state=self.enc(self.emb(src),training=False); initial=state; mask=tf.not_equal(src,0)
        # PAD=0 补齐，BOS=1 开始生成，EOS=2 结束生成，UNK=3 未知词占位。
        # done 为每条样本单独记录结束状态；先以 BOS 作为第一次解码输入。
        size=tf.shape(src)[0]; token=tf.ones((size,1),tf.int32); done=tf.zeros((size,),tf.bool)
        result=tf.TensorArray(tf.int32,size=0,dynamic_size=True)
        for j in tf.range(self.spec['max_tgt']):
            # 单步输入 (B,1)，得到 dec=(B,1,U) 与新 state；下一步继续使用新状态。
            # 推理没有真实下一词，只能把自身预测喂回来，因此需要循环而非一次输出。
            dec,state=self.dec(self.emb(token),initial_state=state,training=False)
            # 当前状态查询源序列，得到本步对齐上下文 ctx=(B,1,U)。
            ctx=self.attn([dec,enc],mask=[tf.ones((size,1),tf.bool),mask],training=False)
            # 与训练模型相同的三路拼接；单步长度为 1，无需重复 BroadcastState。
            logits=self.dense(self.join([dec,ctx,initial[:,None,:]]))
            # (B,1,V) -> (B,V)，沿词表轴选最大 logits 的 ID。logits 不是概率；
            # softmax 不改变最大值位置，故 argmax 前不必归一化。
            next_id=tf.argmax(logits[:,0,:],axis=-1,output_type=tf.int32)
            # 已结束样本后续写 PAD；本步新 EOS 仍保留，供下游确认确实结束。
            result=result.write(j,tf.where(done,tf.zeros_like(next_id),next_id)); done=tf.logical_or(done,tf.equal(next_id,2)); token=next_id[:,None]
            if tf.reduce_all(done): break
        # TensorArray 堆叠是 (步数,B)，转置成逐样本结果；长度受 max_tgt 限制。
        return tf.transpose(result.stack())
    # 输入带方向前缀的字符串列表，返回首次网络输出；不调用语义裁判或固定外壳。
    def _raw(self,texts):
        ids=[]
        for text in texts:
            if not text.isascii() or any(c in text.split(' ',1)[-1] for c in '_<>'): raise Unsupported('Unsupported/reserved input character; no silent token omission')
            # 词法预处理只切分文本；未知字符/词和超长输入直接拒绝，不静默截断。
            ts=tokens(text)
            if len(ts)>self.spec['max_src']: raise Unsupported('Input exceeds trained length; no truncation')
            unknown=set(ts)-set(self.vocab)
            if unknown: raise Unsupported('Unknown input token(s): '+','.join(sorted(unknown)))
            ids.append([self.vocab[t] for t in ts])
        # 补到批内最长输入；零是 PAD，不是数值运算中的数字 0 token。
        arr=np.zeros((len(ids),max(map(len,ids))),dtype='int32')
        for i,seq in enumerate(ids): arr[i,:len(seq)]=seq
        out=self.generate(tf.constant(arr)).numpy(); strings=[]; self.last_eos=[]
        for row in out:
            # EOS 后不再还原文本；若从未生成 EOS，CLI 会拒绝把它当完整翻译。
            seq=list(map(int,row)); has_eos=2 in seq; self.last_eos.append(has_eos)
            if has_eos: seq=seq[:seq.index(2)]
            text=' '.join(self.inverse.get(i,'<unk>') for i in seq if i!=0)
            # 仅移除标点前空格，不修正算术、操作顺序或错误表达式。
            strings.append(re.sub(r'\s+([.,:?])',r'\1',text))
        return strings
    # 英文列表 -> SPL 列表。TO_SPL 分词后是 to、_、spl，告诉同一网络翻译方向。
    # shell 只给网络 body 添加标题/人物/出入场；不读取原指令 IR、不生成正确 body。
    def to_batch(self,texts):
        for s in texts: check('to-spl',s,self.spec)
        self.last_raw=self._raw(['TO_SPL '+s for s in texts]); return [shell(s) for s in self.last_raw]
    # 完整 SPL 列表 -> 英文列表。FROM_SPL 是反向提示；网络读取原始词序列，
    # 没有先将 SPL 求值或转换成规范 IR 再让网络复述的隐藏步骤。
    def from_batch(self,texts):
        for s in texts: check('from-spl',s,self.spec)
        return self._raw(['FROM_SPL '+s for s in texts])
# CLI 输入方向、文本或输入文件、输出路径；只有验收成功才写正式翻译文件。
def main():
    p=argparse.ArgumentParser(); p.add_argument('--direction',choices=['to-spl','from-spl'],required=True); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--text'); g.add_argument('--input'); p.add_argument('--output',required=True); p.add_argument('--model',default='models/spl_translator_stage3_1.keras'); a=p.parse_args()
    from pathlib import Path
    text=a.text if a.text is not None else Path(a.input).read_text()
    spec=load('vocab.json'); check(a.direction,text,spec)  # Reject before loading model.
    tr=Translator(a.model); output=(tr.to_batch if a.direction=='to-spl' else tr.from_batch)([text])[0]
    dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
    record=dict(input=text,first_output=output,eos=tr.last_eos[0]); ex=None
    if a.direction=='to-spl':
        from execution import execute
        ex=execute(output); record['execution']=ex
    dest.with_suffix(dest.suffix+'.raw.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    # 已保存首次输出和真实执行记录。可执行的程序也可能含义错误，
    # 所以还要比较有序 IR、每步状态和最终 stdout，不能只看最终数字。
    from verification import verify
    try:
        if not tr.last_eos[0]: raise RuntimeError('Model did not emit EOS; raw output saved')
        if a.direction=='to-spl': check('from-spl',output)
        record['verification_execution']=verify(a.direction,text,output,execution=ex)
        record['verified']=True
    except Exception as error:
        # 失败保留原始答案并抛错；没有规则恢复、重试选答案或删除失败记录。
        record.update(verified=False,verification_error=str(error))
        if getattr(error,'execution',None) is not None: record['verification_execution']=error.execution
        dest.with_suffix(dest.suffix+'.raw.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
        raise
    dest.with_suffix(dest.suffix+'.raw.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    dest.write_text(output); print(output)
if __name__=='__main__': main()
