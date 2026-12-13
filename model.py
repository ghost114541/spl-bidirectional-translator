"""Randomly initialized GRU encoder-decoder with trainable cross-attention."""
# 中文教学注释：此文件定义实际学习双向文本映射的神经网络。
import keras
# Encoder–Decoder 适合输入与输出长度不同的翻译：前者理解源序列，后者生成目标序列。
# 这里是 GRU 网络，不是规则编译器；同一网络靠方向前缀完成两种翻译。
# 记 B=批大小、S=源长度、T=目标长度、U=GRU 宽度、V=词表大小。
# 注册自定义层后，新进程 import model 即可让 Keras 按保存的类名恢复模型。
@keras.saving.register_keras_serializable(package='SPLMVP')
class BroadcastState(keras.layers.Layer):
    # 输入 [目标序列, 源末状态]；输出把 (B,U) 复制到每个目标时刻的 (B,T,U)。
    # 这就是 Persistent Encoder State：每步都能直接看到固定的全局源摘要。
    # 它不是跨句记忆，也不同于随解码更新的状态；层本身没有可训练参数。
    # 封装为层可处理动态 T，并让该运算随 .keras 配置一起序列化。
    def call(self,inputs):
        import tensorflow as tf
        sequence,state=inputs
        # 插入时间轴 (B,1,U)，沿时间轴重复 T 次；sequence 只用来取得 T。
        return tf.repeat(state[:,None,:],tf.shape(sequence)[1],axis=1)
    # 告知 Keras 输出形状；mask 则沿用 Decoder 的有效时间步标记。
    def compute_output_shape(self,shapes): return (shapes[0][0],shapes[0][1],shapes[1][-1])
    def compute_mask(self,inputs,mask=None): return mask[0] if mask else None
# 输入词表大小与循环宽度，返回尚未 compile/训练的模型。
# 默认 U=160 是旧配置；Stage 3.1 由 train.py 显式传入 U=192，V=108。
# 实际参数：共享 Embedding=108*96=10368；每个 GRU（reset_after=True）
# 为 3*192*(96+192+2)=167040，含输入/循环矩阵及两组偏置。
# Attention 缩放标量=1；Dense=(3*192+1)*108=62316。
# 合计 10368+2*167040+1+62316=406765；复制、拼接及 Input 无权重。
def build(vocab_size,units=160):
    # ID 张量为 (B,S)/(B,T)，不是直接输入算术数值；None 允许可变长度。
    src=keras.Input((None,),dtype='int32',name='source'); tgt=keras.Input((None,),dtype='int32',name='target')
    # Embedding 是可训练查表：一个 ID -> 96 维向量；源/目标共享这一张表。
    # mask_zero 标记 PAD=0，避免把补齐位置当成普通词参与序列理解。
    emb=keras.layers.Embedding(vocab_size,96,mask_zero=True,name='embedding')
    # GRU 通过更新门/重置门控制旧信息保留，比普通 RNN 更利于较长依赖的学习，
    # 但不保证精确算术。Encoder 返回 enc=(B,S,U) 与末状态 state=(B,U)。
    enc,state=keras.layers.GRU(units,return_sequences=True,return_state=True,name='encoder')(emb(src))
    # Decoder 使用另一组 GRU 权重，以源末状态初始化；训练时读右移的真实目标，
    # 输出 dec=(B,T,U)。推理时则逐步读自己预测的 token（见 translate.py）。
    dec,_=keras.layers.GRU(units,return_sequences=True,return_state=True,name='decoder')(emb(tgt),initial_state=state)
    # 点积注意力：dec 为 query，enc 同时为 key/value；对源位置的分数做 softmax，
    # 加权汇总得到 ctx=(B,T,U)，让各目标位置关注不同源词，缓解单一摘要瓶颈。
    # use_scale 学习一个缩放标量；此处不是 Transformer 多头注意力。
    ctx=keras.layers.Attention(use_scale=True,name='attention')([dec,enc])
    persistent=BroadcastState(name='persistent_context')([dec,state])
    # 沿最后一轴拼接：当前解码状态、对齐上下文、固定全局摘要 -> (B,T,3U)。
    joined=keras.layers.Concatenate(name='join')([dec,ctx,persistent])
    # Dense 对每步作共享线性投影，输出 (B,T,V) 的未归一化 logits，绝非概率。
    # 训练损失用 from_logits=True；推理 argmax，均无需在此添加 softmax 层。
    out=keras.layers.Dense(vocab_size,name='logits')(joined)
    return keras.Model([src,tgt],out)
