import os,json,re,hashlib
from pathlib import Path
# ROOT 相对当前源码确定，使解压到新位置后仍能找到词表/模型，不依赖工作目录。
ROOT=Path(__file__).resolve().parent
_runtime=None
# 输入字符串，输出小写 token 列表：特殊标记、带符号整数、英文字母段、标点。
# 词法切分不理解运算；数字如 "10" 是一个词表项，不直接作为 GRU 的数值输入。
# 特殊词表 ID：PAD=0、BOS=1、EOS=2、UNK=3；未知用户词在推理入口会拒绝。
def tokens(text): return re.findall(r'<[^>]+>|-?\d+|[A-Za-z]+|[^\w\s]',text.lower())
# 将 Python 对象写为项目内 JSON（自动建父目录）；load 反向读回对象。
def save(path,obj):
    p=ROOT/path; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def load(path): return json.loads((ROOT/path).read_text())
# 文件字节的 SHA-256，用于确认权重/数据身份；加注释也会改变源码哈希。
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
# 无参数，返回并缓存 (keras,tensorflow)；统一线程、种子与 GPU 按需显存设置。
# 固定种子便于复现实验，不等于任意硬件的浮点运算逐位相同；此处不训练模型。
def configure():
    global _runtime
    if _runtime is not None: return _runtime
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    import keras,tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2); tf.config.threading.set_intra_op_parallelism_threads(6)
    for g in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(g,True)
    keras.utils.set_random_seed(20261017)
    _runtime=(keras,tf); return _runtime
# 输入网络预测 body 或离线标签 body，返回完整 SPL 剧本。
# variant/stage 只改人物与入场形式；固定外壳包裹 body，不计算答案也不修复语句。
def shell(body,variant=0,stage=0):
    a,b=[('Romeo','Juliet'),('Hamlet','Ophelia'),('Macbeth','Lady Macbeth'),('Othello','Desdemona')][variant%4]
    entrance=[f'[Enter {a} and {b}]',f'[Enter {a}]\n[Enter {b}]',f'[Enter {b} and {a}]'][stage%3]
    return f'A modest calculation.\n\n{a}, a speaker.\n{b}, a listener.\n\nAct I: A calculation.\nScene I: The result.\n\n{entrance}\n\n{a}:\n{body}\n\n[Exeunt]\n'
# 输入规范操作表示 IR，返回每次赋值后的状态列表（末项为打印值）。
# P=打印常量，A/D=单次二元加/减；SET 后可跟1..3条 ADD/SUB。
# P 的第三项 None 用于统一旧三元组格式；PRINT 已隐含在支持语法的末尾。
# 这是标签/验证使用的确定性语义，不是网络解码器，不能拿它替换预测结果。
def trajectory(ir):
    if ir[0][0] in ('P','A','D'):
        op,a,b=ir[0]; return [a if op=='P' else a+b if op=='A' else a-b]
    current=ir[0][1]; out=[current]
    for op,n in ir[1:]: current=current+n if op=='ADD' else current-n; out.append(current)
    return out
# IR -> 唯一规范英文监督文本，用于构造反向训练标签与对照。
# 正式反向推理由神经网络生成英文，不调用该函数用原文 IR 直接输出答案。
def canonical(ir):
    op=ir[0][0]
    if op=='P': return f'Print the number {ir[0][1]}.'
    if op=='A': return f'Print the sum of {ir[0][1]} and {ir[0][2]}.'
    if op=='D': return f'Print the difference between {ir[0][1]} and {ir[0][2]}.'
    return 'Set the value to '+str(ir[0][1])+', '+', '.join(('add ' if op=='ADD' else 'subtract ')+str(n) for op,n in ir[1:])+', then print it.'
