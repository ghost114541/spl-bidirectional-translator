"""Syntactic variants for supervised labels ONLY; never imported by inference."""
import random,json
from reference import constant,body as canonical_body,english
from common import shell

# 本模块只生成离线标签；推理只读训练好的权重，不调用这些模板算出正确答案。
ROLES=[('Romeo','Juliet'),('Hamlet','Ophelia'),('Macbeth','Lady Macbeth'),('Othello','Desdemona')]

# 整数 + 随机数发生器 -> 等值 SPL 字面表达式；变换名词/形容词和求和顺序，
# 避免一个数字只对应唯一词串。形容词 big/small 在 SPL 中均使绝对值翻倍。
def literal(n,rng):
    if not n: return 'nothing'
    noun=rng.choice(['hero','flower'] if n>0 else ['coward','pig'])
    terms=['a '+' '.join(rng.choice(['big','small']) for _ in range(i))+(' ' if i else '')+noun for i in range(5) if abs(n)&(1<<i)]
    rng.shuffle(terms); expr=terms.pop()
    for term in terms: expr=f'the sum of {term} and {expr}'
    return expr

# 目标值 n -> 指定0..9家族的等值表达式；如加0、减0、乘1、分拆为和/差。
# family7 对偶数用2倍，奇数再加带符号余数；家族不同不代表任意递归拓扑覆盖。
def expression(n,rng,family):
    c=lambda v:literal(v,rng)
    if family==0: return c(n)
    if family==1: return f'the difference between {c(n)} and nothing'
    if family==2: return f'the sum of nothing and {c(n)}'
    if family==3: return f'the product of a hero and {c(n)}'
    if family==4: return f'the difference between nothing and {c(-n)}'
    if family==5:
        a=rng.choice([i for i in range(-8,9) if -16<=n-i<=16])
        return f'the sum of {c(a)} and {c(n-a)}'
    if family==6:
        a=rng.choice([i for i in range(-8,9) if -16<=i-n<=16])
        return f'the difference between {c(a)} and {c(a-n)}'
    if family==7:
        # Non-identity products for even numbers; odd numbers add +/-1.
        a=int(n/2); rem=n-2*a
        prod=f'the product of a big hero and {c(a)}'
        return prod if rem==0 else f'the sum of {prod} and {c(rem)}'
    if family==8: return f'the product of a coward and the difference between nothing and {c(n)}'
    if family==9: return f'the difference between the sum of {c(n)} and a hero and a hero'
    raise ValueError(family)

# 输入语义 IR、常量家族/角色/舞台参数，返回 (完整 SPL,实际选择的家族列表)。
# flip 可交换发言者/听者；舞台变化可以退场再入场，但数值载体仍保持一致。
def render(ir,rng,families,role,stage,flip=False):
    a,b=ROLES[role]
    if flip: a,b=b,a
    lines=[]; fs=[]
    if ir[0][0]!='SET':
        if ir[0][0]=='P':
            f=rng.choice(families); fs=[f]; lines=[f'You are {expression(ir[0][1],rng,f)}.']
        else: return shell(canonical_body(ir),role,stage%3),[0]
    else:
        for j,(op,n) in enumerate(ir):
            f=rng.choice(families); fs.append(f); e=expression(n,rng,f)
            # yourself 是听者当前值；首次 SET 是常量，后续更新必须读取旧状态。
            if j: e=('the sum of yourself and ' if op=='ADD' else 'the difference between yourself and ')+e
            lines.append('You are '+e+'.')
    lines.append('Open your heart.')
    entrance=[f'[Enter {a} and {b}]',f'[Enter {b}]\n[Enter {a}]',f'[Enter {b} and {a}]'][stage%3]
    if stage in [3,4,5]:
        insert=f'\n[Exit {b}]\n[Enter {b}]\n{a}:\n' if stage==3 else f'\n[Exeunt]\n[Enter {b} and {a}]\n{a}:\n'
        content=lines[0]+insert+' '.join(lines[1:])
    else: content=' '.join(lines)
    declarations=[f'{a}, a speaker.',f'{b}, a listener.']
    if rng.random()<.5: declarations.reverse()
    return f'A modest calculation.\n\n'+ '\n'.join(declarations)+f'\n\nAct I: A calculation.\nScene I: The result.\n\n{entrance}\n\n{a}:\n{content}\n\n[Exeunt]\n',fs

# IR -> 训练/审计记录字典；缺省随机选角色和舞台，tag/index 组成样本 ID。
# spl 是多样化反向输入，body 是规范正向标签；元数据用于隔离审计，不输入网络。
def row(ir,rng,tag,index,families=range(8),role=None,stage=None,flip=None):
    role=rng.randrange(4) if role is None else role
    stage=rng.randrange(4) if stage is None else stage
    flip=bool(rng.randrange(2)) if flip is None else flip
    spl,fs=render(ir,rng,list(families),role,stage,flip)
    return dict(id=f'{tag}_{index:06d}',group=tag,ir=ir,key=json.dumps(ir,separators=(',',':')),english=english(ir,rng.randrange(4)),body=canonical_body(ir),spl=spl,updates=len(ir)-1 if ir[0][0]=='SET' else 0,families=fs,role=role,stage=stage,flip=flip)
