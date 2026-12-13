"""Supervision labels only; not imported by translate.py or model.py."""
from common import shell,canonical
# 仅用于离线监督标签，推理不导入本文件。输入整数/写法变体，输出 SPL 常量。
# 正名词 hero/flower 为+1，负名词 coward/pig 为-1，每个形容词把绝对值翻倍；
# 用二进制分解再求和表示任意本域整数；0 用 nothing。这是标签规则，不是神经层。
def constant(n,variant=0):
    if n==0: return 'nothing'
    noun=('hero' if n>0 else 'coward') if variant%2==0 else ('flower' if n>0 else 'pig')
    terms=['a '+'big '*i+noun for i in range(5) if abs(n)&(1<<i)]
    if variant==2: terms.reverse()
    s=terms[-1]
    for t in reversed(terms[:-1]): s='the sum of '+t+' and '+s
    if variant==3: s='the difference between '+s+' and nothing'
    return s
# IR -> 标准 SPL 语句监督标签。P/A/D 生成单赋值，SET/ADD/SUB 逐步更新听者。
# 二元 A/D 的两个数用 1*x 包裹，供裁判识别操作数边界；Open your heart 打印数字。
def body(ir,variant=0):
    c=lambda n:constant(n,variant)
    op=ir[0][0]
    if op in ['P','A','D']:
        _,a,b=ir[0]; a='the product of a hero and '+c(a)
        e=a if op=='P' else ('the sum of ' if op=='A' else 'the difference between ')+a+' and the product of a hero and '+c(b)
        return 'You are '+e+'. Open your heart.'
    out=['You are '+c(ir[0][1])+'.']
    for op,n in ir[1:]: out.append('You are '+('the sum of yourself and ' if op=='ADD' else 'the difference between yourself and ')+c(n)+'.')
    return ' '.join(out+['Open your heart.'])
# IR -> 多种受支持的等义英文标签；按 variant 选择有限模板，不是通用语言生成。
# 训练让网络学习从 SPL 词序列到规范英文的映射；正式反向推理不调用此函数。
def english(ir,variant=0):
    op=ir[0][0]
    if op in ['P','A','D']:
        _,a,b=ir[0]
        forms={'P':[f'Print the number {a}.',f'Output the integer {a}.',f'Show the number {a}.'],
          'A':[f'Print the sum of {a} and {b}.',f'Add {a} and {b} and print the result.',f'Output the sum of {a} and {b}.',f'Calculate {a} plus {b} and display the result.',f'What is {a} plus {b}? Print it.',f'Print the result of adding {a} and {b}.',f'Show the sum of {a} and {b}.',f'Output {a} plus {b}.',f'Please print the sum of {a} and {b}.'],
          'D':[f'Print the difference between {a} and {b}.',f'Subtract {b} from {a} and print the result.',f'Output the difference between {a} and {b}.',f'Show me the result of subtracting {b} from {a}.',f'Print the difference of {a} and {b}.']}
        return forms[op][variant%len(forms[op])]
    updates=[('add ' if op=='ADD' else 'subtract ')+str(n) for op,n in ir[1:]]
    if variant%4==0: return canonical(ir)
    if variant%4==1: return 'Start with '+str(ir[0][1])+', '+', '.join(updates)+', then print the result.'
    if variant%4==2: return 'Set the value to '+str(ir[0][1])+', then '+', then '.join(updates)+' and print it.'
    return 'Start with '+str(ir[0][1])+', then '+', then '.join(updates)+', then print it.'
# 从 IR 构造历史监督记录：英文、完整 SPL、规范 body、更新数与挑战类别。
# index 保留接口但本函数未使用；challenge 会切换旧挑战的表达式/人物/舞台形式。
def make(ir,variant=0,index=0,challenge=None):
    v=variant%3; stage=variant%2
    # Historical frozen challenge deliberately retained byte-for-byte: tree also changes roles.
    # See controlled_tree_test.py for the isolated known-role contrast; do not conflate them.
    if challenge=='tree': v=3
    if challenge=='roles': v=3
    if challenge=='stage': stage=2
    return dict(ir=ir,key=__import__('json').dumps(ir,separators=(',',':')),english=english(ir,3 if challenge=='english' else variant),spl=shell(body(ir,3 if challenge=='tree' else variant%3),v,stage),body=body(ir,0),updates=len(ir)-1 if ir[0][0]=='SET' else 0,kind=challenge or ('state' if ir[0][0]=='SET' else 'legacy'))
