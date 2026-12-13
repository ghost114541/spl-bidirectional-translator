"""Input validation only. Parsed IR is never provided to the neural decoder."""
import re
from functools import lru_cache
from common import tokens
# 所有不属于支持子集的输入用同一种异常拒绝，不猜测用户真正想表达的意思。
class Unsupported(ValueError): pass
# 输入整数字符串，返回 -16..16 范围内整数；先限长度再转换，避免异常大输入。
def number(s):
    if len(s)>4 or not re.fullmatch(r'-?\d+',s): raise Unsupported('Invalid integer')
    n=int(s)
    if not -16<=n<=16: raise Unsupported('Operand outside -16..16')
    return n
# 英文命令 -> 有序 IR（参见 common.trajectory），用于范围检查、标签与评分。
# 这是有限语法识别器，不是通用英文理解；其输出从不喂给神经网络解码器。
def english_ir(text):
    if not isinstance(text,str) or not text.strip() or len(text)>2048: raise Unsupported('Empty or oversized English')
    s=' '.join(text.lower().split())
    forms=[('P',r'(?:print the number|output the integer|show the number) (-?\d+)\.'),
      ('A',r'(?:print|output|show) the sum of (-?\d+) and (-?\d+)\.'),('A',r'add (-?\d+) and (-?\d+) and print the result\.'),
      ('D',r'(?:print|output) the difference between (-?\d+) and (-?\d+)\.'),('R',r'subtract (-?\d+) from (-?\d+) and print the result\.'),
      ('A',r'calculate (-?\d+) plus (-?\d+) and display the result\.'),('R',r'show me the result of subtracting (-?\d+) from (-?\d+)\.'),
      ('A',r'what is (-?\d+) plus (-?\d+)\? print it\.'),('A',r'print the result of adding (-?\d+) and (-?\d+)\.'),
      ('D',r'print the difference of (-?\d+) and (-?\d+)\.'),('A',r'output (-?\d+) plus (-?\d+)\.'),('A',r'please print the sum of (-?\d+) and (-?\d+)\.')]
    # fullmatch 要求整句匹配；"subtract b from a" 的文字顺序与 a-b 相反，
    # 用 R 临时标记，再 reverse 操作数，防止减法语义被颠倒。
    for op,p in forms:
        m=re.fullmatch(p,s)
        if m:
            ns=[number(v) for v in m.groups()]
            if op=='R': op='D'; ns.reverse()
            return [[op,*ns,*([None] if op=='P' else [])]]
    m=re.fullmatch(r'(?:set the value to|start with) (-?\d+), (.+)\.',s)
    if not m: raise Unsupported('Unsupported English grammar')
    first=number(m[1]); rest=m[2]
    end=re.search(r'(?:, then print (?:it|the result)| and print (?:it|the result))$',rest)
    if not end: raise Unsupported('Missing final print')
    # 连续命令保留 SET 与每条更新的顺序，不能直接折叠成最终数值。
    chunks=re.split(r', (?:then )?',rest[:end.start()])
    if not 1<=len(chunks)<=3: raise Unsupported('Expected 1..3 updates')
    ir=[['SET',first]]
    for chunk in chunks:
        match=re.fullmatch(r'(?:then )?(add|subtract) (-?\d+)',chunk)
        if not match: raise Unsupported('Invalid update clause')
        ir.append(['ADD' if match[1]=='add' else 'SUB',number(match[2])])
    return ir

# 输入真实 SPL 解析器的常量表达式 AST，递归返回整数；不是运行任意程序。
# Nothing=0，正/负名词短语的缓存值由第三方实现按名词符号和形容词个数决定。
# 二元节点只允许 sum/difference/product，限制深度、形容词数与中间绝对值。
def const_value(expr,depth=0):
    from shakespearelang._expression import Nothing,PositiveNounPhrase,NegativeNounPhrase,BinaryOperation
    if depth>8: raise Unsupported('Constant expression too deep')
    if isinstance(expr,Nothing): return 0
    if isinstance(expr,(PositiveNounPhrase,NegativeNounPhrase)):
        if len(expr.ast_node.adjectives)>4: raise Unsupported('Constant exceeds numeric domain')
        return expr.cached_value
    if isinstance(expr,BinaryOperation):
        operation=tuple(expr.ast_node.operation)
        if operation not in [('the','sum','of'),('the','difference','between'),('the','product','of')]: raise Unsupported('Unsupported constant operator')
        a=const_value(expr.first_operand,depth+1); b=const_value(expr.second_operand,depth+1)
        n=a+b if operation[1]=='sum' else a-b if operation[1]=='difference' else a*b
        if abs(n)>64: raise Unsupported('Constant subexpression too large')
        return n
    raise Unsupported('Expected a literal constant tree')
# 常量树求值后要求最终操作数在 -16..16；中间子表达式限制与最终限制不同。
def bounded(expr):
    n=const_value(expr)
    if abs(n)>16: raise Unsupported('Operand outside -16..16')
    return n
# 识别 1*x 的显式操作数边界并返回 x 的值；旧二元指令依靠该标记区分
# “算两个数的和/差”与“打印一个内部恰好含加减法的常量树”。
def marked(expr):
    from shakespearelang._expression import BinaryOperation
    if not isinstance(expr,BinaryOperation) or tuple(expr.ast_node.operation)!=('the','product','of') or const_value(expr.first_operand)!=1: raise Unsupported('Missing operand boundary')
    return bounded(expr.second_operand)
# 历史 Stage 2 的静态检查：SPL -> 有序 IR，只接受固定两角色、入场、
# 1..4次赋值、一次数值输出、退场；不执行循环/跳转/栈/输入等任意 SPL。
# 当前正式入口 scope.py 使用更灵活的舞台检查，但复用本文件的常量/英文语义。
def _parse_spl_ir(text):
    if not isinstance(text,str) or not text.strip() or len(text)>12000 or len(tokens(text))>256: raise Unsupported('Empty or oversized SPL')
    from shakespearelang import Shakespeare
    from shakespearelang._operation import Entrance,Exeunt,Assignment,Output
    from shakespearelang._expression import BinaryOperation,SecondPersonValue
    try: program=Shakespeare(text)
    except Exception as e: raise Unsupported('Invalid SPL: '+str(e)[:200]) from e
    ops=program.play.operations
    if len(program.state.characters)!=2 or not ops: raise Unsupported('Exactly two declared roles required')
    # Simulate only the permitted stage structure. No arbitrary program is run here.
    i=0; on=set()
    while i<len(ops) and isinstance(ops[i],Entrance):
        names=ops[i].characters
        if on.intersection(names): raise Unsupported('Duplicate entrance')
        on.update(names); i+=1
    if on!=set(program.state.characters): raise Unsupported('Both roles must enter')
    # 收集赋值 AST；更新必须读取听者的旧状态 yourself，才能对应 ADD/SUB。
    assignments=[]; speaker=None
    while i<len(ops) and isinstance(ops[i],Assignment):
        o=ops[i]
        if o.has_condition or (speaker is not None and o.character!=speaker): raise Unsupported('Conditional or changing speaker')
        speaker=o.character; assignments.append(o.value); i+=1
    if not 1<=len(assignments)<=4 or i>=len(ops) or not isinstance(ops[i],Output): raise Unsupported('Expected 1..4 assignments then numeric output')
    o=ops[i]
    if o.has_condition or o.output_type!='number' or o.character!=speaker: raise Unsupported('Unsupported output')
    i+=1
    if i!=len(ops)-1 or not isinstance(ops[i],Exeunt) or (ops[i].characters is not None and set(ops[i].characters)!=on): raise Unsupported('Expected final Exeunt; no other operations allowed')
    if len(assignments)>1:
        ir=[['SET',bounded(assignments[0])]]
        for e in assignments[1:]:
            if not isinstance(e,BinaryOperation) or not isinstance(e.first_operand,SecondPersonValue): raise Unsupported('Updates must read previous listener value')
            op=tuple(e.ast_node.operation)
            if op not in [('the','sum','of'),('the','difference','between')]: raise Unsupported('Only ADD/SUB updates')
            ir.append(['ADD' if op[1]=='sum' else 'SUB',bounded(e.second_operand)])
        return ir
    e=assignments[0]
    # Explicit identity products distinguish old binary instructions from a scalar tree.
    if isinstance(e,BinaryOperation) and tuple(e.ast_node.operation) in [('the','sum','of'),('the','difference','between')]:
        try: return [['A' if tuple(e.ast_node.operation)[1]=='sum' else 'D',marked(e.first_operand),marked(e.second_operand)]]
        except Unsupported: pass
    return [['P',bounded(e),None]]

# 缓存只避免重复静态解析，不能代替每次真实执行；缓存内用不可变 tuple。
@lru_cache(maxsize=16384)
def _cached_spl_ir(text):
    # Cache only static validation; every generated program is still executed separately.
    return tuple(tuple(step) for step in _parse_spl_ir(text))
# 返回新的 list 结构，防止调用者修改缓存内容。
def spl_ir(text):
    return [list(step) for step in _cached_spl_ir(text)]

# 输入方向、原文和可选词表，返回检查后的 IR 或抛 Unsupported。
# 额外词表检查包含方向提示长度；拒绝非法字符/未知词，不截断或静默丢词。
def check(direction,text,spec=None):
    if not isinstance(text,str) or not text.isascii() or any(c in text for c in '_<>'): raise Unsupported('Unsupported/reserved input character; no silent token omission')
    ir=english_ir(text) if direction=='to-spl' else spl_ir(text)
    if spec is not None:
        seq=tokens(('TO_SPL ' if direction=='to-spl' else 'FROM_SPL ')+text)
        if len(seq)>spec['max_src']: raise Unsupported('Input exceeds trained length')
        unknown=set(seq)-set(spec['token_to_id'])
        if unknown: raise Unsupported('Unknown vocabulary: '+', '.join(sorted(unknown)))
    return ir
