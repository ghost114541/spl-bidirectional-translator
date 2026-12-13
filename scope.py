"""Static subset validator / scoring judge. Never supplies semantics to decoder."""
import re
from functools import lru_cache
from common import tokens
from stage2_scope import Unsupported, english_ir, const_value, bounded, marked

# 当前正式 SPL 范围裁判；缓存相同文本的静态解析结果，不能替代真实解释器执行。
@lru_cache(maxsize=32768)
# 输入完整 SPL，输出不可变的有序 IR。先限字符/token 数，再由真实解析器建 AST。
# 只承诺课程里的单状态算术子集：任意合法 SPL（如跳转、栈、条件、输入）未必支持。
def _parse(text):
    if not isinstance(text,str) or not text.strip() or len(text)>16000 or len(tokens(text))>360:
        raise Unsupported('Empty or oversized SPL')
    from shakespearelang import Shakespeare
    from shakespearelang._operation import Entrance,Exit,Exeunt,Assignment,Output
    from shakespearelang._expression import BinaryOperation,SecondPersonValue
    try: p=Shakespeare(text)
    except Exception as e: raise Unsupported('Invalid SPL: '+str(e)[:180]) from e
    names=set(p.state.characters)
    if len(names)!=2: raise Unsupported('Exactly two roles required')
    # on 是当前舞台人物集合，target 是携带数值的听者；不是神经网络 hidden state。
    # assignments 保存表达式 AST，printed 防止输出后继续运算或多次打印。
    on=set(); assignments=[]; target=None; printed=False
    for o in p.play.operations:
        if isinstance(o,Entrance):
            if printed: raise Unsupported('Entrance after output')
            new=set(o.characters)
            if len(new)!=len(o.characters) or not new<=names or new&on: raise Unsupported('Invalid entrance')
            on.update(new)
        elif isinstance(o,Exit):
            if o.character not in on: raise Unsupported('Exit off stage')
            on.remove(o.character)
        elif isinstance(o,Exeunt):
            departing=on.copy() if o.characters is None else set(o.characters)
            if not departing<=on: raise Unsupported('Invalid exeunt')
            on-=departing
        elif isinstance(o,(Assignment,Output)):
            # 对话时两人都要在场；SPL 的 You/yourself 指听者，不是发言者。
            # 可改变入退场形式，但不能中途换数值载体或使用条件指令。
            if printed or o.has_condition or on!=names or o.character not in on: raise Unsupported('Invalid dialogue state')
            listener=next(iter(names-{o.character}))
            if target is not None and listener!=target: raise Unsupported('Changing state carrier is outside single-state subset')
            target=listener
            if isinstance(o,Assignment): assignments.append(o.value)
            else:
                if o.output_type!='number' or not assignments: raise Unsupported('Expected final numeric output')
                printed=True
        else: raise Unsupported('Unsupported control flow, stack, input or comparison')
    if not printed or on or not 1<=len(assignments)<=4: raise Unsupported('Expected 1..4 assignments, output, final exit')
    # 多次赋值还原为 SET -> ADD/SUB；要求更新左操作数真的是先前的听者状态。
    # 这样能拒绝“打印值正确但丢失原有计算顺序”的程序。
    if len(assignments)>1:
        ir=[['SET',bounded(assignments[0])]]
        for e in assignments[1:]:
            if not isinstance(e,BinaryOperation) or not isinstance(e.first_operand,SecondPersonValue): raise Unsupported('Update must use listener state')
            op=tuple(e.ast_node.operation)
            if op not in [('the','sum','of'),('the','difference','between')]: raise Unsupported('Only ADD/SUB updates')
            ir.append(['ADD' if op[1]=='sum' else 'SUB',bounded(e.second_operand)])
    else:
        # 单次赋值先识别带显式 1*x 边界的 A/D，否则按常量树 P 求值。
        # 不要求常量的字面语法相同，但有序操作和操作数必须与源命令一致。
        e=assignments[0]; ir=None
        if isinstance(e,BinaryOperation) and tuple(e.ast_node.operation) in [('the','sum','of'),('the','difference','between')]:
            try: ir=[['A' if tuple(e.ast_node.operation)[1]=='sum' else 'D',marked(e.first_operand),marked(e.second_operand)]]
            except Unsupported: pass
        if ir is None: ir=[['P',bounded(e),None]]
    return tuple(tuple(s) for s in ir)

# 返回可修改的副本，避免破坏缓存；此 IR 仅用于检查/判分，不用于生成翻译。
def spl_ir(text): return [list(s) for s in _parse(text)]

# 输入方向/原文/可选词表，返回 IR；字符、结构、长度、词表任一不支持即抛异常。
# 不允许 _<> 出现在用户原文，防止伪造特殊 token；内部方向前缀另行添加。
def check(direction,text,spec=None):
    if not isinstance(text,str) or not text.isascii() or any(c in text for c in '_<>'):
        raise Unsupported('Unsupported or reserved character')
    ir=english_ir(text) if direction=='to-spl' else spl_ir(text)
    if spec:
        ts=tokens(('TO_SPL ' if direction=='to-spl' else 'FROM_SPL ')+text)
        if len(ts)>spec['max_src']: raise Unsupported('Input exceeds supported length; no truncation')
        unknown=set(ts)-set(spec['token_to_id'])
        if unknown: raise Unsupported('Unknown vocabulary: '+', '.join(sorted(unknown)))
    return ir
