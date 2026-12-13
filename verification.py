"""Reject an unfaithful first neural output; never repair or generate a replacement."""
from common import trajectory
from scope import english_ir,spl_ir
from execution import execute
# 验证失败保留真实执行记录，供 CLI 写审计 JSON；异常不会附带“修好”的答案。
class NeuralVerificationError(ValueError):
    def __init__(self,message,execution=None): super().__init__(message); self.execution=execution
# 功能：判定首次网络预测是否忠实。输入方向、原文、候选文本和可选执行记录；
# 成功返回执行字典，失败抛 NeuralVerificationError，绝不生成替代翻译。
# to-spl 执行预测 SPL；from-spl 执行源 SPL，再核对预测英文所描述的过程。
# 可复用 CLI 已获得的 execution，避免同一次验证重复执行。
def verify(direction,source,candidate,execution=None):
    expected=english_ir(source) if direction=='to-spl' else spl_ir(source)
    observed=execution if execution is not None else execute(candidate if direction=='to-spl' else source)
    if not observed['success']: raise NeuralVerificationError('Interpreter rejected the program; first output retained',observed)
    # 两种语言各自解析为同一 IR；这里的解析器是裁判，神经网络已完成首次生成。
    try: predicted=spl_ir(candidate) if direction=='to-spl' else english_ir(candidate)
    except ValueError as error: raise NeuralVerificationError('Invalid first neural output: '+str(error),observed) from error
    # 答辩例：SET 10 -> SUB 4 -> ADD 2 -> PRINT，正确轨迹 [10,6,8]。
    # 如果仅生成“打印8”，即使最终 stdout 同为8，IR 也丢失 SET/SUB/ADD，必须拒绝。
    # 甚至不同操作可能产生同样轨迹，因此先比完整有序 IR，再比真实 trace/stdout。
    if predicted!=expected: raise NeuralVerificationError('Neural output does not preserve the ordered/canonical operations; no repair attempted',observed)
    # Python 按预测 IR 算期望轨迹，再与第三方解释器实际观察相互核对。
    # 这检验标签语义与运行语义一致；能运行、最终数值正确、过程忠实是不同要求。
    states=trajectory(predicted)
    if observed['trace']!=states or observed['stdout']!=str(states[-1]): raise NeuralVerificationError('Neural output disagrees with real program execution; no repair attempted',observed)
    return observed
