"""Audit path: trained neural weights + lexical IDs only; no semantic judge or shell."""
# 审计入口：命令行输入方向/文本/模型，输出原始预测 JSON，不作语义验收。
# 用来展示真正由训练权重产生的 token；原始输出本身不保证是正确/完整 SPL。
import argparse,json
from common import configure,sha,ROOT
configure()
from translate import Translator
p=argparse.ArgumentParser(); p.add_argument('--direction',choices=['to-spl','from-spl'],required=True); p.add_argument('--text',required=True); p.add_argument('--model',default='models/spl_translator_stage3_1.keras'); a=p.parse_args()
t=Translator(a.model)
# 直接 _raw 绕开语义裁判和 shell，但仍保留词法安全、词表和长度检查。
# 正向这里只返回语句 body；EOS 字段说明网络是否主动结束。
out=t._raw([('TO_SPL ' if a.direction=='to-spl' else 'FROM_SPL ')+a.text])[0]
print(json.dumps(dict(direction=a.direction,input=a.text,raw_neural=out,eos=t.last_eos[0],model_sha256=sha(ROOT/a.model),note='Lexical safety checks only; no IR labels, semantic check, repair or program shell'),ensure_ascii=False,indent=2))
