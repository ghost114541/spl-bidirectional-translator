import argparse,json
from common import ROOT,configure
configure()
import model
from translate import Translator
p=argparse.ArgumentParser(); p.add_argument('--model',default='models/spl_translator_stage3_1.keras'); a=p.parse_args()
t=Translator(a.model)
text='Set the value to 4, add 3, then print it.'
f=t.to_batch([text])[0]; r=t.from_batch([f])[0]
print(json.dumps(dict(parameters=t.model.count_params(),input=text,forward=f,reverse=r,eos=t.last_eos)))
