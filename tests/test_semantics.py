import sys,random,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data_design import row,expression
from common import shell,trajectory
from scope import spl_ir,check,Unsupported
from execution import observe

class Semantics(unittest.TestCase):
    def test_constant_families_real_interpreter(self):
        rng=random.Random(9)
        for family in range(10):
            for n in [-16,-9,-1,0,1,8,15,16]:
                s=shell('You are '+expression(n,rng,family)+'. Open your heart.')
                self.assertEqual(spl_ir(s),[['P',n,None]])
                ex=observe(s); self.assertTrue(ex['success'],ex); self.assertEqual(ex['stdout'],str(n))

    def test_roles_and_reentrances(self):
        ir=[['SET',-8],['ADD',4],['SUB',-2],['SUB',1]]
        for stage in range(6):
            for role in range(4):
                for flip in [False,True]:
                    r=row(ir,random.Random(7),'test',0,range(8),role,stage,flip)
                    self.assertEqual(spl_ir(r['spl']),ir)
                    self.assertEqual(observe(r['spl'])['trace'],trajectory(ir))

    def test_same_final_different_process(self):
        a=[['SET',4],['ADD',3],['SUB',2]]; b=[['SET',4],['SUB',2],['ADD',3]]
        self.assertEqual(trajectory(a)[-1],trajectory(b)[-1])
        self.assertNotEqual(a,b); self.assertNotEqual(trajectory(a),trajectory(b))

    def test_state_carrier_change_refused(self):
        s=shell('You are a hero.\nJuliet:\nYou are the sum of yourself and a hero. Open your heart.')
        with self.assertRaises(Unsupported): check('from-spl',s)

    def test_evaluator_same_final_and_refusal_denominators(self):
        from evaluate import score,metrics
        from reference import body
        from common import canonical
        a=[['SET',4],['ADD',3],['SUB',2]]; b=[['SET',4],['SUB',2],['ADD',3]]
        rows=[dict(id='same_final',ir=a),dict(id='refusal',ir=a)]
        predictions={('same_final','to-spl'):dict(accepted=True,output=shell(body(b)),eos=True),('same_final','from-spl'):dict(accepted=True,output=canonical(b),eos=True),('refusal','to-spl'):dict(accepted=False,output='',eos=False),('refusal','from-spl'):dict(accepted=False,output='',eos=False)}
        results=score(rows,predictions,'test'); m=metrics(results)
        self.assertTrue(results[0]['f_final']); self.assertTrue(results[0]['r_final'])
        self.assertFalse(results[0]['f_exact']); self.assertFalse(results[0]['r_exact'])
        self.assertEqual(m['f_final']['pass_count'],1); self.assertEqual(m['f_final']['total'],2)
        self.assertEqual(m['f_exact']['pass_count'],0); self.assertEqual(m['r_exact']['pass_count'],0)

if __name__=='__main__': unittest.main()
