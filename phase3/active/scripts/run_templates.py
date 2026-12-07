# -*- coding: utf-8 -*-
"""템플릿 라이브러리(B1/B2/B3 격자 + STOP/전역) 와 Random 을 모든 인스턴스·설정에서 실행. results/templates/part<i>.jsonl"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import active_env as A, policies as PL
from oracle_all import CONFIGS

def main():
    part = [s for s in sys.argv if s.startswith("--part=")]
    pi, pn = (map(int, part[0][7:].split("/")) if part else (0, 1))
    sp = [x for x in sys.argv if x.startswith("--splits=")]; splits = (sp[0][9:] if sp else "train,val").split(",")
    insts = [i for i in A.load_insts() if i.split in splits][pi::pn]; T = PL.template_library()
    od = A.R + "/results/templates"; os.makedirs(od, exist_ok=True)
    with open(od + "/part%d%s.jsonl" % (pi, "" if splits != ["test"] else "_test"), "w") as f:
        for inst in insts:
            for cfg in CONFIGS:
                env = A.Env(H=cfg["H"], lam=cfg["lam"])
                for name, pol in list(T.items()) + [("random_s%d" % s, PL.random_policy(s)) for s in range(5)]:
                    r = A.run_policy(env, inst, pol)
                    f.write(json.dumps(dict(iid=inst.iid, split=inst.split, task=inst.task, bg=inst.bg, H=cfg["H"], lam=cfg["lam"], pol=name,
                                            J=round(r["J"], 4), Q=round(r["Q"], 4), cost=round(r["cost"], 3), reads=r["reads"], n_edit=r["n_edit"],
                                            hist=r["hist"])) + "\n")

if __name__ == "__main__":
    main()
