# -*- coding: utf-8 -*-
"""Online transition executor for SeqEditEnv: runs the REAL newarch router (read-only import from ~/aec-work)
on a given CURRENT audio and writes everything under ~/aecrl/phase2/seqenv/.

Run with the newarch router venv, bytecode writing disabled so nothing is written into ~/aec-work:
  PYTHONDONTWRITEBYTECODE=1 ~/aec-work/newarch/.venvs/router/bin/python route_worker.py --jobs jobs.jsonl --out runs/pilot

Each job (one line of jsonl):
  {"key": "<clip>|<path>", "id": clip, "input": "/abs/current.wav", "env": {"AGENT_FINAL_CHECK": "1", ...},
   "work": "runs/pilot/work/<clip>/<path>"}
The sample = the clip's MMAE meta entry (instruction, rubrics untouched) with the PRIMARY input audio url replaced by
`input` (absolute). So x_{t+1} = route(x_t, instruction) is a real transition: the output file of this job is
written by the router's tools from exactly `input`.
Per job we record: output path, md5(input/output), trace, wall seconds split into llm (router LLM API),
listen (Omni listener), tool (edit/read tool execution incl. SAM/AuK/TTA/perception HTTP), other.
"""
import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
import traceback

NA = os.path.expanduser("~/aec-work/newarch")
sys.path.insert(0, os.path.join(NA, "src"))
sys.dont_write_bytecode = True


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=os.path.join(NA, "splits/MMAE-meta-eval1686.json"))
    ap.add_argument("--table", default=os.path.join(NA, "splits/classifier_table.json"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = {m["id"]: m for m in json.load(open(a.meta))}
    table = json.load(open(a.table))
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    res_f = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(res_f):
        done = {json.loads(l)["key"] for l in open(res_f) if l.strip()}
    base_env = dict(os.environ)
    for job in jobs:
        if job["key"] in done:
            continue
        # per-job router switches (env read at call time by the router)
        for k in list(os.environ):
            if k.startswith("AGENT_") and k not in base_env:
                del os.environ[k]
        os.environ.update({k: str(v) for k, v in job.get("env", {}).items()})
        import router.router as R                # switches are read from os.environ at call/construct time
        T = dict(llm=0.0, listen=0.0, tool=0.0)
        n = dict(llm=0, listen=0, tool=0)
        rec = dict(key=job["key"], id=job["id"], input=job["input"], env=job.get("env", {}), ok=False)
        t0 = time.time()
        try:
            rt = R.Router(exp_dir=a.out, preserve=True, classifier="table", table=table, cache=None)

            def timed(fn, k):
                def w(*x, **y):
                    s = time.time()
                    try:
                        return fn(*x, **y)
                    finally:
                        T[k] += time.time() - s; n[k] += 1
                return w
            rt.llm.chat.completions.create = timed(rt.llm.chat.completions.create, "llm")
            rt._omni_listen = timed(rt._omni_listen, "listen")
            rt._edit_tool = timed(rt._edit_tool, "tool")
            from tools import READ_TOOLS
            _ex = rt._exec_tool

            def _exec(name, *x, **y):          # Read tools (perception HTTP) count as tool time; edits are timed in _edit_tool
                if name not in READ_TOOLS:
                    return _ex(name, *x, **y)
                s0 = time.time()
                try:
                    return _ex(name, *x, **y)
                finally:
                    T["tool"] += time.time() - s0; n["tool"] += 1
            rt._exec_tool = _exec
            mode = job.get("mode", "ROUTE")
            WR = os.path.expanduser("~/aec/MMAE_data")
            work = os.path.abspath(job["work"])
            os.makedirs(work, exist_ok=True)
            rec.update(mode=mode, md5_in=md5(job["input"]), parent=job.get("parent"), action=job.get("action"))
            if mode == "FINALIZE":
                # env terminal transition: x_final = preserve(x_T, x_0, union of edit spans) with the router's own _finish
                rt.preserve = True
                if not job.get("changed"):
                    out = job["x0"]
                    rec["preserve"] = "no edit -> original"
                else:
                    res = R.RouteResult(output_path=job["input"], changed=True,
                                        trace={"input_audio": job["x0"], "steps": [
                                            {"accumulated_spans": job.get("spans") or [], "length_changed": bool(job.get("length_changed"))}]})
                    r = rt._finish(None, res, WR, work)
                    out = r.output_path; rec["preserve"] = r.trace.get("preserve")
                rec.update(ok=bool(out and os.path.isfile(out)), output=out, md5_out=md5(out) if out and os.path.isfile(out) else None)
            else:
                rt.preserve = False                   # preserve is the env's terminal transition, not part of an action
                s = copy.deepcopy(meta[job["id"]])
                prim = None                           # primary input url; replace EVERY reference to it (multi-round
                for msg in s["messages"]:             # samples repeat the same audio in each user turn)
                    for c in msg.get("content", []):
                        if c.get("type") == "audio":
                            prim = prim or c["audio_url"]
                            if c["audio_url"] == prim:
                                c["audio_url"] = os.path.abspath(job["input"])
                run_route = True
                if mode == "REPAIR_VERIFY":
                    # router's final-check repair, started from the CURRENT state: LLM writes check questions, the
                    # listener compares ORIGINAL (x0) and CURRENT, and every 'no' is sent back as a fix request.
                    instr = rt.parse_sample(copy.deepcopy(meta[job["id"]]), WR)[0]
                    qs = rt._llm_text(R._FC_ASK % instr.replace('"', "'"), 300).strip()
                    ans = rt._omni_listen([job["x0"], job["input"]], R._FC_LISTEN % (instr.replace('"', "'"), qs), 400)
                    no = [l.strip() for l in (ans or "").splitlines() if re.search(r"\bno\b", l.split("-")[0], re.I)]
                    rec["verify"] = dict(questions=qs, answers=ans, n_no=len(no))
                    if not ans or str(ans).startswith("ERROR") or not no:
                        run_route = False             # listener found nothing to fix -> no-op (state unchanged)
                    else:
                        last = [c for msg in s["messages"] if msg["role"] == "user" for c in msg["content"] if c.get("type") == "text"][-1]
                        last["text"] = last["text"] + "\n\n" + (R._FC_FIX % ans)
                if run_route:
                    r = rt.route(s, WR, work)
                    out, changed, tr = r.output_path, bool(r.changed), r.trace
                else:
                    out, changed, tr = job["input"], False, {"steps": [], "noop": "verify found nothing to fix"}
                spans, lc = [], False
                for st in tr.get("steps", []):
                    if st.get("accumulated_spans"):
                        spans = st["accumulated_spans"]
                    lc = lc or bool(st.get("length_changed"))
                rec.update(ok=bool(out and os.path.isfile(out)), output=out, changed=changed, spans=spans, length_changed=lc,
                           md5_out=md5(out) if out and os.path.isfile(out) else None)
                json.dump(tr, open(os.path.join(work, "trace.json"), "w"), ensure_ascii=False, default=str)
                rec["trace"] = os.path.join(work, "trace.json")
                rec["tools"] = [st.get("tool") for st in tr.get("steps", []) if st.get("stage") == "tool" and st.get("output")]
                rec["failed_calls"] = [dict(tool=st.get("tool"), error=str(st.get("error") or st.get("note"))[:200])
                                       for st in tr.get("steps", []) if st.get("stage") == "tool" and not st.get("output")
                                       and (st.get("tool") not in READ_TOOLS or st.get("error"))]
                rec["read_calls"] = [st.get("tool") for st in tr.get("steps", []) if st.get("stage") == "tool" and st.get("tool") in READ_TOOLS]
                rec["seed"] = os.environ.get("AGENT_SEED")
        except Exception as exc:
            rec["error"] = repr(exc)[:500]; rec["tb"] = traceback.format_exc()[-2000:]
        rec["wall"] = time.time() - t0
        rec["time"] = dict(T, other=rec["wall"] - sum(T.values())); rec["calls"] = n
        with open(res_f, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(job["key"], rec["ok"], "%.1fs" % rec["wall"], rec.get("tools"), rec.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
