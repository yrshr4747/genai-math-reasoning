"""
Prompting strategies for multi-step math reasoning (GSM8K / SVAMP) + our Cross-Format Cascade.
AD470 Generative AI & LLMs, IIITDM Kurnool.
Yashraj Singh (123CS0076), Prashant Singh (123CS0070), Shubham Kumar (123AD0016)

Baselines : standard, cot, zs_cot, plan_solve, least_to_most, pot (+ pot_strict), self_consistency
Ours      : pot_repair (self-repairing PoT), cascade (3-format agreement gate + early-stopping SC)
Ablations : cfag, gate3_full, cascade_norepair
"""
import json, os, re, subprocess, sys, time
from collections import Counter

# --------------------------------------------------------------------------
# Few-shot exemplars (the 8 GSM8K exemplars of Wei et al., 2022)
# --------------------------------------------------------------------------
EXEMPLARS = [
    dict(q="There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
         r="There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6.", a="6",
         code="trees_before = 15\ntrees_after = 21\nans = trees_after - trees_before",
         sub=["How many trees were planted today?"],
         sub_ans=["The grove had 15 trees and will have 21, so 21 - 15 = 6 trees were planted."]),
    dict(q="If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
         r="There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.", a="5",
         code="cars_initial = 3\ncars_arrived = 2\nans = cars_initial + cars_arrived",
         sub=["How many cars are in the parking lot after 2 more arrive?"],
         sub_ans=["3 + 2 = 5 cars."]),
    dict(q="Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
         r="Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.", a="39",
         code="leah = 32\nsister = 42\neaten = 35\ntotal = leah + sister\nans = total - eaten",
         sub=["How many chocolates did they have in total?", "How many pieces do they have left?"],
         sub_ans=["32 + 42 = 74 chocolates.", "74 - 35 = 39 pieces."]),
    dict(q="Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
         r="Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.", a="8",
         code="initial = 20\nremaining = 12\nans = initial - remaining",
         sub=["How many lollipops did Jason give to Denny?"],
         sub_ans=["20 - 12 = 8 lollipops."]),
    dict(q="Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
         r="Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9.", a="9",
         code="toys_initial = 5\ntoys_per_parent = 2\nparents = 2\nans = toys_initial + toys_per_parent * parents",
         sub=["How many toys did he get from his parents?", "How many toys does he have now?"],
         sub_ans=["2 + 2 = 4 toys.", "5 + 4 = 9 toys."]),
    dict(q="There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
         r="There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29.", a="29",
         code="computers_initial = 9\nper_day = 5\ndays = 4  # monday to thursday\nans = computers_initial + per_day * days",
         sub=["How many computers were added from monday to thursday?", "How many computers are now in the server room?"],
         sub_ans=["5 computers for each of 4 days: 5 * 4 = 20.", "9 + 20 = 29 computers."]),
    dict(q="Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
         r="Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls.", a="33",
         code="golf_balls = 58\nlost_tuesday = 23\nlost_wednesday = 2\nans = golf_balls - lost_tuesday - lost_wednesday",
         sub=["How many golf balls did he have after tuesday?", "How many golf balls did he have at the end of wednesday?"],
         sub_ans=["58 - 23 = 35 golf balls.", "35 - 2 = 33 golf balls."]),
    dict(q="Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
         r="Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8.", a="8",
         code="money = 23\nbagels = 5\nprice = 3\nans = money - bagels * price",
         sub=["How much did the bagels cost?", "How much money does she have left?"],
         sub_ans=["5 * 3 = 15 dollars.", "23 - 15 = 8 dollars."]),
]

SYSTEM = "You are a careful assistant that solves math word problems."
PS_PLUS_TRIGGER = ("Let's first understand the problem, extract relevant variables and their corresponding numerals, "
                   "and devise a plan. Then, let's carry out the plan, calculate intermediate variables (pay attention "
                   "to correct numerical calculation and commonsense), solve the problem step by step, and show the answer.")
ZS_TRIGGER = "Let's think step by step."
ANSWER_TRIGGER = "\nTherefore, the answer (arabic numerals) is"


# --------------------------------------------------------------------------
# Answer handling
# --------------------------------------------------------------------------
NUM = r"-?\d+(?:\.\d+)?"

def _clean(t):
    return t.replace(",", "").replace("$", "")

def extract_answer(text):
    """Final numeric answer from a free-text rationale (None if absent)."""
    if text is None:
        return None
    t = _clean(text)
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", t)
    for b in reversed(boxed):
        m = re.findall(NUM, b)
        if m:
            return m[-1]
    m = re.findall(r"answer is[:\s]*\**\s*(" + NUM + ")", t, flags=re.I)
    if m:
        return m[-1]
    m = re.findall(NUM, t)
    return m[-1] if m else None

def first_number(text):
    m = re.findall(NUM, _clean(text or ""))
    return m[0] if m else None

def is_correct(pred, gold):
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except (TypeError, ValueError):
        return False

def norm(x):
    """Normalise a numeric string so '8', '8.0' and '8.00' vote together."""
    try:
        f = float(x)
        return str(int(round(f))) if abs(f - round(f)) < 1e-6 else str(round(f, 4))
    except (TypeError, ValueError):
        return None

def extract_code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return m.group(1)
    m = re.search(r"```(?:python)?\s*\n(.*)", text, flags=re.S)  # unterminated block
    return m.group(1) if m else text

def last_assigned_name(code):
    """Name of the last top-level variable assigned in `code` (None if unparsable)."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in reversed(tree.body):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for t in reversed(targets):
            if isinstance(t, ast.Name):
                return t.id
    return None

def run_program(code, timeout=5, fallback_last_var=True):
    """Execute model-written code in a separate process and return the value of `ans`.
    If the program never assigns `ans` (common for small models), optionally fall back
    to the last top-level variable it assigned."""
    var = last_assigned_name(code) if fallback_last_var else None
    wrapper = (code + "\n\n_v = globals().get('ans', None)\n"
               + (f"if _v is None: _v = globals().get({var!r}, None)\n" if var else "")
               + "try:\n    print('__ANS__', float(_v))\nexcept Exception:\n    pass\n")
    try:
        out = subprocess.run([sys.executable, "-c", wrapper], capture_output=True,
                             text=True, timeout=timeout)
        m = re.search(r"__ANS__ (\S+)", out.stdout)
        return m.group(1) if m else None
    except subprocess.TimeoutExpired:
        return None


def execute_program(code, timeout=5, fallback_last_var=True):
    """Run model-written code in a separate process.
    Returns (value_or_None, error_message_or_None, used_ans_variable: bool)."""
    var = last_assigned_name(code) if fallback_last_var else None
    wrapper = (code + "\n\n_h = 'ans' in globals()\n_v = globals().get('ans', None)\n"
               + (f"if _v is None: _v = globals().get({var!r}, None)\n" if var else "")
               + "try:\n    print('__ANS__', float(_v), int(_h))\n"
               + "except Exception:\n    print('__NOANS__', int(_h))\n")
    try:
        out = subprocess.run([sys.executable, "-c", wrapper], capture_output=True,
                             text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"TimeoutError: the program did not finish within {timeout} seconds", False
    m = re.search(r"__ANS__ (\S+) (\d)", out.stdout)
    if m:
        return m.group(1), None, m.group(2) == "1"
    if out.returncode != 0:
        err = (out.stderr.strip().splitlines() or ["unknown error"])[-1]
        return None, err[:300], False
    return None, "The program ran but did not store a numeric final answer in the variable `ans`.", False


# --------------------------------------------------------------------------
# LLM engine
# --------------------------------------------------------------------------
class Engine:
    """generate(prompts, max_tokens, temperature, n) -> [[(text, n_tokens), ...], ...]
    backend="hf" (Hugging Face transformers, works on every Colab GPU) or "vllm" (faster when it starts)."""

    def __init__(self, model_name, backend="hf", max_model_len=4096, seed=0, max_seqs_per_batch=64):
        self.model_name, self.seed, self.max_seqs = model_name, seed, max_seqs_per_batch
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.backend = None
        if backend == "vllm":
            try:
                from vllm import LLM
                self.llm = LLM(model=model_name, dtype="half", max_model_len=max_model_len,
                               gpu_memory_utilization=0.85, seed=seed)
                self.backend = "vllm"
            except Exception as e:
                print("vLLM failed to start, using transformers instead:", repr(e)[:300])
        if self.backend is None:
            import torch
            from transformers import AutoModelForCausalLM
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            import transformers
            major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
            dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"   # renamed in newer versions
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, device_map="auto", **{dtype_kw: torch.float16})
            self.model.eval()
            self.backend = "hf"
        print("Backend:", self.backend)

    def chat(self, messages, assistant_prefix=""):
        p = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return p + assistant_prefix

    def generate(self, prompts, max_tokens=384, temperature=0.0, n=1, top_p=1.0):
        if not prompts:
            return []
        if self.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(n=n, temperature=temperature, top_p=top_p if temperature > 0 else 1.0,
                                max_tokens=max_tokens)
            outs = self.llm.generate(prompts, sp, use_tqdm=True)
            return [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]
        import torch
        from tqdm.auto import tqdm
        torch.manual_seed(self.seed)
        # sort by length so each batch has little padding; restore the order afterwards
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        bs = max(1, self.max_seqs // n)
        res = [None] * len(prompts)
        for s in tqdm(range(0, len(order), bs)):
            idx = order[s:s + bs]
            batch = [prompts[i] for i in idx]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p if temperature > 0 else None, top_k=None,
                    num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            gen = gen[:, enc["input_ids"].shape[1]:].tolist()
            for j, i in enumerate(idx):
                group = []
                for k in range(n):
                    ids = gen[j * n + k]
                    ntok = sum(1 for t in ids if t != self.tok.pad_token_id)
                    group.append((self.tok.decode(ids, skip_special_tokens=True), ntok))
                res[i] = group
        return res


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------
def fewshot_messages(question, kind):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in EXEMPLARS:
        msgs.append({"role": "user", "content": f"Q: {ex['q']}"})
        if kind == "standard":
            msgs.append({"role": "assistant", "content": f"The answer is {ex['a']}."})
        elif kind == "cot":
            msgs.append({"role": "assistant", "content": f"{ex['r']} The answer is {ex['a']}."})
        elif kind == "pot":
            msgs.append({"role": "assistant", "content": f"```python\n{ex['code']}\n```"})
    if kind == "standard":
        msgs[0]["content"] += " Reply only with 'The answer is <number>.'"
    if kind == "pot":
        msgs[0]["content"] = ("You solve math word problems by writing Python code. Use descriptive variable "
                              "names and store the final numeric answer in a variable named `ans`. "
                              "Output only the code block.")
    msgs.append({"role": "user", "content": f"Q: {question}"})
    return msgs

LTM_DECOMP_SYS = ("Break the problem into the simpler sub-questions that must be answered in order. "
                  "The last sub-question must be the original question. List them one per line, numbered.")
LTM_SOLVE_SYS = ("Answer the sub-questions one by one, using earlier answers for later ones. "
                 "End with 'The answer is <number>.'")
LTM_EXAMPLES = [2, 5, 6, 7]  # exemplars with multi-step decompositions

def ltm_decomp_messages(question):
    msgs = [{"role": "system", "content": LTM_DECOMP_SYS}]
    for i in LTM_EXAMPLES:
        ex = EXEMPLARS[i]
        msgs.append({"role": "user", "content": f"Q: {ex['q']}"})
        msgs.append({"role": "assistant", "content": "\n".join(f"{k+1}. {s}" for k, s in enumerate(ex["sub"]))})
    msgs.append({"role": "user", "content": f"Q: {question}"})
    return msgs

def ltm_solve_messages(question, subqs):
    msgs = [{"role": "system", "content": LTM_SOLVE_SYS}]
    for i in LTM_EXAMPLES:
        ex = EXEMPLARS[i]
        subs = "\n".join(f"{k+1}. {s}" for k, s in enumerate(ex["sub"]))
        ans = "\n".join(f"{k+1}. {s}" for k, s in enumerate(ex["sub_ans"]))
        msgs.append({"role": "user", "content": f"Q: {ex['q']}\nSub-questions:\n{subs}"})
        msgs.append({"role": "assistant", "content": f"{ans}\nThe answer is {ex['a']}."})
    msgs.append({"role": "user", "content": f"Q: {question}\nSub-questions:\n{subqs.strip()}"})
    return msgs


# --------------------------------------------------------------------------
# Baseline methods. Each: (eng, rows, cfg, ctx) -> list of per-question dicts
# with at least pred, tokens, calls, raw.
# --------------------------------------------------------------------------
def m_standard(eng, rows, cfg, ctx):
    outs = eng.generate([eng.chat(fewshot_messages(r["question"], "standard")) for r in rows], max_tokens=32)
    return [dict(pred=extract_answer(o[0][0]), tokens=o[0][1], calls=1, raw=o[0][0]) for o in outs]

def m_cot(eng, rows, cfg, ctx):
    outs = eng.generate([eng.chat(fewshot_messages(r["question"], "cot")) for r in rows], max_tokens=cfg["max_tokens"])
    return [dict(pred=extract_answer(o[0][0]), tokens=o[0][1], calls=1, raw=o[0][0]) for o in outs]

def _two_stage(eng, rows, trigger, cfg):
    p1 = [eng.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Q: {r['question']}"}],
                   assistant_prefix=trigger) for r in rows]
    s1 = eng.generate(p1, max_tokens=cfg["max_tokens"])
    p2 = [p + o[0][0] + ANSWER_TRIGGER for p, o in zip(p1, s1)]
    s2 = eng.generate(p2, max_tokens=16)
    res = []
    for o1, o2 in zip(s1, s2):
        pred = first_number(o2[0][0]) or extract_answer(o1[0][0])
        res.append(dict(pred=pred, tokens=o1[0][1] + o2[0][1], calls=2,
                        raw=o1[0][0] + ANSWER_TRIGGER + o2[0][0]))
    return res

def m_zs_cot(eng, rows, cfg, ctx):
    return _two_stage(eng, rows, ZS_TRIGGER, cfg)

def m_plan_solve(eng, rows, cfg, ctx):
    return _two_stage(eng, rows, PS_PLUS_TRIGGER, cfg)

def m_least_to_most(eng, rows, cfg, ctx):
    qs = [r["question"] for r in rows]
    d = eng.generate([eng.chat(ltm_decomp_messages(q)) for q in qs], max_tokens=200)
    s = eng.generate([eng.chat(ltm_solve_messages(q, o[0][0])) for q, o in zip(qs, d)],
                     max_tokens=cfg["max_tokens"])
    return [dict(pred=extract_answer(o2[0][0]), tokens=o1[0][1] + o2[0][1], calls=2,
                 raw="SUBQ:\n" + o1[0][0] + "\nSOLVE:\n" + o2[0][0]) for o1, o2 in zip(d, s)]

def m_pot(eng, rows, cfg, ctx):
    """Program-of-Thoughts. `pred` uses the last-variable fallback; `pred_strict` reads only `ans`
    (the original protocol). Both come from the same generation."""
    outs = eng.generate([eng.chat(fewshot_messages(r["question"], "pot")) for r in rows], max_tokens=cfg["max_tokens"])
    res = []
    for o in outs:
        code = extract_code(o[0][0])
        val, err, has_ans = execute_program(code)
        res.append(dict(pred=val, pred_strict=val if has_ans else None, error=err,
                        tokens=o[0][1], calls=1, raw=code))
    return res

def m_self_consistency(eng, rows, cfg, ctx):
    n = cfg["sc_n"]
    outs = eng.generate([eng.chat(fewshot_messages(r["question"], "cot")) for r in rows], max_tokens=cfg["max_tokens"],
                        temperature=cfg["sc_temperature"], top_p=cfg["sc_top_p"], n=n)
    res = []
    for o in outs:
        votes = [norm(extract_answer(t)) for t, _ in o]
        cnt = Counter(v for v in votes if v is not None)
        pred, top = cnt.most_common(1)[0] if cnt else (None, 0)
        res.append(dict(pred=pred, tokens=sum(k for _, k in o), calls=n, votes=votes,
                        sample_tokens=[k for _, k in o], vote_share=top / n, raw=json.dumps(votes)))
    return res


# --------------------------------------------------------------------------
# Component 3 of our method: self-repairing PoT
# Programs that still give no answer (crash, timeout, no numeric variable) are sent
# back to the model ONCE together with the error message.
# --------------------------------------------------------------------------
REPAIR_INSTR = ("Running your program failed with this error:\n{err}\n"
                "Fix the program. Store the final numeric answer in a variable named `ans`. "
                "Output only the corrected code block.")

def m_pot_repair(eng, rows, cfg, ctx):
    pot = _read_jsonl(os.path.join(ctx["out_dir"], "predictions", f"{ctx['dataset']}__pot.jsonl"))
    base = [pot[r["id"]] for r in rows]
    need = [i for i, b in enumerate(base) if b["pred"] is None]
    prompts = []
    for i in need:
        msgs = fewshot_messages(rows[i]["question"], "pot")
        msgs.append({"role": "assistant", "content": f"```python\n{base[i]['raw']}\n```"})
        msgs.append({"role": "user", "content": REPAIR_INSTR.format(err=base[i]["error"] or "no answer")})
        prompts.append(eng.chat(msgs))
    outs = eng.generate(prompts, max_tokens=cfg["max_tokens"])
    fixed = {}
    for i, o in zip(need, outs):
        code = extract_code(o[0][0])
        val, err, _ = execute_program(code)
        fixed[i] = (val, o[0][1], code)
    res = []
    for i, b in enumerate(base):
        if i in fixed:
            val, tok, code = fixed[i]
            res.append(dict(pred=val, tokens=b["tokens"] + tok, calls=2, repaired=True,
                            raw=b["raw"] + "\n# ---- repaired ----\n" + code))
        else:
            res.append(dict(pred=b["pred"], tokens=b["tokens"], calls=1, repaired=False, raw=b["raw"]))
    print(f"repair attempted on {len(need)} programs, fixed {sum(v is not None for v, _, _ in fixed.values())}")
    return res

METHODS = {
    "standard": m_standard, "cot": m_cot, "zs_cot": m_zs_cot, "plan_solve": m_plan_solve,
    "least_to_most": m_least_to_most, "pot": m_pot, "pot_repair": m_pot_repair,
    "self_consistency": m_self_consistency,
}
PRETTY = {"standard": "Standard (8-shot)", "cot": "Few-shot CoT", "zs_cot": "Zero-shot-CoT",
          "plan_solve": "Plan-and-Solve (PS+)", "least_to_most": "Least-to-Most",
          "pot_strict": "PoT (strict `ans`)", "pot": "PoT", "pot_repair": "PoT + self-repair (ours)",
          "self_consistency": "Self-Consistency",
          "cfag": "CFAG: 2-format gate + full SC", "gate3_full": "3-format gate + full SC",
          "cascade": "Cross-Format Cascade (ours)", "cascade_norepair": "Cascade without PoT repair"}


# --------------------------------------------------------------------------
# Runner (resumable): every (dataset, method) is saved as soon as it finishes
# --------------------------------------------------------------------------
def _read_jsonl(path):
    with open(path) as f:
        return {d["id"]: d for d in map(json.loads, f)}

def _append_result(csv, row):
    import pandas as pd
    if os.path.exists(csv):
        df = pd.concat([pd.read_csv(csv), pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(csv, index=False)

def _save(out_dir, ds, name, rows, outs, model, backend, seconds, extra=None):
    path = os.path.join(out_dir, "predictions", f"{ds}__{name}.jsonl")
    correct = 0
    with open(path, "w") as f:
        for r, o in zip(rows, outs):
            o["correct"] = is_correct(o["pred"], r["gold"])
            correct += o["correct"]
            f.write(json.dumps({**r, **o}) + "\n")
    n = len(rows)
    row = dict(dataset=ds, method=name, n=n, accuracy=round(100 * correct / n, 2),
               avg_tokens=round(sum(o["tokens"] for o in outs) / n, 1),
               calls_per_q=round(sum(o["calls"] for o in outs) / n, 2),
               seconds=round(seconds, 1), model=model, backend=backend)
    row.update(extra or {})
    _append_result(os.path.join(out_dir, "results.csv"), row)
    print(row)
    return row

def _done(out_dir):
    import pandas as pd
    csv = os.path.join(out_dir, "results.csv")
    if not os.path.exists(csv):
        return set()
    d = pd.read_csv(csv)
    return set(zip(d["dataset"], d["method"]))

def run_all(eng, datasets, methods, cfg, out_dir):
    import pandas as pd
    os.makedirs(os.path.join(out_dir, "predictions"), exist_ok=True)
    for ds, rows in datasets.items():
        for m in methods:
            if (ds, m) in _done(out_dir):
                print(f"skip {ds}/{m} (already done)")
                continue
            print(f"\n=== {ds} | {m} | {len(rows)} questions ===")
            t0 = time.time()
            outs = METHODS[m](eng, rows, cfg, dict(out_dir=out_dir, dataset=ds))
            _save(out_dir, ds, m, rows, outs, eng.model_name, eng.backend, time.time() - t0)
            if m == "pot":   # the original strict protocol, from the same generation
                strict = [dict(pred=o["pred_strict"], tokens=o["tokens"], calls=1, raw=o["raw"]) for o in outs]
                _save(out_dir, ds, "pot_strict", rows, strict, eng.model_name, eng.backend, 0.0)
    return pd.read_csv(os.path.join(out_dir, "results.csv"))


# --------------------------------------------------------------------------
# OUR METHOD: Cross-Format Cascade
#   1) three cheap answers in different formats: CoT (text), PoT + self-repair (code), PS+ (plan)
#   2) gate: if at least 2 of the 3 agree -> accept (no sampling at all)
#   3) otherwise: early-stopping Self-Consistency. Votes start from the three cheap answers;
#      samples are added `batch` at a time, and sampling stops as soon as the leading answer
#      is ahead of the runner-up by `margin` votes (or `max_n` samples are used).
# Computed from the saved predictions; the cost counts only the samples actually used.
# --------------------------------------------------------------------------
def gate(answers, need):
    """Answer agreed on by at least `need` of the cheap answers, else None."""
    cnt = Counter(a for a in answers if a is not None)
    if cnt:
        a, c = cnt.most_common(1)[0]
        if c >= need:
            return a
    return None

def early_stop_vote(prior, samples, sample_tokens, batch=2, margin=2, max_n=10):
    cnt = Counter(a for a in prior if a is not None)
    used = 0
    while used < min(max_n, len(samples)):
        take = samples[used:used + batch]
        used += len(take)
        cnt.update(a for a in take if a is not None)
        top = cnt.most_common(2)
        lead = top[0][1] - (top[1][1] if len(top) > 1 else 0) if top else 0
        if top and lead >= margin:
            break
    pred = cnt.most_common(1)[0][0] if cnt else None
    return pred, used, sum(sample_tokens[:used])

def cascade_one(q, formats, need, early_stop, batch, margin, max_n):
    """q: dict method -> prediction record for one question."""
    answers = [norm(q[f]["pred"]) for f in formats]
    tokens = sum(q[f]["tokens"] for f in formats)
    calls = sum(q[f]["calls"] for f in formats)
    acc = gate(answers, need)
    if acc is not None:
        return dict(pred=acc, tokens=tokens, calls=calls, escalated=False, samples_used=0)
    sc = q["self_consistency"]
    if early_stop:
        pred, used, stok = early_stop_vote(answers, sc["votes"], sc["sample_tokens"], batch, margin, max_n)
    else:
        cnt = Counter(v for v in sc["votes"] if v is not None)
        pred = cnt.most_common(1)[0][0] if cnt else None
        used, stok = len(sc["votes"]), sum(sc["sample_tokens"])
    return dict(pred=pred, tokens=tokens + stok, calls=calls + used, escalated=True, samples_used=used)

VARIANTS = {
    #  name              formats                                need  early_stop
    "cfag":             (["cot", "pot_repair"],                 2,    False),
    "gate3_full":       (["cot", "pot_repair", "plan_solve"],   2,    False),
    "cascade":          (["cot", "pot_repair", "plan_solve"],   2,    True),
    "cascade_norepair": (["cot", "pot", "plan_solve"],          2,    True),
}

def load_all_preds(out_dir, ds, methods):
    P = {m: _read_jsonl(os.path.join(out_dir, "predictions", f"{ds}__{m}.jsonl")) for m in methods}
    ids = list(P[methods[0]].keys())
    return ids, P

def run_cascade(out_dir, dataset_names, batch=2, margin=2, max_n=10, model="", backend=""):
    need_methods = ["cot", "pot", "pot_repair", "plan_solve", "self_consistency"]
    for ds in dataset_names:
        ids, P = load_all_preds(out_dir, ds, need_methods)
        rows = [{k: P["cot"][i][k] for k in ("id", "question", "gold", "steps")} for i in ids]
        for name, (formats, need, es) in VARIANTS.items():
            if (ds, name) in _done(out_dir):
                print(f"skip {ds}/{name} (already done)")
                continue
            outs = [cascade_one({m: P[m][i] for m in need_methods}, formats, need, es, batch, margin, max_n)
                    for i in ids]
            n = len(outs)
            esc = sum(o["escalated"] for o in outs)
            agreed_ok = sum(is_correct(o["pred"], r["gold"]) for o, r in zip(outs, rows) if not o["escalated"])
            extra = dict(escalation_rate=round(100 * esc / n, 1),
                         agree_precision=round(100 * agreed_ok / max(n - esc, 1), 1),
                         avg_samples_when_escalated=round(sum(o["samples_used"] for o in outs) / max(esc, 1), 2))
            _save(out_dir, ds, name, rows, outs, model, backend, 0.0, extra)
    import pandas as pd
    return pd.read_csv(os.path.join(out_dir, "results.csv"))

def cascade_sweep(out_dir, ds, margins=(1, 2, 3, 4), batches=(1, 2, 3), max_n=10):
    """Accuracy/cost trade-off of the full cascade for different stopping settings."""
    import pandas as pd
    need_methods = ["cot", "pot_repair", "plan_solve", "self_consistency"]
    ids, P = load_all_preds(out_dir, ds, need_methods)
    out = []
    for b in batches:
        for m in margins:
            res = [cascade_one({k: P[k][i] for k in need_methods}, ["cot", "pot_repair", "plan_solve"], 2, True, b, m, max_n)
                   for i in ids]
            acc = 100 * sum(is_correct(o["pred"], P["cot"][i]["gold"]) for o, i in zip(res, ids)) / len(ids)
            out.append(dict(dataset=ds, batch=b, margin=m, accuracy=round(acc, 2),
                            avg_tokens=round(sum(o["tokens"] for o in res) / len(ids), 1)))
    return pd.DataFrame(out)

# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
def load_gsm8k(n=None, seed=0):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for i, r in enumerate(ds):
        sol, gold = r["answer"].split("####")
        steps = len([l for l in sol.strip().split("\n") if l.strip()])
        rows.append(dict(id=f"gsm8k-{i}", question=r["question"], gold=gold.strip().replace(",", ""), steps=steps))
    return _subset(rows, n, seed)

def load_svamp(n=None, seed=0):
    rows = []
    try:
        from datasets import load_dataset
        ds = load_dataset("ChilleD/SVAMP", split="test")
        for i, r in enumerate(ds):
            q = r.get("question_concat") or f"{r['Body'].strip()} {r['Question'].strip()}"
            rows.append(dict(id=f"svamp-{i}", question=q, gold=str(r["Answer"]), steps=None))
    except Exception as e:
        print("HF SVAMP failed, using GitHub copy:", repr(e)[:200])
        import urllib.request
        url = "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json"
        data = json.load(urllib.request.urlopen(url))
        for i, r in enumerate(data):
            rows.append(dict(id=f"svamp-{i}", question=f"{r['Body'].strip()} {r['Question'].strip()}",
                             gold=str(r["Answer"]), steps=None))
    return _subset(rows, n, seed)

def _subset(rows, n, seed):
    if n is None or n >= len(rows):
        return rows
    import random
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in idx]


