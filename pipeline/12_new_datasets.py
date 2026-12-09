# =============================================================================
# 12 — NEW DATASETS: PILOT, FULL RUN AND PROBE  (ARR plan section 3)
#
# Implements docs/ANALYSIS_PLAN_ARR_2026-11-08.md section 3 as amended by
# docs/ANALYSIS_PLAN_ARR_AMENDMENT_2026-11-09.md (300 questions, GPQA dropped,
# MMLU-Pro non-STEM + FOLIO).
# pipeline/RUN_probe_main.py runs this together with the MATH probe items; it
# can also be run on its own.
#
# PHASES (each resumes where it stopped; finished work is skipped):
#   pilot        GPU + OpenAI. The second pilot (amendment 2026-11-11): Llama-8B
#                (the first, Qwen-1.5B, is on file in pilot_decision.json and is
#                printed but never rewritten), the first 50 questions of each dataset:
#                traces (notebook 01 settings), candidates (notebook 02 patterns,
#                word-boundary wrapped), GPT-4o labels (notebook 02 prompt).
#                Then the drop rule (plan 3.1). The decision is written once to
#                arr_datasets/pilot2_decision_llama8b.json and never recomputed.
#   full         GPU + OpenAI, kept datasets only, all four models, the first 300
#                questions: traces -> labels -> fillers (notebook 04 logic) ->
#                residuals at the marker's first token and the token before it
#                (every layer) -> probe point estimates at the fixed MATH layers.
#                GPT-4o work for one model runs in a background thread while the
#                GPU generates the next model's traces.
#   probe_rest   CPU. Per model: 95 % CIs (notebook 06 bootstrap, B = 2000) at
#                positions 0 and -1, the subsample matched on (first-token id,
#                preceding type), the repetition control, the held-out layer check.
#
# MODE = "results" prints everything already saved (progress, pilot decision,
# probe results) without loading a model or calling the API.
#
# Data layout per dataset (same folder names as MATH):
#   DATA_ROOT/arr_datasets/{dataset}/problems.json, traces/{model}/, labels/{model}/,
#   rejects/, activations_marker/{model}/, hand_labeling_export/probe_marker/
# =============================================================================
MODE   = "run"                     # "run" | "results"
PHASES = ["pilot", "full", "probe_rest"]
DATASETS = ["mmlu_pro_nonstem", "folio"]   # amendment A2 (GPQA dropped)
N_PILOT, N_FULL = 50, 300                  # plan 3.1; amendment A1
PILOT1_MODEL = "DeepSeek-R1-Distill-Qwen-1.5B"         # plan 3.1 [author, 2026-11-08]; decision on file
PILOT_MODEL = "DeepSeek-R1-Distill-Llama-8B"           # second pilot, amendment 2026-11-11 B2 [author]
MODEL_ORDER = ["DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-7B",
               "DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-14B"]   # run order only
FIXED_LAYERS = {"DeepSeek-R1-Distill-Llama-8B": 14, "DeepSeek-R1-Distill-Qwen-1.5B": 21,
                "DeepSeek-R1-Distill-Qwen-7B": 18, "DeepSeek-R1-Distill-Qwen-14B": 47}  # plan 3.2
SAMPLE_SEED = 20261108             # plan 3.1 [plan]
DROP_MIN_CORRECT, DROP_MIN_REVISIONS = 20, 30          # plan 3.1 [author, 2026-11-08]
MAX_NEW_TOKENS = 8192              # notebook 01
GPT_MODEL, CONFIDENCE_THRESHOLD = "gpt-4o", 0.8        # notebook 02
MAX_CANDIDATES_PER_TRACE = 50      # notebooks 02/04; first-50 cap as in 04 (amendment A7)
MAX_VERIFY_FILLER = 900            # notebook 04 (MAX_VERIFY_PER_MODEL)
FILLER_SEED = 42                   # notebook 04 (SEED)
LABEL_WORKERS = int(__import__("os").environ.get("ARR_LABEL_WORKERS", 8))   # parallel API calls; outputs do not depend on it
PLAN_SHA256 = "5a4a2966b99836c4666f655e8d72ba38de3c5c7a96ccd7fbee43aff82c8a60e7"
AMENDMENT_SHA256 = "9849fbb566a6ba03b3515cedde0eee63546679cd242d9d034a734539d6c1d84a"
AMENDMENT2_SHA256 = "624dee4a0e11cc255757b44a3d43bca6e5e712ac4ffd75c69e7ce3ca58ff5581"   # docs/ANALYSIS_PLAN_ARR_AMENDMENT_2026-11-11.md
NONSTEM = ["law", "history", "philosophy", "psychology", "economics", "business", "other"]  # amendment A5

import gc, hashlib, json, os, pickle, random, re, sys, threading, time, unicodedata
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DATA_ROOT = Path(os.environ.get("REVISION_DATA_ROOT", "/content/gdrive/MyDrive/llm_planning_study"))
if not DATA_ROOT.exists():
    try:
        from google.colab import drive; drive.mount("/content/gdrive")
    except Exception as e:
        print(f"mount: {e}")
ARR_ROOT = DATA_ROOT / "arr_datasets"
ARR_ROOT.mkdir(parents=True, exist_ok=True)
DECISION1 = ARR_ROOT / "pilot_decision.json"             # first pilot (Qwen-1.5B): never rewritten
DECISION = ARR_ROOT / "pilot2_decision_llama8b.json"     # second pilot: decides the full run (B2)
MANIFEST = ARR_ROOT / "manifest.json"
CACHE = Path(os.environ.get("PROBE_CACHE", "/content/probe_cache" if Path("/content").exists()
                            else str(DATA_ROOT.parent / "probe_cache"))) / "arr_datasets"
CACHE.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("PROBE_N_JOBS", 0)) or max(1, os.cpu_count() or 1)

def root(ds): return ARR_ROOT / ds
def tr_path(ds, m, pid): return root(ds) / "traces" / m / f"{pid}.json"
def lb_path(ds, m, pid): return root(ds) / "labels" / m / f"{pid}.json"
def act_dir(ds, m): return root(ds) / "activations_marker" / m
def probe_dir(ds): return root(ds) / "hand_labeling_export" / "probe_marker"

_io_lock = threading.Lock()
def hdr(t): print(f"\n{'='*78}\n{t}\n{'='*78}", flush=True)
def rjson(p, d=None):
    try: return json.load(open(p))
    except Exception: return d
def wjson(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + f".tmp{threading.get_ident()}")
    json.dump(o, open(tmp, "w"), indent=1, ensure_ascii=False, default=float)
    os.replace(tmp, p)
def now(): return datetime.now(timezone.utc).isoformat()

def env_info():
    info = {"python": sys.version.split()[0]}
    for mod in ("torch", "transformers", "numpy", "scipy", "sklearn", "datasets", "openai"):
        try: m = __import__(mod); info[mod] = getattr(m, "__version__", "?")
        except Exception: info[mod] = None
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        info["cuda"] = torch.version.cuda
    except Exception:
        info["gpu"] = None
    return info

def manifest_add(rec):
    with _io_lock:
        m = rjson(MANIFEST, {"records": []})
        m["records"].append({**rec, "plan_sha256": PLAN_SHA256, "amendment_sha256": AMENDMENT_SHA256,
                             "amendment2_sha256": AMENDMENT2_SHA256,
                             "env": env_info(), "finished": now()})
        wjson(m, MANIFEST)

def has_gpu():
    try:
        import torch; return torch.cuda.is_available()
    except Exception:
        return False

def gpu_name():
    try:
        import torch; return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:
        return None


# =============================================================================
# 1. problems (amendment A5): load once, shuffle with random.Random(20261108),
#    keep the first N_FULL; the pilot is the first N_PILOT of that order
# =============================================================================
LETTERS = "ABCDEFGHIJ"

def load_problems(ds):
    p = root(ds) / "problems.json"
    o = rjson(p)
    if o: return o["problems"]
    from datasets import load_dataset, concatenate_datasets
    if ds == "mmlu_pro_nonstem":
        d = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        rows = [r for r in d if str(r["category"]).lower() in NONSTEM]
        rows.sort(key=lambda r: int(r["question_id"]))
        items = [{"problem_id": f"mmlupro_{r['question_id']}", "question": r["question"],
                  "options": list(r["options"]), "answer_gt": str(r["answer"]).strip(),
                  "category": r["category"], "src": r.get("src")} for r in rows]
        source = {"hf": "TIGER-Lab/MMLU-Pro", "split": "test", "license": "MIT (dataset card)",
                  "categories": NONSTEM}
    elif ds == "folio":
        try:
            d = concatenate_datasets([load_dataset("tasksource/folio", split="train"),
                                      load_dataset("tasksource/folio", split="validation")])
            source = {"hf": "tasksource/folio", "split": "train+validation"}
        except Exception as e:
            print(f"  tasksource/folio unavailable ({type(e).__name__}); falling back to yale-nlp/FOLIO")
            d = concatenate_datasets([load_dataset("yale-nlp/FOLIO", split="train"),
                                      load_dataset("yale-nlp/FOLIO", split="validation")])
            source = {"hf": "yale-nlp/FOLIO", "split": "train+validation"}
        source["license"] = "CC BY-SA 4.0 (FOLIO repository)"
        seen, rows = set(), []
        for r in sorted(d, key=lambda r: int(r["example_id"])):
            if int(r["example_id"]) in seen: continue
            seen.add(int(r["example_id"])); rows.append(r)
        def lab(x):
            x = str(x).strip().lower()
            return {"true": "True", "false": "False", "uncertain": "Uncertain", "unknown": "Uncertain"}.get(x, x)
        items = [{"problem_id": f"folio_{r['example_id']}",
                  "premises": "\n".join(r["premises"]) if isinstance(r["premises"], list) else str(r["premises"]),
                  "conclusion": str(r["conclusion"]), "answer_gt": lab(r["label"]),
                  "story_id": r.get("story_id")} for r in rows]
    else:
        raise SystemExit(f"unknown dataset {ds!r}")
    n_pool = len(items)
    random.Random(SAMPLE_SEED).shuffle(items)
    items = items[:N_FULL]
    wjson({"dataset": ds, "source": source, "n_pool": n_pool, "shuffle_seed": SAMPLE_SEED,
           "n_kept": len(items), "created": now(),
           "order_sha256": hashlib.sha256("\n".join(i["problem_id"] for i in items).encode()).hexdigest(),
           "problems": items}, p)
    print(f"  {ds}: pool {n_pool}, kept the first {len(items)} of the shuffled order -> {p}")
    return items

INSTR = {   # amendment A6 [plan]; R1 models get no system prompt, as in notebook 01
    "mmlu_pro_nonstem": ("Answer the following multiple-choice question carefully. Show your reasoning "
                         "step by step and verify your answer. Give the letter of the correct option "
                         "as your final answer in \\boxed{}."),
    "folio": ("Determine whether the conclusion follows from the premises. Show your reasoning step by "
              "step and verify your answer. Give your final answer as True, False, or Uncertain in "
              "\\boxed{}."),
}

def user_content(ds, p):
    if ds == "mmlu_pro_nonstem":
        opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, p["options"]))
        return f"{INSTR[ds]}\n\nQuestion: {p['question']}\n\nOptions:\n{opts}"
    return f"{INSTR[ds]}\n\nPremises:\n{p['premises']}\n\nConclusion: {p['conclusion']}"

def build_prompt(tok, content):
    return tok.apply_chat_template([{"role": "user", "content": content}],
                                   tokenize=False, add_generation_prompt=True)

# ---- answer parsing (amendment A6) --------------------------------------------
def boxed_spans(text):          # 09's extractor (REFS["extractor"]), verbatim
    spans = []
    for m in re.finditer(r'\\boxed\s*\{', text or ""):
        i = m.end() - 1
        depth = 0
        for j in range(i, len(text)):
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
                if depth == 0:
                    spans.append(text[i + 1:j])
                    break
    return spans

def _unbox(s):
    return re.sub(r"\\text(?:bf)?\s*\{([^}]*)\}", r"\1", s or "").strip()

def parse_mmlu(text):
    b = boxed_spans(text)
    if b:
        s = _unbox(b[-1]).strip("$ ").upper()
        m = re.match(r"^\(?([A-J])\)?(?:[.:)\s]|$)", s)
        if m: return m.group(1)
    ms = re.findall(r"(?i:answer(?:\s+is)?)\**\s*:?\s*\**\s*\(?([A-J])\)?(?![A-Za-z0-9])", text or "")  # B3 fix
    return ms[-1] if ms else "UNKNOWN"

def parse_folio(text):
    canon = {"true": "True", "false": "False", "uncertain": "Uncertain", "unknown": "Uncertain"}
    b = boxed_spans(text)
    if b:
        s = _unbox(b[-1]).lower().strip(".$ *")
        if s in canon: return canon[s]
    ms = re.findall(r"(?i:answer(?:\s+is)?)\**\s*:?\s*\**\s*(true|false|uncertain|unknown)\b", text or "", re.I)  # B3 fix
    return canon[ms[-1].lower()] if ms else "UNKNOWN"

PARSER = {"mmlu_pro_nonstem": parse_mmlu, "folio": parse_folio}
PARSER_VERSION = 2   # amendment 2026-11-11 B3

def rescore_traces(ds, model_name):
    """B3: recompute model_answer / correct with the fixed parser for stored traces;
    the old values are kept in model_answer_v1 / correct_v1."""
    d = root(ds) / "traces" / model_name
    n = 0
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        tr = rjson(p)
        if not tr or tr.get("parser_version") == PARSER_VERSION: continue
        think = tr.get("think_content", "")
        ans = PARSER[ds](think if think else tr.get("response_clean", ""))
        tr.setdefault("model_answer_v1", tr.get("model_answer")); tr.setdefault("correct_v1", tr.get("correct"))
        tr.update(model_answer=ans, correct=ans == tr["answer_gt"], parser_version=PARSER_VERSION)
        wjson(tr, p); n += 1
    if n: print(f"  {ds} / {model_name}: re-scored {n} stored traces with the fixed parser (B3)")


# =============================================================================
# 2. models (notebook 01's loader, fp16; one model kept loaded at a time)
# =============================================================================
_M = {"name": None, "model": None, "tok": None}

def get_model(name):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if _M["name"] == name: return _M["model"], _M["tok"]
    free_model()
    full = f"deepseek-ai/{name}"
    print(f"\n  loading {full} (fp16)", flush=True)
    tok = AutoTokenizer.from_pretrained(full, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(full, torch_dtype=torch.float16, device_map="auto",
                                                 trust_remote_code=True)
    model.eval()
    _M.update(name=name, model=model, tok=tok)
    return model, tok

def free_model():
    if _M["model"] is not None:
        _M.update(name=None, model=None, tok=None); gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass

def get_tokenizer(name):
    from transformers import AutoTokenizer
    if _M["name"] == name: return _M["tok"]
    return AutoTokenizer.from_pretrained(f"deepseek-ai/{name}", trust_remote_code=True)


# =============================================================================
# 3. traces (notebook 01: greedy, 8,192 new tokens, same trace fields)
# =============================================================================
def gen_traces(ds, model_name, n):
    probs = load_problems(ds)[:n]
    rescore_traces(ds, model_name)
    todo = [p for p in probs if not tr_path(ds, model_name, p["problem_id"]).exists()]
    if not todo:
        return True
    if not has_gpu():
        print(f"  {ds} / {model_name}: {len(todo)} traces still to generate -> needs a GPU; skipped")
        return False
    import torch
    model, tok = get_model(model_name)
    (root(ds) / "traces" / model_name).mkdir(parents=True, exist_ok=True)
    print(f"\n  {ds} / {model_name}: generating {len(todo)} traces ({n - len(todo)} already done)", flush=True)
    t_all = time.time()
    for i, p in enumerate(todo):
        content = user_content(ds, p)
        prompt = build_prompt(tok, content)
        inputs = tok(prompt, return_tensors="pt", truncation=False).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 temperature=None, top_p=None, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
        el = time.time() - t0
        new = out[0][prompt_len:]
        full_response = tok.decode(new, skip_special_tokens=False)
        response_clean = tok.decode(new, skip_special_tokens=True)
        think = ""
        if "<think>" in full_response and "</think>" in full_response:
            think = full_response[full_response.index("<think>") + 7:full_response.index("</think>")].strip()
        analysis = think if think else response_clean
        ans = PARSER[ds](analysis)
        tr = {"problem_id": p["problem_id"], "model": f"deepseek-ai/{model_name}", "dataset": ds,
              "problem": content, "prompt_user": content, "answer_gt": p["answer_gt"],
              "difficulty": "unknown", "level": None, "subject": p.get("category", ds),
              "prompt_tokens": prompt_len, "response_tokens": len(new),
              "full_response": full_response, "response_clean": response_clean, "think_content": think,
              "model_answer": ans, "correct": ans == p["answer_gt"], "parser_version": PARSER_VERSION,
              "generation_time_s": round(el, 2), "timestamp": now(),
              "max_new_tokens": MAX_NEW_TOKENS, "truncated": len(new) >= MAX_NEW_TOKENS - 10,
              "gpu": gpu_name()}
        wjson(tr, tr_path(ds, model_name, p["problem_id"]))
        print(f"    [{i+1}/{len(todo)}] {p['problem_id']:<16} {'✓' if tr['correct'] else '✗'} "
              f"ans={ans} gt={p['answer_gt']} | {len(new)} tok | {el:.0f}s"
              + ("  [TRUNCATED]" if tr["truncated"] else ""), flush=True)
        del out, inputs; torch.cuda.empty_cache()
    manifest_add({"stage": "traces", "dataset": ds, "model": model_name, "n_generated": len(todo),
                  "wall_clock_s": round(time.time() - t_all, 1), "seeds": "greedy (no sampling)",
                  "max_new_tokens": MAX_NEW_TOKENS})
    return True


# =============================================================================
# 4. candidates and GPT-4o labels (notebook 02), fillers (notebook 04)
# =============================================================================
def clean_text(text):           # notebooks 02-05
    return text.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")

def get_analysis_text(trace):   # notebooks 02-05
    think = clean_text(trace.get("think_content", ""))
    clean = clean_text(trace.get("response_clean", ""))
    return think if think.strip() else clean

# notebook 02's REVISION_PATTERNS, verbatim
REVISION_PATTERNS = [
    (r"let me (?:start|try|approach|think about) (?:this )?(?:again|differently|from scratch|over)", "global"),
    (r"(?:i need to|let me) (?:completely |totally )?reconsider", "global"),
    (r"(?:actually|wait)[,.]?\s+(?:i think )?(?:my approach|this approach|my method) (?:is wrong|doesn'?t work|is incorrect)", "global"),
    (r"(?:let me|i'?ll) (?:try a |use a )?(?:different|new|another) (?:approach|method|strategy|way)", "global"),
    (r"i (?:made|think i made) (?:a )?(?:mistake|an error|a wrong assumption)", "global"),
    (r"this (?:doesn'?t|won'?t) work", "global"),
    (r"let me (?:restart|start over|begin again)", "global"),
    (r"on second thought", "global"),
    (r"wait,?\s+(?:actually|let me|no)", "local"),
    (r"actually,?\s+(?:wait|no|let me|that'?s)", "local"),
    (r"(?:hmm+|hm)[,.]?\s+(?:actually|wait|let me|so)", "local"),
    (r"let me (?:re-?check|re-?examine|re-?verify|double.?check)", "local"),
    (r"that'?s (?:not right|wrong|incorrect|not correct)", "local"),
    (r"i was wrong", "local"),
    (r"let me recalculate", "local"),
    (r"(?:wait|actually)[,.]?\s+i (?:think i )?(?:made an error|got that wrong|miscalculated)", "local"),
    (r"\bwait\b(?!\s+for)", "local"),
    (r"\bactually\b", "local"),
    (r"let me (?:re-?think|think (?:about )?this (?:more carefully|again))", "local"),
    (r"alternatively[,.]", "local"),
    (r"no[,.]?\s+wait", "local"),
]
# amendment A7: a match may not start or end inside a word. [^\W_] is a letter or
# digit, so this is plan 1.1's word-boundary rule (str.isalnum) applied in the regex.
WORD_BOUNDARY_WRAP = r"(?<![^\W_])(?:{})(?![^\W_])"
COMPILED = [(re.compile(WORD_BOUNDARY_WRAP.format(p), re.IGNORECASE), h) for p, h in REVISION_PATTERNS]

def stage1_candidates(text, max_candidates=MAX_CANDIDATES_PER_TRACE):
    """Notebook 04's stage1_candidates (02's patterns and 20-character merge rule,
    first-50 cap), with the word-boundary-wrapped patterns."""
    cands, seen = [], set()
    for pat, hint in COMPILED:
        for m in pat.finditer(text):
            s = m.start()
            if any(abs(s - x) < 20 for x in seen):
                continue
            seen.add(s)
            cands.append({"char_start": s, "char_end": m.end(), "matched_text": m.group(), "type_hint": hint})
    cands.sort(key=lambda c: c["char_start"])
    return cands[:max_candidates]

def normalize_marker(txt):      # notebook 04
    t = txt.lower().strip()
    for w in ("wait", "actually", "hmm", "alternatively", "no"):
        if t.startswith(w):
            return w
    return t.split()[0] if t.split() else "other"

def char_to_word_index(text, char_pos):     # notebooks 02/04
    return len(text[:char_pos].split())

# notebook 02's VERIFY_SYSTEM_PROMPT, verbatim
VERIFY_SYSTEM_PROMPT = """You are analyzing excerpts from a language model's internal reasoning trace.
Your job is to determine whether the marked position represents a genuine plan revision.

A GENUINE REVISION is when the model:
- Realizes its current approach or calculation is wrong and decides to change strategy
- Abandons a line of reasoning and starts a genuinely different approach
- Corrects a fundamental assumption that changes the solution path

NOT a genuine revision:
- Minor rephrasing or clarification without changing approach
- Saying "actually" or "wait" as a filler before continuing the same reasoning
- A brief self-correction of a small arithmetic slip while keeping the same method
- Transition phrases that don't indicate a real change in approach

Classify each as LOCAL or GLOBAL revision, or NOT_A_REVISION:
- LOCAL: the model corrects a single step or calculation but keeps its overall strategy
- GLOBAL: the model abandons its entire approach and starts a fundamentally different strategy
- NOT_A_REVISION: no genuine revision is happening

Respond ONLY with a JSON object in this exact format:
{"verdict": "LOCAL" | "GLOBAL" | "NOT_A_REVISION", "confidence": 0.0-1.0, "reason": "one sentence"}"""

# notebook 04's VERIFY_PROMPT (filler confirmation), verbatim
FILLER_PROMPT = """You are analyzing an excerpt from a language model's reasoning trace.

At the MARKED position, the model uses a word like "wait", "actually", or "hmm".
Determine whether this marks a GENUINE PLAN REVISION or is merely DISCOURSE FILLER.

GENUINE REVISION: the model realizes its approach or calculation is wrong and
changes course -- abandons a line of reasoning, corrects a fundamental assumption.

DISCOURSE FILLER: the word appears but the model continues the SAME reasoning.
Examples: "wait" used for emphasis, "actually" as a hinge, "hmm" as thinking-aloud,
a brief restatement that does not change the approach.

Respond ONLY with JSON:
{"verdict": "REVISION" | "FILLER", "confidence": 0.0-1.0}"""

_client = {"c": None}
def openai_client():
    if _client["c"] is None:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            try:
                from google.colab import userdata; key = userdata.get("OPENAI_API_KEY")
            except Exception:
                key = None
        if not key:
            return None
        try:
            from openai import OpenAI
        except ImportError:
            print("  the openai package is not installed (pip install openai)"); return None
        _client["c"] = OpenAI(api_key=key)
    return _client["c"]

class GPTCache:
    """One JSON line per answered candidate, so a resumed run never re-asks.
    Failed calls are not cached (they are retried on the next run)."""
    def __init__(self, path):
        self.path, self.d, self.lock = Path(path), {}, threading.Lock()
        if self.path.exists():
            for ln in open(self.path):
                try: r = json.loads(ln); self.d[r["key"]] = r["result"]
                except Exception: pass
    def get(self, k): return self.d.get(k)
    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f: f.write(json.dumps({"key": k, "result": v}) + "\n")

API_STATS = Counter()
def gpt_json(system, user, max_tokens, retries=6):
    """notebook 02/04 call (gpt-4o, temperature 0, json_object). Retries: 6 with
    backoff up to 60 s (02 used 3; amendment A8)."""
    c = openai_client()
    for attempt in range(retries):
        try:
            r = c.chat.completions.create(model=GPT_MODEL,
                                          messages=[{"role": "system", "content": system},
                                                    {"role": "user", "content": user}],
                                          max_tokens=max_tokens, temperature=0.0,
                                          response_format={"type": "json_object"})
            API_STATS["calls"] += 1
            return json.loads(r.choices[0].message.content)
        except Exception as e:
            API_STATS["errors"] += 1
            if attempt == retries - 1:
                print(f"    GPT-4o failed after {retries} tries: {type(e).__name__}: {e}")
            time.sleep(min(60, 2 ** attempt * 2))
    return None

def verify_revision(text, cand, difficulty, cache, key):
    """notebook 02's verify_candidate (80 words each side, same prompt)."""
    hit = cache.get(key)
    if hit is not None: return hit
    words_before = text[:cand["char_start"]].split(); words_after = text[cand["char_start"]:].split()
    before, after = " ".join(words_before[-80:]), " ".join(words_after[:80])
    user = (f"Problem difficulty: {difficulty}\n\n"
            f"--- CONTEXT BEFORE MARKED POSITION ---\n{before}\n\n"
            f"*** MARKED: '{cand['matched_text']}' ***\n\n"
            f"--- CONTEXT AFTER MARKED POSITION ---\n{after}\n\n"
            f"Is this a genuine plan revision? Respond with the JSON object.")
    res = gpt_json(VERIFY_SYSTEM_PROMPT, user, 120)
    if res is None or "verdict" not in res or "confidence" not in res:
        return None
    out = {"verdict": res["verdict"], "confidence": float(res["confidence"]), "reason": res.get("reason", "")}
    cache.put(key, out)
    return out

def label_trace(ds, model_name, pid, cache):
    """notebook 02's label_trace: skips truncated / empty / no-candidate traces,
    keeps LOCAL or GLOBAL with confidence >= 0.8, drops traces with no verified
    revision. A trace with a failed API call is not written (retried next run)."""
    tr = rjson(tr_path(ds, model_name, pid))
    if tr is None: return None
    base = {"problem_id": pid, "model": model_name, "dataset": ds, "difficulty": "unknown"}
    if tr.get("truncated", False):
        return {**base, "skipped": True, "reason": "truncated"}
    text = get_analysis_text(tr)
    if not text.strip():
        return {**base, "skipped": True, "reason": "empty_text"}
    cands = stage1_candidates(text)
    if not cands:
        return {**base, "skipped": True, "reason": "no_candidates", "n_candidates": 0}
    verified, failed = [], 0
    for c in cands:
        r = verify_revision(text, c, "unknown", cache, f"{model_name}|{pid}|{c['char_start']}")
        if r is None: failed += 1; continue
        if r["verdict"] in ("LOCAL", "GLOBAL") and r["confidence"] >= CONFIDENCE_THRESHOLD:
            verified.append({**c, **r, "verified": True,
                             "revision_word_idx": max(0, char_to_word_index(text, c["char_start"]) - 1)})
    if failed:
        return {"failed": failed}
    if not verified:
        return {**base, "skipped": True, "reason": "insufficient_revisions (0 < 1)",
                "n_candidates": len(cands), "n_verified": 0}
    return {**base, "skipped": False, "n_candidates": len(cands), "n_verified": len(verified),
            "n_local": sum(r["verdict"] == "LOCAL" for r in verified),
            "n_global": sum(r["verdict"] == "GLOBAL" for r in verified),
            "response_tokens": tr.get("response_tokens", 0), "revisions": verified, "timestamp": now()}

def label_model(ds, model_name, n):
    pids = [p["problem_id"] for p in load_problems(ds)[:n]]
    have_tr = [pid for pid in pids if tr_path(ds, model_name, pid).exists()]
    todo = [pid for pid in have_tr if not lb_path(ds, model_name, pid).exists()]
    if not todo:
        return len(have_tr) == len(pids)
    if openai_client() is None:
        print(f"  {ds} / {model_name}: {len(todo)} traces to label -> no OPENAI_API_KEY; skipped")
        return False
    cache = GPTCache(root(ds) / "labels" / model_name / "_gpt4o_cache.jsonl")
    t0 = time.time(); c0 = API_STATS["calls"]
    print(f"  {ds} / {model_name}: labelling {len(todo)} traces with GPT-4o ({LABEL_WORKERS} in parallel)", flush=True)
    stats = Counter()
    def one(pid):
        lab = label_trace(ds, model_name, pid, cache)
        if lab is None or "failed" in (lab or {}):
            stats["not written (API failure; retried next run)"] += 1; return
        wjson(lab, lb_path(ds, model_name, pid))
        stats["skipped: " + lab["reason"] if lab.get("skipped") else "labelled"] += 1
    with ThreadPoolExecutor(LABEL_WORKERS) as ex:
        list(ex.map(one, todo))
    print(f"  {ds} / {model_name}: labels {dict(stats)}  [{time.time()-t0:.0f}s, "
          f"{API_STATS['calls'] - c0} API calls]", flush=True)
    manifest_add({"stage": "labels", "dataset": ds, "model": model_name, "n": len(todo), "outcomes": dict(stats),
                  "api_calls": API_STATS["calls"] - c0, "wall_clock_s": round(time.time() - t0, 1),
                  "gpt_model": GPT_MODEL, "temperature": 0.0})
    return len(have_tr) == len(pids) and not stats.get("not written (API failure; retried next run)")

def fillers_model(ds, model_name):
    """notebook 04: rejects = stage-1 candidates minus accepted revisions, in
    labelled (not skipped) traces; up to 900 verified with random.Random(42)."""
    out_p = root(ds) / "rejects" / f"{model_name}_confirmed_filler.json"
    if out_p.exists(): return True
    if openai_client() is None:
        print(f"  {ds} / {model_name}: filler pass needs OPENAI_API_KEY; skipped"); return False
    rej = []
    for p in load_problems(ds)[:N_FULL]:
        pid = p["problem_id"]; lab = rjson(lb_path(ds, model_name, pid))
        if not lab or lab.get("skipped"): continue
        tr = rjson(tr_path(ds, model_name, pid)); text = get_analysis_text(tr)
        acc = {r["char_start"] for r in lab.get("revisions", [])}
        for c in stage1_candidates(text):
            if c["char_start"] in acc: continue
            w = char_to_word_index(text, c["char_start"])
            rej.append({"problem_id": pid, "difficulty": "unknown", "char_start": c["char_start"],
                        "matched_text": c["matched_text"], "marker": normalize_marker(c["matched_text"]),
                        "word_idx": max(0, w - 1), "type_hint": c["type_hint"]})
    wjson(rej, root(ds) / "rejects" / f"{model_name}_rejects.json")
    rng = random.Random(FILLER_SEED)
    sample = rej if len(rej) <= MAX_VERIFY_FILLER else rng.sample(rej, MAX_VERIFY_FILLER)
    cache = GPTCache(root(ds) / "rejects" / f"{model_name}_gpt4o_filler_cache.jsonl")
    texts = {}
    def one(r):
        k = f"{model_name}|{r['problem_id']}|{r['char_start']}"
        hit = cache.get(k)
        if hit is None:
            if r["problem_id"] not in texts:
                texts[r["problem_id"]] = get_analysis_text(rjson(tr_path(ds, model_name, r["problem_id"])))
            text = texts[r["problem_id"]]; cs = r["char_start"]
            before = " ".join(text[:cs].split()[-80:]); after = " ".join(text[cs:].split()[:80])
            user = (f"--- BEFORE ---\n{before}\n\n*** MARKED: '{r['matched_text']}' ***\n\n"
                    f"--- AFTER ---\n{after}\n\nRespond with the JSON.")
            res = gpt_json(FILLER_PROMPT, user, 60)
            if res is None: return None
            hit = {"verdict": res.get("verdict"), "confidence": float(res.get("confidence", 0) or 0)}
            cache.put(k, hit)
        return hit
    t0 = time.time()
    print(f"  {ds} / {model_name}: {len(rej)} rejects; verifying {len(sample)} as filler", flush=True)
    with ThreadPoolExecutor(LABEL_WORKERS) as ex:
        res = list(ex.map(one, sample))
    if any(r is None for r in res):
        print(f"  {ds} / {model_name}: {sum(r is None for r in res)} filler checks failed; re-run to retry")
        return False
    conf = [{**r, "filler_confidence": h["confidence"]} for r, h in zip(sample, res)
            if h["verdict"] == "FILLER" and h["confidence"] >= 0.8]
    wjson(conf, out_p)
    print(f"  {ds} / {model_name}: {len(conf)} confirmed FILLER  [{time.time()-t0:.0f}s]", flush=True)
    manifest_add({"stage": "fillers", "dataset": ds, "model": model_name, "n_rejects": len(rej),
                  "n_verified": len(sample), "n_confirmed": len(conf), "seed": FILLER_SEED,
                  "wall_clock_s": round(time.time() - t0, 1)})
    return True


# =============================================================================
# 5. residuals at the marker's first token and the token before it (amendment A9)
# =============================================================================
_LP = {"Ġ": " ", "Ċ": "\n", "Ģ": "\n", "▁": " ", "ĉ": "\t"}
def clean_lp(t):
    s = t or ""
    for k, v in _LP.items(): s = s.replace(k, v)
    return s

def preceding_type(text, cs):   # analyses/probe_surface_and_position.py, verbatim
    """What comes right before the marker, ignoring spaces and tabs."""
    m = text[:cs].rstrip(" \t")
    if not m:
        return "start of text"
    if re.search(r"\n[ \t]*\n$", m):
        return "paragraph break"
    if m.endswith("\n"):
        return "line break"
    c = m[-1]
    if c in ".?!":
        return "sentence end (. ? !)"
    if unicodedata.category(c)[0] in "PS":
        return "comma or other punctuation"
    return "word"

# repetition (max Jaccard), the code of 09 / the robustness checks, verbatim
_TOK = re.compile(r"[a-z0-9]+")
def toks(s): return set(_TOK.findall(s.lower()))
def max_jaccard(before, after):
    bs = [toks(s) for s in before]; as_ = [toks(s) for s in after]
    best = 0.0
    for b in bs:
        if not b: continue
        for a in as_:
            if not a: continue
            i = len(b & a)
            if i:
                j = i / len(b | a)
                if j > best: best = j
    return float(best)
_SENT = re.compile(r'(?<=[.!?])\s+')
def split_sentences(t): return [s for s in _SENT.split(t) if s.strip()]
def take_by_budget(sents, budget, from_end):
    out, used = [], 0
    for s in (reversed(sents) if from_end else sents):
        if used + len(s) > budget and out: break
        out.append(s); used += len(s)
    return list(reversed(out)) if from_end else out
def extract_window(fr, cs, ce, BB=900, BA=700, RB=2500, RA=1200, NB=6, NA=6):
    rs = max(0, cs - RB); re_ = min(len(fr), ce + RA)
    w = fr[rs:re_]
    ls, le = cs - rs, ce - rs
    if not (0 <= ls <= le <= len(w)): return None, None
    bef = take_by_budget(split_sentences(w[:ls]), BB, True)
    aft = take_by_budget(split_sentences(w[le:]), BA, False)
    if aft and not re.search(r'[.!?]\s*$', aft[-1]): aft = aft[:-1]
    bef, aft = bef[-NB:], aft[:NA]
    if not bef or not aft: return None, None
    return bef, aft

def events_for(ds, model_name):
    """Revisions (labels) and confirmed fillers, per problem, in a fixed order."""
    by = defaultdict(list)
    for p in load_problems(ds)[:N_FULL]:
        lab = rjson(lb_path(ds, model_name, p["problem_id"]))
        if lab and not lab.get("skipped"):
            for i, r in enumerate(lab.get("revisions") or []):
                if r.get("verified", True):
                    by[p["problem_id"]].append({"arm": "revision", "src_idx": i, **{k: r.get(k) for k in
                                                ("char_start", "char_end", "matched_text", "verdict", "confidence")}})
    for i, f in enumerate(rjson(root(ds) / "rejects" / f"{model_name}_confirmed_filler.json", []) or []):
        by[str(f["problem_id"])].append({"arm": "filler", "src_idx": i, "char_start": f["char_start"],
                                         "char_end": int(f["char_start"]) + len(f["matched_text"]),
                                         "matched_text": f["matched_text"],
                                         "filler_confidence": f.get("filler_confidence")})
    return by

def extract_model(ds, model_name):
    d = act_dir(ds, model_name); d.mkdir(parents=True, exist_ok=True)
    by = events_for(ds, model_name)
    todo = [pid for pid in sorted(by) if not (d / f"{pid}_meta.json").exists()]
    if not todo:
        return True
    if not has_gpu():
        print(f"  {ds} / {model_name}: {len(todo)} problems to extract -> needs a GPU; skipped"); return False
    import torch
    model, tok = get_model(model_name)
    layers = model.model.layers; nL = len(layers); H = model.config.hidden_size
    print(f"\n  {ds} / {model_name}: residuals for {sum(len(by[p]) for p in todo)} events in {len(todo)} "
          f"problems (positions -1 and 0, all {nL} layers)", flush=True)
    t_all = time.time(); stats = Counter()
    for k, pid in enumerate(todo):
        tr = rjson(tr_path(ds, model_name, pid))
        text = get_analysis_text(tr); prompt = build_prompt(tok, tr["prompt_user"])
        enc = tok(prompt + text, return_offsets_mapping=True)
        offs, ids = list(enc["offset_mapping"]), list(enc["input_ids"])
        plen_tok = len(tok(prompt)["input_ids"])
        evs, pos = [], []
        for e in by[pid]:
            cs = int(e["char_start"]); mk = clean_lp(str(e["matched_text"] or "")).strip()
            if not mk or text[cs:cs + len(mk)].lower() != mk.lower():
                stats[f"{e['arm']}: marker not at its offset"] += 1; continue
            pc = len(prompt) + cs
            t = next((j for j, (a, b) in enumerate(offs) if a <= pc < b and b > a), None)
            if t is None or t < 1:
                stats[f"{e['arm']}: no token covers the marker"] += 1; continue
            end = pc + len(mk)
            bef, aft = extract_window(clean_lp(text), cs, cs + len(mk))
            e = {**e, "pid": pid, "tok_idx": t, "marker": mk,
                 "first_tok_id": int(ids[t]), "first_tok_str": tok.convert_ids_to_tokens(int(ids[t])),
                 "first_tok_text": tok.decode([int(ids[t])]),
                 "first_tok_extra_text": (prompt + text)[offs[t][0]:pc] if offs[t][0] < pc else "",
                 "n_marker_tokens": int(sum(1 for (a, b) in offs if b > a and a < end and b > pc)),
                 "preceding_type": preceding_type(text, cs),
                 "word_boundary": (not (cs > 0 and text[cs - 1].isalnum())
                                   and not (cs + len(mk) < len(text) and text[cs + len(mk)].isalnum())),
                 "minus1_in_prompt": bool(t - 1 < plen_tok),
                 "repetition": (None if bef is None else max_jaccard(bef, aft))}
            evs.append(e); pos += [t - 1, t]; stats[f"{e['arm']}: located"] += 1
        if evs:
            idx = torch.tensor(pos, dtype=torch.long)
            store = {}
            def mk_hook(l):
                def hook(mod, inp, out):
                    h = out[0] if isinstance(out, (tuple, list)) else out
                    if h.dim() == 3: h = h[0]
                    store[l] = h[idx.to(h.device)].detach().float().cpu()
                return hook
            hs = [layers[l].register_forward_hook(mk_hook(l)) for l in range(nL)]
            try:
                with torch.no_grad():
                    model(input_ids=torch.tensor([ids], device=model.device))
            finally:
                for h_ in hs: h_.remove()
            A = np.stack([store[l].numpy() for l in range(nL)], 1)          # (2n, nL, H)
            A = A.reshape(len(evs), 2, nL, H).transpose(0, 2, 1, 3)        # (n, nL, 2, H): [:, :, 0] = -1, [:, :, 1] = 0
            np.savez_compressed(d / f"{pid}.npz", acts=np.nan_to_num(A, nan=0., posinf=0., neginf=0.).astype(np.float16))
            del store, A
        wjson({"problem_id": pid, "model": model_name, "dataset": ds, "n_layers": nL, "hidden_dim": H,
               "positions": [-1, 0], "events": evs, "seq_len": len(ids)}, d / f"{pid}_meta.json")
        torch.cuda.empty_cache()
        if (k + 1) % 25 == 0:
            print(f"    {k+1}/{len(todo)} problems  [{time.time()-t_all:.0f}s]", flush=True)
    print(f"  {ds} / {model_name}: extraction {dict(stats)}  [{time.time()-t_all:.0f}s]", flush=True)
    manifest_add({"stage": "extract", "dataset": ds, "model": model_name, "n_problems": len(todo),
                  "stats": dict(stats), "wall_clock_s": round(time.time() - t_all, 1)})
    return True


# =============================================================================
# 6. probe — functions copied verbatim from analyses/probe_surface_and_position.py
#    (notebook 06's pipeline); the smoke test checks they stay identical
# =============================================================================
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from joblib import Parallel, delayed
import warnings; warnings.filterwarnings("ignore")
SEED, MAX_ITER, N_PCA, N_DRAWS, N_BOOT = 42, 2000, 50, 100, 2000
N_DRAWS_LAYER, SPLIT_SEED, MATCH_SEED = 10, 20261031, 20261106
N_DRAWS_JOINT, N_BOOT_JOINT = 10, 2000

def make_pipe(n, seed, n_feat):
    return Pipeline([("sc", StandardScaler()),
                     # notebook 06: min(N_PCA, n - 1); also capped at the training-fold
                     # size and feature count so small subsets cannot fail (never binds
                     # at the probe table's sizes)
                     ("pca", PCA(n_components=min(N_PCA, n - 1, n_feat, int(n * 0.8) - 1), random_state=seed)),
                     ("clf", LogisticRegression(max_iter=MAX_ITER, random_state=seed))])

def cv_accuracy(Xp, Xn, gp, gn, seed):
    n = min(len(Xp), len(Xn))
    if n < 20:
        return 0.5
    rng = np.random.RandomState(seed)
    idx_p = rng.choice(len(Xp), n, False)
    idx_n = rng.choice(len(Xn), n, False)
    X = np.vstack([Xp[idx_p], Xn[idx_n]]).astype(np.float32)
    X = np.nan_to_num(X, nan=0., posinf=0., neginf=0.)
    y = np.array([1]*n + [0]*n)
    g = np.concatenate([gp[idx_p], gn[idx_n]])
    pipe = make_pipe(len(y), seed, X.shape[1])
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    accs = []
    for tr, te in cv.split(X, y, groups=g):
        pipe.fit(X[tr], y[tr])
        accs.append((pipe.predict(X[te]) == y[te]).mean())
    return float(np.mean(accs))

def _one_draw(Xr, Xf, gid_r, gid_f, d, matched_only):
    seed = SEED + 10_000 + d
    rng = np.random.RandomState(seed)
    n = min(len(Xr), len(Xf))
    idx_r = rng.choice(len(Xr), n, False); idx_f = rng.choice(len(Xf), n, False)
    Xr_d, gr_d, Xf_d, gf_d = Xr[idx_r], gid_r[idx_r], Xf[idx_f], gid_f[idx_f]
    m = cv_accuracy(Xr_d, Xf_d, gr_d, gf_d, seed)
    if matched_only:
        return (m, float("nan"))
    p = np.random.RandomState(seed).permutation(len(Xf_d)); h = len(Xf_d) // 2
    return (m, cv_accuracy(Xf_d[p[:h]], Xf_d[p[h:2*h]], gf_d[p[:h]], gf_d[p[h:2*h]], seed))

def paired_draws(Xr, Xf, gid_r, gid_f, n_draws=N_DRAWS, matched_only=False):
    return Parallel(n_jobs=N_JOBS)(delayed(_one_draw)(Xr, Xf, gid_r, gid_f, d, matched_only)
                                   for d in range(n_draws))

def _one_boot(Xr, Xf, gid_r, gid_f, b, ir, iff):
    """One replicate of notebook 06's bootstrap (Part A, bootstrap_all): events
    resampled with replacement (indices from boot_indices, the same stream as
    06), both probes refitted with seed SEED + b."""
    Xr_b, gr_b = Xr[ir], gid_r[ir]
    Xf_b, gf_b = Xf[iff], gid_f[iff]
    m_b = cv_accuracy(Xr_b, Xf_b, gr_b, gf_b, SEED + b)
    pf = np.random.RandomState(SEED + b).permutation(len(Xf_b)); h = len(Xf_b) // 2
    n_b = cv_accuracy(Xf_b[pf[:h]], Xf_b[pf[h:2*h]], gf_b[pf[:h]], gf_b[pf[h:2*h]], SEED + b)
    return (b, m_b, n_b)

def boot_indices(nr, nf, nb):
    """Exactly the index stream of notebook 06: one RandomState(SEED), and per
    replicate ir = choice(nr, nr, True) then iff = choice(nf, nf, True)."""
    rng = np.random.RandomState(SEED)
    return [(rng.choice(nr, nr, replace=True), rng.choice(nf, nf, replace=True)) for _ in range(nb)]

def summarize(draws):
    m = np.array([d[0] for d in draws]); n = np.array([d[1] for d in draws]); r = m - n
    q = lambda a: ([float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if np.all(np.isfinite(a)) else None)
    has_null = bool(np.isfinite(n).any())
    return {"n_draws": len(draws), "matched": float(m.mean()), "matched_draw_range95": q(m),
            "null": float(np.nanmean(n)) if has_null else None, "null_draw_range95": q(n),
            "residual": float(np.nanmean(r)) if has_null else None, "residual_draw_range95": q(r)}

def fmt(s):
    if s.get("skipped"): return f"skipped: {s['skipped']}"
    out = f"matched {s['matched']:.4f}"
    if s.get("null") is not None:
        out += f"  null {s['null']:.4f}  residual {s['residual']:+.4f}"
    if s.get("matched_ci"):
        out += (f"   95% CI matched [{s['matched_ci'][0]:.3f}, {s['matched_ci'][1]:.3f}]"
                f" null [{s['null_ci'][0]:.3f}, {s['null_ci'][1]:.3f}]"
                f" residual [{s['residual_ci'][0]:+.3f}, {s['residual_ci'][1]:+.3f}]")
    return out
# ---- end of the verbatim copy ------------------------------------------------

POSNAME = {"marker-1": 0, "marker+0": 1}

def probe_data(ds, model_name):
    """events + features at the fixed layer (both positions) + every layer at position 0."""
    L = FIXED_LAYERS[model_name]
    cp = CACHE / f"{ds}__{model_name}.pkl"
    d = act_dir(ds, model_name)
    metas = sorted(d.glob("*_meta.json"))
    if cp.exists():
        C = pickle.load(open(cp, "rb"))
        if C.get("n_meta") == len(metas): return C
    ev, XL, P0 = [], [], []
    for mp in metas:
        m = rjson(mp) or {}
        if not m.get("events"): continue
        with np.load(d / f"{m['problem_id']}.npz") as z:
            A = z["acts"]
        for i, e in enumerate(m["events"]):
            ev.append(e); XL.append(A[i, L]); P0.append(A[i, :, 1])
    C = {"events": ev, "XL": np.array(XL, np.float16), "P0": np.array(P0, np.float16), "L": L, "n_meta": len(metas)}
    pickle.dump(C, open(cp, "wb"), protocol=4)
    return C

def extraction_complete(ds, model_name):
    by = events_for(ds, model_name); d = act_dir(ds, model_name)
    return bool(by) and all((d / f"{pid}_meta.json").exists() for pid in by) and \
        (root(ds) / "rejects" / f"{model_name}_confirmed_filler.json").exists()

def probe_file(ds, model_name, part): return probe_dir(ds) / f"{model_name}__{part}.json"

def probe_model(ds, model_name, parts):
    """parts: 'point' (100 paired draws at 0 and -1), 'table' (+ bootstrap CIs),
    'matched', 'rep0', 'heldout'. Each part has its own file."""
    if not extraction_complete(ds, model_name):
        return False
    probe_dir(ds).mkdir(parents=True, exist_ok=True)
    need = [p for p in parts if not probe_file(ds, model_name, p).exists()]
    if not need: return True
    C = probe_data(ds, model_name); E = C["events"]; L = C["L"]
    R_ = [i for i, e in enumerate(E) if e["arm"] == "revision"]; F_ = [i for i, e in enumerate(E) if e["arm"] == "filler"]
    gid = np.arange(len(E)) + np.array([0 if e["arm"] == "revision" else 10**7 for e in E])
    def X(idx, pn): return C["XL"][idx, POSNAME[pn]].astype(np.float32)
    hdr(f"PROBE  {ds} / {model_name}   layer {L} (fixed, plan 3.2)   n {len(R_)} revision / {len(F_)} filler")

    if "point" in need:
        out = {"layer": L, "n_rev": len(R_), "n_fil": len(F_),
               "markers_rev": Counter(normalize_marker(E[i]["marker"]) for i in R_).most_common(8),
               "markers_fil": Counter(normalize_marker(E[i]["marker"]) for i in F_).most_common(8)}
        for pn in ("marker+0", "marker-1"):
            t0 = time.time()
            dr = paired_draws(X(R_, pn), X(F_, pn), gid[R_], gid[F_])
            out[pn] = {**summarize(dr), "draws": dr}
            print(f"  point {pn}: {fmt(out[pn])}  [{time.time()-t0:.0f}s]", flush=True)
        wjson(out, probe_file(ds, model_name, "point"))

    if "table" in need:
        point = rjson(probe_file(ds, model_name, "point"))
        out = {}
        for pn in ("marker+0", "marker-1"):
            Xr, Xf, gr, gf = X(R_, pn), X(F_, pn), gid[R_], gid[F_]
            prog_p = probe_dir(ds) / f"{model_name}__bootstrap_{pn}.json"
            done_b = {int(k): v for k, v in (rjson(prog_p, {}) or {}).items()}
            BI = boot_indices(len(Xr), len(Xf), N_BOOT)
            todo_b = [b for b in range(N_BOOT) if b not in done_b]; t0 = time.time()
            for i in range(0, len(todo_b), 100):
                for b, m_b, n_b in Parallel(n_jobs=N_JOBS)(delayed(_one_boot)(Xr, Xf, gr, gf, b, *BI[b])
                                                           for b in todo_b[i:i + 100]):
                    done_b[b] = [m_b, n_b]
                wjson({str(k): v for k, v in done_b.items()}, prog_p)
                print(f"    bootstrap {pn} {len(done_b)}/{N_BOOT}  [{time.time()-t0:.0f}s]", flush=True)
            mb = np.array([done_b[b][0] for b in range(N_BOOT)]); nb = np.array([done_b[b][1] for b in range(N_BOOT)])
            ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
            pt = {k: point[pn][k] for k in ("matched", "null", "residual", "n_draws")}
            out[pn] = {"n_rev": len(R_), "n_fil": len(F_), "layer": L, **pt, "matched_ci": ci(mb),
                       "null_ci": ci(nb), "residual_ci": ci(mb - nb), "n_boot": N_BOOT,
                       "residual_ci_excludes_zero": bool(np.percentile(mb - nb, 2.5) > 0)}
            print(f"  table {pn}: {fmt(out[pn])}", flush=True)
        wjson(out, probe_file(ds, model_name, "table"))

    if "matched" in need:
        cells = defaultdict(lambda: ([], []))
        for i, e in enumerate(E):
            cells[(e["first_tok_id"], e["preceding_type"])][0 if e["arm"] == "revision" else 1].append(i)
        rng = np.random.RandomState(MATCH_SEED); mr, mf = [], []
        for k in sorted(cells, key=str):
            A, B = cells[k]; n = min(len(A), len(B))
            if n == 0: continue
            mr += [A[i] for i in rng.choice(len(A), n, replace=False)]
            mf += [B[i] for i in rng.choice(len(B), n, replace=False)]
        info = {"pairs": len(mr), "cells_matched": sum(1 for k in cells if min(map(len, cells[k])) > 0),
                "revision_unmatched": len(R_) - len(mr), "filler_unmatched": len(F_) - len(mf)}
        out = {"info": info}
        print(f"  matched on (first-token id, preceding type): {info}")
        for pn in ("marker+0", "marker-1"):
            if min(len(mr), len(mf)) < 20:
                out[pn] = {"skipped": "fewer than 20 pairs"}; continue
            t0 = time.time(); dr = paired_draws(X(mr, pn), X(mf, pn), gid[mr], gid[mf])
            out[pn] = {**summarize(dr), "draws": dr}
            print(f"    {pn}: {fmt(out[pn])}  [{time.time()-t0:.0f}s]", flush=True)
        wjson(out, probe_file(ds, model_name, "matched"))

    if "rep0" in need:
        wjson(rep_control(E, R_, F_, X, L), probe_file(ds, model_name, "rep0"))

    if "heldout" in need:
        nl = C["P0"].shape[1]
        def XY(sel, layer):
            rr = [i for i in R_ if sel is None or E[i]["pid"] in sel]; ff = [i for i in F_ if sel is None or E[i]["pid"] in sel]
            return (C["P0"][rr, layer].astype(np.float32), C["P0"][ff, layer].astype(np.float32), gid[rr], gid[ff])
        out = {}; t0 = time.time()
        out["profile_marker+0"] = [{"layer": l, **summarize(paired_draws(*XY(None, l), N_DRAWS_LAYER))} for l in range(nl)]
        print(f"  held-out, residual by layer at marker+0 ({N_DRAWS_LAYER} draws/layer) [{time.time()-t0:.0f}s]:\n     "
              + "  ".join(f"{p['layer']}:{p['residual']:+.3f}" for p in out["profile_marker+0"]), flush=True)
        pids = sorted({E[i]["pid"] for i in R_ + F_}); sh = pids[:]; random.Random(SPLIT_SEED).shuffle(sh)
        half = {"A": set(sh[:len(sh)//2]), "B": set(sh[len(sh)//2:])}
        for a, b in (("A", "B"), ("B", "A")):
            accs = [summarize(paired_draws(*XY(half[a], l), N_DRAWS_LAYER, matched_only=True))["matched"] for l in range(nl)]
            best = int(np.argmax(accs)); dr = paired_draws(*XY(half[b], best), N_DRAWS)
            out[f"select_on_{a}_evaluate_on_{b}"] = {"selected_layer": best, "fixed_layer": L,
                                                     "selection_matched_by_layer": accs, **summarize(dr)}
            print(f"  held-out: choose on {a} -> layer {best} (fixed: {L}); on {b}: {fmt(summarize(dr))}", flush=True)
        wjson(out, probe_file(ds, model_name, "heldout"))
    return True

def rep_control(E, R_, F_, X, L):
    """analyses/probe_surface_and_position.py part rep0 (the robustness checks' 1c
    joint model and B2 caliper-matched pairs), on these events at marker+0."""
    from sklearn.metrics import roc_auc_score
    from scipy.stats import mannwhitneyu
    t0 = time.time()
    ir2 = [i for i in R_ if E[i].get("repetition") is not None]; if2 = [i for i in F_ if E[i].get("repetition") is not None]
    Rr = np.array([E[i]["repetition"] for i in ir2]); Rf = np.array([E[i]["repetition"] for i in if2])
    Xr, Xf = X(ir2, "marker+0"), X(if2, "marker+0")
    Pr = [E[i]["pid"] for i in ir2]; Pf = [E[i]["pid"] for i in if2]
    def oof(XA, XB, gA, gB, seed):
        n = min(len(XA), len(XB)); rng = np.random.RandomState(seed)
        ia = rng.choice(len(XA), n, False); ib = rng.choice(len(XB), n, False)
        X_ = np.nan_to_num(np.vstack([XA[ia], XB[ib]]).astype(np.float32))
        y = np.array([1]*n + [0]*n); g = np.concatenate([gA[ia], gB[ib]])
        sc = np.full(len(y), np.nan); pipe = make_pipe(len(y), seed, X_.shape[1])
        for tr_, te_ in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X_, y, groups=g):
            pipe.fit(X_[tr_], y[tr_]); sc[te_] = pipe.predict_proba(X_[te_])[:, 1]
        return ia, ib, y, sc
    def ls_fit(Y, X_):
        b, *_ = np.linalg.lstsq(X_, Y, rcond=None); return b
    def cluster_boot(Y, X_, groups, nb=N_BOOT_JOINT, seed=8080):
        beta = ls_fit(Y, X_); rng = np.random.RandomState(seed); gi = defaultdict(list)
        for i, g in enumerate(groups): gi[g].append(i)
        arrs = [np.array(v) for v in gi.values()]; G = len(arrs)
        D = np.empty((nb, X_.shape[1]))
        for k in range(nb):
            idx = np.concatenate([arrs[j] for j in rng.randint(0, G, G)])
            D[k] = ls_fit(Y[idx], X_[idx])
        return beta, D, G
    def ci_p(col):
        lo, hi = np.percentile(col, [2.5, 97.5]); p = 2 * min((col <= 0).mean(), (col >= 0).mean())
        return float(lo), float(hi), float(min(1.0, max(p, 1.0 / len(col))))
    if min(len(ir2), len(if2)) < 20:
        return {"skipped": "fewer than 20 events with a repetition value in an arm"}
    joint = []
    for d in range(N_DRAWS_JOINT):
        seed = SEED + 10_000 + d
        ia, ib, y, sc = oof(Xr, Xf, np.arange(len(Xr)), np.arange(len(Xf)) + 10**7, seed)
        repv = np.concatenate([Rr[ia], Rf[ib]]); grp = [Pr[i] for i in ia] + [Pf[i] for i in ib]
        X_ = np.column_stack([np.ones(len(y)), sc - sc.mean(), repv - repv.mean()])
        beta, D, G = cluster_boot(y.astype(float), X_, grp)
        lo, hi, p = ci_p(D[:, 1]); lo2, hi2, p2 = ci_p(D[:, 2])
        joint.append({"draw": d, "n_per_arm": int(len(ia)), "clusters_problems": G,
                      "probe_beta": float(beta[1]), "probe_ci95": [lo, hi], "probe_p": p,
                      "rep_beta": float(beta[2]), "rep_ci95": [lo2, hi2], "rep_p": p2,
                      "probe_auc_oof": float(roc_auc_score(y, sc))})
    pb = np.array([j["probe_beta"] for j in joint])
    rep_auc = float(roc_auc_score(np.r_[np.ones(len(Rf)), np.zeros(len(Rr))], np.r_[Rf, Rr]))
    cal = {"found": False}
    tol = 0.5 * float(np.std(np.r_[Rr, Rf]) or 1.0)
    for _ in range(8):
        fs = np.argsort(Rf); fv = Rf[fs]; used = set(); pr_, pf_ = [], []
        for i in range(len(Rr)):
            j = int(np.searchsorted(fv, Rr[i])); best, bd = None, 1e18
            for k in range(max(0, j - 12), min(len(fs), j + 12)):
                if fs[k] in used: continue
                dd = abs(fv[k] - Rr[i])
                if dd < bd: best, bd = fs[k], dd
            if best is not None and bd <= tol:
                used.add(best); pr_.append(i); pf_.append(int(best))
        if len(pr_) >= 100:
            _, pbal = mannwhitneyu(Rr[pr_], Rf[pf_], alternative="two-sided")
            if pbal > 0.2:
                _, _, y, sc = oof(Xr[pr_], Xf[pf_], np.arange(len(pr_)), np.arange(len(pf_)) + 10**7, SEED)
                cal = {"found": True, "pairs": len(pr_), "balance_p": float(pbal), "caliper": float(tol),
                       "probe_auc_oof": float(roc_auc_score(y, sc))}
                break
        tol *= 0.6
    s = {"position": "marker+0", "layer": L, "n_rev": len(ir2), "n_fil": len(if2),
         "no_repetition_rev": len(R_) - len(ir2), "no_repetition_fil": len(F_) - len(if2),
         "repetition_auc_filler_vs_revision": rep_auc,
         "probe_beta_median_over_draws": float(np.median(pb)),
         "probe_beta_range_over_draws": [float(pb.min()), float(pb.max())],
         "draw0": joint[0], "caliper_matched": cal, "draws": joint}
    j0 = joint[0]
    print(f"  rep0 (marker+0, n {len(ir2)}/{len(if2)}): probe {j0['probe_beta']:+.3f} "
          f"[{j0['probe_ci95'][0]:+.3f}, {j0['probe_ci95'][1]:+.3f}] p={j0['probe_p']:.3g} | repetition "
          f"{j0['rep_beta']:+.3f} p={j0['rep_p']:.3g} | over draws {pb.min():+.3f}..{pb.max():+.3f}")
    print(f"       repetition AUC {rep_auc:.3f}; caliper-matched: {cal}  [{time.time()-t0:.0f}s]", flush=True)
    return s


# =============================================================================
# 7. pilot report and drop rule (plan 3.1)
# =============================================================================
def pilot_report(ds):
    pids = [p["problem_id"] for p in load_problems(ds)[:N_PILOT]]
    trs = [rjson(tr_path(ds, PILOT_MODEL, pid)) for pid in pids]
    lbs = [rjson(lb_path(ds, PILOT_MODEL, pid)) for pid in pids]
    if any(t is None for t in trs) or any(l is None for l in lbs):
        return None
    nt = [l for l in lbs if l.get("reason") != "truncated"]
    rev = [l.get("n_verified", 0) or 0 for l in lbs]
    ok = [bool(t["correct"]) and not t["truncated"] for t in trs]
    r = {"n": len(pids), "correct": sum(bool(t["correct"]) for t in trs),
         "accuracy": sum(bool(t["correct"]) for t in trs) / len(pids),
         "truncated": sum(bool(t["truncated"]) for t in trs),
         "truncation_rate": sum(bool(t["truncated"]) for t in trs) / len(pids),
         "candidates_per_nontruncated_trace": float(np.mean([l.get("n_candidates", 0) or 0 for l in nt])) if nt else 0.0,
         "verified_revisions_total": int(sum(rev)), "verified_revisions_per_trace": float(np.mean(rev)),
         "verified_revisions_in_correct_nontruncated": int(sum(v for v, o in zip(rev, ok) if o))}
    r["passes"] = r["correct"] >= DROP_MIN_CORRECT and r["verified_revisions_total"] >= DROP_MIN_REVISIONS
    return r

def print_pilot(rep):
    for ds, r in rep.items():
        if r is None: print(f"  {ds:<18} not complete"); continue
        print(f"  {ds:<18} correct {r['correct']}/{r['n']} ({r['accuracy']:.0%})  truncated {r['truncated']}  "
              f"candidates/trace {r['candidates_per_nontruncated_trace']:.1f}  verified revisions "
              f"{r['verified_revisions_total']} ({r['verified_revisions_per_trace']:.2f}/trace; "
              f"{r['verified_revisions_in_correct_nontruncated']} in correct non-truncated)  -> "
              f"{'KEPT' if r['passes'] else 'DROPPED'}")


# =============================================================================
# 8. phases
# =============================================================================
def show_first_pilot():
    d1 = rjson(DECISION1)
    if d1:
        print(f"  first pilot ({PILOT1_MODEL}, plan 3.1; on file, not used for the full run, "
              f"amendment 2026-11-11 B2; shipped parser):")
        print_pilot(d1["report"])

def phase_pilot():
    d = rjson(DECISION)
    if d:
        hdr(f"PILOT — second pilot ({PILOT_MODEL}) decision already recorded (not recomputed)")
        show_first_pilot(); print(f"  second pilot ({PILOT_MODEL}):"); print_pilot(d["report"])
        return d["kept"]
    hdr(f"PILOT — {PILOT_MODEL}, first {N_PILOT} questions per dataset")
    for ds in DATASETS: load_problems(ds)
    api = ThreadPoolExecutor(1); fut = {}
    for ds in DATASETS:
        gen_traces(ds, PILOT_MODEL, N_PILOT)
        fut[ds] = api.submit(label_model, ds, PILOT_MODEL, N_PILOT)
    for ds in DATASETS:
        try: fut[ds].result()
        except Exception as e: print(f"  labelling {ds} failed: {type(e).__name__}: {e}")
    api.shutdown()
    rep = {ds: pilot_report(ds) for ds in DATASETS}
    if any(v is None for v in rep.values()):
        print_pilot(rep); print("  pilot not complete; run again to finish it"); return None
    kept = [ds for ds in DATASETS if rep[ds]["passes"]]
    wjson({"report": rep, "kept": kept, "rule": f"drop if correct < {DROP_MIN_CORRECT} of {N_PILOT} "
           f"or verified revisions < {DROP_MIN_REVISIONS} (plan 3.1)", "decided": now(),
           "plan_sha256": PLAN_SHA256, "amendment_sha256": AMENDMENT_SHA256,
           "amendment2_sha256": AMENDMENT2_SHA256, "pilot_model": PILOT_MODEL}, DECISION)
    hdr(f"PILOT — decision (recorded once in {DECISION.name})")
    show_first_pilot(); print(f"  second pilot ({PILOT_MODEL}):"); print_pilot(rep)
    manifest_add({"stage": "pilot_decision", "kept": kept, "report": rep})
    return kept

def api_job(ds, m):
    a = label_model(ds, m, N_FULL)
    return a and fillers_model(ds, m)

def phase_full(kept):
    hdr(f"FULL RUN — {kept}, {N_FULL} questions, models in order {MODEL_ORDER}")
    jobs = [(ds, m) for m in MODEL_ORDER for ds in kept]
    api = ThreadPoolExecutor(1); fut, pending = {}, []
    def finish(k):
        try:
            ok = fut[k].result()
        except Exception as e:
            print(f"  GPT-4o work for {k} failed: {type(e).__name__}: {e}"); ok = False
        if ok and extract_model(*k):
            probe_model(*k, ["point"])
    for k in jobs:
        gen_traces(k[0], k[1], N_FULL)
        fut[k] = api.submit(api_job, *k); pending.append(k)
        for j in [j for j in pending if j != k and fut[j].done()]:
            finish(j); pending.remove(j)
    for j in pending: finish(j)
    api.shutdown(); free_model()

def phase_probe_rest(kept):
    hdr("PROBE — CIs, matched subsample, repetition control, held-out layer check (CPU)")
    for ds in kept:
        for m in MODEL_ORDER:
            if not probe_model(ds, m, ["point", "table", "matched", "rep0", "heldout"]):
                print(f"  {ds} / {m}: extraction not complete yet; skipped")


# =============================================================================
# 9. results so far (MODE = "results"; also printed at the end of a run)
# =============================================================================
def print_results():
    hdr("NEW DATASETS — RESULTS SO FAR")
    d = rjson(DECISION)
    show_first_pilot()
    print(f"  second pilot ({PILOT_MODEL}):" if d else f"  second pilot ({PILOT_MODEL}): no decision yet")
    if d: print_pilot(d["report"])
    kept = d["kept"] if d else DATASETS
    for ds in DATASETS:
        probs = rjson(root(ds) / "problems.json")
        if not probs: print(f"\n  {ds}: not started"); continue
        pids = [p["problem_id"] for p in probs["problems"]]
        print(f"\n  {ds}  ({'kept' if ds in kept else 'dropped'}; source {probs['source'].get('hf')})")
        for m in MODEL_ORDER:
            trs = [t for t in (rjson(tr_path(ds, m, pid)) for pid in pids) if t]
            if not trs: continue
            lbs = [l for l in (rjson(lb_path(ds, m, pid)) for pid in pids) if l]
            nrev = sum(l.get("n_verified", 0) or 0 for l in lbs)
            fil = rjson(root(ds) / "rejects" / f"{m}_confirmed_filler.json")
            nx = len(list(act_dir(ds, m).glob("*_meta.json"))) if act_dir(ds, m).exists() else 0
            print(f"    {m:<31}traces {len(trs)}/{len(pids)}  correct {sum(bool(t['correct']) for t in trs)}  "
                  f"truncated {sum(bool(t['truncated']) for t in trs)}  labelled {len(lbs)}  revisions {nrev}  "
                  f"fillers {('%d' % len(fil)) if fil is not None else '-'}  extracted problems {nx}")
        for m in MODEL_ORDER:
            pt = rjson(probe_file(ds, m, "point")); tb = rjson(probe_file(ds, m, "table"))
            if not pt: continue
            print(f"    probe {m:<31}layer {pt['layer']}  n {pt['n_rev']}/{pt['n_fil']}")
            for pn in ("marker+0", "marker-1"):
                s = (tb or {}).get(pn) or pt[pn]
                print(f"       {pn:<9} {fmt(s)}" + ("" if tb else "   (CIs pending)"))
            mt = rjson(probe_file(ds, m, "matched"))
            if mt:
                print(f"       matched (first token, preceding type) {mt['info']['pairs']} pairs: " +
                      "; ".join(f"{pn} {fmt(mt[pn])}" for pn in ("marker+0", "marker-1")))
            rp = rjson(probe_file(ds, m, "rep0"))
            if rp and not rp.get("skipped"):
                j0 = rp["draw0"]
                print(f"       repetition control: probe {j0['probe_beta']:+.3f} [{j0['probe_ci95'][0]:+.3f}, "
                      f"{j0['probe_ci95'][1]:+.3f}]  caliper-matched {rp['caliper_matched']}")
            ho = rjson(probe_file(ds, m, "heldout"))
            if ho:
                for k in ("select_on_A_evaluate_on_B", "select_on_B_evaluate_on_A"):
                    print(f"       held-out {k}: layer {ho[k]['selected_layer']} -> {fmt(ho[k])}")


def main():
    t0 = time.time()
    print(f"12_new_datasets: plan {PLAN_SHA256[:16]}..., amendments {AMENDMENT_SHA256[:16]}... and "
          f"{AMENDMENT2_SHA256[:16]}...;  "
          f"GPU: {has_gpu()};  OpenAI key: {'found' if openai_client() else 'not found'};  N_JOBS {N_JOBS}")
    if MODE == "results":
        print_results(); return
    kept = None
    if "pilot" in PHASES:
        kept = phase_pilot()
    else:
        d = rjson(DECISION); kept = d["kept"] if d else None
    if kept is None:
        print("\n  no pilot decision yet: the full run waits for it"); print_results(); return
    if not kept:
        print("\n  both datasets were dropped by the pilot rule; nothing more to run"); return
    if "full" in PHASES: phase_full(kept)
    if "probe_rest" in PHASES: phase_probe_rest(kept)
    free_model()
    print_results()
    print(f"\n  12_new_datasets finished this pass in {time.time()-t0:.0f}s; GPT-4o calls this pass: "
          f"{API_STATS['calls']} (errors {API_STATS['errors']})")

main()
