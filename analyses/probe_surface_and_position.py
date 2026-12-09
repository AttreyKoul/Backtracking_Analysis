# =============================================================================
# PROBE: SURFACE FORM OF THE MARKER, AND THE PROBE AT THE MARKER TOKEN  (CPU)
#
# Windows: the three Qwen models use activations/ and activations_filler/;
# DeepSeek-R1-Distill-Llama-8B uses the re-extraction
# (activations_reextract_2026_11/, activations_filler_reextract_2026_11/),
# i.e. the windows behind the probe table. Layers: the probe table's
# (peak_layer in the point-fix files). Probe pipeline: notebook 06's
# (StandardScaler -> PCA-50 fit in each training fold -> logistic regression,
# StratifiedGroupKFold(5) grouped on event, balanced draws, paired null).
#
# Positions are relative to the marker's TRUE first token, found by
# re-tokenizing the extractor's exact prompt + text with character offsets
# ("align"). "marker+0" = the token containing the marker's first character;
# "marker-1" = the token before it. Position o is taken from the stored ±30
# window, so an event is used at o only if that token lies inside its window.
#
# PARTS (each result saved as soon as it is computed; re-running resumes and
# skips what is done):
#   check     stored centre, 100 paired draws: must reproduce the probe table's
#             residual exactly (confirms sample, pipeline and layer)
#   surface   per arm: the marker's first token (id, token string, decoded
#             text), what precedes it (paragraph break / line break / sentence
#             end / comma or other punctuation / word / start of text), whether
#             the first token also contains text before the marker, and how
#             many tokens the marker spans
#   matched   probe at stored centre, marker-1, marker+0 on a subsample matched
#             1:1 on (exact first-token id, preceding type) within the model;
#             100 paired draws; sizes and unmatched counts
#   initial   the same three positions, only events whose marker is
#             sentence-initial (preceded by paragraph break, line break or
#             sentence end), revisions vs fillers; 100 paired draws
#   table     the probe table at marker+0 and marker-1: matched / null /
#             residual from 100 paired draws, 95 % CIs from notebook 06's
#             bootstrap (B = 2000, events resampled with replacement, both
#             probes refitted per replicate, seeds SEED + b)
#   heldout   the held-out layer check at marker+0 (residual at every layer;
#             choose the layer on half the problems by matched accuracy,
#             evaluate on the other half with 100 paired draws; both ways)
#   rep0      (ARR plan section 4) the repetition control of the robustness
#             checks (1c: arm ~ probe score + repetition, out-of-fold scores,
#             cluster bootstrap by problem; and the repetition-matched pairs,
#             caliper rule from the Qwen-7B analysis) with features at marker+0,
#             on the events of the marker+0 table
#   nomidword (ARR plan section 4) the marker+0 and marker-1 tables without
#             events whose marker is not at a word boundary (character before
#             or after the marker is a letter or digit); point estimates from
#             100 paired draws, beside the table's, to three decimals
#
# RUNNING IN PARALLEL. Results go to one file per model:
#   hand_labeling_export/probe_surface_position/{model}.json (+ _draws.json,
#   _events.json). Set MODELS to one model per Colab runtime to run them side
#   by side; nothing is shared between runs. Draws and bootstrap replicates
#   run on all CPU cores (N_JOBS); results do not depend on N_JOBS.
# =============================================================================
import gc, json, os, pickle, random, re, time, unicodedata
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

MODELS  = ["DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-1.5B",
           "DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-Qwen-14B"]
PARTS   = ["check", "surface", "matched", "initial", "table", "heldout", "rep0", "nomidword",
           "lead", "transfer", "geometry",     # EXPLORATORY, docs/EXPLORATORY_2026-11-27_*.md
           "state"]                            # EXPLORATORY, docs/EXPLORATORY_2026-11-28_probe_state.md
CENTER  = 30
SEED    = 42                 # the probe table's seed (paired draw d: SEED + 10000 + d; bootstrap b: SEED + b)
MAX_ITER = 2000
N_PCA   = 50
N_DRAWS = 100                # paired draws (the probe table's number)
N_BOOT  = 2000               # the probe table's bootstrap size (notebook 06)
N_DRAWS_LAYER = 10           # per layer, for the held-out profile and layer choice (as in the robustness checks)
SPLIT_SEED = 20261031        # held-out problem split (as in the robustness checks)
MATCH_SEED = 20261106        # which events are kept when a (token, preceding type) cell has more of one arm
N_DRAWS_JOINT = 10          # rep0: balanced draws for the joint model (as in the robustness checks, 1c)
N_BOOT_JOINT  = 2000        # rep0: cluster bootstrap by problem (as 1c)
N_JOBS  = int(os.environ.get("PROBE_N_JOBS", 0)) or max(1, os.cpu_count() or 1)
SENTENCE_INITIAL = ("paragraph break", "line break", "sentence end (. ? !)")
# EXPLORATORY 2026-11-27 (docs/EXPLORATORY_2026-11-27_probe_timing_transfer_geometry.md)
LEAD_OFFSETS = list(range(-25, 1))
N_DRAWS_LEAD = 20
LEAD_BOOT_OFFSETS = (-20, -10, -5)
N_BOOT_LEAD = 500
N_DRAWS_TRANSFER = 100
N_DRAWS_GEOM = 20
PCA_KS = (1, 2, 5, 10, 20)
EXPL_SEED = 20261127

DATA_ROOT = Path(os.environ.get("REVISION_DATA_ROOT", "/content/gdrive/MyDrive/llm_planning_study"))
if not DATA_ROOT.exists():
    from google.colab import drive; drive.mount("/content/gdrive")
LABELS, REJECTS, TRACES = DATA_ROOT / "labels", DATA_ROOT / "rejects", DATA_ROOT / "traces"
EXPORT = DATA_ROOT / "hand_labeling_export"
OUTDIR = EXPORT / "probe_surface_position"; OUTDIR.mkdir(parents=True, exist_ok=True)
CACHE  = Path(os.environ.get("PROBE_CACHE", "/content/probe_cache" if Path("/content").exists()
                             else str(DATA_ROOT.parent / "probe_cache"))) / "surface_position"
CACHE.mkdir(parents=True, exist_ok=True)
LLAMA = "DeepSeek-R1-Distill-Llama-8B"

def dirs_for(model):
    if model == LLAMA:
        return (DATA_ROOT / "activations_reextract_2026_11" / model,
                DATA_ROOT / "activations_filler_reextract_2026_11" / model,
                DATA_ROOT / "results_v3" / "task1_residual_pointfix_llama8b_reextract.json")
    return (DATA_ROOT / "activations" / model, DATA_ROOT / "activations_filler" / model,
            DATA_ROOT / "results_v3" / "task1_residual_pointfix.json")


def hdr(t): print(f"\n{'='*78}\n{t}\n{'='*78}", flush=True)

def _remount():
    try:
        from google.colab import drive; drive.mount("/content/gdrive", force_remount=True)
    except Exception:
        pass

def rjson(p, d=None):
    for _ in range(4):
        try:
            return json.load(open(p))
        except FileNotFoundError:
            return d
        except OSError as e:
            if e.errno in (107, 5, 103, 108):
                time.sleep(5); _remount(); continue
            return d
        except Exception:
            return d
    return d

def save(obj, p):
    tmp = Path(str(p) + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, p)


# =============================================================================
# probe — notebook 06's cv_accuracy and Part B's pairing (as in
# analyses/probe_robustness_checks.py), draws run in parallel
# =============================================================================
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from joblib import Parallel, delayed
import warnings; warnings.filterwarnings("ignore")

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


# =============================================================================
# text side — the extractor's prompt and text, the label / reject rows
# =============================================================================
def _clean_extractor(t):
    """clean_text from notebooks 02-05 (the text char_start and word_idx refer to)."""
    return t.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")

def extractor_text(tr):
    th = _clean_extractor(tr.get("think_content", "") or "")
    cl = _clean_extractor(tr.get("response_clean", "") or "")
    return th if th.strip() else cl

def build_prompt(tr, tok):
    """The extractors' prompt (R1 models: no system prompt)."""
    instr = ("Solve the following competition mathematics problem carefully. "
             "Show your reasoning step by step and verify your answer."
             if tr.get("difficulty") == "hard" else
             "Solve the following mathematics competition problem. Show your working step by step.")
    msgs = [{"role": "user", "content": f"{instr}\n\nProblem: {tr['problem']}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

_tr, _lb, _rj = {}, {}, {}
def trace(model, pid):
    k = (model, pid)
    if k not in _tr: _tr[k] = rjson(TRACES / model / f"{pid}.json")
    return _tr[k]
def labels_rows(model, pid):
    k = (model, pid)
    if k not in _lb:
        o = rjson(LABELS / model / f"{pid}.json")
        _lb[k] = [r for r in ((o or {}).get("revisions") or []) if r.get("verified", True)]
    return _lb[k]
def rejects_rows(model):
    if model not in _rj:
        by = defaultdict(list)
        for r in (rjson(REJECTS / f"{model}_confirmed_filler.json") or []):
            by[str(r.get("problem_id"))].append(r)
        _rj[model] = by
    return _rj[model]
def source_row(arm, model, pid, idx):
    rows = labels_rows(model, pid) if arm == "revision" else rejects_rows(model).get(str(pid), [])
    return rows[idx] if idx < len(rows) else None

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
def rep_at(txt, cs, ce, marker):
    if not txt or cs is None: return None
    cs = int(cs)
    if not (0 <= cs < len(txt)): return None
    mk = clean_lp(str(marker or "")).strip()
    if mk and txt[cs:cs + len(mk)].lower() != mk.lower(): return None
    if ce is None: ce = cs + max(len(mk), 1)
    b, a = extract_window(txt, cs, int(ce))
    return None if b is None else max_jaccard(b, a)
def analysis_text(tr):
    th = clean_lp((tr or {}).get("think_content") or "")
    cl = clean_lp((tr or {}).get("response_clean") or "")
    return th if th.strip() else cl
def repetition_of(arm, model, pid, row):
    """Repetition (max Jaccard), the robustness checks' B1/B2 code."""
    e = source_row(arm, model, pid, row); tr = trace(model, pid)
    if e is None or tr is None: return None
    mk = str(e.get("marker_phrase") or e.get("matched_text") or "")
    full = clean_lp(tr.get("full_response") or ""); an = extractor_text(tr)
    for txt in ((full, an) if arm == "revision" else (an, full)):
        r = rep_at(txt, e.get("char_start"), e.get("char_end"), mk)
        if r is not None: return r
    return None

def preceding_type(text, cs):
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

def extra_kind(s):
    if s == "": return "none"
    if s.strip(" ") == "": return "space(s) only"
    if s.strip(" \n\t") == "": return "whitespace incl. newline"
    return "punctuation or other text"


# =============================================================================
# events: align from metadata + traces (no activations), then one pass over
# the .npz files keeping the probe-table layer window and all layers at marker+0
# =============================================================================
def build_events(model, tok, rev_dir, fil_dir):
    ev = []
    stats = Counter()
    enc_cache = {}
    for arm, d, key in (("revision", rev_dir, "revision_meta"), ("filler", fil_dir, "filler_meta")):
        for p in sorted(d.glob("*.npz")):                       # the probe table's load order
            meta = rjson(Path(str(p)[:-4] + "_meta.json"), {}) or {}
            for i, row in enumerate(meta.get(key) or []):
                e = {"arm": arm, "pid": p.stem, "file": p.name, "row": i,
                     "token_idx": row.get("token_idx"), "marker_win": None}
                ev.append(e)
                src = source_row(arm, model, p.stem, i); tr = trace(model, p.stem)
                if src is None or tr is None or e["token_idx"] is None:
                    stats[f"{arm}: no source row / trace / token_idx"] += 1; continue
                text = extractor_text(tr); cs = src.get("char_start")
                mk = clean_lp(str(src.get("matched_text") or src.get("marker_phrase") or "")).strip()
                if cs is None or not mk or text[int(cs):int(cs) + len(mk)].lower() != mk.lower():
                    stats[f"{arm}: marker not at the stored offset"] += 1; continue
                if p.stem not in enc_cache:
                    prompt = build_prompt(tr, tok)
                    enc = tok(prompt + text, return_offsets_mapping=True)
                    enc_cache = {p.stem: (len(prompt), list(enc["offset_mapping"]), list(enc["input_ids"]),
                                          len(tok(prompt)["input_ids"]), prompt + text)}
                plen_c, offs, ids, plen, full_s = enc_cache[p.stem]
                pos = plen_c + int(cs)
                t = next((k for k, (a, b) in enumerate(offs) if a <= pos < b and b > a), None)
                if t is None:
                    stats[f"{arm}: no token covers the marker"] += 1; continue
                # the extractor's own centre must be the stored one (alignment check)
                widx = src.get("revision_word_idx") if arm == "revision" else src.get("word_idx")
                if widx is not None:
                    pref = " ".join(text.split()[:int(widx)])
                    t_ex = plen + len(tok(pref, add_special_tokens=False)["input_ids"])
                    t_ex = max(CENTER, min(t_ex, len(ids) - CENTER - 1))
                    stats[f"{arm}: extractor centre recomputed {'==' if t_ex == int(e['token_idx']) else '!='} stored"] += 1
                end = pos + len(mk)
                e.update({
                    "marker_win": t - int(e["token_idx"]) + CENTER,
                    "marker": mk,
                    "first_tok_id": int(ids[t]),
                    "first_tok_str": tok.convert_ids_to_tokens(int(ids[t])),
                    "first_tok_text": tok.decode([int(ids[t])]),
                    "first_tok_starts_before_marker": bool(offs[t][0] < pos),
                    "first_tok_extra_text": full_s[offs[t][0]:pos] if offs[t][0] < pos else "",
                    "n_marker_tokens": int(sum(1 for (a, b) in offs if b > a and a < end and b > pos)),
                    "preceding_type": preceding_type(text, int(cs)),
                    "word_boundary": (not (int(cs) > 0 and text[int(cs) - 1].isalnum())
                                      and not (int(cs) + len(mk) < len(text) and text[int(cs) + len(mk)].isalnum())),
                    "preceding_char": repr(text[:int(cs)].rstrip(" \t")[-1:]) if text[:int(cs)].rstrip(" \t") else "''",
                })
                stats[f"{arm}: located"] += 1
    return ev, dict(stats)

_LP = {"Ġ": " ", "Ċ": "\n", "Ģ": "\n", "▁": " ", "ĉ": "\t"}
def clean_lp(t):
    s = t or ""
    for k, v in _LP.items(): s = s.replace(k, v)
    return s

def load_npz_key(path, key):
    for attempt in range(5):
        try:
            with np.load(path) as z:
                return z[key] if key in z.files else None
        except OSError as e:
            if getattr(e, "errno", None) in (107, 5, 103, 108) or "zip" in str(e).lower():
                print(f"    Drive read failed on {path.name}, retry {attempt+1}/5", flush=True)
                time.sleep(10 * (attempt + 1)); _remount(); continue
            raise
        except Exception as e:
            if "zip" in str(e).lower():
                print(f"    Drive read failed on {path.name}, retry {attempt+1}/5", flush=True)
                time.sleep(10 * (attempt + 1)); _remount(); continue
            raise
    raise RuntimeError(f"could not read {path} after 5 tries")

def build_cache(model, L, rev_dir, fil_dir, tok):
    cp = CACHE / f"{model}_v2.pkl"     # v2: events carry word_boundary
    C = pickle.load(open(cp, "rb")) if cp.exists() else None
    if C is None:
        t0 = time.time()
        ev, astats = build_events(model, tok, rev_dir, fil_dir)
        C = {"events": ev, "align_stats": astats, "done_files": [], "L": L}
        print(f"  align: {astats}  [{time.time()-t0:.0f}s]", flush=True)
        pickle.dump(C, open(cp, "wb"), protocol=4)
    by_file = defaultdict(list)
    for e in C["events"]:
        by_file[(e["arm"], e["file"])].append(e)
    done = set(map(tuple, C["done_files"])); t0 = time.time(); k = 0
    for (arm, fname), evs in by_file.items():
        if (arm, fname) in done: continue
        d, key = (rev_dir, "revision_windows") if arm == "revision" else (fil_dir, "filler_windows")
        W = load_npz_key(d / fname, key)
        for e in evs:
            if W is None or e["row"] >= W.shape[0]:
                e["missing_window"] = True; continue
            e["window"] = W[e["row"], L, :, :].astype(np.float16)
            mw = e.get("marker_win")
            e["pos0_all"] = (W[e["row"], :, mw, :].astype(np.float16)
                             if mw is not None and 0 <= mw < W.shape[2] else None)
        del W
        C["done_files"].append([arm, fname]); k += 1
        if k % 10 == 0:
            pickle.dump(C, open(cp, "wb"), protocol=4)
            print(f"    {model[-10:]} {k}/{len(by_file) - len(done)} files, {time.time()-t0:.0f}s", flush=True)
    pickle.dump(C, open(cp, "wb"), protocol=4)
    gc.collect()
    return C


# =============================================================================
# run
# =============================================================================
from transformers import AutoTokenizer

for model in MODELS:
    rev_dir, fil_dir, pf_path = dirs_for(model)
    pf = rjson(pf_path, {}) or {}
    if model not in pf:
        print(f"\n{model}: no probe-table layer in {pf_path.name}; skipped"); continue
    L = int(pf[model]["peak_layer"])
    OUT = OUTDIR / f"{model}.json"; DRW_P = OUTDIR / f"{model}_draws.json"; EV_P = OUTDIR / f"{model}_events.json"
    RES = rjson(OUT, {}) or {}; DRW = rjson(DRW_P, {}) or {}
    def put(part, key, value, draws=None):
        RES.setdefault(part, {})[key] = value
        if draws is not None: DRW.setdefault(part, {})[key] = draws
        save(RES, OUT); save(DRW, DRW_P)
    def have(part, key): return key in RES.get(part, {})
    EXPECT = {"check": ["stored_centre"], "surface": ["summary"], "rep0": ["joint"],
              "nomidword": ["marker+0", "marker-1"],
              "matched": ["stored_centre", "marker-1", "marker+0"],
              "initial": ["stored_centre", "marker-1", "marker+0"],
              "table": ["marker+0", "marker-1"],
              "heldout": ["profile_marker+0", "select_on_A_evaluate_on_B", "select_on_B_evaluate_on_A"],
              "lead": ["profile", "bootstrap"], "transfer": ["difficulty", "subject"],
              "geometry": ["pca_k", "mean_difference", "direction_stability"],
              "state": ["marker-25", "marker+0"]}
    todo = [(pt, k) for pt in PARTS for k in EXPECT[pt] if not have(pt, k)]
    hdr(f"{model}   layer {L}   windows: {rev_dir.parent.name}, {fil_dir.parent.name}")
    if not todo:
        print("  every result for this model is already saved; skipped (nothing is loaded or recomputed)")
        continue
    print(f"  {len(todo)} results still to compute: {', '.join(sorted({p for p, _ in todo}))};  N_JOBS = {N_JOBS}")
    tok = AutoTokenizer.from_pretrained(f"deepseek-ai/{model}", trust_remote_code=True)
    C = build_cache(model, L, rev_dir, fil_dir, tok)
    E = [e for e in C["events"] if not e.get("missing_window")]
    R_ = [e for e in E if e["arm"] == "revision"]; F_ = [e for e in E if e["arm"] == "filler"]
    gid = {id(e): (i if e["arm"] == "revision" else i + 10**7)
           for i, e in enumerate(R_)} | {id(e): i + 10**7 for i, e in enumerate(F_)}
    print(f"  events: {len(R_)} revision / {len(F_)} filler;  align: {C['align_stats']}")
    save([{k: v for k, v in e.items() if k not in ("window", "pos0_all")} for e in E], EV_P)

    def feats(evs, posname):
        if posname == "stored_centre":
            return np.array([e["window"][CENTER] for e in evs], np.float32)
        o = int(posname.replace("marker", ""))
        return np.array([e["window"][e["marker_win"] + o] for e in evs], np.float32)
    def ok_at(e, posname):
        if posname == "stored_centre": return True
        o = int(posname.replace("marker", ""))
        return e.get("marker_win") is not None and 0 <= e["marker_win"] + o < e["window"].shape[0]
    def run_probe(revs, fils, posname, n_draws=N_DRAWS):
        Xr, Xf = feats(revs, posname), feats(fils, posname)
        gr = np.array([gid[id(e)] for e in revs]); gf = np.array([gid[id(e)] for e in fils])
        return paired_draws(Xr, Xf, gr, gf, n_draws), Xr, Xf, gr, gf

    # ---- check: the stored centre must reproduce the probe table -------------
    if "check" in PARTS and not have("check", "stored_centre"):
        t0 = time.time()
        dr, *_ = run_probe(R_, F_, "stored_centre", int(pf[model].get("n_pt_draws", N_DRAWS)))
        s = summarize(dr); s["probe_table_residual"] = pf[model].get("residual_paired")
        s["difference"] = float(s["probe_table_residual"] - s["residual"])
        s["reproduces"] = bool(abs(s["difference"]) < 1e-4)
        put("check", "stored_centre", s, dr)
        print(f"  check  stored centre {fmt(s)}  [{time.time()-t0:.0f}s]")
        print(f"         probe table residual {s['probe_table_residual']:+.6f}: reproduces {s['reproduces']} "
              f"(difference {s['difference']:+.2e})", flush=True)

    # ---- surface form ----------------------------------------------------------
    if "surface" in PARTS and not have("surface", "summary"):
        summ = {}
        for arm, evs in (("revision", R_), ("filler", F_)):
            loc = [e for e in evs if e.get("first_tok_id") is not None]
            n = len(loc)
            tokc = Counter((e["first_tok_id"], e["first_tok_str"], e["first_tok_text"]) for e in loc)
            prev = Counter(e["preceding_type"] for e in loc)
            summ[arm] = {
                "n_events": len(evs), "n_located": n,
                "n_distinct_first_tokens": len(tokc),
                "first_tokens_top20": [{"id": i, "token": s, "text": repr(t), "n": c, "share": c / n}
                                       for (i, s, t), c in tokc.most_common(20)],
                "preceding_type": {k: {"n": v, "share": v / n} for k, v in prev.most_common()},
                "preceding_char_top12": Counter(e["preceding_char"] for e in loc).most_common(12),
                "first_token_starts_before_marker": {k: {"n": v, "share": v / n} for k, v in
                                                     Counter(extra_kind(e["first_tok_extra_text"]) for e in loc).most_common()},
                "first_token_extra_text_top10": Counter(repr(e["first_tok_extra_text"]) for e in loc).most_common(10),
                "n_marker_tokens": dict(sorted(Counter(e["n_marker_tokens"] for e in loc).items())),
                "marker_in_window_at_0": sum(1 for e in loc if ok_at(e, "marker+0")),
                "marker_in_window_at_-1": sum(1 for e in loc if ok_at(e, "marker-1")),
            }
        put("surface", "summary", summ)
        for arm in ("revision", "filler"):
            s = summ[arm]
            print(f"\n  surface, {arm}: {s['n_located']}/{s['n_events']} located, "
                  f"{s['n_distinct_first_tokens']} distinct first tokens")
            print("    first token (id, token, text, share): " + "; ".join(
                f"{t['id']} {t['token']} {t['text']} {t['share']:.1%}" for t in s["first_tokens_top20"][:10]))
            print("    preceded by: " + "; ".join(f"{k} {v['share']:.1%}" for k, v in s["preceding_type"].items()))
            print("    first token also contains text before the marker: " + "; ".join(
                f"{k} {v['share']:.1%}" for k, v in s["first_token_starts_before_marker"].items()))
            print(f"    tokens per marker: {s['n_marker_tokens']}")

    # ---- matched on surface form -----------------------------------------------
    POS3 = ["stored_centre", "marker-1", "marker+0"]
    if "matched" in PARTS and any(not have("matched", k) for k in POS3):
        usable = [e for e in E if e.get("first_tok_id") is not None and all(ok_at(e, p) for p in POS3)]
        cells = defaultdict(lambda: ([], []))
        for e in usable:
            cells[(e["first_tok_id"], e["preceding_type"])][0 if e["arm"] == "revision" else 1].append(e)
        rng = np.random.RandomState(MATCH_SEED); mr, mf = [], []
        for k in sorted(cells, key=str):
            A, B = cells[k]; n = min(len(A), len(B))
            if n == 0: continue
            mr += [A[i] for i in rng.choice(len(A), n, replace=False)]
            mf += [B[i] for i in rng.choice(len(B), n, replace=False)]
        info = {"pairs": len(mr), "cells_matched": sum(1 for k in cells if min(map(len, cells[k])) > 0),
                "revision_usable": sum(1 for e in usable if e["arm"] == "revision"),
                "filler_usable": sum(1 for e in usable if e["arm"] == "filler"),
                "revision_unmatched": sum(1 for e in usable if e["arm"] == "revision") - len(mr),
                "filler_unmatched": sum(1 for e in usable if e["arm"] == "filler") - len(mf),
                "revision_not_usable": len(R_) - sum(1 for e in usable if e["arm"] == "revision"),
                "filler_not_usable": len(F_) - sum(1 for e in usable if e["arm"] == "filler")}
        print(f"\n  matched on (first-token id, preceding type): {info}")
        for pn in POS3:
            if have("matched", pn): continue
            t0 = time.time(); dr, *_ = run_probe(mr, mf, pn)
            s = {**info, **summarize(dr)}; put("matched", pn, s, dr)
            print(f"    {pn:<14} {fmt(s)}  [{time.time()-t0:.0f}s]", flush=True)

    # ---- sentence-initial markers only -----------------------------------------
    if "initial" in PARTS and any(not have("initial", k) for k in POS3):
        ir = [e for e in R_ if e.get("preceding_type") in SENTENCE_INITIAL and all(ok_at(e, p) for p in POS3)]
        if_ = [e for e in F_ if e.get("preceding_type") in SENTENCE_INITIAL and all(ok_at(e, p) for p in POS3)]
        info = {"n_rev": len(ir), "n_fil": len(if_), "types": list(SENTENCE_INITIAL)}
        print(f"\n  sentence-initial markers only: {len(ir)} revision / {len(if_)} filler")
        for pn in POS3:
            if have("initial", pn): continue
            if min(len(ir), len(if_)) < 20:
                put("initial", pn, {**info, "skipped": "fewer than 20 events in an arm"}); continue
            t0 = time.time(); dr, *_ = run_probe(ir, if_, pn)
            s = {**info, **summarize(dr)}; put("initial", pn, s, dr)
            print(f"    {pn:<14} {fmt(s)}  [{time.time()-t0:.0f}s]", flush=True)

    # ---- the probe table at marker+0 and marker-1 ------------------------------
    for pn in ("marker+0", "marker-1"):
        if "table" not in PARTS or have("table", pn): continue
        ir = [e for e in R_ if ok_at(e, pn)]; if_ = [e for e in F_ if ok_at(e, pn)]
        t0 = time.time()
        dr, Xr, Xf, gr, gf = run_probe(ir, if_, pn)
        point = summarize(dr)
        print(f"\n  table {pn}: n {len(ir)}/{len(if_)} (excluded: marker token outside the window or not "
              f"located: {len(R_)-len(ir)} revision, {len(F_)-len(if_)} filler)")
        print(f"    point estimates (100 paired draws): {fmt(point)}  [{time.time()-t0:.0f}s]", flush=True)
        prog_p = OUTDIR / f"{model}_bootstrap_{pn}.json"
        prog = rjson(prog_p, {}) or {}
        done_b = {int(k): v for k, v in prog.items()}
        BOOT_IDX = boot_indices(len(Xr), len(Xf), N_BOOT)
        todo_b = [b for b in range(N_BOOT) if b not in done_b]
        t0 = time.time()
        for i in range(0, len(todo_b), 100):
            chunk = todo_b[i:i + 100]
            for b, m_b, n_b in Parallel(n_jobs=N_JOBS)(delayed(_one_boot)(Xr, Xf, gr, gf, b, *BOOT_IDX[b])
                                                       for b in chunk):
                done_b[b] = [m_b, n_b]
            save({str(k): v for k, v in done_b.items()}, prog_p)
            print(f"      bootstrap {len(done_b)}/{N_BOOT}  [{time.time()-t0:.0f}s]", flush=True)
        mb = np.array([done_b[b][0] for b in range(N_BOOT)]); nb = np.array([done_b[b][1] for b in range(N_BOOT)])
        ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        s = {"n_rev": len(ir), "n_fil": len(if_), "excluded_rev": len(R_) - len(ir), "excluded_fil": len(F_) - len(if_),
             "layer": L, **point, "matched_ci": ci(mb), "null_ci": ci(nb), "residual_ci": ci(mb - nb),
             "n_boot": N_BOOT, "residual_ci_excludes_zero": bool(np.percentile(mb - nb, 2.5) > 0)}
        put("table", pn, s, {"paired_draws": dr})
        print(f"    {pn}: {fmt(s)}", flush=True)
        BOOT_IDX = None

    # ---- held-out layer check at marker+0 -----------------------------------------
    if "heldout" in PARTS and any(not have("heldout", k) for k in EXPECT["heldout"]):
        H = [e for e in E if e.get("pos0_all") is not None]
        Hr = [e for e in H if e["arm"] == "revision"]; Hf = [e for e in H if e["arm"] == "filler"]
        nl = Hr[0]["pos0_all"].shape[0]
        def XY(sel, layer):
            rr = [e for e in Hr if sel is None or e["pid"] in sel]; ff = [e for e in Hf if sel is None or e["pid"] in sel]
            return (np.array([e["pos0_all"][layer] for e in rr], np.float32),
                    np.array([e["pos0_all"][layer] for e in ff], np.float32),
                    np.array([gid[id(e)] for e in rr]), np.array([gid[id(e)] for e in ff]))
        if not have("heldout", "profile_marker+0"):
            t0 = time.time()
            prof = [{"layer": l, **summarize(paired_draws(*XY(None, l), N_DRAWS_LAYER))} for l in range(nl)]
            put("heldout", "profile_marker+0", {"n_rev": len(Hr), "n_fil": len(Hf), "profile": prof})
            print(f"\n  held-out, residual by layer at marker+0 ({N_DRAWS_LAYER} draws/layer, n {len(Hr)}/{len(Hf)}) "
                  f"[{time.time()-t0:.0f}s]:\n     " + "  ".join(f"{p['layer']}:{p['residual']:+.3f}" for p in prof))
        pids = sorted({e["pid"] for e in H}); sh = pids[:]; random.Random(SPLIT_SEED).shuffle(sh)
        half = {"A": set(sh[:len(sh)//2]), "B": set(sh[len(sh)//2:])}
        for a, b in (("A", "B"), ("B", "A")):
            key = f"select_on_{a}_evaluate_on_{b}"
            if have("heldout", key): continue
            t0 = time.time()
            accs = [summarize(paired_draws(*XY(half[a], l), N_DRAWS_LAYER, matched_only=True))["matched"] for l in range(nl)]
            best = int(np.argmax(accs)); dr = paired_draws(*XY(half[b], best), N_DRAWS)
            s = {"selected_layer": best, "probe_table_layer": L, "selection_matched_by_layer": accs, **summarize(dr)}
            put("heldout", key, s, dr)
            print(f"  held-out at marker+0: choose on {a} -> layer {best} (table: {L}); on {b}: {fmt(s)}  "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    # ---- rep0: repetition control at marker+0 (ARR plan 4) ---------------------
    if "rep0" in PARTS and not have("rep0", "joint"):
        from sklearn.metrics import roc_auc_score
        from scipy.stats import mannwhitneyu
        t0 = time.time()
        ir = [e for e in R_ if ok_at(e, "marker+0")]; if_ = [e for e in F_ if ok_at(e, "marker+0")]
        rr = [repetition_of("revision", model, e["pid"], e["row"]) for e in ir]
        rf = [repetition_of("filler", model, e["pid"], e["row"]) for e in if_]
        ir2 = [e for e, v in zip(ir, rr) if v is not None]; if2 = [e for e, v in zip(if_, rf) if v is not None]
        Rr = np.array([v for v in rr if v is not None]); Rf = np.array([v for v in rf if v is not None])
        Xr, Xf = feats(ir2, "marker+0"), feats(if2, "marker+0")
        Pr = [e["pid"] for e in ir2]; Pf = [e["pid"] for e in if2]
        def oof(XA, XB, gA, gB, seed):
            n = min(len(XA), len(XB)); rng = np.random.RandomState(seed)
            ia = rng.choice(len(XA), n, False); ib = rng.choice(len(XB), n, False)
            X = np.nan_to_num(np.vstack([XA[ia], XB[ib]]).astype(np.float32))
            y = np.array([1]*n + [0]*n); g = np.concatenate([gA[ia], gB[ib]])
            sc = np.full(len(y), np.nan); pipe = make_pipe(len(y), seed, X.shape[1])
            for tr_, te_ in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups=g):
                pipe.fit(X[tr_], y[tr_]); sc[te_] = pipe.predict_proba(X[te_])[:, 1]
            return ia, ib, y, sc
        def ls_fit(Y, X):
            b, *_ = np.linalg.lstsq(X, Y, rcond=None); return b
        def cluster_boot(Y, X, groups, nb=N_BOOT_JOINT, seed=8080):
            beta = ls_fit(Y, X); rng = np.random.RandomState(seed); gi = defaultdict(list)
            for i, g in enumerate(groups): gi[g].append(i)
            arrs = [np.array(v) for v in gi.values()]; G = len(arrs)
            D = np.empty((nb, X.shape[1]))
            for k in range(nb):
                idx = np.concatenate([arrs[j] for j in rng.randint(0, G, G)])
                D[k] = ls_fit(Y[idx], X[idx])
            return beta, D, G
        def ci_p(col):
            lo, hi = np.percentile(col, [2.5, 97.5]); p = 2 * min((col <= 0).mean(), (col >= 0).mean())
            return float(lo), float(hi), float(min(1.0, max(p, 1.0 / len(col))))
        joint = []
        for d in range(N_DRAWS_JOINT):
            seed = SEED + 10_000 + d
            ia, ib, y, sc = oof(Xr, Xf, np.arange(len(Xr)), np.arange(len(Xf)) + 10**7, seed)
            repv = np.concatenate([Rr[ia], Rf[ib]]); grp = [Pr[i] for i in ia] + [Pf[i] for i in ib]
            X = np.column_stack([np.ones(len(y)), sc - sc.mean(), repv - repv.mean()])
            beta, D, G = cluster_boot(y.astype(float), X, grp)
            lo, hi, p = ci_p(D[:, 1]); lo2, hi2, p2 = ci_p(D[:, 2])
            joint.append({"draw": d, "n_per_arm": int(len(ia)), "clusters_problems": G,
                          "probe_beta": float(beta[1]), "probe_ci95": [lo, hi], "probe_p": p,
                          "rep_beta": float(beta[2]), "rep_ci95": [lo2, hi2], "rep_p": p2,
                          "probe_auc_oof": float(roc_auc_score(y, sc))})
        pb = np.array([j["probe_beta"] for j in joint])
        rep_auc = float(roc_auc_score(np.r_[np.ones(len(Rf)), np.zeros(len(Rr))], np.r_[Rf, Rr]))
        cal = {"found": False}      # the robustness checks' (B2) caliper rule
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
             "no_repetition_rev": len(ir) - len(ir2), "no_repetition_fil": len(if_) - len(if2),
             "repetition_auc_filler_vs_revision": rep_auc,
             "probe_beta_median_over_draws": float(np.median(pb)),
             "probe_beta_range_over_draws": [float(pb.min()), float(pb.max())],
             "draw0": joint[0], "caliper_matched": cal}
        put("rep0", "joint", s, joint)
        j0 = joint[0]
        print(f"\n  rep0 (marker+0, n {len(ir2)}/{len(if2)}): probe {j0['probe_beta']:+.3f} "
              f"[{j0['probe_ci95'][0]:+.3f}, {j0['probe_ci95'][1]:+.3f}] p={j0['probe_p']:.3g} | repetition "
              f"{j0['rep_beta']:+.3f} p={j0['rep_p']:.3g} | {j0['clusters_problems']} problems | over draws "
              f"{pb.min():+.3f}..{pb.max():+.3f}")
        print(f"       repetition AUC {rep_auc:.3f}; caliper-matched: {cal}  [{time.time()-t0:.0f}s]", flush=True)

    # ---- nomidword: tables without mid-word markers (ARR plan 4) ---------------
    for pn in ("marker+0", "marker-1"):
        if "nomidword" not in PARTS or have("nomidword", pn): continue
        ir = [e for e in R_ if ok_at(e, pn) and e.get("word_boundary", True)]
        if_ = [e for e in F_ if ok_at(e, pn) and e.get("word_boundary", True)]
        n_mid = (sum(1 for e in R_ if ok_at(e, pn) and not e.get("word_boundary", True)),
                 sum(1 for e in F_ if ok_at(e, pn) and not e.get("word_boundary", True)))
        t0 = time.time(); dr, *_ = run_probe(ir, if_, pn); s = summarize(dr)
        ref = RES.get("table", {}).get(pn)
        s.update({"n_rev": len(ir), "n_fil": len(if_), "midword_removed_rev": n_mid[0], "midword_removed_fil": n_mid[1],
                  "table_point": ({k: ref[k] for k in ("matched", "null", "residual")} if ref else None)})
        if ref:
            s["unchanged_at_3_decimals"] = all(round(s[k], 3) == round(ref[k], 3) for k in ("matched", "null", "residual"))
        put("nomidword", pn, s, dr)
        print(f"\n  nomidword {pn}: removed {n_mid[0]} revision / {n_mid[1]} filler mid-word events; {fmt(s)}"
              + (f"\n     table: matched {ref['matched']:.4f} null {ref['null']:.4f} residual {ref['residual']:+.4f}"
                 f"  -> unchanged at 3 decimals: {s['unchanged_at_3_decimals']}" if ref else "")
              + f"  [{time.time()-t0:.0f}s]", flush=True)
    # =====================================================================
    # EXPLORATORY 2026-11-27: lead (timing), transfer, geometry
    # =====================================================================
    # ---- lead: residual at offsets -25..0, one fixed set of events ---------------
    if "lead" in PARTS and any(not have("lead", k) for k in EXPECT["lead"]):
        names = [f"marker{o:+d}" if o else "marker+0" for o in LEAD_OFFSETS]
        lr = [e for e in R_ if all(ok_at(e, n) for n in names)]; lf = [e for e in F_ if all(ok_at(e, n) for n in names)]
        if not have("lead", "profile"):
            prof = []; t0 = time.time()
            for o, n in zip(LEAD_OFFSETS, names):
                dr, *_ = run_probe(lr, lf, n, N_DRAWS_LEAD); s = summarize(dr); s["offset"] = o; prof.append(s)
            put("lead", "profile", {"n_rev": len(lr), "n_fil": len(lf), "n_draws": N_DRAWS_LEAD, "profile": prof,
                                    "excluded_rev": len(R_) - len(lr), "excluded_fil": len(F_) - len(lf)})
            print(f"\n  lead (EXPLORATORY): same {len(lr)}/{len(lf)} events at every offset "
                  f"({len(R_) - len(lr)}/{len(F_) - len(lf)} without the full range)  [{time.time()-t0:.0f}s]")
            print("     " + "  ".join(f"{p['offset']}:{p['residual']:+.3f}" for p in prof), flush=True)
        if not have("lead", "bootstrap"):
            out = {}
            for o in LEAD_BOOT_OFFSETS:
                n = f"marker{o:+d}"; t0 = time.time()
                _, Xr, Xf, gr, gf = run_probe(lr, lf, n, 1)
                BI = boot_indices(len(Xr), len(Xf), N_BOOT_LEAD)
                bs = Parallel(n_jobs=N_JOBS)(delayed(_one_boot)(Xr, Xf, gr, gf, b, *BI[b]) for b in range(N_BOOT_LEAD))
                mb = np.array([x[1] for x in bs]); nb = np.array([x[2] for x in bs]); r = mb - nb
                out[n] = {"residual_ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                          "matched_ci": [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))], "n_boot": N_BOOT_LEAD}
                print(f"     {n}: residual 95% CI [{out[n]['residual_ci'][0]:+.3f}, {out[n]['residual_ci'][1]:+.3f}]"
                      f"  (B = {N_BOOT_LEAD})  [{time.time()-t0:.0f}s]", flush=True)
            put("lead", "bootstrap", out)

    # ---- transfer: train on one group of problems, test on another ----------------
    def _transfer_draw(XAr, XAf, XBr, XBf, d):
        seed = SEED + 10_000 + d; rng = np.random.RandomState(seed)
        def bal(Xp, Xn):
            n = min(len(Xp), len(Xn)); ip = rng.choice(len(Xp), n, False); i_n = rng.choice(len(Xn), n, False)
            return np.nan_to_num(np.vstack([Xp[ip], Xn[i_n]]).astype(np.float32)), np.array([1]*n + [0]*n)
        XA, yA = bal(XAr, XAf); XB, yB = bal(XBr, XBf)
        pipe = make_pipe(len(yA), seed, XA.shape[1]); pipe.fit(XA, yA)
        acc = float((pipe.predict(XB) == yB).mean())
        pa = rng.permutation(len(XAf)); pb = rng.permutation(len(XBf)); ha, hb = len(pa) // 2, len(pb) // 2
        XA0, yA0 = bal(XAf[pa[:ha]], XAf[pa[ha:2*ha]]); XB0, yB0 = bal(XBf[pb[:hb]], XBf[pb[hb:2*hb]])
        p0 = make_pipe(len(yA0), seed, XA0.shape[1]); p0.fit(XA0, yA0)
        return acc, float((p0.predict(XB0) == yB0).mean())
    if "transfer" in PARTS and any(not have("transfer", k) for k in EXPECT["transfer"]):
        meta = {}
        for e in R_ + F_:
            if e["pid"] not in meta:
                tr = trace(model, e["pid"]) or {}
                meta[e["pid"]] = (tr.get("difficulty"), tr.get("subject"))
        subs = sorted({v[1] for v in meta.values() if v[1]}); sh = subs[:]; random.Random(EXPL_SEED).shuffle(sh)
        halfS = {"A": set(sh[:len(sh) // 2]), "B": set(sh[len(sh) // 2:])}
        splits = {"difficulty": (lambda e: meta[e["pid"]][0] == "medium", lambda e: meta[e["pid"]][0] == "hard",
                                 "medium", "hard"),
                  "subject": (lambda e: meta[e["pid"]][1] in halfS["A"], lambda e: meta[e["pid"]][1] in halfS["B"],
                              "subjects A", "subjects B")}
        pn = "marker+0"
        for name, (inA, inB, la, lb) in splits.items():
            if have("transfer", name): continue
            t0 = time.time()
            G = {g: ([e for e in R_ if f(e) and ok_at(e, pn)], [e for e in F_ if f(e) and ok_at(e, pn)])
                 for g, f in (("A", inA), ("B", inB))}
            res = {"groups": {"A": la, "B": lb}, "n": {g: [len(v[0]), len(v[1])] for g, v in G.items()}}
            if name == "subject": res["subject_halves"] = {k: sorted(v) for k, v in halfS.items()}
            if min(len(x) for v in G.values() for x in v) < 20:
                res["skipped"] = "fewer than 20 events in an arm of a group"; put("transfer", name, res)
                print(f"\n  transfer {name}: skipped ({res['n']})"); continue
            X = {g: (feats(v[0], pn), feats(v[1], pn)) for g, v in G.items()}
            for a_, b_ in (("A", "B"), ("B", "A")):
                dr = Parallel(n_jobs=N_JOBS)(delayed(_transfer_draw)(*X[a_], *X[b_], d) for d in range(N_DRAWS_TRANSFER))
                within = summarize(paired_draws(*X[b_], np.arange(len(X[b_][0])), np.arange(len(X[b_][1])) + 10**7,
                                                N_DRAWS_GEOM))
                s = summarize(dr)
                res[f"train_{a_}_test_{b_}"] = {"transfer": s["matched"], "null": s["null"], "residual": s["residual"],
                                                "residual_draw_range95": s["residual_draw_range95"],
                                                "within_test_group_matched": within["matched"],
                                                "within_test_group_residual": within["residual"], "n_draws": N_DRAWS_TRANSFER}
                r = res[f"train_{a_}_test_{b_}"]
                print(f"\n  transfer {name}: train {res['groups'][a_]} -> test {res['groups'][b_]}: accuracy {r['transfer']:.4f}"
                      f"  null {r['null']:.4f}  residual {r['residual']:+.4f}  (within {res['groups'][b_]}: matched "
                      f"{r['within_test_group_matched']:.4f}, residual {r['within_test_group_residual']:+.4f})", flush=True)
            res["seconds"] = round(time.time() - t0); put("transfer", name, res, None)

    # ---- geometry: fewer components, one direction, direction stability ------------
    def _cv_k(Xp, Xn, gp, gn, seed, k, mean_dir=False):
        n = min(len(Xp), len(Xn))
        if n < 20: return 0.5
        rng = np.random.RandomState(seed)
        ip = rng.choice(len(Xp), n, False); i_n = rng.choice(len(Xn), n, False)
        X = np.nan_to_num(np.vstack([Xp[ip], Xn[i_n]]).astype(np.float32)); y = np.array([1]*n + [0]*n)
        g = np.concatenate([gp[ip], gn[i_n]]); accs = []
        for tr_, te_ in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups=g):
            if mean_dir:
                sc = StandardScaler().fit(X[tr_]); A, B = sc.transform(X[tr_]), sc.transform(X[te_])
                w = A[y[tr_] == 1].mean(0) - A[y[tr_] == 0].mean(0); w /= (np.linalg.norm(w) or 1.0)
                clf = LogisticRegression(max_iter=MAX_ITER, random_state=seed).fit((A @ w)[:, None], y[tr_])
                accs.append(float((clf.predict((B @ w)[:, None]) == y[te_]).mean()))
            else:
                pipe = Pipeline([("sc", StandardScaler()),
                                 ("pca", PCA(n_components=min(k, len(tr_) - 1, X.shape[1]), random_state=seed)),
                                 ("clf", LogisticRegression(max_iter=MAX_ITER, random_state=seed))])
                pipe.fit(X[tr_], y[tr_]); accs.append(float((pipe.predict(X[te_]) == y[te_]).mean()))
        return float(np.mean(accs))
    def _geom_draw(Xr, Xf, gr, gf, d, k, mean_dir):
        seed = SEED + 10_000 + d; rng = np.random.RandomState(seed)
        n = min(len(Xr), len(Xf)); ir = rng.choice(len(Xr), n, False); iff = rng.choice(len(Xf), n, False)
        m = _cv_k(Xr[ir], Xf[iff], gr[ir], gf[iff], seed, k, mean_dir)
        p = np.random.RandomState(seed).permutation(n); h = n // 2
        Xf_d, gf_d = Xf[iff], gf[iff]
        return m, _cv_k(Xf_d[p[:h]], Xf_d[p[h:2*h]], gf_d[p[:h]], gf_d[p[h:2*h]], seed, k, mean_dir)
    if "geometry" in PARTS and any(not have("geometry", k) for k in EXPECT["geometry"]):
        pn = "marker+0"
        gr_ = [e for e in R_ if ok_at(e, pn)]; gf_ = [e for e in F_ if ok_at(e, pn)]
        Xr, Xf = feats(gr_, pn), feats(gf_, pn)
        g_r = np.array([gid[id(e)] for e in gr_]); g_f = np.array([gid[id(e)] for e in gf_])
        if not have("geometry", "pca_k"):
            out = {}; t0 = time.time()
            for k in PCA_KS:
                out[str(k)] = summarize(Parallel(n_jobs=N_JOBS)(delayed(_geom_draw)(Xr, Xf, g_r, g_f, d, k, False)
                                                                for d in range(N_DRAWS_GEOM)))
            ref = RES.get("table", {}).get(pn)
            put("geometry", "pca_k", {"by_k": out, "pca50_table": ({k: ref[k] for k in ("matched", "null", "residual")}
                                                                    if ref else None), "n": [len(gr_), len(gf_)]})
            print(f"\n  geometry (EXPLORATORY), {pn}, residual by number of PCA components ({N_DRAWS_GEOM} draws): "
                  + "  ".join(f"k={k}:{out[str(k)]['residual']:+.3f}" for k in PCA_KS)
                  + (f"  | PCA-50 (table) {ref['residual']:+.3f}" if ref else "") + f"  [{time.time()-t0:.0f}s]", flush=True)
        if not have("geometry", "mean_difference"):
            s = summarize(Parallel(n_jobs=N_JOBS)(delayed(_geom_draw)(Xr, Xf, g_r, g_f, d, 0, True)
                                                  for d in range(N_DRAWS_GEOM)))
            put("geometry", "mean_difference", s)
            print(f"  geometry: one direction (difference of class means, fit in each fold): {fmt(s)}", flush=True)
        if not have("geometry", "direction_stability"):
            pids = sorted({e["pid"] for e in gr_ + gf_}); cos, cos0 = [], []
            Z = StandardScaler().fit(np.vstack([Xr, Xf]))
            Zr, Zf = Z.transform(Xr), Z.transform(Xf)
            def unit(v): return v / (np.linalg.norm(v) or 1.0)
            for sp in range(N_DRAWS_GEOM):
                sh = pids[:]; random.Random(EXPL_SEED + sp).shuffle(sh); A_ = set(sh[:len(sh) // 2])
                ra = np.array([e["pid"] in A_ for e in gr_]); fa = np.array([e["pid"] in A_ for e in gf_])
                if min(ra.sum(), (~ra).sum(), fa.sum(), (~fa).sum()) < 4: continue
                wa = unit(Zr[ra].mean(0) - Zf[fa].mean(0)); wb = unit(Zr[~ra].mean(0) - Zf[~fa].mean(0))
                cos.append(float(wa @ wb))
                # null: filler-vs-filler direction in each half (a random split of each half's fillers)
                rng = np.random.RandomState(EXPL_SEED + sp)
                def fdir(mask):
                    idx = np.where(mask)[0]; rng.shuffle(idx); h = len(idx) // 2
                    return unit(Zf[idx[:h]].mean(0) - Zf[idx[h:2*h]].mean(0))
                cos0.append(abs(float(fdir(fa) @ fdir(~fa))))   # sign of a filler-filler direction is arbitrary
            s = {"cosine_mean": float(np.mean(cos)), "cosine_range": [float(np.min(cos)), float(np.max(cos))],
                 "null_abs_cosine_mean": float(np.mean(cos0)), "null_abs_cosine_range": [float(np.min(cos0)), float(np.max(cos0))],
                 "n_splits": len(cos)}
            put("geometry", "direction_stability", s)
            print(f"  geometry: mean-difference direction, cosine between problem halves {s['cosine_mean']:.3f} "
                  f"(range {s['cosine_range'][0]:.3f}..{s['cosine_range'][1]:.3f}); filler-only null |cosine| "
                  f"{s['null_abs_cosine_mean']:.3f} (range {s['null_abs_cosine_range'][0]:.3f}..{s['null_abs_cosine_range'][1]:.3f})", flush=True)
    # ---- state (EXPLORATORY 2026-11-28): probe vs tokens remaining ----------------
    if "state" in PARTS and any(not have("state", k) for k in EXPECT["state"]):
        from sklearn.metrics import roc_auc_score
        from scipy.stats import mannwhitneyu, spearmanr
        names = [f"marker{o:+d}" if o else "marker+0" for o in LEAD_OFFSETS]
        sr = [e for e in R_ if all(ok_at(e, n) for n in names)]; sf = [e for e in F_ if all(ok_at(e, n) for n in names)]
        def tok_left(e):
            src = source_row(e["arm"], model, e["pid"], e["row"]); tr = trace(model, e["pid"])
            if src is None or tr is None or src.get("char_start") is None: return None
            return len(tok(extractor_text(tr)[int(src["char_start"]):], add_special_tokens=False)["input_ids"])
        t0 = time.time()
        lr_ = [tok_left(e) for e in sr]; lf_ = [tok_left(e) for e in sf]
        sr2 = [e for e, v in zip(sr, lr_) if v is not None]; sf2 = [e for e, v in zip(sf, lf_) if v is not None]
        Tr = np.log1p(np.array([v for v in lr_ if v is not None], float)); Tf = np.log1p(np.array([v for v in lf_ if v is not None], float))
        Pr = [e["pid"] for e in sr2]; Pf = [e["pid"] for e in sf2]
        print(f"\n  state (EXPLORATORY): {len(sr2)}/{len(sf2)} events (no tokens-remaining value: "
              f"{len(sr) - len(sr2)}/{len(sf) - len(sf2)});  median tokens remaining revision "
              f"{np.median(np.expm1(Tr)):.0f}, filler {np.median(np.expm1(Tf)):.0f}  [{time.time()-t0:.0f}s]", flush=True)
        def oof_s(XA, XB, gA, gB, seed):
            n = min(len(XA), len(XB)); rng = np.random.RandomState(seed)
            ia = rng.choice(len(XA), n, False); ib = rng.choice(len(XB), n, False)
            X = np.nan_to_num(np.vstack([XA[ia], XB[ib]]).astype(np.float32))
            y = np.array([1]*n + [0]*n); g = np.concatenate([gA[ia], gB[ib]])
            sc = np.full(len(y), np.nan); pipe = make_pipe(len(y), seed, X.shape[1])
            for tr_, te_ in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups=g):
                pipe.fit(X[tr_], y[tr_]); sc[te_] = pipe.predict_proba(X[te_])[:, 1]
            return ia, ib, y, sc
        def ls_fit(Y, X):
            b, *_ = np.linalg.lstsq(X, Y, rcond=None); return b
        def groups_idx(groups):
            gi = defaultdict(list)
            for i, g in enumerate(groups): gi[g].append(i)
            return [np.array(v) for v in gi.values()]
        def cboot(Y, X, groups, nb=N_BOOT_JOINT, seed=8080):
            beta = ls_fit(Y, X); rng = np.random.RandomState(seed); arrs = groups_idx(groups); G = len(arrs)
            D = np.empty((nb, X.shape[1]))
            for k in range(nb):
                idx = np.concatenate([arrs[j] for j in rng.randint(0, G, G)]); D[k] = ls_fit(Y[idx], X[idx])
            return beta, D, G
        def ci_p(col):
            lo, hi = np.percentile(col, [2.5, 97.5]); p = 2 * min((col <= 0).mean(), (col >= 0).mean())
            return float(lo), float(hi), float(min(1.0, max(p, 1.0 / len(col))))
        def rho_ci(a, b, groups, nb=N_BOOT_JOINT, seed=8080):
            r0 = float(spearmanr(a, b).correlation); rng = np.random.RandomState(seed); arrs = groups_idx(groups); bs = []
            for _ in range(nb):
                idx = np.concatenate([arrs[j] for j in rng.randint(0, len(arrs), len(arrs))])
                if len(set(a[idx])) > 1: bs.append(spearmanr(a[idx], b[idx]).correlation)
            return r0, [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
        tl_auc = float(roc_auc_score(np.r_[np.ones(len(Tr)), np.zeros(len(Tf))], np.r_[Tr, Tf]))
        for pn in ("marker-25", "marker+0"):
            if have("state", pn): continue
            t0 = time.time(); Xr, Xf = feats(sr2, pn), feats(sf2, pn); joint = []
            for d in range(N_DRAWS_JOINT):
                seed = SEED + 10_000 + d
                ia, ib, y, sc = oof_s(Xr, Xf, np.arange(len(Xr)), np.arange(len(Xf)) + 10**7, seed)
                tv = np.concatenate([Tr[ia], Tf[ib]]); grp = [Pr[i] for i in ia] + [Pf[i] for i in ib]
                Xj = np.column_stack([np.ones(len(y)), sc - sc.mean(), tv - tv.mean()])
                beta, D, G = cboot(y.astype(float), Xj, grp); lo, hi, pv = ci_p(D[:, 1]); lo2, hi2, p2 = ci_p(D[:, 2])
                b_only = ls_fit(y.astype(float), Xj[:, :2])
                rec = {"draw": d, "n_per_arm": int(len(ia)), "clusters_problems": G,
                       "probe_beta": float(beta[1]), "probe_ci95": [lo, hi], "probe_p": pv,
                       "tokens_beta": float(beta[2]), "tokens_ci95": [lo2, hi2], "tokens_p": p2,
                       "probe_beta_without_covariate": float(b_only[1]), "probe_auc_oof": float(roc_auc_score(y, sc))}
                if d == 0:
                    rv = y == 1
                    rec["spearman_revision"] = rho_ci(sc[rv], tv[rv], [g for g, k in zip(grp, rv) if k])
                    rec["spearman_filler"] = rho_ci(sc[~rv], tv[~rv], [g for g, k in zip(grp, ~rv) if k])
                joint.append(rec)
            cal = {"found": False}; tol = 0.5 * float(np.std(np.r_[Tr, Tf]) or 1.0)
            for _ in range(8):
                fs = np.argsort(Tf); fv = Tf[fs]; used = set(); pr_, pf_ = [], []
                for i in range(len(Tr)):
                    j = int(np.searchsorted(fv, Tr[i])); best, bd = None, 1e18
                    for k in range(max(0, j - 12), min(len(fs), j + 12)):
                        if fs[k] in used: continue
                        dd = abs(fv[k] - Tr[i])
                        if dd < bd: best, bd = fs[k], dd
                    if best is not None and bd <= tol:
                        used.add(best); pr_.append(i); pf_.append(int(best))
                if len(pr_) >= 100:
                    _, pbal = mannwhitneyu(Tr[pr_], Tf[pf_], alternative="two-sided")
                    if pbal > 0.2:
                        _, _, y, sc = oof_s(Xr[pr_], Xf[pf_], np.arange(len(pr_)), np.arange(len(pf_)) + 10**7, SEED)
                        cal = {"found": True, "pairs": len(pr_), "balance_p": float(pbal), "caliper": float(tol),
                               "probe_auc_oof": float(roc_auc_score(y, sc))}
                        break
                tol *= 0.6
            pb = np.array([j["probe_beta"] for j in joint]); j0 = joint[0]
            s = {"position": pn, "layer": L, "n_rev": len(sr2), "n_fil": len(sf2),
                 "tokens_remaining_auc_revision_vs_filler": tl_auc,
                 "probe_beta_median_over_draws": float(np.median(pb)), "probe_beta_range_over_draws": [float(pb.min()), float(pb.max())],
                 "draw0": j0, "caliper_matched_on_tokens_remaining": cal}
            put("state", pn, s, joint)
            print(f"  state {pn}: probe {j0['probe_beta']:+.3f} [{j0['probe_ci95'][0]:+.3f}, {j0['probe_ci95'][1]:+.3f}]"
                  f" (without the covariate {j0['probe_beta_without_covariate']:+.3f}) | log tokens remaining "
                  f"{j0['tokens_beta']:+.3f} [{j0['tokens_ci95'][0]:+.3f}, {j0['tokens_ci95'][1]:+.3f}] | over draws "
                  f"{pb.min():+.3f}..{pb.max():+.3f}")
            print(f"       tokens-remaining AUC {tl_auc:.3f}; Spearman(score, tokens remaining): revision "
                  f"{j0['spearman_revision'][0]:+.3f} {[round(x, 3) for x in j0['spearman_revision'][1]]}, filler "
                  f"{j0['spearman_filler'][0]:+.3f} {[round(x, 3) for x in j0['spearman_filler'][1]]}; matched on tokens "
                  f"remaining: {cal}  [{time.time()-t0:.0f}s]", flush=True)
    C = None; E = R_ = F_ = None; gc.collect()

print(f"\nResults: {OUTDIR}/<model>.json  (per-draw values in <model>_draws.json, per-event surface data in <model>_events.json)")
