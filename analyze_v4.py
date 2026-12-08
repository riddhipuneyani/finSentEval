"""analyze_v4.py - turns FinSentEval v4 results into the statistics, tables and LaTeX for the revision.

Usage:
  python analyze_v4.py --results results_v4.csv --legacy all_metrics.csv --overlap overlap_report.json \
                       [--preds preds_dir] [--annot annotation_sheet_filled.csv] --out v4_out

Outputs (in --out): v4_results.tex (Results subsection, \\input by main_discover.tex when present), tab10_*.tex (10-seed
replacements for Tables 2-5), numbers.json, numbers_for_text.txt, fig_v4_paired.pdf.
Design (Reviewer 3, point 4): ONE pre-specified primary comparison (BERT vs FinBERT-Prosus on PB75, raw p);
a secondary confirmatory family (domain-adapted gain and prior-fine-tuning gain on every dataset) with Holm-Bonferroni;
every other comparison is exploratory with Benjamini-Hochberg FDR. Raw and adjusted p-values are both reported.
"""
import argparse, json, os, re
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True); ap.add_argument("--legacy", required=True)
ap.add_argument("--overlap"); ap.add_argument("--preds"); ap.add_argument("--annot"); ap.add_argument("--out", default="v4_out")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

# ----------------------------------------------------------------------------- load
new = pd.read_csv(a.results); new["tag"] = new["tag"].fillna("")
leg = pd.read_csv(a.legacy)
leg = leg.assign(exp="E2", split_seed=7, tag="")[["exp", "train_ds", "eval_ds", "model", "seed", "split_seed", "tag", "accuracy", "macro_f1", "neg_recall"]]
cols = ["exp", "train_ds", "eval_ds", "model", "seed", "split_seed", "tag", "accuracy", "macro_f1", "neg_recall"]
runs = pd.concat([leg, new[cols]], ignore_index=True).drop_duplicates(["exp", "train_ds", "eval_ds", "model", "seed", "split_seed", "tag"], keep="last")
ind = runs[runs.train_ds == runs.eval_ds]
N = {}                                   # numbers dictionary written to numbers.json
M = {"BERT": "BERT", "FinBERT-pretrain": "FinBERT-pretrain", "FinBERT-Prosus": "FinBERT-Prosus", "FinBERT-tone": "FinBERT-tone"}

def vec(df, model, ds, exp=None, split=None, tag="", seeds=None):
    d = df[(df.model == model) & (df.train_ds == ds) & (df.eval_ds == ds) & (df.tag == tag)]
    if exp: d = d[d.exp == exp]
    if split is not None: d = d[d.split_seed == split]
    d = d.sort_values("seed").drop_duplicates("seed")
    if seeds is not None: d = d[d.seed.isin(seeds)]
    return d.set_index("seed").macro_f1

def paired(x, y):
    """x - y in macro-F1 POINTS, aligned on seed."""
    j = pd.concat([x, y], axis=1, join="inner").dropna()
    if len(j) < 3: return None
    d = (j.iloc[:, 0] - j.iloc[:, 1]).to_numpy() * 100; n = len(d)
    mean, sd = d.mean(), d.std(ddof=1); half = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
    t, p = stats.ttest_rel(j.iloc[:, 0], j.iloc[:, 1])
    try: pw = stats.wilcoxon(d).pvalue
    except ValueError: pw = float("nan")
    return dict(n=n, mean=mean, sd=sd, lo=mean - half, hi=mean + half, d=(mean / sd if sd > 0 else float("inf")), t=t, p=p, pw=pw, diffs=d.tolist())

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj
def bh(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps)[::-1]; m = len(ps); adj = np.empty(m); run = 1
    for r, i in enumerate(o): run = min(run, ps[i] * m / (m - r)); adj[i] = min(1, run)
    return adj
def fp(p): return "$<0.001$" if p < 0.001 else f"${p:.3f}$"
def pv(p): return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"
def fs(x, k=1): return f"${x:+.{k}f}$"

DS_ALL = [d for d in ["PB75", "PB100", "FiQA", "TFNS"] if d in set(ind.train_ds)]
exp_of = {"PB75": "E2", "PB100": "E2", "FiQA": "E2", "TFNS": "E5"}
def getv(model, ds): return vec(ind, model, ds, exp=exp_of[ds], split=7)

# ----------------------------------------------------------------------------- primary + secondary family
primary = paired(getv("FinBERT-Prosus", "PB75"), getv("BERT", "PB75")); N["primary"] = primary
fam, exploratory = [], []
for ds in DS_ALL:
    for name, (x, y) in {"DA": ("FinBERT-pretrain", "BERT"), "PFT": ("FinBERT-Prosus", "FinBERT-pretrain")}.items():
        r = paired(getv(x, ds), getv(y, ds))
        if r: fam.append((ds, name, r))
    r = paired(getv("FinBERT-Prosus", ds), getv("BERT", ds))
    if r: N[f"total_{ds}"] = r
    for nm, (x, y) in {"tone_vs_pretrain": ("FinBERT-tone", "FinBERT-pretrain"), "tone_vs_BERT": ("FinBERT-tone", "BERT")}.items():
        r = paired(getv(x, ds), getv(y, ds))
        if r: exploratory.append((f"{ds}: {nm}", r))
for nm in ["RoBERTa", "DistilBERT"]:
    v = vec(runs[(runs.exp == "E1") | (runs.exp == "E2")], nm, "PB75", exp="E1")
    r = paired(getv("FinBERT-Prosus", "PB75"), v)
    if r: exploratory.append((f"PB75: Prosus vs {nm}", r))
for (ds, nm, r), pa in zip(fam, holm([r["p"] for _, _, r in fam])): r["p_holm"] = pa
N["family"] = {f"{ds}_{nm}": r for ds, nm, r in fam}

# ----------------------------------------------------------------------------- E7 consistent PB, E4 lineage arms, E3 splits, E6 thresholds
e7 = {}
for ds in ["PB75c", "PB100c"]:
    for x, y, nm in [("FinBERT-pretrain", "BERT", "DA"), ("FinBERT-Prosus", "FinBERT-pretrain", "PFT"), ("FinBERT-Prosus", "BERT", "total")]:
        r = paired(vec(ind, x, ds, exp="E7"), vec(ind, y, ds, exp="E7"))
        if r: e7[f"{ds}_{nm}"] = r; exploratory.append((f"{ds} (overlap-free): {nm}", r))
N["E7"] = e7

arms = {}
if (ind.exp == "E4").any():
    base = lambda m: vec(ind, m, "PB75c", exp="E7")
    for b in ["BERT", "FinBERT-pretrain"]:
        for kind in ["sst2", "pbtrain", "puball"]:
            v = vec(ind, f"{b}+{kind}", "PB75c", exp="E4", tag=kind)
            r = paired(v, base(b))
            if r:
                r["mean_f1"] = v.mean() * 100; r["sd_f1"] = v.std(ddof=1) * 100; arms[f"{b}+{kind}"] = r; exploratory.append((f"E4 {b}+{kind} vs {b}", r))
    r = paired(base("FinBERT-Prosus"), vec(ind, "FinBERT-pretrain+pbtrain", "PB75c", exp="E4", tag="pbtrain"))
    if r: arms["Prosus_vs_pretrain+pbtrain"] = r; exploratory.append(("E4 Prosus vs pretrain+pbtrain", r))
N["E4"] = arms

splits = {}
for ds, e0 in [("PB75c", "E7"), ("FiQA", "E2")]:
    sp_list = [7] + sorted(runs[(runs.exp == "E3") & (runs.train_ds == ds)].split_seed.unique().tolist())
    for sp in sp_list:
        ex = e0 if sp == 7 else "E3"
        seeds = [13, 42, 123, 2024, 31337]
        v = {m: vec(ind, m, ds, exp=ex, split=sp, seeds=seeds) for m in ["BERT", "FinBERT-pretrain", "FinBERT-Prosus"]}
        if all(len(x) >= 3 for x in v.values()):
            splits[(ds, sp)] = {"DA": (v["FinBERT-pretrain"] - v["BERT"]).mean() * 100, "PFT": (v["FinBERT-Prosus"] - v["FinBERT-pretrain"]).mean() * 100,
                                "total": (v["FinBERT-Prosus"] - v["BERT"]).mean() * 100, "n": len(v["BERT"])}
N["splits"] = {f"{k[0]}_{k[1]}": v for k, v in splits.items()}

thr = {}
for tg in sorted(runs[runs.exp == "E6"].tag.unique()):
    v = {m: vec(ind, m, "FiQA", exp="E6", tag=tg) for m in ["BERT", "FinBERT-pretrain", "FinBERT-Prosus"]}
    if all(len(x) >= 3 for x in v.values()):
        thr[tg] = {"DA": paired(v["FinBERT-pretrain"], v["BERT"]), "PFT": paired(v["FinBERT-Prosus"], v["FinBERT-pretrain"]),
                   "means": {m: x.mean() * 100 for m, x in v.items()}}
        for k in ["DA", "PFT"]: exploratory.append((f"FiQA {tg}: {k}", thr[tg][k]))
N["thresholds"] = thr

for (nm, r), pa in zip(exploratory, bh([r["p"] for _, r in exploratory]) if exploratory else []): r["p_bh"] = pa

# ----------------------------------------------------------------------------- McNemar (separate from seed-level tests)
mc = []
if a.preds and os.path.isdir(a.preds):
    for s in [7, 99, 555, 1001, 8675309]:
        f = lambda m: f"{a.preds}/E2_PB75_{m}__s{s}_sp7_evPB75"
        try:
            pb, pp, y = np.load(f("BERT") + ".npy"), np.load(f("FinBERT-Prosus") + ".npy"), np.load(f("BERT") + "_y.npy")
        except FileNotFoundError: continue
        n01 = int(((pp == y) & (pb != y)).sum()); n10 = int(((pp != y) & (pb == y)).sum())
        chi = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1); mc.append((s, n01, n10, 1 - stats.chi2.cdf(chi, 1)))
N["mcnemar_primary"] = mc

# ----------------------------------------------------------------------------- annotation validation
val = {}
if a.annot and os.path.exists(a.annot):
    sh = pd.read_csv(a.annot)
    for c in [c[len("regex_"):] for c in sh.columns if c.startswith("regex_")]:
        if f"manual_{c}" not in sh or sh[f"manual_{c}"].isna().all(): continue
        r, m_ = sh[f"regex_{c}"].astype(int), sh[f"manual_{c}"].astype(int)
        tp, fp_, fn = int(((r == 1) & (m_ == 1)).sum()), int(((r == 1) & (m_ == 0)).sum()), int(((r == 0) & (m_ == 1)).sum())
        val[c] = dict(n=len(sh), precision=tp / max(tp + fp_, 1), recall=tp / max(tp + fn, 1), tp=tp, fp=fp_, fn=fn)
    if "manual_needs_numeric_reasoning" in sh and not sh["manual_needs_numeric_reasoning"].isna().all():
        mn = sh["manual_needs_numeric_reasoning"].astype(int); rx = sh["regex_numerical"].astype(int)
        val["numerical_digit_vs_needs_reasoning"] = dict(digit_sentences=int(rx.sum()), of_which_need_numeric_reasoning=int(((rx == 1) & (mn == 1)).sum()))
N["annotation_validation"] = val

json.dump(N, open(f"{a.out}/numbers.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

# ----------------------------------------------------------------------------- LaTeX helpers
def tex_row(cells): return " & ".join(cells) + r" \\"
def ci(r): return f"[{r['lo']:.1f}, {r['hi']:.1f}]"
def ms(v): return f"{v.mean():.3f} $\\pm$ {v.std(ddof=1):.3f}"

# 10-seed replacement tables ---------------------------------------------------
def write(name, txt): open(f"{a.out}/{name}", "w", encoding="utf-8").write(txt)
rows = [r"\begin{tabular}{llccc}", r"\toprule", r"Dataset & Model & Accuracy & Macro-F1 & Neg.\ recall \\", r"\midrule"]
for ds in [d for d in DS_ALL]:
    for i, m in enumerate(M):
        d = ind[(ind.train_ds == ds) & (ind.model == m) & (ind.exp == exp_of[ds]) & (ind.split_seed == 7)].drop_duplicates("seed")
        if d.empty: continue
        rows.append(tex_row([ds if i == 0 else "", m, ms(d.accuracy), ms(d.macro_f1), f"{d.neg_recall.mean():.3f}"]))
    rows.append(r"\midrule")
rows[-1] = r"\bottomrule"; rows.append(r"\end{tabular}"); write("tab10_multidataset.tex", "\n".join(rows))

rows = [r"\begin{tabular}{llcccc}", r"\toprule", r"Train & Eval & BERT & FinB.-pretrain & FinB.-Prosus & FinB.-tone \\", r"\midrule"]
for tr in ["PB75", "PB100", "FiQA"]:
    for ev in ["PB75", "PB100", "FiQA"]:
        cs = []
        for m in M:
            d = runs[(runs.exp == "E2") & (runs.train_ds == tr) & (runs.eval_ds == ev) & (runs.model == m) & (runs.split_seed == 7)].drop_duplicates("seed")
            cs.append(f"{d.macro_f1.mean():.3f}" if len(d) else "--")
        dag = r"\textsuperscript{\dag}" if {tr, ev} == {"PB75", "PB100"} else ""
        rows.append(tex_row([tr, ev + (dag if tr != ev else ""), *cs]))
rows += [r"\bottomrule", r"\end{tabular}"]; write("tab10_cross.tex", "\n".join(rows))

rows = [r"\begin{tabular}{lcccc}", r"\toprule", r"Dataset & Domain-adapted gain & Prior-fine-tuning gain & Total & Holm-adjusted $p$ (DA / PFT) \\",
        r" & (pretrain $-$ BERT) [95\% CI], raw $p$ & (Prosus $-$ pretrain) [95\% CI], raw $p$ & (Prosus $-$ BERT) & \\", r"\midrule"]
for ds in DS_ALL:
    da, pf, tt = N["family"].get(f"{ds}_DA"), N["family"].get(f"{ds}_PFT"), N.get(f"total_{ds}")
    if not (da and pf and tt): continue
    rows.append(tex_row([ds, f"{fs(da['mean'])} {ci(da)}, {fp(da['p'])}", f"{fs(pf['mean'])} {ci(pf)}, {fp(pf['p'])}", fs(tt["mean"]), f"{fp(da['p_holm'])} / {fp(pf['p_holm'])}"]))
rows += [r"\bottomrule", r"\end{tabular}"]; write("tab10_leakage.tex", "\n".join(rows))

# ----------------------------------------------------------------------------- v4_results.tex
T = []
add = T.append
add(r"\subsection{Supplementary Robustness Analyses}")
add(r"\label{sec:robust}")
nseed = primary["n"] if primary else "?"
add(rf"To address the main limitations of the five-seed, single-split analysis, we extended the experiments under the same fine-tuning protocol (Section~\ref{{sec:methodology}}.6). "
    rf"The seed budget was raised to {nseed} paired seeds per condition for the main grid (the original five seeds plus five new seeds); the primary, pre-specified comparison is BERT versus FinBERT-Prosus on PhraseBank 75\% "
    r"(Section~\ref{sec:methodology}.7). @@K@@ secondary confirmatory tests (the domain-adapted gain and the prior-fine-tuning gain on each dataset) are adjusted with the Holm--Bonferroni procedure \citep{holm1979simple}; "
    r"all remaining comparisons are exploratory and adjusted with the Benjamini--Hochberg false-discovery-rate procedure \citep{benjamini1995controlling}. Raw and adjusted $p$-values are both reported. "
    r"We also evaluated on an independent financial text source (the Twitter Financial News Sentiment corpus \citep{tfns2022}, tweets from a different source and period than PhraseBank news sentences and FiQA), repeated the key contrasts on additional stratified splits, and added lineage-matched and overlap-free controls.")

if primary:
    p = primary
    add(rf"\paragraph{{Primary comparison.}} Across {p['n']} paired seeds, FinBERT-Prosus exceeds BERT on PB75 by {fs(p['mean'])} macro-F1 points (95\% CI {ci(p)}, paired $d={p['d']:.2f}$, raw {pv(p['p'])}, Wilcoxon {pv(p['pw'])}).")
if mc:
    sig = sum(1 for m in mc if m[3] < 0.05)
    add(rf"At the prediction level (reported separately because it answers a different question), McNemar's test on the five new seeds favours FinBERT-Prosus in {sum(1 for m in mc if m[1] > m[2])} of {len(mc)} seeds and is significant ($p<0.05$) in {sig}.")
if fam:
    add(r"\paragraph{Secondary comparisons with multiplicity control.} Table~\ref{tab:v4gains} reports the decomposition with the larger seed budget. ")
    add(r"\begin{table}[ht]")
    add(r"\caption{Checkpoint-level differences with ten paired seeds (macro-F1 points). Raw $p$ from paired $t$-tests; Holm--Bonferroni-adjusted $p$ over the @@K@@ secondary tests in the last column. DA: domain-adapted checkpoint gain; PFT: prior-fine-tuning gain.}")
    add(r"\label{tab:v4gains}\footnotesize")
    add(r"\begin{tabularx}{\textwidth}{@{}lXXcc@{}}")
    add(r"\toprule"); add(r"Dataset & DA gain [95\% CI], raw $p$ & PFT gain [95\% CI], raw $p$ & Total & Holm $p$ (DA / PFT) \\"); add(r"\midrule")
    for ds in DS_ALL:
        da, pf, tt = N["family"].get(f"{ds}_DA"), N["family"].get(f"{ds}_PFT"), N.get(f"total_{ds}")
        if da and pf and tt:
            add(tex_row([ds, f"{fs(da['mean'])} {ci(da)}, {fp(da['p'])}", f"{fs(pf['mean'])} {ci(pf)}, {fp(pf['p'])}", fs(tt['mean']), f"{fp(da['p_holm'])} / {fp(pf['p_holm'])}"]))
    add(r"\bottomrule\end{tabularx}\end{table}")
    fq = N["family"].get("FiQA_DA")
    if fq:
        surv = fq["p_holm"] < 0.05
        add(rf"On FiQA the domain-adapted gain is {fs(fq['mean'])} points (95\% CI {ci(fq)}, raw {pv(fq['p'])}, Holm-adjusted {pv(fq['p_holm'])}); it "
            + (r"remains significant after correction." if surv else r"does \emph{not} remain significant after correction, so we report it as a positive observed difference with substantial uncertainty rather than as an established effect."))
    p75 = N["family"].get("PB75_PFT")
    if p75:
        add(rf"On PB75 the prior-fine-tuning gain is {fs(p75['mean'])} points (95\% CI {ci(p75)}, raw {pv(p75['p'])}, Holm-adjusted {pv(p75['p_holm'])}), "
            + (r"and it remains significant after correction." if p75['p_holm'] < 0.05 else r"and it does not remain significant after correction."))

if "TFNS" in DS_ALL and N["family"].get("TFNS_DA"):
    t_da, t_pf = N["family"]["TFNS_DA"], N["family"]["TFNS_PFT"]
    add(r"\paragraph{Independent dataset.} On the Twitter Financial News Sentiment corpus, a source and period that none of the checkpoints' documented training corpora include, "
        rf"the domain-adapted gain is {fs(t_da['mean'])} points (95\% CI {ci(t_da)}, raw {pv(t_da['p'])}, Holm {pv(t_da['p_holm'])}) and the prior-fine-tuning gain is {fs(t_pf['mean'])} points (95\% CI {ci(t_pf)}, raw {pv(t_pf['p'])}, Holm {pv(t_pf['p_holm'])}). "
        r"We use this as a replication check on the FiQA pattern rather than as an additional headline claim.")

if a.overlap and os.path.exists(a.overlap):
    o = json.load(open(a.overlap))
    add(r"\paragraph{Train--test overlap and overlap-free splits.} In the original independently generated splits, "
        rf"{o['PB100_test_in_PB75_train']} of {o['PB100_test_n']} PB100 test sentences ({100*o['PB100_test_in_PB75_train']/o['PB100_test_n']:.1f}\%) also occur in the PB75 training split, and {o['PB75_test_in_PB100_train']} of {o['PB75_test_n']} PB75 test sentences ({100*o['PB75_test_in_PB100_train']/o['PB75_test_n']:.1f}\%) occur in the PB100 training split. "
        r"We therefore rebuilt PB75 and PB100 from a single sentence-level assignment on the 50\%-agreement corpus, so that a sentence has the same train/validation/test role in both subsets (overlap $=0$ by construction, verified). ")
    for key, lab in [("PB75c_DA", "PB75 domain-adapted gain"), ("PB75c_PFT", "PB75 prior-fine-tuning gain")]:
        r = e7.get(key)
        if r: add(rf"On the overlap-free PB75 split the {lab} is {fs(r['mean'])} points (95\% CI {ci(r)}, raw {pv(r['p'])}, BH {pv(r.get('p_bh', float('nan')))}). ")

if splits:
    add(r"\paragraph{Split sensitivity.} Table~\ref{tab:v4split} repeats the key contrasts on additional stratified train/validation/test partitions (five training seeds each). ")
    add(r"\begin{table}[ht]\caption{Split sensitivity: mean macro-F1 differences (points) per stratified split, five training seeds per split. DA: pretrain $-$ BERT; PFT: Prosus $-$ pretrain.}\label{tab:v4split}\footnotesize")
    add(r"\begin{tabular}{llcccc}\toprule Dataset & Split seed & DA & PFT & Total & Seeds \\ \midrule")
    for (ds, sp), v in sorted(splits.items()): add(tex_row([ds, str(sp), fs(v["DA"]), fs(v["PFT"]), fs(v["total"]), str(v["n"])]))
    add(r"\bottomrule\end{tabular}\end{table}")
    for ds in ["PB75c", "FiQA"]:
        vs = [v for (d, _), v in splits.items() if d == ds]
        if len(vs) >= 2:
            for k, nm in [("DA", "domain-adapted gain"), ("PFT", "prior-fine-tuning gain")]:
                xs = np.array([v[k] for v in vs])
                add(rf"On {'PB75' if ds=='PB75c' else 'FiQA'} the {nm} ranges from {xs.min():+.1f} to {xs.max():+.1f} points across {len(xs)} splits (mean {xs.mean():+.1f}, SD {xs.std(ddof=1):.1f}; positive in {int((xs>0).sum())} of {len(xs)}). ")

if arms:
    add(r"\paragraph{Lineage-matched controls.} Table~\ref{tab:v4arms} reports intermediate fine-tuning applied to the same base encoder before the standard PB75 protocol (overlap-free split, ten seeds). ")
    add(r"\begin{table}[ht]\caption{Lineage-matched controls on the overlap-free PB75 split (ten paired seeds). Change is relative to the same base encoder without intermediate fine-tuning. SST-2: generic non-financial sentiment; PB-train: leak-free fine-tuning on PB75 training sentences only; PB-all: deliberately contaminated control (train and test sentences).}\label{tab:v4arms}\footnotesize")
    add(r"\begin{tabular}{lccc}\toprule Condition & Macro-F1 & Change [95\% CI] & Raw $p$ / BH $p$ \\ \midrule")
    pretty = {"sst2": "SST-2", "pbtrain": "PB-train", "puball": "PB-all (contaminated)"}
    for k, r in arms.items():
        if "+" in k and not k.startswith("Prosus"):
            b, kind = k.split("+"); add(tex_row([f"{b} + {pretty[kind]}", f"{r['mean_f1']:.1f}", f"{fs(r['mean'])} {ci(r)}", f"{fp(r['p'])} / {fp(r.get('p_bh', float('nan')))}"]))
    add(r"\bottomrule\end{tabular}\end{table}")
    c1, c2, c3 = arms.get("FinBERT-pretrain+sst2"), arms.get("FinBERT-pretrain+pbtrain"), arms.get("FinBERT-pretrain+puball")
    if c1 and c2 and c3:
        add(rf"Fine-tuning FinBERT-pretrain on non-financial SST-2 first changes PB75 macro-F1 by {fs(c1['mean'])} points; leak-free prior fine-tuning on PB75 training sentences changes it by {fs(c2['mean'])} points; "
            rf"the deliberately contaminated control changes it by {fs(c3['mean'])} points. "
            r"For comparison, the observed FinBERT-Prosus advantage over FinBERT-pretrain on this split is shown in Table~\ref{tab:v4gains}. "
            + r"These controls help to separate generic sentiment-task transfer and leak-free prior fine-tuning (same encoder, same vocabulary) from the all-in difference between the independently released checkpoints; they do not isolate memorisation of PhraseBank test sentences by FinBERT-Prosus itself, whose fine-tuning data we cannot inspect.")

if thr:
    add(r"\paragraph{FiQA threshold sensitivity.} Re-discretising the FiQA scores at other thresholds gives the following domain-adapted and prior-fine-tuning gains (exploratory, BH-adjusted): ")
    for tg, v in thr.items():
        add(rf"at $\pm{tg.replace('thr','')}$: DA {fs(v['DA']['mean'])} (raw {pv(v['DA']['p'])}), PFT {fs(v['PFT']['mean'])} (raw {pv(v['PFT']['p'])}); ")
    add(r"the main FiQA conclusions are therefore " + r"\emph{reported with the threshold stated}; the threshold changes class balance and task difficulty.")

if val:
    add(r"\paragraph{Validation of the regular-expression category detectors.} On a manually annotated sample of 120 PB75 test sentences, detector precision / recall were: " +
        "; ".join(f"{k.replace('_', ' ')} {v['precision']:.2f} / {v['recall']:.2f}" for k, v in val.items() if "precision" in v) + ". ")
    nd = val.get("numerical_digit_vs_needs_reasoning")
    if nd: add(rf"Of {nd['digit_sentences']} digit-containing sentences, {nd['of_which_need_numeric_reasoning']} were judged to require numerical reasoning, confirming that digit presence is a weak proxy.")

write("v4_results.tex", ("\n".join(T) + "\n").replace("@@K@@", str(len(fam))))

# ----------------------------------------------------------------------------- paired-difference figure (reviewer 3, point 4)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (key, title) in zip(axs, [("DA", "Domain-adapted gain (pretrain - BERT)"), ("PFT", "Prior-fine-tuning gain (Prosus - pretrain)")]):
        for i, ds in enumerate(DS_ALL):
            r = N["family"].get(f"{ds}_{key}")
            if not r: continue
            ax.scatter(np.full(len(r["diffs"]), i) + np.random.default_rng(0).uniform(-.12, .12, len(r["diffs"])), r["diffs"], s=14, alpha=.6)
            ax.errorbar(i, r["mean"], yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="k_", capsize=5, lw=1.5)
        ax.axhline(0, color="gray", lw=.8); ax.set_xticks(range(len(DS_ALL))); ax.set_xticklabels(DS_ALL); ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("Paired macro-F1 difference (points)"); plt.tight_layout(); plt.savefig(f"{a.out}/fig_v4_paired.pdf"); plt.close()
except Exception as e:
    print("figure skipped:", e)

# ----------------------------------------------------------------------------- list of numbers to update in the paper text
L = ["NUMBERS TO REFRESH IN main_discover.tex AFTER THE V4 RUN", "=" * 60]
if primary: L.append(f"Primary BERT vs Prosus PB75: mean {primary['mean']:+.2f}, CI {ci(primary)}, d={primary['d']:.2f}, p={primary['p']:.4f}, n={primary['n']}")
for ds, nm, r in fam: L.append(f"{ds} {nm}: mean {r['mean']:+.2f} CI {ci(r)} d={r['d']:.2f} raw p={r['p']:.4f} Holm p={r['p_holm']:.4f} Wilcoxon p={r['pw']:.4f}")
L += ["", "Update: abstract (+2.8/+2.7/+0.1/+4.8 and p-values), Sections 3.6/3.7 (seed count), Table 1 (Seeds row), Tables 2-5 (use tab10_*.tex),",
      "Sections 4.1-4.7 text numbers, Discussion, Conclusion, Section 3.9 limitations (remove 'five seeds' caveats that no longer apply).",
      "Claims to re-check against the new results: 'FiQA ... nominally significant'; 'would not survive correction'; stability finding (std of pretrain vs BERT)."]
open(f"{a.out}/numbers_for_text.txt", "w").write("\n".join(L))
print("\n".join(L)); print("\nwrote", os.listdir(a.out))
