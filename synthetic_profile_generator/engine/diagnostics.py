"""Monte Carlo diagnostics: marginals vs evidence-bank targets, copula signs, cross-layer effects, Gate 1 audit."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from statistics import NormalDist, correlation, median, quantiles

from . import validators
from .dag_sampler import Context, DOMAINS, DagSampler, generate
from .distributions import GaussianCopula


# Fixed before the evidence upgrade and validation runs. Familywise tolerances
# quantify Monte Carlo error. They do not judge clinical validity or transportability.
_ALPHA = 0.01


def _field_values(obj, path):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _field_values(value, f"{path}.{key}")
    elif isinstance(obj, list):
        # Canonical combination preserves multiple signs/pathways per person.
        yield path, " + ".join(sorted(str(x) for x in obj)) or "(empty)"
    elif obj != "" and obj is not None:
        yield path, obj


def _complete_marginals(P):
    """Every nonempty structured block field. ECDFs also work for lexical category order."""
    counts = defaultdict(lambda: [Counter(), Counter()])
    mid = len(P) // 2
    for i, p in enumerate(P):
        for block, obj in p.items():
            if block[:1] not in set("1234567") or block[1:2] != "_":
                continue
            for path, v in _field_values(obj, block):
                counts[path][int(i >= mid)][v] += 1
    result = []
    k = len(counts)
    for path, (a, b) in sorted(counts.items()):
        na, nb = sum(a.values()), sum(b.values())
        c = a + b
        ordered = sorted(c)
        ca = cb = 0
        d = 0.0
        for v in ordered:
            ca += a[v]
            cb += b[v]
            if na and nb:
                d = max(d, abs(ca / na - cb / nb))
        # Two one-sample DKW bounds + union bound across fields (no assumption
        # of independence between fields). Zero counts or missing rows fail.
        tol = (sum(math.sqrt(math.log(4*k/_ALPHA)/(2*m)) for m in (na, nb))
               if na and nb else None)
        row = {"field": path, "counts": {str(v): c[v] for v in ordered},
               "n": na+nb, "max_cdf_difference": round(d, 5),
               "stability_tolerance": round(tol, 5) if tol is not None else None,
               "pass": tol is not None and d <= tol and na+nb == len(P)}
        if path.endswith((".residual_physical_signs", ".major_vci_pathway", ".salient_bottleneck_hints")):
            item_counts=Counter()
            for combo,count in c.items():
                item_counts.update({item:count for item in set(combo.split(" + "))})
            row["nonexclusive_item_counts"]=dict(sorted(item_counts.items()))
        if all(isinstance(v, (float,int)) and not isinstance(v,bool) for v in c):
            v = sorted(c.elements())
            quart = quantiles(v, n=4, method='inclusive') if len(v) >= 2 else v*3
            row["summary"] = {"min": v[0], "q1": quart[0], "median": median(v),
                              "q3": quart[2], "max": v[-1], "mean": round(sum(v)/len(v), 4)}
        result.append(row)
    return result


def _copula_checks(spec, E, n, seed):
    cop = GaussianCopula(spec["variables"], spec["corr"])
    rng = random.Random(seed + 19449)
    names = cop.names
    u = [cop.sample_uniforms(rng) for _ in range(n)]
    z = {k: [NormalDist().inv_cdf(min(1-1e-15, max(1e-15, r[k]))) for r in u] for k in names}
    k = len(names)*(len(names)-1)//2
    # Fisher-z normal approximation with two-sided Bonferroni adjustment.
    bound = NormalDist().inv_cdf(1 - _ALPHA / (2*k)) / math.sqrt(max(1,n-3))
    pairs = []
    for i, a in enumerate(names):
        for j in range(i):
            b = names[j]
            obs = correlation(z[a], z[b]) if n > 2 else None
            rho = spec["corr"][i][j]
            binary = [(v[a] != "none", v[b] != "none") for v in E]
            phi = _phi(binary)
            adverse = None
            if math.isfinite(phi) and rho != 0:
                adverse = _opposite_sign_p(binary, rho)
            gap = (abs(math.atanh(max(-1+1e-15, min(1-1e-15,obs))) - math.atanh(rho))
                   if obs is not None else None)
            pairs.append({"pair": [b,a], "latent_input": rho, "latent_observed": round(obs, 5) if obs is not None else None,
                          "fisher_z_tolerance": round(bound, 5), "observed_binary_phi": round(phi, 5) if math.isfinite(phi) else None,
                          "latent_pass": n > 3 and gap is not None and gap <= bound,
                          "observed_adverse_direction_p": round(adverse, 7) if adverse is not None else None,
                          "observed_direction_status": ("undefined" if adverse is None else
                              "same_sign" if phi*rho > 0 else
                              "opposite_sign_detected" if adverse < _ALPHA/k else "inconclusive"),
                          "observed_direction_pass": (adverse >= _ALPHA/k if adverse is not None else None)})
    return pairs


def _opposite_sign_p(rows, rho):
    """One-sided Fisher exact test for a binary association opposite the model sign."""
    n = len(rows)
    x = sum(a for a,b in rows)
    y = sum(b for a,b in rows)
    xy = sum(a and b for a,b in rows)
    low, high = max(0, x+y-n), min(x,y)
    def logchoose(m,j):
        return math.lgamma(m+1) - math.lgamma(j+1) - math.lgamma(m-j+1)
    denom = logchoose(n,y)
    counts = range(low, xy+1) if rho>0 else range(xy, high+1)
    return min(1.0, sum(math.exp(logchoose(x,i)+logchoose(n-x,y-i)-denom) for i in counts))


def _rounded_cdf(spec, cut, lo, hi):
    """Independent CDF for a rounded bounded normal or median/IQR lognormal component."""
    dist=spec.get("dist")
    if dist=="truncated_normal":
        cdf=NormalDist(spec["mean"],spec["sd"]).cdf
    elif dist=="lognormal_iqr":
        sigma=(math.log(spec["q3"])-math.log(spec["q1"]))/(2*0.67449)
        z=NormalDist(math.log(spec["median"]),sigma)
        cdf=lambda y: z.cdf(math.log(y)) if y>0 else 0.0
    else:
        return None
    if cut+.5 <= lo:
        return 0.0
    if cut+.5 >= hi:
        return 1.0
    return (cdf(cut+.5)-cdf(lo))/(cdf(hi)-cdf(lo))


def _mrs_targets(shares, cap, p5=0.0):
    """Condition the independent mRS reference on G1.15 and the support cap.

    The source shares are conditional on mRS <= 4. Mix in the separate
    month-three mass for 5 before excluding zero and normalising.
    """
    source_total = sum(shares)
    weights = [(1 - p5) * x / source_total for x in shares] + [p5]
    weights = [w if 1 <= j <= cap else 0.0 for j, w in enumerate(weights)]
    total = sum(weights)
    return [w / total for w in weights]


def _preselection(bank, mode, w, n, seed):
    """Independent one-pass draws before full-profile selection. No real data.

    Compare bank inputs with the actual component implementations. Fixed-n
    Hoeffding inequalities for bounded independent draws allow simultaneous
    comparisons of heterogeneous, independent model proposals.
    """
    sampler = DagSampler(bank, mode, w)
    ctx = Context(rng=random.Random(seed+90281), locks={})
    seen = defaultdict(list)
    def measure(name, event, probability):
        seen[name].append((int(event), probability))
    def target(k):
        return sum(w * s["p"] for w,s in sampler._components(k))
    def ctargets(k):
        out=Counter()
        for weight,s in sampler._components(k):
            out.update({x: weight*p for x,p in s["probs"].items()})
        return out
    flags = {k:target("basic."+k) for k in ("married", "living_with_helper", "hypertension", "hyperlipidaemia", "diabetes")}
    if any("probs" not in s for _,s in sampler._components("stroke.nihss_severity")):
        raise ValueError("diagnostics requires categorised NIHSS targets")
    cats = {k:ctargets(k) for k in ("stroke.nihss_severity","stroke.phase","basic.language")}
    if "basic.ethnicity" in bank.params:
        cats["basic.ethnicity"] = ctargets("basic.ethnicity")
    score_bins = bank.params["stroke.nihss_score"].get("empirical_subbands")
    mrs_inputs = bank.params["stroke.mrs_current"].get("mrs_le4_subacute_ischaemic")
    mrs5 = bank.params["stroke.mrs_current"].get("mrs5_first_ever_month3")
    if sampler.elig.get("allowed_languages"):
        a = sampler.elig["allowed_languages"]
        v = {k:p for k,p in cats["basic.language"].items() if k in a}
        cats["basic.language"] = {k:p/sum(v.values()) for k,p in v.items()}
    continuous=[]
    for k, cuts in [("age",(45,55,65,75,85)),("education_years",(6,10,14,18))]:
        for cut in cuts:
            p=0.0
            for weight,spec in sampler._components("basic."+k):
                lo,hi=((sampler.elig["age_low"],sampler.elig["age_high"]) if k=="age" else
                       (spec.get("low",0),spec.get("high",22)))
                cp=_rounded_cdf(spec,cut,lo,hi)
                if cp is None:
                    break
                p+=weight*cp
            else:
                continuous.append((k,cut,p))
    for _ in range(n):
        ctx.profile, ctx.prov = {}, {}
        sampler._block1(ctx)
        sampler._block2(ctx)
        sampler._block3(ctx)
        sampler._block5(ctx)
        b1,b2,b3,b5 = (ctx.profile[k] for k in ("1_basic_info","2_stroke_severity_course","3_cognition","5_emotion_associated"))
        for key,p in flags.items():
            measure("basic."+key, b1[key], p)
        for key,cut,p in continuous:
            measure(f"basic.{key} <= {cut}",b1[key]<=cut,p)
        measure("basic.male", b1["sex"]=="male", target("basic.male"))
        measure("basic.living_with_family", b1["living_with_family"], 1.0 if b1["married"] else target("basic.living_with_family"))
        measure("stroke.ischaemic", b2["subtype"]=="ischaemic", target("stroke.ischaemic"))
        measure("stroke.recurrent", b2["recurrence"]=="recurrent", target("stroke.recurrent"))
        for key, obs in [("stroke.nihss_severity",b2["nihss_severity"]),("stroke.phase",sampler._phase_key(ctx)),("basic.language",b1["language"])]:
            for val,p in cats[key].items():
                measure(key+"="+val, obs==val, p)
        if "basic.ethnicity" in cats:
            for val,p in cats["basic.ethnicity"].items():
                measure("basic.ethnicity="+val,b1["ethnicity"]==val,p)
        if score_bins:
            sev=b2["nihss_severity"]
            bins=score_bins["table"][sev]
            for interval,count in bins.items():
                low,high=map(int,interval.split("-"))
                measure(f"stroke.nihss_score {interval} | {sev}",
                        low<=b2["nihss_score"]<=high,count/sum(bins.values()))
        shares = None
        if mrs_inputs and b2["subtype"] == "ischaemic" and 3 <= b2["time_since_stroke_months"] <= 5:
            for band, row in mrs_inputs["table"].items():
                low, high = map(int, band.split("-"))
                if low <= b2["nihss_score"] <= high:
                    shares = row
                    break
        if shares is not None and b2["mrs_current"] <= 4:
            cap=min(4,sampler.elig["max_mrs"])
            if not (b1["living_with_family"] or b1["living_with_helper"]):
                cap=min(cap,2 if b1["caregiver_role"]=="none" else 3)
            for j, expected in enumerate(_mrs_targets(shares, cap)[:5]):
                measure(f"stroke.mrs_current={j} | ischaemic, 3-5 mo, mRS <=4; adjusted for NIHSS, support and G1.15",
                        b2["mrs_current"] == j, expected)
        phase=sampler._phase_key(ctx)
        no_coresident=not b1["living_with_family"] and not b1["living_with_helper"]
        if mrs5 and sampler.elig["max_mrs"]>=5 and not no_coresident and b2["time_since_stroke_months"]==3 and b2["recurrence"]=="first_ever":
            for br,p in mrs5["table"].items():
                low,high=map(int,br.split("-"))
                if low<=b2["nihss_score"]<=high:
                    if shares is None:
                        prior = bank.params["stroke.mrs_current"]["prior"]["table"][b2["nihss_severity"]]["subacute"]
                        shares = [prior[str(j)] for j in range(5)]
                    measure("stroke.mrs_current=5 | first stroke, month 3, permissible support, NIHSS band and G1.15",
                            b2["mrs_current"] == 5, _mrs_targets(shares, 5, p)[5])
        phase_spec=bank.params["cognition.trajectory"].get("public_by_phase",{}).get(phase,{})
        phase_probs=phase_spec.get("probs")
        mixed=phase_spec.get("population_scope")=="mixed_recurrence"
        if phase_probs and (mixed or b2["recurrence"]=="first_ever"):
            for label,p in phase_probs.items():
                scope="mixed recurrence" if mixed else "first stroke"
                measure(f"cognition.trajectory={label} | {phase}, {scope}",b3["trajectory"]==label,p)
        # Intercept calibration uses a fixed 3000-draw independent approximation.
        measure("cognition.major_vci", b3["overall_vci"]=="major_vci", target("cognition.major_vci"))
        for name,(p,_,_,_) in sampler._emotion_terms(ctx).items():
            measure("emotion."+name, b5[name]!="none", p)
            if name!="sleep_disturbance" and b5[name]!="none":
                cfg=bank.params["emotion.marked_given_present"]
                ref=cfg.get("fatigue_public" if name=="fatigue" else "mood_public",{}).get("table",{}).get(name,{})
                mark=ref[phase] if phase in ref else cfg["prior"]["p"]
                measure(f"emotion.{name}=marked | present, {phase}",b5[name]=="marked",mark)
    out=[]
    for key, values in sorted(seen.items()):
        achieved = _mean(v for v,p in values)
        target_p = _mean(p for v,p in values)
        absolute = all(p==values[0][1] for v,p in values)
        # With a random profile-specific target, event-target has width <= 2.
        width = 1 if absolute else 2
        subsample=len(values)
        tol = width*math.sqrt(math.log(2*len(seen)/_ALPHA)/(2*subsample))
        # Independent calibration error is present for these intercepts;
        # nominal tolerance does not correct selection against clinical cohorts.
        out.append({"input":key, "n":subsample, "observed":round(achieved,5), "target":round(target_p,5),
                    "tolerance":round(tol,5), "pass":abs(achieved-target_p)<=tol})
    return out


def _rate(xs, f):
    xs = list(xs)
    return sum(1 for x in xs if f(x)) / len(xs) if xs else float("nan")


def _mean(vals):
    vals = list(vals)
    return sum(vals) / len(vals) if vals else float("nan")


def _phi(pairs):
    """Pearson correlation of two binary indicators."""
    n = len(pairs)
    if not n:
        return float("nan")
    a = sum(x for x, _ in pairs) / n
    b = sum(y for _, y in pairs) / n
    cov = sum((x - a) * (y - b) for x, y in pairs) / n
    sa = math.sqrt(a * (1 - a))
    sb = math.sqrt(b * (1 - b))
    return cov / (sa * sb) if sa > 0 and sb > 0 else float("nan")


def _blend(bank, key, mode, w, phase=None):
    p = bank.params[key]
    base = (p.get("public_by_phase") or {}).get(phase) if phase else None
    base = base or p.get("public") or p.get("prior")
    tyb = p.get("tyb")
    if mode == "clinical_spectrum" or w == 0 or not tyb:
        return (base or tyb)
    if not base:
        return tyb
    out = {}
    for k in ("p", "mean"):
        if k in base and k in tyb:
            out[k] = (1 - w) * base[k] + w * tyb[k]
    return out


def run(bank, n=5000, seed=20261205, population_mode="rehab_eligible", w_tyb=None):
    if n < 2:
        raise ValueError("diagnostics requires at least two profiles per population mode")
    profiles, stats = generate(bank, [("natural", {}, n)], seed=seed, population_mode=population_mode, w_tyb=w_tyb)
    for prof in profiles:
        prof.pop("provenance", None)  # discard bulky unused synthetic traces
    w = stats["w_tyb"]
    elig = bank.modes[population_mode]["eligibility"]
    band = {k: tuple(v) for k, v in bank.params["cognition.moca_synthesis"]["prior"]["band"].items()}
    P = profiles
    b = lambda blk: [p[blk] for p in P]  # noqa: E731

    rows = []

    def add(name, achieved, target=None, note=""):
        rows.append({"check": name, "achieved": round(achieved, 4) if isinstance(achieved, float) else achieved,
                     "input_or_target": (round(target, 4) if isinstance(target, float) else target), "note": note})

    add("mean age", _mean(x["age"] for x in b("1_basic_info")),
        _blend(bank, "basic.age", population_mode, w).get("mean"), "truncated to the population-mode bounds")
    add("male share", _rate(b("1_basic_info"), lambda x: x["sex"] == "male"),
        _blend(bank, "basic.male", population_mode, w)["p"])
    add("mean education years", _mean(x["education_years"] for x in b("1_basic_info")),
        _blend(bank, "basic.education_years", population_mode, w).get("mean"))
    add("hypertension", _rate(b("1_basic_info"), lambda x: x["hypertension"]),
        _blend(bank, "basic.hypertension", population_mode, w)["p"])
    add("ischaemic share", _rate(b("2_stroke_severity_course"), lambda x: x["subtype"] == "ischaemic"),
        _blend(bank, "stroke.ischaemic", population_mode, w)["p"])
    add("recurrent share", _rate(b("2_stroke_severity_course"), lambda x: x["recurrence"] == "recurrent"),
        _blend(bank, "stroke.recurrent", population_mode, w)["p"])
    add("acute phase count", sum(x["phase"] not in ("subacute", "chronic") for x in b("2_stroke_severity_course")), 0)
    add("subacute share", _rate(b("2_stroke_severity_course"), lambda x: x["phase"] == "subacute"))
    nihss_param = bank.params["stroke.nihss_severity"]
    nihss_input = (nihss_param.get("public") or nihss_param["prior"])["probs"]["severe"]
    add("NIHSS severe share", _rate(b("2_stroke_severity_course"), lambda x: x["nihss_severity"] == "severe"), nihss_input,
        "Public or prior input. The formal pre-selection check below tests the mode-specific mixture.")
    add("major VCI share", _rate(b("3_cognition"), lambda x: x["overall_vci"] == "major_vci"),
        _blend(bank, "cognition.major_vci", population_mode, w)["p"],
        "intercept calibrated so the pre-gate average equals the base; rehab mode then excludes MoCA below the floor")
    for d in DOMAINS:
        ds = bank.params["cognition.domain_impaired"].get("public", {})
        dom_target = (ds.get("p_by_domain") or ds.get("by_domain") or {}).get(d, ds.get("p"))
        add(f"domain impaired: {d}", _rate(b("3_cognition"), lambda x, d=d: x["domains"][d] != "none"), dom_target,
            "STROKOG all-stroke rate is the base; the sample is PSCI-selected (>= 1 impaired domain), so higher rates are expected")
    for sev in ("mild", "moderate", "severe"):
        grp = [p for p in P if p["2_stroke_severity_course"]["nihss_severity"] == sev]
        add(f"major VCI share | NIHSS {sev}", _rate(grp, lambda p: p["3_cognition"]["overall_vci"] == "major_vci"),
            None, f"n = {len(grp)}; OXVASC 1-year dementia 8.2% (NIHSS < 3) vs 34.4% (NIHSS > 10) in an all-stroke cohort")
    rule = bank.params["cognition.major_vci_pathway"]["prior"]
    mild_major = [p for p in P if p["2_stroke_severity_course"]["nihss_severity"] in rule["applies_to_nihss_severity"]
                  and p["3_cognition"]["overall_vci"] == "major_vci"]
    add("mild stroke x major VCI without a pathway (count)",
        sum(not [x for x in p["3_cognition"]["major_vci_pathway"] if x != "index_stroke_moderate_or_severe"]
            for p in mild_major), 0, f"{len(mild_major)} mild-stroke major-VCI profiles in total")
    for pw in ("recurrent_stroke", "small_vessel_disease", "strategic_infarct", "low_cognitive_reserve"):
        add(f"pathway present: {pw} (share of mild stroke x major VCI)",
            _rate(mild_major, lambda p, pw=pw: pw in p["3_cognition"]["major_vci_pathway"]), None,
            "pathways can co-occur")
    add("strategic infarct share", _rate(b("2_stroke_severity_course"), lambda x: x["strategic_location"] != "none"),
        None, "Tier 4 occurrence rates by archetype")
    mild = [x["moca_total"] for x in b("3_cognition") if x["overall_vci"] == "mild_vci"]
    major = [x["moca_total"] for x in b("3_cognition") if x["overall_vci"] == "major_vci"]
    add("mean MoCA, mild VCI", _mean(mild), bank.params["cognition.moca_synthesis"]["calibration_target_tyb"]["mean"],
        "TYB descriptive comparison (MoCA < 26 survivors), Tier 3")
    add("mean MoCA, major VCI", _mean(major) if major else float("nan"))
    def phase_target(key):
        tot = 0.0
        for p in P:
            s2 = p["2_stroke_severity_course"]
            ph = "subacute" if s2["phase"] == "subacute" else f"chronic_{s2['chronic_subphase']}"
            tot += _blend(bank, key, population_mode, w, ph)["p"]
        return tot / len(P)
    for name in ("depression", "anxiety", "fatigue"):
        add(f"{name} any", _rate(b("5_emotion_associated"), lambda x, n=name: x[n] != "none"),
            phase_target(f"emotion.{name}"), "phase-weighted literature/TYB base; intercept calibrated, OR shifts redistribute it")
    add("sleep disturbance", _rate(b("5_emotion_associated"), lambda x: x["sleep_disturbance"] == "present"),
        phase_target("emotion.sleep_disturbance"), "Hasan 2021 phase-specific insomnia prevalence")
    add("aphasia any (all profiles)", _rate(b("6_communication"), lambda x: x["aphasia"] != "none"),
        "30-34% (Flowers 2016)", "calibration reference only; this sample is post-acute and PSCI-selected")

    # copula signs
    E = b("5_emotion_associated")
    phi_da = _phi([(x["depression"] != "none", x["anxiety"] != "none") for x in E])
    phi_fs = _phi([(x["fatigue"] != "none", x["sleep_disturbance"] == "present") for x in E])
    effects = []

    def eff(name, a, b_, expect):
        ok = (a > b_) if expect == ">" else (a < b_)
        effects.append({"effect": name, "group_a": round(a, 4), "group_b": round(b_, 4), "expected": f"A {expect} B",
                        "pass": bool(ok)})

    eff("copula: phi(depression, anxiety) vs 0", phi_da, 0.0, ">")
    eff("copula: phi(fatigue, sleep disturbance) vs 0", phi_fs, 0.0, ">")
    left = [p for p in P if p["2_stroke_severity_course"]["hemisphere_archetype"] == "left_hemisphere"]
    right = [p for p in P if p["2_stroke_severity_course"]["hemisphere_archetype"] == "right_hemisphere"]
    eff("aphasia rate: left vs right hemisphere", _rate(left, lambda p: p["6_communication"]["aphasia"] != "none"),
        _rate(right, lambda p: p["6_communication"]["aphasia"] != "none"), ">")
    eff("visuospatial impairment: right vs left hemisphere",
        _rate(right, lambda p: p["3_cognition"]["domains"]["visuospatial"] != "none"),
        _rate(left, lambda p: p["3_cognition"]["domains"]["visuospatial"] != "none"), ">")

    def share_done(ps):
        items = [v for p in ps for v in p["4_daily_life_func"]["cognitive_iadls"].values()]
        return _rate(items, lambda v: v == "done_by_others")
    maj = [p for p in P if p["3_cognition"]["overall_vci"] == "major_vci"]
    mil = [p for p in P if p["3_cognition"]["overall_vci"] == "mild_vci"]
    eff("cognitive IADL done-by-others share: major vs mild VCI", share_done(maj), share_done(mil), ">")
    sev_s = [p for p in P if p["2_stroke_severity_course"]["nihss_severity"] == "severe"]
    sev_m = [p for p in P if p["2_stroke_severity_course"]["nihss_severity"] == "mild"]
    eff("major VCI: severe vs mild index stroke", _rate(sev_s, lambda p: p["3_cognition"]["overall_vci"] == "major_vci"),
        _rate(sev_m, lambda p: p["3_cognition"]["overall_vci"] == "major_vci"), ">")
    strat = [p for p in P if p["2_stroke_severity_course"]["strategic_location"] != "none"]
    nostrat = [p for p in P if p["2_stroke_severity_course"]["strategic_location"] == "none"]
    eff("major VCI: strategic infarct vs none", _rate(strat, lambda p: p["3_cognition"]["overall_vci"] == "major_vci"),
        _rate(nostrat, lambda p: p["3_cognition"]["overall_vci"] == "major_vci"), ">")
    low = [p for p in P if p["3_cognition"]["moca_total"] <= 21]
    high = [p for p in P if p["3_cognition"]["moca_total"] >= 24]
    eff("mostly-short turns: MoCA <= 21 vs MoCA >= 24",
        _rate(low, lambda p: p["6_communication"]["turn_length"] == "mostly_short"),
        _rate(high, lambda p: p["6_communication"]["turn_length"] == "mostly_short"), ">")
    eff("depression any: major vs mild VCI", _rate(maj, lambda p: p["5_emotion_associated"]["depression"] != "none"),
        _rate(mil, lambda p: p["5_emotion_associated"]["depression"] != "none"), ">")
    fat_m = [p for p in P if p["5_emotion_associated"]["fatigue"] == "marked"]
    fat_n = [p for p in P if p["5_emotion_associated"]["fatigue"] == "none"]
    eff("tires quickly: marked vs no fatigue",
        _rate(fat_m, lambda p: p["6_communication"]["conversational_stamina"] == "tires_quickly"),
        _rate(fat_n, lambda p: p["6_communication"]["conversational_stamina"] == "tires_quickly"), ">")
    eff("underestimates awareness: major vs mild VCI",
        _rate(maj, lambda p: p["7_self_perception"]["awareness"] == "underestimates"),
        _rate(mil, lambda p: p["7_self_perception"]["awareness"] == "underestimates"), ">")
    sub = [p for p in P if p["2_stroke_severity_course"]["phase"] == "subacute"]
    chr_ = [p for p in P if p["2_stroke_severity_course"]["phase"] == "chronic"]
    if sub and chr_:
        eff("improving trajectory: subacute vs chronic", _rate(sub, lambda p: p["3_cognition"]["trajectory"] == "improving"),
            _rate(chr_, lambda p: p["3_cognition"]["trajectory"] == "improving"), ">")
    svd = [p for p in P if p["2_stroke_severity_course"]["hemisphere_archetype"] == "subcortical_svd"]
    if svd:
        eff("subcortical SVD: executive vs verbal_language impairment",
            _rate(svd, lambda p: p["3_cognition"]["domains"]["executive"] != "none"),
            _rate(svd, lambda p: p["3_cognition"]["domains"]["verbal_language"] != "none"), ">")
    mood_pos = [p for p in P if p["5_emotion_associated"]["depression"] != "none"
                or p["5_emotion_associated"]["anxiety"] != "none"]
    mood_neg = [p for p in P if p["5_emotion_associated"]["depression"] == "none"
                and p["5_emotion_associated"]["anxiety"] == "none"]
    if mood_pos and mood_neg:
        eff("over-worried awareness: mood distress vs no mood distress",
            _rate(mood_pos, lambda p: p["7_self_perception"]["awareness"] == "over_worried"),
            _rate(mood_neg, lambda p: p["7_self_perception"]["awareness"] == "over_worried"), ">")

    violations = sum(len(validators.gate1(p, elig, band, rule)) for p in P)
    def forbidden(obj):
        if isinstance(obj, dict):
            return any("apathy" in k.lower() or forbidden(v) for k,v in obj.items())
        return isinstance(obj, list) and any(forbidden(v) for v in obj)
    apathy = sum(forbidden(p) for p in P)
    complete = _complete_marginals(P)
    inputs = _preselection(bank, population_mode, w, n, seed)
    cop = bank.params["emotion.copula"]
    spec_cop = cop.get("public") or cop["prior"]
    pairs = _copula_checks(spec_cop, E, n, seed)
    ok = (len(P)==n and not violations and not apathy and all(r["pass"] for r in complete + inputs + effects)
          and all(r["latent_pass"] and r["observed_direction_pass"] is not False for r in pairs))
    return {
        "evidence_bank_version": bank.meta["version"], "n": n, "seed": seed, "population_mode": population_mode, "w_tyb": w,
        "marginals": rows, "effects": effects,
        "accepted_field_marginals": complete, "preselection_targets": inputs, "copula_pairs": pairs,
        "copula_input_source": spec_cop["source"], "copula_input_note": spec_cop.get("note"),
        "all_checks_pass": ok, "familywise_alpha_per_suite": _ALPHA,
        "gate1_violations_in_final_set": violations,
        "apathy_fields_present": apathy,
        "run_stats": {k: v for k, v in stats.items() if k != "cells"},
    }


def render(results: list) -> str:
    lines = ["# Monte Carlo distribution check", "",
             "The first table compares accepted synthetic profiles with input values for context. Eligibility, conditioning on PSCI and clinical gates change the accepted distribution. These descriptive comparisons do not test population representativeness.", "",
             "Formal checks use pre-specified 1% familywise error per suite. Independent one-pass proposals are compared with the corresponding bank inputs using simultaneous Hoeffding bounds. Sparse conditional strata can have wide tolerances. All accepted structured fields are compared across the first and second halves using two one-sample DKW bounds and a Bonferroni correction. Categorical outcomes have fixed lexical order and list values are sorted combinations. Empty expert-authored text fields are excluded. The JSON includes the full counts and nonexclusive item frequencies. Stability measures reproducibility within the generator.", "",
             "For each symptom pair, fresh Gaussian-copula uniforms are inverted to normal scores. The latent correlation is checked against the bank using a simultaneous Fisher-z tolerance. Binary phi is computed on accepted profiles. A one-sided Fisher exact test with Bonferroni adjustment flags evidence of a reversed direction. Inconclusive signs do not establish an association. Shared covariates and marginal thresholds can change phi. The two original directional checks are also retained. Gate 2 is run separately on the quota batch.", ""]
    for r in results:
        lines += [f"## Population mode `{r['population_mode']}` (n = {r['n']}, seed = {r['seed']}, w_tyb = {r['w_tyb']})", "",
                  "| Check | Achieved | Input / target | Note |", "|---|---|---|---|"]
        for m in r["marginals"]:
            label=m["check"].replace("|","given")
            lines.append(f"| {label} | {m['achieved']} | {m['input_or_target'] if m['input_or_target'] is not None else '-'} | {m['note']} |")
        lines += ["", "### Pre-selection bank targets", "", "| Parameter | n | Observed | Target | Max. absolute difference allowed | Pass |", "|---|---:|---:|---:|---:|---|"]
        for t in r["preselection_targets"]:
            label=t['input'].replace('|','given')
            lines.append(f"| {label} | {t['n']} | {t['observed']} | {t['target']} | {t['tolerance']} | {t['pass']} |")
        lines += ["", "### Accepted profile marginals", "", "| Field | Summary or category counts | Split max. CDF difference | Limit | Pass |", "|---|---|---:|---:|---|"]
        for t in r["accepted_field_marginals"]:
            txt = ", ".join(f"{k}={v}" for k,v in (t.get("summary") or t["counts"]).items())
            if len(txt) > 250:
                txt = f"{len(t['counts'])} combinations. Full counts in JSON."
            lines.append(f"| {t['field']} | {txt} | {t['max_cdf_difference']} | {t['stability_tolerance']} | {t['pass']} |")
        lines += ["", "### All symptom correlations", "",
                  f"Bank source: {r['copula_input_source']}. {r['copula_input_note'] or ''} The binary phi column is on the observed scale.",
                  "", "| Pair | Latent input | Sampled latent | Observed binary phi | Latent pass | Observed direction |", "|---|---:|---:|---:|---|---|"]
        for t in r["copula_pairs"]:
            lines.append(f"| {' / '.join(t['pair'])} | {t['latent_input']} | {t['latent_observed']} | {t['observed_binary_phi']} | {t['latent_pass']} | {t['observed_direction_status']} |")
        lines += ["", "### Directional effects", "", "| Cross-layer / copula effect | Group A | Group B | Expected | Pass |", "|---|---|---|---|---|"]
        for e in r["effects"]:
            lines.append(f"| {e['effect']} | {e['group_a']} | {e['group_b']} | {e['expected']} | {'yes' if e['pass'] else 'NO'} |")
        s = r["run_stats"]
        lines += ["", f"- Gate 1 conflicts caught during sampling, by rule: {s['gate1_conflicts_by_rule']}; "
                      f"local redraws {s['gate1_local_redraws']}; full redraws {s['gate1_full_restarts']}.",
                  f"- Gate 1 violations in the final accepted set: **{r['gate1_violations_in_final_set']}**.",
                  f"- Profiles containing a forbidden symptom field: **{r['apathy_fields_present']}**.",
                  f"- Combined diagnostic status: **{'PASS' if r['all_checks_pass'] else 'FAIL'}**.", ""]
    return "\n".join(lines) + "\n"
