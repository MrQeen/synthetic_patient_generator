"""Five-layer DAG sampler for synthetic PSCI profiles.

Topology (PSCI_synthetic_profile_logic_diagram_20261205.svg):

  Layer 1  evidence bank + quota/query spec
  Layer 2  [1] basic info & reserve -> [2] stroke severity & course (Axis A) -> [3] cognition (Axis B, VICCCS)
  Cross    1 -> 4, 2 -> 5, 3 -> 6 (trunks); 2 (mRS, phase) + 3 (cognitive status) -> 4;
           2 (hemisphere / lesion) -> 6 (aphasia); 3 (cognitive burden) -> 5 (emotion); 5 (fatigue) -> 6 (stamina)
  Layer 3  [4] daily-life function, [5] emotion & associated symptoms (4-D Gaussian copula), [6] communication
  Layer 4  [7] self-perception & awareness (from 4 + 5 + 6, 3 executive / overall, 2 right hemisphere)
  Layer 5  Gate 1 clinical plausibility (local redraw) -> Gate 2 non-identity (full redraw, in generator)

Apathy is not part of the model (blocks 5 and 6 carry no apathy field).

Conditioning (quota / query) is exact rejection sampling: a locked categorical node that has parents is
accepted with probability P(node in locked set | parents) and otherwise the whole draw restarts from
Layer 2, so unlocked ancestors ([1] and unlocked [2] fields) follow their conditional distribution
given the locks. Locked root nodes are sampled from their restricted distribution directly.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import yaml

from .distributions import (Bernoulli, Categorical, GaussianCopula, LogNormalFromIQR, TruncatedNormal,
                            expit, logit, logit_shift, ordinal_from_uniform)
from . import validators
from .exporters import public_profile

DOMAINS = ("executive", "attention", "memory", "verbal_language", "visuospatial")
LEVELS = ("none", "mild", "moderate", "severe")
LEVEL_RANK = {v: i for i, v in enumerate(LEVELS)}
IADL_ITEMS = ("money", "medication", "appointments", "shopping")
BLOCKS = ("1_basic_info", "2_stroke_severity_course", "3_cognition", "4_daily_life_func",
          "5_emotion_associated", "6_communication", "7_self_perception")

# ------------------------------------------------------------------ field vocabulary (for --where validation)
BOOL = {"true", "false"}
FIELD_VALUES = {
    "1_basic_info.sex": {"male", "female"},
    "1_basic_info.ethnicity": {"chinese", "malay", "indian", "other_or_unspecified"},
    "1_basic_info.language": {"english", "mandarin", "english_and_mandarin", "malay", "tamil"},
    "1_basic_info.married": BOOL,
    "1_basic_info.living_with_family": BOOL,
    "1_basic_info.living_with_helper": BOOL,
    "1_basic_info.caregiver_role": {"spouse", "adult_child", "other_family", "domestic_helper", "none"},
    "1_basic_info.hypertension": BOOL,
    "1_basic_info.hyperlipidaemia": BOOL,
    "1_basic_info.diabetes": BOOL,
    "2_stroke_severity_course.phase": {"subacute", "chronic"},
    "2_stroke_severity_course.chronic_subphase": {"6_to_12m", "gt_1y", "not_applicable"},
    "2_stroke_severity_course.subtype": {"ischaemic", "haemorrhagic"},
    "2_stroke_severity_course.recurrence": {"first_ever", "recurrent"},
    "2_stroke_severity_course.nihss_severity": {"mild", "moderate", "severe"},
    "2_stroke_severity_course.hemisphere_archetype": {"left_hemisphere", "right_hemisphere", "subcortical_svd",
                                                      "posterior_circulation"},
    "2_stroke_severity_course.strategic_location": {"left_frontotemporal", "left_thalamus", "right_parietal", "none"},
    "3_cognition.overall_vci": {"mild_vci", "major_vci"},
    "3_cognition.impairment_level": {"mild", "moderate", "major"},
    "3_cognition.major_vci_pathway": {"index_stroke_moderate_or_severe", "recurrent_stroke", "small_vessel_disease",
                                      "strategic_infarct", "low_cognitive_reserve", "not_applicable"},
    "3_cognition.trajectory": {"improving", "stable", "declining"},
    "4_daily_life_func.need_assistance_level": {"independent", "minimal_assist", "moderate_assist",
                                                "dependent_physical"},
    "4_daily_life_func.rtw_readiness": {"retired", "ready_or_returned", "ready_with_adjustments", "not_ready"},
    "5_emotion_associated.depression": {"none", "mild", "marked"},
    "5_emotion_associated.anxiety": {"none", "mild", "marked"},
    "5_emotion_associated.fatigue": {"none", "mild", "marked"},
    "5_emotion_associated.sleep_disturbance": {"none", "present"},
    "6_communication.aphasia": {"none", "mild", "moderate", "severe"},
    "6_communication.word_finding_or_repair": {"rare", "occasional", "frequent"},
    "6_communication.follow_up": {"normal", "needs_slower_or_repeated"},
    "6_communication.topic_maintenance": {"stable", "occasional_drift", "frequent_drift"},
    "6_communication.conversational_stamina": {"full_session", "tires_second_half", "tires_quickly"},
    "6_communication.turn_length": {"mostly_short", "mixed", "long"},
    "7_self_perception.awareness": {"accurate", "over_worried", "underestimates"},
}
for _d in DOMAINS:
    FIELD_VALUES[f"3_cognition.domains.{_d}"] = set(LEVELS)
for _i in IADL_ITEMS:
    FIELD_VALUES[f"4_daily_life_func.cognitive_iadls.{_i}"] = {"independent", "needs_reminders", "done_by_others"}
NUMERIC_FIELDS = {
    "1_basic_info.age", "1_basic_info.education_years", "2_stroke_severity_course.nihss_score",
    "2_stroke_severity_course.mrs_current", "2_stroke_severity_course.time_since_stroke_months",
    "2_stroke_severity_course.time_since_stroke_years", "3_cognition.moca_total",
}
BLOCK_ALIASES = {
    "basic": "1_basic_info", "1": "1_basic_info",
    "stroke": "2_stroke_severity_course", "2": "2_stroke_severity_course",
    "cognition": "3_cognition", "3": "3_cognition",
    "daily": "4_daily_life_func", "4": "4_daily_life_func",
    "emotion": "5_emotion_associated", "5": "5_emotion_associated",
    "communication": "6_communication", "comm": "6_communication", "6": "6_communication",
    "self": "7_self_perception", "7": "7_self_perception",
}
FIELD_ALIASES = {
    "2_stroke_severity_course.severity": "2_stroke_severity_course.nihss_severity",
    "2_stroke_severity_course.mrs": "2_stroke_severity_course.mrs_current",
    "2_stroke_severity_course.hemisphere": "2_stroke_severity_course.hemisphere_archetype",
    "3_cognition.overall": "3_cognition.overall_vci",
    "3_cognition.level": "3_cognition.impairment_level",
    "3_cognition.moca": "3_cognition.moca_total",
    "3_cognition.pathway": "3_cognition.major_vci_pathway",
    "2_stroke_severity_course.strategic": "2_stroke_severity_course.strategic_location",
    "4_daily_life_func.iadl": "4_daily_life_func.cognitive_iadls",
}
VALUE_ALIASES = {"3_cognition.overall_vci": {"mild": "mild_vci", "major": "major_vci"}}


class Restart(Exception):
    """Raised when a draw is incompatible with the locks; the profile is redrawn from Layer 2."""


class ConditionError(ValueError):
    """Raised for invalid or unreachable query/quota conditions."""


@dataclass
class Lock:
    path: str
    op: str  # "=" (value set) or "range" (numeric bounds from >= and/or <=)
    values: tuple = ()
    lo: float | None = None
    hi: float | None = None

    def match(self, value) -> bool:
        if self.op == "=":
            if isinstance(value, (list, tuple)):  # list-valued field (major_vci_pathway): any element matches
                return any(_norm(v) in self.values for v in value)
            return _norm(value) in self.values
        try:
            x = float(value)
        except (TypeError, ValueError):
            return False
        return (self.lo is None or x >= self.lo) and (self.hi is None or x <= self.hi)

    def describe(self) -> str:
        if self.op == "=":
            return f"{self.path}={'|'.join(self.values)}"
        parts = []
        if self.lo is not None:
            parts.append(f"{self.path}>={self.lo:g}")
        if self.hi is not None:
            parts.append(f"{self.path}<={self.hi:g}")
        return " & ".join(parts)


def _norm(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip().lower()


def canonical_path(key: str) -> str:
    parts = key.strip().split(".")
    if parts[0] in BLOCK_ALIASES:
        parts[0] = BLOCK_ALIASES[parts[0]]
    if parts[0] not in BLOCKS:
        raise ConditionError(f"unknown block in '{key}'; use one of {sorted(BLOCK_ALIASES)} or {BLOCKS}")
    path = ".".join(parts)
    for alias, target in FIELD_ALIASES.items():
        if path == alias or path.startswith(alias + "."):
            path = target + path[len(alias):]
    if parts[0] == "3_cognition" and len(parts) == 2 and parts[1] in DOMAINS:
        path = f"3_cognition.domains.{parts[1]}"
    return path


def parse_condition(text: str) -> Lock:
    for op in (">=", "<=", "="):
        if op in text:
            key, raw = text.split(op, 1)
            break
    else:
        raise ConditionError(f"condition '{text}' needs '=', '>=' or '<='")
    path = canonical_path(key)
    raw = raw.strip()
    if path not in FIELD_VALUES and path not in NUMERIC_FIELDS:
        raise ConditionError(f"field '{key}' ({path}) cannot be locked; lockable fields: "
                             f"{sorted(set(FIELD_VALUES) | NUMERIC_FIELDS)}")
    if op != "=":
        if path not in NUMERIC_FIELDS:
            raise ConditionError(f"'{op}' needs a numeric field, got {path}")
        x = float(raw)
        return Lock(path, "range", lo=x if op == ">=" else None, hi=x if op == "<=" else None)
    values = tuple(_norm(v) for v in raw.split("|") if v.strip())
    if path == "2_stroke_severity_course.phase" and "acute" in values:
        raise ConditionError("the acute (inpatient) phase is excluded by design; use subacute or chronic")
    alias = VALUE_ALIASES.get(path, {})
    values = tuple(alias.get(v, v) for v in values)
    if path in FIELD_VALUES:
        bad = [v for v in values if v not in FIELD_VALUES[path]]
        if bad:
            raise ConditionError(f"invalid value(s) {bad} for {path}; allowed: {sorted(FIELD_VALUES[path])}")
    else:
        for v in values:
            try:
                float(v)
            except ValueError as exc:
                raise ConditionError(f"{path} needs numeric values, got {v}") from exc
        values = tuple(_norm(float(v)) for v in values)
    return Lock(path, "=", values=values)


def parse_conditions(items) -> dict:
    locks = {}
    for item in items or []:
        lock = parse_condition(item)
        prev = locks.get(lock.path)
        if prev is not None:
            if prev.op == lock.op == "range":  # combine age>=56 and age<=60 into one range
                lo = lock.lo if lock.lo is not None else prev.lo
                hi = lock.hi if lock.hi is not None else prev.hi
                if (lock.lo is not None and prev.lo is not None) or (lock.hi is not None and prev.hi is not None):
                    raise ConditionError(f"bound given twice for {lock.path}")
                if lo is not None and hi is not None and lo > hi:
                    raise ConditionError(f"empty range for {lock.path}")
                locks[lock.path] = Lock(lock.path, "range", lo=lo, hi=hi)
                continue
            raise ConditionError(f"field locked twice: {lock.path}")
        locks[lock.path] = lock
    return locks


def locks_from_mapping(mapping: dict) -> dict:
    """Quota YAML form: {key: value | [values] | '>=n'}."""
    items = []
    for key, value in (mapping or {}).items():
        if isinstance(value, (list, tuple)):
            items.append(f"{key}={'|'.join(_norm(v) for v in value)}")
        elif isinstance(value, str) and value.strip()[:2] in (">=", "<="):
            items.append(f"{key}{value.strip()}")
        else:
            items.append(f"{key}={_norm(value)}")
    return parse_conditions(items)


def get_path(profile: dict, path: str):
    node = profile
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


# ------------------------------------------------------------------ evidence bank access
class EvidenceBank:
    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            self.raw = yaml.safe_load(fh)
        self.path = str(path)
        self.params = self.raw["parameters"]
        self.sources = self.raw["sources"]
        self.modes = self.raw["population_modes"]
        self.validation = self.raw["validation"]
        self.meta = self.raw["meta"]
        problems = self.audit()
        if problems:
            raise ValueError("evidence bank audit failed:\n" + "\n".join(problems))

    def iter_specs(self):
        """Yield (param_key, slot, spec) for every sourced spec, including effects."""
        for key, p in self.params.items():
            for slot, group in p.items():
                if isinstance(group, dict):
                    if "source" in group:
                        yield key, slot, group
                    else:
                        for name, spec in group.items():
                            if isinstance(spec, dict) and "source" in spec:
                                yield key, f"{slot}.{name}", spec
            for eff in p.get("effects") or []:
                yield key, f"effect:{eff['id']}", eff

    def audit(self):
        problems = []
        for key, slot, spec in self.iter_specs():
            src, tier = spec.get("source"), spec.get("tier")
            if src not in self.sources:
                problems.append(f"{key}/{slot}: unknown source {src}")
            if tier not in (1, 2, 3, 4):
                problems.append(f"{key}/{slot}: tier must be 1-4")
            if tier == 4 and spec.get("expert_review_required") is not True:
                problems.append(f"{key}/{slot}: Tier 4 must carry expert_review_required: true")
            if spec.get("formula") and (tier != 2 or spec.get("expert_review_required") is not True):
                problems.append(f"{key}/{slot}: formula-derived inputs require Tier 2 and expert_review_required")
            if tier in (1, 2) and src in self.sources:
                s = self.sources[src]
                if not (s.get("doi") or s.get("url") or s.get("pmid")):
                    problems.append(f"{key}/{slot}: Tier {tier} source {src} lacks DOI/URL/PMID")
                if src in ("EXPERT_PRIOR", "TYB_V1_AGG", "TYB_CORPUS_AGG"):
                    problems.append(f"{key}/{slot}: Tier {tier} cannot cite {src}")
            if tier == 3 and src not in ("TYB_V1_AGG", "TYB_CORPUS_AGG"):
                problems.append(f"{key}/{slot}: Tier 3 must cite a TYB aggregate")
            if src == "EXPERT_PRIOR" and tier != 4:
                problems.append(f"{key}/{slot}: EXPERT_PRIOR must be Tier 4")
            # Synthea GMF Level 1 style check: probability vectors sum to 1.0
            if isinstance(spec.get("probs"), dict):
                tot = sum(spec["probs"].values())
                if any(v < 0 for v in spec["probs"].values()) or abs(tot - 1.0) > 1e-6:
                    problems.append(f"{key}/{slot}: probs must be non-negative and sum to 1.0 (got {tot})")
        return problems


@dataclass
class Context:
    rng: random.Random
    locks: dict
    profile: dict = field(default_factory=dict)
    prov: dict = field(default_factory=dict)


def _tier_label(tier):
    return {1: "Tier 1", 2: "Tier 2", 3: "Tier 3",
            4: "Tier 4 (expert_prior, expert_review_required: true)"}[tier]


class DagSampler:
    """Draws one profile at a time through Layers 2-4 and applies Gate 1 with local redraws."""

    def __init__(self, bank: EvidenceBank, population_mode: str = "rehab_eligible", w_tyb: float | None = None):
        if population_mode not in bank.modes:
            raise ValueError(f"unknown population_mode {population_mode}; choose {sorted(bank.modes)}")
        self.bank = bank
        self.mode = population_mode
        self.mode_cfg = bank.modes[population_mode]
        self.w_tyb = float(self.mode_cfg["w_tyb"] if w_tyb is None else w_tyb)
        if not 0.0 <= self.w_tyb <= 1.0:
            raise ValueError("w_tyb must lie in [0, 1]")
        self.elig = self.mode_cfg["eligibility"]
        self.vcfg = bank.validation
        cop = bank.params["emotion.copula"].get("public") or bank.params["emotion.copula"]["prior"]
        self.copula = GaussianCopula(cop["variables"], cop["corr"])
        band = bank.params["cognition.moca_synthesis"]["prior"]["band"]
        self.moca_band = {k: tuple(v) for k, v in band.items()}
        self.pathway_rule = bank.params["cognition.major_vci_pathway"]["prior"]
        self.stats = {"conditional_restarts": 0, "gate1_conflicts": {}, "gate1_local_redraws": 0,
                      "gate1_full_restarts": 0}
        self.calib = {}
        self._calibrate()
        trajectory = bank.params["cognition.trajectory"]
        rr = sum(w*sp["p"] for w,sp in self._components("stroke.recurrent"))
        for ph,sp in trajectory.get("public_by_phase",{}).items():
            if sp.get("population_scope") == "mixed_recurrence":
                target = sp["probs"]["declining"]
                beta = math.log(trajectory["effects"][0]["or"])
                lo,hi=-10.,10.
                for _ in range(60):
                    mid=(lo+hi)/2
                    a=logit(target)+mid
                    if (1-rr)*expit(a)+rr*expit(a+beta)>target: hi=mid
                    else: lo=mid
                self.calib["trajectory."+ph]=(lo+hi)/2

    # ---------------------------------------------------------- marginal-preserving intercepts
    def _calibrate(self, n=3000, seed=20261205):
        """Shift each OR-adjusted intercept so the population average equals the literature base rate.

        A published prevalence p0 is a population average, while the OR terms are not centred on that
        population. For each such node we solve for delta with mean_i expit(logit(p0_i) + delta + eta_i)
        = mean_i p0_i over n forward draws of the unlocked upstream DAG (fixed internal seed, so results do
        not depend on the user's seed). Draws where major VCI is ruled out (mild index stroke without a
        pathway) contribute 0 to the left side, so the remaining draws carry the whole base rate.
        """
        rng = random.Random(seed)
        ctx = Context(rng=rng, locks={})
        major_rows = []
        for _ in range(n):
            ctx.profile, ctx.prov = {}, {}
            self._block1(ctx)
            self._block2(ctx)
            p0, terms, allowed, _ = self._major_terms(ctx)
            major_rows.append((p0, terms, allowed))
        self.calib["cognition.major_vci"] = _solve_delta(major_rows)
        emo_rows = {k: [] for k in ("depression", "anxiety", "fatigue", "sleep_disturbance")}
        for _ in range(n):
            ctx.profile, ctx.prov = {}, {}
            self._block1(ctx)
            self._block2(ctx)
            self._block3(ctx)
            for name, (p0, terms, _c, _e) in self._emotion_terms(ctx).items():
                emo_rows[name].append((p0, terms))
        for name, rows in emo_rows.items():
            self.calib[f"emotion.{name}"] = _solve_delta(rows)

    # ---------------------------------------------------------- evidence resolution
    def _components(self, key, phase_key=None):
        p = self.bank.params[key]
        base = None
        if phase_key and p.get("public_by_phase"):
            base = p["public_by_phase"][phase_key]
        base = base or p.get("public") or p.get("prior")
        tyb = p.get("tyb")
        if self.mode == "clinical_spectrum" or self.w_tyb == 0.0:
            return [(1.0, base or tyb)]
        if base and tyb:
            return [(1.0 - self.w_tyb, base), (self.w_tyb, tyb)]
        return [(1.0, base or tyb)]

    @staticmethod
    def _prov_entry(key, comps, distribution, parents=(), effects=(), locked=False, extra_specs=()):
        specs = [s for _, s in comps] + list(extra_specs) + list(effects)
        tiers = sorted({s["tier"] for s in specs})
        return {
            "evidence_ids": [key] + [e["id"] for e in effects],
            "sources": sorted({s["source"] for s in specs}),
            "tiers": [_tier_label(t) for t in tiers],
            "weights": [round(w, 3) for w, _ in comps] if len(comps) > 1 else None,
            "distribution": distribution,
            "parents": list(parents),
            "expert_review_required": any(s.get("expert_review_required") or s["tier"] == 4 for s in specs),
            "locked": locked,
        }

    def _set(self, ctx, path, value, prov):
        block, *rest = path.split(".")
        node = ctx.profile.setdefault(block, {})
        for part in rest[:-1]:
            node = node.setdefault(part, {})
        node[rest[-1]] = value
        ctx.prov[path] = prov

    def _draw_cat(self, ctx, path, probs: dict, root=False):
        """Categorical draw honouring a lock on ``path`` (exact conditioning by rejection)."""
        dist = Categorical(probs)
        lock = ctx.locks.get(path)
        if lock is None:
            return dist.sample(ctx.rng), False
        allowed = [k for k in dist.probs if lock.match(k)]
        mass = dist.mass(allowed)
        if mass <= 0.0:
            raise Restart(path)
        if not root and ctx.rng.random() >= mass:
            raise Restart(path)
        return dist.restricted(allowed).sample(ctx.rng), True

    def _draw_cont(self, ctx, path, sampler, root=False, max_local=10000):
        lock = ctx.locks.get(path)
        x = sampler()
        if lock is None:
            return x, False
        tries = 0
        while not lock.match(x):
            if not root:
                raise Restart(path)
            tries += 1
            if tries > max_local:
                raise ConditionError(f"lock {lock.describe()} is unreachable")
            x = sampler()
        return x, True

    def _effects(self, key, covars: dict, target=None):
        effs = [e for e in self.bank.params[key].get("effects") or []
                if target is None or e.get("target") == target]
        terms, used = [], []
        for e in effs:
            cov = e["covariate"]
            x = covars.get(cov, 0.0)  # continuous covariates arrive already centred
            if x:
                terms.append((e["or"], x))
                used.append(e)
        return terms, used, effs

    def _phase_key(self, ctx):
        s = ctx.profile["2_stroke_severity_course"]
        return "subacute" if s["phase"] == "subacute" else f"chronic_{s['chronic_subphase']}"

    # ---------------------------------------------------------- block 1
    def _block1(self, ctx):
        rng, B = ctx.rng, "1_basic_info"
        lo, hi = self.elig["age_low"], self.elig["age_high"]
        comps = self._components("basic.age")

        def age_sampler():
            w, spec = _pick_component(rng, comps)
            return int(round(TruncatedNormal(spec["mean"], spec["sd"], lo, hi).sample(rng)))
        age, locked = self._draw_cont(ctx, f"{B}.age", age_sampler, root=True)
        self._set(ctx, f"{B}.age", age, self._prov_entry(
            "basic.age", comps, f"TruncatedNormal mixture, bounds [{lo}, {hi}] (population mode)", locked=locked))

        comps = self._components("basic.male")
        p = sum(w * s["p"] for w, s in comps)
        sex, locked = self._draw_cat(ctx, f"{B}.sex", {"male": p, "female": 1 - p}, root=True)
        self._set(ctx, f"{B}.sex", sex, self._prov_entry("basic.male", comps, f"Bernoulli(p_male={p:.3f})",
                                                          locked=locked))
        if "basic.ethnicity" in self.bank.params:
            comps = self._components("basic.ethnicity")
            eth, locked = self._draw_cat(ctx, f"{B}.ethnicity", _blend_probs(comps), root=True)
            self._set(ctx, f"{B}.ethnicity", eth, self._prov_entry("basic.ethnicity", comps,
                      "Registry marginal. No downstream effect on language, cognition or behaviour.", locked=locked))

        comps = self._components("basic.education_years")

        def edu_sampler():
            w, spec = _pick_component(rng, comps)
            return int(round(TruncatedNormal(spec["mean"], spec["sd"], spec.get("low", 0), spec.get("high", 22)).sample(rng)))
        edu, locked = self._draw_cont(ctx, f"{B}.education_years", edu_sampler, root=True)
        self._set(ctx, f"{B}.education_years", edu, self._prov_entry(
            "basic.education_years", comps, "TruncatedNormal mixture (cognitive reserve)", locked=locked))

        comps = self._components("basic.language")
        probs = _blend_probs(comps)
        allowed_langs = self.elig.get("allowed_languages")
        if allowed_langs:
            probs = {k: v for k, v in probs.items() if k in allowed_langs}
        lang, locked = self._draw_cat(ctx, f"{B}.language", {k.lower(): v for k, v in probs.items()}, root=True)
        pretty = {k.lower(): k for k in probs}
        self._set(ctx, f"{B}.language", pretty[lang], self._prov_entry("basic.language", comps,
                                                                        _cat_desc(probs), locked=locked))

        flags = {}
        for name in ("married", "living_with_helper"):
            comps = self._components(f"basic.{name}")
            p = sum(w * s["p"] for w, s in comps)
            v, locked = self._draw_cat(ctx, f"{B}.{name}", {"true": p, "false": 1 - p}, root=True)
            flags[name] = v == "true"
            self._set(ctx, f"{B}.{name}", flags[name], self._prov_entry(f"basic.{name}", comps,
                                                                        f"Bernoulli(p={p:.3f})", locked=locked))
        comps = self._components("basic.living_with_family")
        p = 1.0 if flags["married"] else sum(w * s["p"] for w, s in comps)
        v, locked = self._draw_cat(ctx, f"{B}.living_with_family", {"true": p, "false": 1 - p})
        flags["living_with_family"] = v == "true"
        self._set(ctx, f"{B}.living_with_family", flags["living_with_family"], self._prov_entry(
            "basic.living_with_family", comps,
            "fixed true (married)" if flags["married"] else f"Bernoulli(p={p:.3f})",
            parents=["1_basic_info.married"], locked=locked))

        spec = self.bank.params["basic.caregiver_role"]["prior"]
        if flags["married"]:
            row = "married"
        elif flags["living_with_family"]:
            row = "family_not_married"
        elif flags["living_with_helper"]:
            row = "helper_only"
        else:
            row = "alone"
        probs = dict(spec["table"][row])
        if not flags["living_with_helper"]:
            probs.pop("domestic_helper", None)
        if age < spec.get("min_age_for_adult_child", 55):
            probs.pop("adult_child", None)
        if not probs or sum(probs.values()) <= 0:
            probs = {"spouse": 1.0} if flags["married"] else ({"other_family": 1.0} if flags["living_with_family"] else {"none": 1.0})
        v, locked = self._draw_cat(ctx, f"{B}.caregiver_role", probs)
        self._set(ctx, f"{B}.caregiver_role", v, self._prov_entry(
            "basic.caregiver_role", [(1.0, spec)], f"Categorical by living arrangement '{row}' and age >= 55 rule",
            parents=["1_basic_info.age", "1_basic_info.married", "1_basic_info.living_with_family",
                     "1_basic_info.living_with_helper"],
            locked=locked))

        for name in ("hypertension", "hyperlipidaemia", "diabetes"):
            comps = self._components(f"basic.{name}")
            p = sum(w * s["p"] for w, s in comps)
            v, locked = self._draw_cat(ctx, f"{B}.{name}", {"true": p, "false": 1 - p}, root=True)
            self._set(ctx, f"{B}.{name}", v == "true", self._prov_entry(f"basic.{name}", comps,
                                                                        f"Bernoulli(p={p:.3f})", locked=locked))
        self._set(ctx, f"{B}.pre_stroke_work_and_roles", "", {"distribution": "free text placeholder for experts"})

    # ---------------------------------------------------------- block 2
    def _block2(self, ctx):
        rng, B = ctx.rng, "2_stroke_severity_course"
        b1 = ctx.profile["1_basic_info"]
        min_onset = self.elig.get("min_onset_age", 25)
        max_years = max(1.0, float(b1["age"] - min_onset))
        comps = self._components("stroke.phase")
        probs = _blend_probs(comps)
        phase_lock = ctx.locks.get(f"{B}.phase")
        sub_lock = ctx.locks.get(f"{B}.chronic_subphase")
        split = {"subacute": ("subacute", "not_applicable"), "chronic_6_to_12m": ("chronic", "6_to_12m"),
                 "chronic_gt_1y": ("chronic", "gt_1y")}
        allowed = {k: v for k, v in probs.items()
                   if (phase_lock is None or phase_lock.match(split[k][0]))
                   and (sub_lock is None or sub_lock.match(split[k][1]))}
        if not allowed or sum(allowed.values()) <= 0:
            raise ConditionError("phase locks exclude every phase available in this population mode")
        combined = Categorical(allowed).sample(rng)
        phase, sub = split[combined]
        locked = bool(phase_lock or sub_lock)
        self._set(ctx, f"{B}.phase", phase, self._prov_entry("stroke.phase", comps, _cat_desc(probs) +
                                                              "; acute excluded", locked=locked))
        self._set(ctx, f"{B}.chronic_subphase", sub, self._prov_entry("stroke.phase", comps, "split of phase",
                                                                       locked=locked))
        if phase == "subacute":
            spec = self.bank.params["stroke.months_subacute"]["prior"]
            months = rng.randint(spec["low"], spec["high"])
            years = round(months / 12, 2)
            prov = self._prov_entry("stroke.months_subacute", [(1.0, spec)], "UniformInt months [1, 5]",
                                    parents=[f"{B}.phase"])
        elif sub == "6_to_12m":
            spec = self.bank.params["stroke.months_6_to_12"]["prior"]
            months = rng.randint(spec["low"], spec["high"])
            years = round(months / 12, 2)
            prov = self._prov_entry("stroke.months_6_to_12", [(1.0, spec)], "UniformInt months [6, 11]",
                                    parents=[f"{B}.phase"])
        else:
            comps_y = self._components("stroke.years_gt_1y")
            w, spec = _pick_component(rng, comps_y)
            if spec["dist"] == "lognormal_iqr":
                hi_y = max(1.0, min(float(spec["high"]), max_years))
                years = LogNormalFromIQR(spec["median"], spec["q1"], spec["q3"], spec["low"], hi_y).sample(rng)
            else:
                valid_bins = {}
                for k_bin, p_bin in spec["bins"].items():
                    a_b, b_b = (int(x) for x in k_bin.split("-"))
                    if a_b <= max_years:
                        valid_bins[k_bin] = p_bin
                if not valid_bins:
                    valid_bins = {"1-2": 1.0}
                lo_hi = Categorical(valid_bins).sample(rng)
                a, b = (int(x) for x in lo_hi.split("-"))
                hi_cap = min(float(b) + 0.99, max_years)
                years = a + rng.random() * max(0.0, hi_cap - a)
            years = round(min(max_years, max(years, 1.0)), 1)
            months = max(12, int(round(years * 12)))
            years = round(months / 12, 1)
            if b1["age"] - years < min_onset:
                years = round(max(1.0, float(b1["age"] - min_onset)), 1)
                months = max(12, int(math.floor(years * 12)))
                years = round(months / 12, 1)
            prov = self._prov_entry("stroke.years_gt_1y", comps_y,
                                    f"LogNormalFromIQR / binned years capped by onset_age >= {min_onset}",
                                    parents=[f"{B}.phase", "1_basic_info.age"])
        for path, value in ((f"{B}.time_since_stroke_months", months), (f"{B}.time_since_stroke_years", years)):
            lock = ctx.locks.get(path)
            if lock and not lock.match(value):
                raise Restart(path)
            self._set(ctx, path, value, dict(prov, locked=bool(lock)))

        comps = self._components("stroke.ischaemic")
        p = sum(w * s["p"] for w, s in comps)
        v, locked = self._draw_cat(ctx, f"{B}.subtype", {"ischaemic": p, "haemorrhagic": 1 - p}, root=True)
        self._set(ctx, f"{B}.subtype", v, self._prov_entry("stroke.ischaemic", comps, f"Bernoulli(p_ischaemic={p:.3f})",
                                                            locked=locked))
        comps = self._components("stroke.recurrent")
        p = sum(w * s["p"] for w, s in comps)
        v, locked = self._draw_cat(ctx, f"{B}.recurrence", {"recurrent": p, "first_ever": 1 - p}, root=True)
        self._set(ctx, f"{B}.recurrence", v, self._prov_entry("stroke.recurrent", comps,
                                                               f"Bernoulli(p_recurrent={p:.3f})", locked=locked))
        comps = self._components("stroke.nihss_severity")
        probs = _blend_probs(comps)
        sev, locked = self._draw_cat(ctx, f"{B}.nihss_severity", probs, root=True)
        self._set(ctx, f"{B}.nihss_severity", sev, self._prov_entry("stroke.nihss_severity", comps, _cat_desc(probs),
                                                                     locked=locked))
        spec = self.bank.params["stroke.nihss_score"]["prior"]
        t = spec["table"][sev]
        grouped = self.bank.params["stroke.nihss_score"].get("empirical_subbands")
        def draw_score():
            low, high = t["low"], t["high"]
            if grouped:
                band = Categorical(grouped["table"][sev]).sample(rng)
                low, high = map(int, band.split("-"))
            if low == high:
                return low
            return int(round(TruncatedNormal(t["mean"], t["sd"], low, high).sample(rng)))
        score, locked = self._draw_cont(
            ctx, f"{B}.nihss_score", draw_score)
        self._set(ctx, f"{B}.nihss_score", score, self._prov_entry(
            "stroke.nihss_score", [(1.0, spec)], "Recorded NIHSS subband mass with prior within-band rounded truncated normal",
            extra_specs=[grouped] if grouped else [],
            parents=[f"{B}.nihss_severity"], locked=locked))

        comps_arch = self._components("stroke.hemisphere_archetype")
        probs_arch = _blend_probs(comps_arch)
        svd_max = comps_arch[0][1].get("svd_max_nihss", 10)
        if sev == "severe" or score > svd_max or ctx.profile[B]["subtype"] != "ischaemic":
            probs_arch.pop("subcortical_svd", None)
        arch, locked = self._draw_cat(ctx, f"{B}.hemisphere_archetype", probs_arch)
        self._set(ctx, f"{B}.hemisphere_archetype", arch, self._prov_entry(
            "stroke.hemisphere_archetype", comps_arch,
            _cat_desc(probs_arch) + f" (subcortical_svd requires NIHSS <= {svd_max})",
            parents=[f"{B}.nihss_severity", f"{B}.nihss_score"], locked=locked))
        p_sl = self.bank.params["stroke.strategic_location"]
        subtype = ctx.profile[B]["subtype"]
        if subtype in p_sl["prior"].get("applies_to_subtype", [subtype]):
            row = {k: v for k, v in p_sl["prior"]["table"][arch].items() if v > 0}
            sl_desc = f"Categorical given {arch}: " + _cat_desc(row)
        else:
            row = {"none": 1.0}
            sl_desc = f"none ({subtype}: strategic infarct sites are defined for ischaemic stroke only)"
        site, locked = self._draw_cat(ctx, f"{B}.strategic_location", row)
        self._set(ctx, f"{B}.strategic_location", site, self._prov_entry(
            "stroke.strategic_location", [(1.0, p_sl["prior"])], sl_desc,
            parents=[f"{B}.hemisphere_archetype", f"{B}.subtype"], extra_specs=[p_sl["anchor"]], locked=locked))

        self._sample_mrs_and_signs(ctx)
        self._set(ctx, f"{B}.residual_physical_problems", "", {"distribution": "free text placeholder for experts"})

    def _sample_mrs_and_signs(self, ctx):
        B = "2_stroke_severity_course"
        b1, s = ctx.profile["1_basic_info"], ctx.profile[B]
        phase, sev = s["phase"], s["nihss_severity"]
        spec = self.bank.params["stroke.mrs_current"]["prior"]
        row = spec["table"][sev]["subacute" if phase == "subacute" else "chronic"]
        lives_alone = (not b1["living_with_family"]) and (not b1["living_with_helper"])
        max_mrs = self.elig["max_mrs"]
        if lives_alone and b1["caregiver_role"] == "none":
            max_mrs = min(max_mrs, 2)
        elif lives_alone:
            max_mrs = min(max_mrs, 3)
        source_specs = [(1., spec)]
        p5_spec = None
        p5 = row["5"]
        h = self.bank.params["stroke.mrs_current"].get("mrs5_first_ever_month3")
        if h and s["recurrence"] == "first_ever" and s["time_since_stroke_months"] == 3 and max_mrs >= 5:
            p5 = next(p for k,p in h["table"].items()
                      if int(k.split("-")[0]) <= s["nihss_score"] <= int(k.split("-")[1]))
            row = {**{str(j): row[str(j)]/(1-row["5"])*(1-p5) for j in range(5)}, "5": p5}
            p5_spec = h
        empirical = self.bank.params["stroke.mrs_current"].get("mrs_le4_subacute_ischaemic")
        if empirical and s["subtype"] == "ischaemic" and 3 <= s["time_since_stroke_months"] <= 5:
            for bounds, shares in empirical["table"].items():
                lo, hi = map(int, bounds.split("-"))
                if lo <= s["nihss_score"] <= hi:
                    p5 = row["5"]
                    row = {str(j): (1-p5)*a/sum(shares) for j, a in enumerate(shares)}
                    row["5"] = p5
                    source_specs = [(1., empirical)]
                    break
        # G1.15 excludes mRS 0 from this synthetic PSCI cohort. Categorical renormalises the remaining mass.
        probs = {int(k): v for k, v in row.items() if 1 <= int(k) <= max_mrs and v > 0}
        if not probs:
            raise Restart(f"{B}.mrs_current")
        mrs_key, locked = self._draw_cat(ctx, f"{B}.mrs_current", {str(k): v for k, v in probs.items()})
        self._set(ctx, f"{B}.mrs_current", int(mrs_key), self._prov_entry(
            "stroke.mrs_current", source_specs,
            f"Categorical by NIHSS band x phase, restricted to 1 <= mRS <= {max_mrs} (G1.15)",
            extra_specs=([p5_spec] if p5_spec else ([spec] if max_mrs >= 5 and source_specs[0][1] is not spec else [])),
            parents=[f"{B}.nihss_severity", f"{B}.nihss_score", f"{B}.subtype", f"{B}.time_since_stroke_months",
                     f"{B}.recurrence", "1_basic_info.living_with_family","1_basic_info.living_with_helper",
                     "1_basic_info.caregiver_role"], locked=locked))
        self._residual_signs(ctx)

    def _residual_signs(self, ctx):
        rng, B = ctx.rng, "2_stroke_severity_course"
        s = ctx.profile[B]
        spec = self.bank.params["stroke.residual_signs"]["prior"]
        arch, sev, mrs = s["hemisphere_archetype"], s["nihss_severity"], s["mrs_current"]
        site = s.get("strategic_location", "none")
        tags = []
        if mrs == 0:
            # mRS 0 is strictly no residual symptoms/signs
            self._set(ctx, f"{B}.residual_physical_signs", ["none_significant"], self._prov_entry(
                "stroke.residual_signs", [(1.0, spec)], "mRS 0 -> none_significant",
                parents=[f"{B}.mrs_current", f"{B}.hemisphere_archetype", f"{B}.strategic_location", f"{B}.nihss_severity"]))
            return
        if s["nihss_score"] == 0 and mrs <= 2:
            if arch == "posterior_circulation" and (mrs == 2 or rng.random() < spec["p_ataxia_posterior"]):
                tags.append("ataxia_or_imbalance")
            self._set(ctx, f"{B}.residual_physical_signs", tags or ["none_significant"], self._prov_entry(
                "stroke.residual_signs", [(1.0, spec)], "index NIHSS 0 -> no NIHSS-scored motor/cortical signs",
                parents=[f"{B}.nihss_score", f"{B}.mrs_current", f"{B}.hemisphere_archetype"]))
            return
        if arch == "left_hemisphere" or site.startswith("left_"):
            hemi_side = "right_hemiparesis"
        elif arch == "right_hemisphere" or site.startswith("right_"):
            hemi_side = "left_hemiparesis"
        else:
            hemi_side = None
        p_hemi = spec["p_hemiparesis_by_severity"][sev]
        if arch == "posterior_circulation":
            p_hemi *= spec["hemiparesis_multiplier_posterior"]
        if rng.random() < p_hemi:
            tags.append(hemi_side or rng.choice(["right_hemiparesis", "left_hemiparesis"]))
        if arch == "right_hemisphere":
            p_neg = (spec.get("p_neglect_right_by_severity") or {}).get(sev, 0.25)
            if rng.random() < p_neg:
                tags.append("left_spatial_neglect")
        if arch == "posterior_circulation":
            if rng.random() < spec["p_ataxia_posterior"]:
                tags.append("ataxia_or_imbalance")
            if rng.random() < spec["p_visual_field_loss_posterior"]:
                tags.append("visual_field_loss")
        if rng.random() < spec["p_dysarthria"][arch]:
            tags.append("dysarthria")
        if mrs >= 3 and not (set(tags) & validators.MOTOR_OR_ATAXIA_SIGNS):
            # mRS >= 3 physical disability requires a motor or gait/ataxia sign rather than isolated dysarthria/visual loss
            if arch == "posterior_circulation":
                tags.insert(0, "ataxia_or_imbalance")
            else:
                tags.insert(0, hemi_side or rng.choice(["right_hemiparesis", "left_hemiparesis"]))
        self._set(ctx, f"{B}.residual_physical_signs", tags or ["none_significant"], self._prov_entry(
            "stroke.residual_signs", [(1.0, spec)],
            "Bernoulli focal signs conditioned on hemisphere, strategic site, NIHSS severity and mRS >= 3 motor requirement",
            parents=[f"{B}.hemisphere_archetype", f"{B}.strategic_location", f"{B}.nihss_severity", f"{B}.mrs_current"]))

    # ---------------------------------------------------------- block 3
    def _block3(self, ctx):
        rng, B = ctx.rng, "3_cognition"
        b1, b2 = ctx.profile["1_basic_info"], ctx.profile["2_stroke_severity_course"]
        key = "cognition.major_vci"
        comps = self._components(key)
        effs_all = self.bank.params[key]["effects"]
        p0, terms, allowed, pathways = self._major_terms(ctx)
        delta = self.calib.get(key, 0.0)
        p = _shifted(p0, terms, delta) if allowed else 0.0
        rule_spec = self.bank.params["cognition.major_vci_pathway"]
        overall, locked = self._draw_cat(ctx, f"{B}.overall_vci", {"major_vci": p, "mild_vci": 1 - p})
        desc = (f"OR logit shift: logit(p) = logit({p0:.3f}) + delta({delta:+.3f}, marginal-preserving) "
                f"+ sum(ln OR * x) -> p_major={p:.3f}") if allowed else \
            "p_major = 0: mild index stroke without recurrence, small-vessel disease, strategic infarct or low reserve"
        self._set(ctx, f"{B}.overall_vci", overall, self._prov_entry(
            key, comps, desc,
            parents=["1_basic_info.age", "1_basic_info.education_years", "1_basic_info.diabetes", "2_stroke_severity_course.recurrence",
                     "2_stroke_severity_course.nihss_severity", "2_stroke_severity_course.hemisphere_archetype",
                     "2_stroke_severity_course.strategic_location"],
            effects=effs_all, extra_specs=[rule_spec["prior"], rule_spec["anchor"]], locked=locked))
        value = pathways if overall == "major_vci" else ["not_applicable"]
        path = f"{B}.major_vci_pathway"
        lock = ctx.locks.get(path)
        if lock and not lock.match(value):
            raise Restart(path)
        self._set(ctx, path, value, self._prov_entry(
            "cognition.major_vci_pathway", [(1.0, rule_spec["prior"])],
            "deterministic: every route to major VCI present in this profile (index stroke severity, recurrence, "
            "small-vessel disease, strategic infarct, low reserve)",
            parents=[f"{B}.overall_vci", "2_stroke_severity_course.nihss_severity", "2_stroke_severity_course.recurrence",
                     "2_stroke_severity_course.hemisphere_archetype", "2_stroke_severity_course.strategic_location",
                     "1_basic_info.age", "1_basic_info.education_years"],
            extra_specs=[rule_spec["anchor"]], locked=bool(lock)))
        self._sample_domains_and_moca(ctx)

        spec = self._components("cognition.trajectory", self._phase_key(ctx))[0][1]
        row = dict(spec["probs"] if "probs" in spec else spec["table"][b2["phase"]])
        eff = self.bank.params["cognition.trajectory"]["effects"][0]
        d_traj = self.calib.get("trajectory."+self._phase_key(ctx),0.)
        if b2["recurrence"] == "recurrent" or d_traj:
            pd_new = _shifted(row["declining"], [(eff["or"], float(b2["recurrence"] == "recurrent"))], d_traj)
            rest = 1.0 - row["declining"]
            scale = (1.0 - pd_new) / rest if rest > 0 else 0.0
            row = {k: (pd_new if k == "declining" else v * scale) for k, v in row.items()}
        traj, locked = self._draw_cat(ctx, f"{B}.trajectory", row)
        self._set(ctx, f"{B}.trajectory", traj, self._prov_entry(
            "cognition.trajectory", [(1.0, spec)], "Categorical by phase, OR shift on declining for recurrence",
            parents=["2_stroke_severity_course.phase", "2_stroke_severity_course.recurrence"], effects=[eff],
            locked=locked))

    def _major_terms(self, ctx):
        b1, b2 = ctx.profile["1_basic_info"], ctx.profile["2_stroke_severity_course"]
        key = "cognition.major_vci"
        p0 = sum(w * s["p"] for w, s in self._components(key))
        centre = {e["covariate"]: e.get("centre") for e in self.bank.params[key]["effects"]}
        covars = {
            "recurrent": 1.0 if b2["recurrence"] == "recurrent" else 0.0,
            "diabetes": float(b1["diabetes"]),
            "age_centred_per10y": (b1["age"] - centre["age_centred_per10y"]) / 10.0,
            "edu_centred_per4y": (b1["education_years"] - centre["edu_centred_per4y"]) / 4.0,
            "severity_moderate": 1.0 if b2["nihss_severity"] == "moderate" else 0.0,
            "severity_severe": 1.0 if b2["nihss_severity"] == "severe" else 0.0,
            "strategic_location": 1.0 if b2.get("strategic_location", "none") != "none" else 0.0,
        }
        terms, _, _ = self._effects(key, covars)
        rule = self.bank.params["cognition.major_vci_pathway"]["prior"]
        pathways = major_vci_pathways(b1, b2, rule)
        allowed = b2["nihss_severity"] not in rule["applies_to_nihss_severity"] or bool(pathways)
        return p0, terms, allowed, pathways

    def _sample_domains(self, ctx):
        rng, B = ctx.rng, "3_cognition"
        b2 = ctx.profile["2_stroke_severity_course"]
        overall = ctx.profile[B]["overall_vci"]
        key = "cognition.domain_impaired"
        comps = self._components(key)
        effs = self.bank.params[key]["effects"]
        cons = self.bank.params["cognition.domain_constraints"]["prior"][overall]
        level_spec = self.bank.params["cognition.domain_level"]["prior"]
        level_probs = level_spec["table"][overall]
        cap = LEVEL_RANK[self.elig["max_verbal_language"]]
        arch = b2["hemisphere_archetype"]
        p_by_domain = {}
        for d in DOMAINS:
            p0 = sum(w * (s["p_by_domain"][d] if "p_by_domain" in s else s["p"]) for w, s in comps)
            covars = {"major_vci": 1.0 if overall == "major_vci" else 0.0,
                      f"archetype={arch}&domain={d}": 1.0}
            terms, _, _ = self._effects(key, covars)
            p_by_domain[d] = logit_shift(p0, terms)
        for _ in range(100000):
            levels = {}
            for d in DOMAINS:
                if rng.random() < p_by_domain[d]:
                    lp = dict(level_probs)
                    if d == "verbal_language":
                        # G1.13: moderate+ verbal language impairment needs aphasia, which needs a left-hemisphere
                        # lesion; other archetypes are capped at mild.
                        d_cap = cap if arch == "left_hemisphere" else min(cap, LEVEL_RANK["mild"])
                        lp = {k: v for k, v in lp.items() if LEVEL_RANK[k] <= d_cap}
                    levels[d] = Categorical(lp).sample(rng)
                else:
                    levels[d] = "none"
            impaired = [d for d in DOMAINS if levels[d] != "none"]
            site = b2.get("strategic_location", "none")
            if "left_spatial_neglect" in (b2.get("residual_physical_signs") or []) and levels["visuospatial"] == "none":
                continue
            if site == "left_frontotemporal" and levels["executive"] == "none" and levels["verbal_language"] == "none":
                continue
            if site == "right_parietal" and levels["visuospatial"] == "none" and levels["attention"] == "none":
                continue
            if site == "left_thalamus" and levels["executive"] == "none" and levels["attention"] == "none" and levels["memory"] == "none":
                continue
            if len(impaired) < cons.get("min_impaired", 1):
                continue
            if "max_level" in cons and any(LEVEL_RANK[levels[d]] > LEVEL_RANK[cons["max_level"]] for d in impaired):
                continue
            if sum(LEVEL_RANK[levels[d]] >= 2 for d in impaired) < cons.get("min_moderate_plus", 0):
                continue
            break
        else:  # pragma: no cover - probabilities make this practically unreachable
            raise Restart("domains")
        cons_spec = self.bank.params["cognition.domain_constraints"]["prior"]
        for d in DOMAINS:
            path = f"{B}.domains.{d}"
            lock = ctx.locks.get(path)
            if lock and not lock.match(levels[d]):
                raise Restart(path)
            self._set(ctx, path, levels[d], self._prov_entry(
                key, comps,
                f"Bernoulli impairment p={p_by_domain[d]:.3f} (OR logit shift) x level Categorical; "
                f"VICCCS constraint for {overall} by rejection",
                parents=[f"{B}.overall_vci", "2_stroke_severity_course.hemisphere_archetype"],
                effects=[e for e in effs if e["covariate"] in ("major_vci", f"archetype={arch}&domain={d}")],
                extra_specs=[level_spec, cons_spec], locked=bool(lock)))

    MOCA_JOINT_MAX_TRIES = 2000

    def _moca_terms(self, ctx):
        """Deterministic parts of the MoCA synthesis for the current domain pattern.

        Returns (spec, slope_spec, burden, reserve, lo, hi), where [lo, hi] is the VCI band from the evidence bank.
        The population-mode MoCA floor stays an eligibility rule (Gate 1 G1.7, full redraw) and is not applied here."""
        spec = self.bank.params["cognition.moca_synthesis"]["prior"]
        c = ctx.profile["3_cognition"]
        edu = ctx.profile["1_basic_info"]["education_years"]
        burden = sum(spec["penalty"][c["domains"][d]] for d in DOMAINS)
        slope_spec = self.bank.params["cognition.moca_synthesis"].get("reserve_age50_plus")
        if slope_spec and ctx.profile["1_basic_info"]["age"] < slope_spec["min_age"]:
            slope_spec = None
        slope = (slope_spec or spec)["reserve_per_year"]
        reserve = max(-spec["reserve_cap"], min(spec["reserve_cap"], slope * (edu - spec["reserve_centre"])))
        lo, hi = spec["band"][c["overall_vci"]]
        return spec, slope_spec, burden, reserve, lo, hi

    def _moca_raw(self, ctx, spec, burden, reserve):
        nz = spec["noise"]
        noise = TruncatedNormal(nz["mean"], nz["sd"], nz["low"], nz["high"]).sample(ctx.rng)
        return round(spec["ceiling"] - burden + reserve + noise)

    def _sample_domains_and_moca(self, ctx):
        """Draw the domain pattern and the MoCA total jointly, by rejection against the VCI band.

        The MoCA total is derived from the five-domain burden, so a domain pattern whose implied score cannot fall
        inside the band of its VCI level is not a valid draw. Until 2026-12-18 the score was drawn once and clipped
        to the band, which piled scores up on the band edges (25 took about half of MoCA 22-25 and 17 about half of
        MoCA 12-17 in the stratified quota). Here the whole (domain pattern, noise) pair is redrawn while the score
        falls outside the band, which is the exact conditional distribution given the VCI level, and nothing is
        clipped."""
        first = None
        for _ in range(self.MOCA_JOINT_MAX_TRIES):
            self._sample_domains(ctx)
            spec, _, burden, reserve, lo, hi = self._moca_terms(ctx)
            raw = self._moca_raw(ctx, spec, burden, reserve)
            if lo <= raw <= hi:
                first = int(raw)
                break
        else:
            raise Restart("3_cognition.moca_total:band")
        self._sample_moca(ctx, first=first)

    def _sample_moca(self, ctx, first=None):
        """Set ``moca_total`` for the current domain pattern.

        ``first`` is the score already accepted by ``_sample_domains_and_moca``. Without it (Gate 1 local redraw
        of module 3.moca) only the noise is redrawn for the fixed domain pattern."""
        B = "3_cognition"
        c = ctx.profile[B]
        spec, slope_spec, burden, reserve, lo, hi = self._moca_terms(ctx)
        pending = [first]

        def moca_sampler():
            if pending[0] is not None:
                value, pending[0] = pending[0], None
                return value
            # Truncate rather than clip: redraw the noise while the score falls outside the VCI band. The domain
            # pattern was accepted with a score inside the band, so the clip below is a last resort only.
            raw = None
            for _ in range(200):
                raw = self._moca_raw(ctx, spec, burden, reserve)
                if lo <= raw <= hi:
                    return int(raw)
            return int(min(hi, max(lo, raw)))
        moca, locked = self._draw_cont(ctx, f"{B}.moca_total", moca_sampler)
        self._set(ctx, f"{B}.moca_total", moca, self._prov_entry(
            "cognition.moca_synthesis", [(1.0, spec)],
            f"{spec['ceiling']} - domain burden ({burden:g}) + reserve ({reserve:+.2f}) + TruncatedNormal noise; "
            f"domain pattern and noise redrawn jointly until the score lies in the {c['overall_vci']} band [{lo}, {hi}]",
            parents=[f"{B}.domains", "1_basic_info.education_years", "1_basic_info.age", f"{B}.overall_vci"],
            extra_specs=[slope_spec] if slope_spec else [], locked=locked))

        # Derived label, no random draw, so seeded profiles stay as they were apart from this field.
        path = f"{B}.impairment_level"
        spec = self.bank.params["cognition.impairment_level"]["prior"]
        level = validators.impairment_level(c["overall_vci"], moca, spec["moderate_moca_max"])
        lock = ctx.locks.get(path)
        if lock and not lock.match(level):
            raise Restart(path)
        self._set(ctx, path, level, self._prov_entry(
            "cognition.impairment_level", [(1.0, spec)],
            f"deterministic: major if major_vci, else moderate if MoCA <= {spec['moderate_moca_max']}, else mild",
            parents=[f"{B}.overall_vci", f"{B}.moca_total"], locked=bool(lock)))

    # ---------------------------------------------------------- block 4
    def _block4(self, ctx):
        rng, B = ctx.rng, "4_daily_life_func"
        b1, b2, b3 = ctx.profile["1_basic_info"], ctx.profile["2_stroke_severity_course"], ctx.profile["3_cognition"]
        lives_alone = (not b1["living_with_family"]) and (not b1["living_with_helper"])
        no_support = b1["caregiver_role"] == "none"

        spec = self.bank.params["daily.need_assistance_level"]["prior"]
        row = dict(spec["table"][str(b2["mrs_current"])])
        if no_support:
            row = {"independent": 1.0} if "independent" in row else row
        elif lives_alone:
            row = {k: v for k, v in row.items() if k not in ("moderate_assist", "dependent_physical")} or row
        signs = set(b2.get("residual_physical_signs") or [])
        first_mild = b2["nihss_severity"] == "mild" and b2["recurrence"] == "first_ever"
        if first_mild or not (signs & validators.MOTOR_OR_ATAXIA_SIGNS):  # G1.15 and G1.9
            row = {k: v for k, v in row.items() if k not in ("moderate_assist", "dependent_physical")} or row
        v, locked = self._draw_cat(ctx, f"{B}.need_assistance_level", row)
        self._set(ctx, f"{B}.need_assistance_level", v, self._prov_entry(
            "daily.need_assistance_level", [(1.0, spec)], f"Categorical given mRS {b2['mrs_current']} and support/motor constraints",
            parents=["2_stroke_severity_course.mrs_current", "2_stroke_severity_course.residual_physical_signs",
                     "2_stroke_severity_course.nihss_severity", "2_stroke_severity_course.recurrence",
                     "1_basic_info.caregiver_role"], locked=locked))

        spec = self.bank.params["daily.cognitive_iadls"]["prior"]
        overall = b3["overall_vci"]
        hi_items = set(spec.get("high_complexity_items") or ("money", "medication"))
        for _ in range(200):
            drawn = {}
            locked_flags = {}
            for item in IADL_ITEMS:
                drivers = spec["drivers"][item]
                impaired = any(b3["domains"][d] != "none" for d in drivers)
                if overall == "major_vci" and item in hi_items:
                    row_key = "high_complexity_impaired" if impaired else "high_complexity_intact"
                else:
                    row_key = "driver_impaired" if impaired else "driver_intact"
                item_row = dict(spec["table"][overall][row_key])
                if b2["mrs_current"] == 5 and not no_support:
                    item_row = {"done_by_others": 1.0}
                elif b2["mrs_current"] <= 2 and overall == "mild_vci":
                    item_row.pop("done_by_others", None)
                elif item == "shopping":
                    if b2["mrs_current"] >= 4:
                        item_row = {"done_by_others": 1.0} if not no_support else {}
                    elif v in ("moderate_assist", "dependent_physical"):
                        item_row.pop("independent", None)
                # G1.12 pruning (domain severity vs independence) before drawing, so the rejection loop rarely fires.
                doms_ = b3["domains"]
                if (doms_["memory"] == "severe" or doms_["executive"] == "severe" or doms_["attention"] == "severe"
                        or (doms_["memory"] == "moderate" and item in ("appointments", "medication"))):
                    if len(item_row) > 1:
                        item_row.pop("independent", None)
                if item == "shopping" and doms_["visuospatial"] == "severe" and not no_support:
                    item_row = {"done_by_others": 1.0}
                if overall == "mild_vci" and item in hi_items and len(item_row) > 1:
                    item_row.pop("done_by_others", None)
                if no_support:
                    item_row.pop("done_by_others", None)
                    if not lives_alone:
                        item_row = {"independent": 1.0} if "independent" in item_row else item_row
                if not item_row or sum(item_row.values()) <= 0:
                    raise Restart(f"{B}.cognitive_iadls.{item}")
                val, lk = self._draw_cat(ctx, f"{B}.cognitive_iadls.{item}", item_row)
                drawn[item] = val
                locked_flags[item] = (lk, drivers, impaired)
            n_others = sum(val == "done_by_others" for val in drawn.values())
            if validators.domain_iadl_conflicts(b3["domains"], drawn, overall):
                continue
            if overall == "mild_vci":
                if n_others > 1:
                    continue
                if (b2["mrs_current"] <= 2 and not (signs & {"left_spatial_neglect", "visual_field_loss"})
                        and all(drawn[k] == "independent" for k in hi_items)
                        and any(drawn[k] == "done_by_others" for k in ("appointments", "shopping"))):
                    continue
            if overall == "major_vci":
                if n_others < 1 or not any(drawn[k] == "done_by_others" for k in hi_items):
                    continue
            break
        for item in IADL_ITEMS:
            lk, drivers, impaired = locked_flags[item]
            self._set(ctx, f"{B}.cognitive_iadls.{item}", drawn[item], self._prov_entry(
                "daily.cognitive_iadls", [(1.0, spec)],
                f"Categorical given {overall} (money/medication hierarchy & mRS shopping constraint), "
                f"driver domains {drivers} {'impaired' if impaired else 'intact'}",
                parents=["3_cognition.overall_vci", "2_stroke_severity_course.mrs_current"] +
                [f"3_cognition.domains.{d}" for d in drivers], locked=lk))
        self._rtw(ctx)
        self._set(ctx, f"{B}.mobility_and_social_change", "", {"distribution": "free text placeholder for experts"})
        self._set(ctx, f"{B}.who_helps_and_how", "", {"distribution": "free text placeholder for experts"})

    def _rtw(self, ctx):
        rng, B = ctx.rng, "4_daily_life_func"
        b1, b2, b3 = ctx.profile["1_basic_info"], ctx.profile["2_stroke_severity_course"], ctx.profile["3_cognition"]
        rules = self.bank.params["daily.rtw_rules"]["prior"]
        table = self.bank.params["daily.rtw_return_by_phase"]["public"]
        effs = self.bank.params["daily.rtw_return_by_phase"]["effects"]
        age = b1["age"]
        if age < 55:
            p_ret = rules["p_retired"]["lt_55"]
        elif age < rules["statutory_retirement_age"]:
            p_ret = rules["p_retired"]["55_to_63"]
        elif age < rules["reemployment_age"]:
            p_ret = rules["p_retired"]["64_to_68"]
        else:
            p_ret = rules["p_retired"]["ge_69"]
        phase_key = self._phase_key(ctx)
        need = ctx.profile.get(B, {}).get("need_assistance_level", "independent")
        signs = set(b2.get("residual_physical_signs") or [])
        blocked = ((b3["overall_vci"] == "major_vci" and rules["not_ready_if"]["major_vci"])
                   or b2["mrs_current"] >= rules["not_ready_if"]["mrs_min"]
                   or need in ("moderate_assist", "dependent_physical"))
        if blocked:
            p_back = 0.0
        else:
            covars = {"mrs_eq_3": 1.0 if b2["mrs_current"] == 3 else 0.0,
                      "executive_moderate_plus": 1.0 if LEVEL_RANK[b3["domains"]["executive"]] >= 2 else 0.0}
            terms, _, _ = self._effects("daily.rtw_return_by_phase", covars)
            p_back = logit_shift(table["table"][phase_key], terms)
        candidate = self.bank.params["daily.rtw_return_by_phase"].get("young_sg_mrs_effect")
        used_young = (candidate and not blocked and candidate["min_age"] <= age <= candidate["max_age"]
                      and b2["subtype"] == candidate["subtype"] and b2["time_since_stroke_months"] == candidate["months"]
                      and b2["mrs_current"] <= 2)
        if used_young:
            # Directly observed joint stratum. The reported per-point OR lacks an intercept.
            p_back = candidate["p_return_mrs_le2"]
            table, effs = candidate, []
        cog = any(b3["domains"][d] != "none" for d in ("executive", "attention", "memory"))
        n_others_cur = sum(v_i == "done_by_others" for v_i in ctx.profile.get(B, {}).get("cognitive_iadls", {}).values())
        force_adj = (b2["mrs_current"] >= 3 or need != "independent" or n_others_cur >= 1
                     or b3.get("moca_total", 25) <= 20 or LEVEL_RANK[b3["domains"]["verbal_language"]] >= 2
                     or ctx.profile.get("5_emotion_associated", {}).get("fatigue") == "marked"
                     or "left_spatial_neglect" in signs
                     or (b2.get("time_since_stroke_months", 12) <= 2 and b2["nihss_severity"] in ("moderate", "severe")))
        if b2["mrs_current"] <= 1:
            p_adj = 0.0
            p_back = 1.0 if not blocked else 0.0
        else:
            p_adj = 1.0 if force_adj else rules["p_adjustments_given_return"]["cognitive_domain_impaired" if cog else "default"]
        probs = {"retired": p_ret,
                 "ready_or_returned": (1 - p_ret) * p_back * (1 - p_adj),
                 "ready_with_adjustments": (1 - p_ret) * p_back * p_adj,
                 "not_ready": (1 - p_ret) * (1 - p_back)}
        v, locked = self._draw_cat(ctx, f"{B}.rtw_readiness", probs)
        self._set(ctx, f"{B}.rtw_readiness", v, self._prov_entry(
            "daily.rtw_return_by_phase", [(1.0, table)],
            f"age band -> P(retired)={p_ret:.2f}; working age: " + ("Kwok SG young 90-day mRS 0-2 stratum " if used_young else f"RTW by phase ({phase_key}) with OR shifts ") +
            f"-> P(back)={p_back:.3f}; major VCI or mRS >= 4 -> not_ready",
            parents=["1_basic_info.age", "2_stroke_severity_course.phase", "2_stroke_severity_course.mrs_current",
                     "2_stroke_severity_course.subtype", "2_stroke_severity_course.time_since_stroke_months",
                     "3_cognition.overall_vci", "3_cognition.domains.executive", "3_cognition.domains.attention",
                     "3_cognition.domains.memory"],
            effects=effs, extra_specs=[rules], locked=locked))

    # ---------------------------------------------------------- block 5
    def _block5(self, ctx):
        rng, B = ctx.rng, "5_emotion_associated"
        marked_cfg = self.bank.params["emotion.marked_given_present"]
        p_any, comps_by, effs_by = {}, {}, {}
        for name, (p0, terms, comps, effs) in self._emotion_terms(ctx).items():
            p_any[name] = _shifted(p0, terms, self.calib.get(f"emotion.{name}", 0.0))
            comps_by[name], effs_by[name] = comps, effs
        u = self.copula.sample_uniforms(rng)
        values = {}
        phase = self._phase_key(ctx)
        marked_specs = {}
        for name in ("depression", "anxiety", "fatigue"):
            part = marked_cfg.get("mood_public" if name != "fatigue" else "fatigue_public", {})
            by_phase = part.get("table", {}).get(name, {})
            marked_specs[name] = part if phase in by_phase else marked_cfg["prior"]
            p_marked = by_phase[phase] if phase in by_phase else marked_specs[name]["p"]
            values[name] = ordinal_from_uniform(u[name], p_any[name], p_marked)
        values["sleep_disturbance"] = "present" if u["sleep_disturbance"] >= 1.0 - p_any["sleep_disturbance"] else "none"
        cop_spec = self.bank.params["emotion.copula"].get("public") or self.bank.params["emotion.copula"]["prior"]
        for name, v in values.items():
            path = f"{B}.{name}"
            lock = ctx.locks.get(path)
            if lock and not lock.match(v):
                raise Restart(path)
            extra = [cop_spec] + ([marked_specs[name]] if name != "sleep_disturbance" else [])
            self._set(ctx, path, v, self._prov_entry(
                f"emotion.{name}", comps_by[name],
                f"4-D Gaussian copula margin, P(any)={p_any[name]:.3f} (OR logit shift on literature base, "
                f"marginal-preserving delta {self.calib.get('emotion.' + name, 0.0):+.3f})",
                parents=["3_cognition.overall_vci", "3_cognition.domains", "2_stroke_severity_course.nihss_severity",
                         "2_stroke_severity_course.nihss_score", "2_stroke_severity_course.phase",
                         "2_stroke_severity_course.chronic_subphase"],
                effects=effs_by[name], extra_specs=extra, locked=bool(lock)))
        self._set(ctx, f"{B}.personality_or_behaviour_change", "", {"distribution": "free text placeholder for experts"})

    def _emotion_terms(self, ctx):
        b2, b3 = ctx.profile["2_stroke_severity_course"], ctx.profile["3_cognition"]
        phase_key = self._phase_key(ctx)
        n_imp = sum(b3["domains"][d] != "none" for d in DOMAINS)
        covars = {"major_vci": 1.0 if b3["overall_vci"] == "major_vci" else 0.0,
                  "impaired_domains_centred": n_imp - 2.0,
                  "nihss_gt5": float(b2["nihss_score"] > 5),
                  "severity_moderate": 1.0 if b2["nihss_severity"] == "moderate" else 0.0,
                  "severity_severe": 1.0 if b2["nihss_severity"] == "severe" else 0.0}
        out = {}
        for name in ("depression", "anxiety", "fatigue", "sleep_disturbance"):
            key = f"emotion.{name}"
            comps = self._components(key, phase_key)
            p0 = sum(w * s["p"] for w, s in comps)
            terms, _, effs = self._effects(key, covars)
            out[name] = (p0, terms, comps, effs)
        return out

    # ---------------------------------------------------------- block 6
    def _block6(self, ctx):
        rng, B = ctx.rng, "6_communication"
        b2, b3, b5 = (ctx.profile["2_stroke_severity_course"], ctx.profile["3_cognition"],
                      ctx.profile["5_emotion_associated"])
        lang = b3["domains"]["verbal_language"]
        spec = self.bank.params["comm.aphasia"]["prior"]
        if b2["hemisphere_archetype"] == "left_hemisphere" and lang != "none":
            max_aph = min(LEVEL_RANK[lang], LEVEL_RANK[self.elig["max_aphasia"]])
            if b2["mrs_current"] == 0:
                max_aph = 0
            elif b2["mrs_current"] == 1:
                max_aph = min(max_aph, 1)
            row = {k: v for k, v in spec["table"][lang].items() if LEVEL_RANK[k] <= max_aph and v > 0}
            if LEVEL_RANK[lang] >= 2 and max_aph >= 1:
                # G1.13: moderate+ verbal language impairment in a left-hemisphere stroke is an aphasia (at least mild).
                row = {k: v for k, v in row.items() if k != "none"} or {"mild": 1.0}
            if not row:
                row = {"none": 1.0}
            desc = f"Categorical given left hemisphere, mRS={b2['mrs_current']} and verbal_language={lang} (aphasia <= verbal_language)"
        else:
            row = {"none": 1.0}
            desc = "none (no left-hemisphere lesion with language impairment)"
        aph, locked = self._draw_cat(ctx, f"{B}.aphasia", row)
        self._set(ctx, f"{B}.aphasia", aph, self._prov_entry(
            "comm.aphasia", [(1.0, spec)], desc,
            parents=["2_stroke_severity_course.hemisphere_archetype", "3_cognition.domains.verbal_language"],
            locked=locked))

        spec = self.bank.params["comm.word_finding_or_repair"]["prior"]
        arch = b2["hemisphere_archetype"]
        if LEVEL_RANK[aph] >= 2:
            k = "aphasia_moderate_plus"
        elif LEVEL_RANK[lang] >= 2:
            k = "language_moderate_plus_no_aphasia"
        elif aph == "mild" or lang == "mild":
            k = "language_mild"
        else:
            k = "intact"
        repair_probs = dict(spec["table"][k])
        if aph == "none" and (arch == "right_hemisphere" or LEVEL_RANK[lang] <= 1):
            repair_probs.pop("frequent", None)
        if LEVEL_RANK[lang] >= 2:
            # G1.13: 'noticeable word-finding pauses' (verbal_language moderate) cannot coexist with rare repair.
            repair_probs = {k: v for k, v in repair_probs.items() if k != "rare"} or {"occasional": 1.0}
        v, locked = self._draw_cat(ctx, f"{B}.word_finding_or_repair", repair_probs)
        self._set(ctx, f"{B}.word_finding_or_repair", v, self._prov_entry(
            "comm.word_finding_or_repair", [(1.0, spec)], f"Categorical row '{k}' (right-hemisphere non-aphasic cap applied)",
            parents=["3_cognition.domains.verbal_language", f"{B}.aphasia", "2_stroke_severity_course.hemisphere_archetype"],
            extra_specs=[self.bank.params["comm.word_finding_or_repair"]["anchor_tyb"]], locked=locked))

        key = "comm.follow_up"
        spec = self.bank.params[key]["prior"]
        att = LEVEL_RANK[b3["domains"]["attention"]]
        effs = self.bank.params[key]["effects"]
        if LEVEL_RANK[aph] >= 2 or att >= 2 or LEVEL_RANK[lang] >= 2:
            p = 1.0
            fu_desc = "forced 1.0 (moderate+ aphasia, verbal language or attention deficit)"
        else:
            covars = {"attention_mild": 1.0 if att == 1 else 0.0, "attention_moderate_plus": 0.0,
                      "aphasia_or_language_moderate_plus": 1.0 if (aph != "none" or LEVEL_RANK[lang] >= 2) else 0.0}
            terms, _, _ = self._effects(key, covars)
            p = logit_shift(spec["p"], terms)
            fu_desc = f"OR logit shift -> P(needs_slower_or_repeated)={p:.3f}"
        v, locked = self._draw_cat(ctx, f"{B}.follow_up", {"needs_slower_or_repeated": p, "normal": 1 - p})
        self._set(ctx, f"{B}.follow_up", v, self._prov_entry(
            key, [(1.0, spec)], fu_desc,
            parents=["3_cognition.domains.attention", "3_cognition.domains.verbal_language", f"{B}.aphasia"],
            effects=effs, locked=locked))

        p_tm = self.bank.params["comm.topic_maintenance"]
        exe = LEVEL_RANK[b3["domains"]["executive"]]
        if exe == 0:
            row = p_tm["prior"]["table"].get("executive_intact", p_tm["tyb"]["probs"])
            comps, desc = [(1.0, p_tm["prior"])], "prior row 'executive_intact'"
        else:
            k = "executive_mild" if exe == 1 else "executive_moderate_plus"
            row, comps, desc = p_tm["prior"]["table"][k], [(1.0, p_tm["prior"])], f"prior row '{k}'"
        if b3["domains"]["attention"] == "severe":
            # G1.14: 'able to hold focus only briefly' cannot coexist with stable topic maintenance.
            row = {k: v for k, v in row.items() if k != "stable"} or {"occasional_drift": 1.0}
        v, locked = self._draw_cat(ctx, f"{B}.topic_maintenance", row)
        self._set(ctx, f"{B}.topic_maintenance", v, self._prov_entry(
            "comm.topic_maintenance", comps, desc, parents=["3_cognition.domains.executive", "3_cognition.domains.attention"],
            extra_specs=[p_tm["tyb"]], locked=locked))

        spec = self.bank.params["comm.conversational_stamina"]["prior"]
        stam_probs = dict(spec["table"][b5["fatigue"]])
        if (b3["overall_vci"] == "major_vci" and b5["fatigue"] != "none") or b3["domains"]["attention"] == "severe":
            # G1.14: severe attention deficit -> not a full session of sustained engagement.
            stam_probs.pop("full_session", None)
        v, locked = self._draw_cat(ctx, f"{B}.conversational_stamina", stam_probs)
        self._set(ctx, f"{B}.conversational_stamina", v, self._prov_entry(
            "comm.conversational_stamina", [(1.0, spec)], f"Categorical given fatigue={b5['fatigue']} and VCI={b3['overall_vci']}",
            parents=["5_emotion_associated.fatigue", "3_cognition.overall_vci", "3_cognition.domains.attention"], locked=locked))

        p_tl = self.bank.params["comm.turn_length"]
        spec = p_tl["prior"]
        moca = b3["moca_total"]
        terms = [(spec["or_short_per_moca_point"], moca - spec["moca_ref"])]
        if aph == "mild":
            terms.append((spec["or_short_aphasia_mild"], 1.0))
        elif LEVEL_RANK[aph] >= 2:
            terms.append((spec["or_short_aphasia_moderate_plus"], 1.0))
        p_short = logit_shift(spec["p_short_at_ref"], terms)
        lo, hi = spec["p_long_bounds"]
        p_long = min(hi, max(lo, spec["p_long_given_not_short_at_ref"] + spec["p_long_slope_per_moca_point"] *
                             (moca - spec["moca_ref"])))
        probs = {"mostly_short": p_short, "mixed": (1 - p_short) * (1 - p_long), "long": (1 - p_short) * p_long}
        if LEVEL_RANK[aph] >= 2 or b3["overall_vci"] == "major_vci" or v == "tires_quickly":
            probs.pop("long", None)
        v, locked = self._draw_cat(ctx, f"{B}.turn_length", probs)
        self._set(ctx, f"{B}.turn_length", v, self._prov_entry(
            "comm.turn_length", [(1.0, spec)],
            f"OR logit shift on MoCA ({moca}) and aphasia -> P(mostly_short)={p_short:.3f}",
            parents=["3_cognition.moca_total", f"{B}.aphasia"], extra_specs=[p_tl["anchor_tyb"]], locked=locked))

    # ---------------------------------------------------------- block 7
    def _block7(self, ctx):
        rng, B = ctx.rng, "7_self_perception"
        b2, b3, b5 = (ctx.profile["2_stroke_severity_course"], ctx.profile["3_cognition"],
                      ctx.profile["5_emotion_associated"])
        key = "self.awareness"
        spec = self.bank.params[key]["prior"]
        covars = {"depression_or_anxiety": 1.0 if (b5["depression"] != "none" or b5["anxiety"] != "none") else 0.0,
                  "major_vci": 1.0 if b3["overall_vci"] == "major_vci" else 0.0,
                  "executive_moderate_plus": 1.0 if LEVEL_RANK[b3["domains"]["executive"]] >= 2 else 0.0,
                  "right_hemisphere": 1.0 if b2["hemisphere_archetype"] == "right_hemisphere" else 0.0}
        base = spec["base"]
        eta = {k: math.log(base[k] / base["accurate"]) for k in base}
        effs = self.bank.params[key]["effects"]
        for e in effs:
            eta[e["target"]] += math.log(e["or"]) * covars.get(e["covariate"], 0.0)
        z = sum(math.exp(v) for v in eta.values())
        probs = {k: math.exp(v) / z for k, v in eta.items()}
        if spec.get("forbid_over_worried_without_mood") and not covars["depression_or_anxiety"]:
            probs.pop("over_worried", None)
        v, locked = self._draw_cat(ctx, f"{B}.awareness", probs)
        self._set(ctx, f"{B}.awareness", v, self._prov_entry(
            key, [(1.0, spec)], "multinomial logit (reference: accurate) with OR shifts: " + _cat_desc(probs),
            parents=["5_emotion_associated.depression", "5_emotion_associated.anxiety", "3_cognition.overall_vci",
                     "3_cognition.domains.executive", "2_stroke_severity_course.hemisphere_archetype"],
            effects=effs, locked=locked))
        self._set(ctx, f"{B}.salient_bottleneck_hints", bottleneck_hints(ctx.profile),
                  {"distribution": "deterministic rule: top 2-3 structured focus tags from blocks 4, 5, 6",
                   "parents": ["4_daily_life_func", "5_emotion_associated", "6_communication"]})
        for name in ("own_words_main_complaint", "biggest_worry", "rehab_goal", "strategies_in_use"):
            self._set(ctx, f"{B}.{name}", "", {"distribution": "free text placeholder for experts"})

    # ---------------------------------------------------------- orchestration
    def _draw_all(self, ctx):
        ctx.profile, ctx.prov = {}, {}
        self._block1(ctx)
        self._block2(ctx)
        self._block3(ctx)
        self._block4(ctx)
        self._block5(ctx)
        self._block6(ctx)
        self._block7(ctx)

    def _check_lock_eligibility(self, locks):
        caps = {"6_communication.aphasia": self.elig["max_aphasia"],
                "3_cognition.domains.verbal_language": self.elig["max_verbal_language"]}
        for path, cap in caps.items():
            lock = locks.get(path)
            if lock and lock.op == "=" and all(LEVEL_RANK[v] > LEVEL_RANK[cap] for v in lock.values):
                raise ConditionError(f"{lock.describe()} is outside the {self.mode} eligibility "
                                     f"(maximum {cap}); use --population-mode clinical_spectrum")
        if locks:
            self._check_consistency_locks(locks)
        lock = locks.get("3_cognition.moca_total")
        if lock and lock.op == "=" and all(float(v) < self.elig["moca_floor"] for v in lock.values):
            raise ConditionError(f"{lock.describe()} is below the MoCA floor {self.elig['moca_floor']} for {self.mode}")
        pw = locks.get("3_cognition.major_vci_pathway")
        ov = locks.get("3_cognition.overall_vci")
        level = locks.get("3_cognition.impairment_level")
        if level:
            cut = self.bank.params["cognition.impairment_level"]["prior"]["moderate_moca_max"]
            band = self.bank.params["cognition.moca_synthesis"]["prior"]["band"]
            if not any(level.match(validators.impairment_level(status, score, cut))
                       for status, (low, high) in band.items() if ov is None or ov.match(status)
                       for score in range(max(low, self.elig["moca_floor"]), high + 1)
                       if lock is None or lock.match(score)):
                raise ConditionError(f"{level.describe()} contradicts the VCI or MoCA lock")
        sev = locks.get("2_stroke_severity_course.nihss_severity")
        if pw and ov and ov.values == ("mild_vci",) and "not_applicable" not in pw.values:
            raise ConditionError("a major_vci_pathway lock needs overall_vci=major_vci (mild VCI has no pathway)")
        if pw and set(pw.values) <= {"index_stroke_moderate_or_severe"} and sev and \
                set(sev.values) <= set(self.pathway_rule["applies_to_nihss_severity"]):
            raise ConditionError(f"{pw.describe()} contradicts {sev.describe()}")
        allowed_langs = self.elig.get("allowed_languages")
        lock = locks.get("1_basic_info.language")
        if allowed_langs and lock and lock.op == "=":
            allowed_norm = {_norm(x) for x in allowed_langs}
            if all(v not in allowed_norm for v in lock.values):
                raise ConditionError(f"{lock.describe()} is outside allowed languages {allowed_langs} for {self.mode}")

    def _check_consistency_locks(self, locks):
        """Reject direct contradictions before spending the conditional sampling budget."""
        def requires(path, *values):
            lock = locks.get(path)
            return lock is not None and lock.op == "=" and set(lock.values).issubset(values)

        mrs = locks.get("2_stroke_severity_course.mrs_current")
        if mrs:
            allowed = [j for j in range(1, self.elig["max_mrs"] + 1) if mrs.match(j)]
            if not allowed:
                raise ConditionError(f"{mrs.describe()} excludes every eligible mRS score "
                                     f"(1 to {self.elig['max_mrs']} for {self.mode}, G1.15)")
            vci = locks.get("3_cognition.overall_vci")
            if max(allowed) <= 2:
                if vci and not vci.match("mild_vci"):
                    raise ConditionError(f"{mrs.describe()} conflicts with major VCI (mRS >= 3 under G1.2 and G1.9)")
                for item in IADL_ITEMS:
                    task = locks.get(f"4_daily_life_func.cognitive_iadls.{item}")
                    if task and requires(task.path, "done_by_others"):
                        raise ConditionError(f"{mrs.describe()} conflicts with {task.describe()} (G1.9)")
            if min(allowed) == 5 and vci and not vci.match("major_vci"):
                raise ConditionError(f"{mrs.describe()} requires delegated money and medication (G1.9 and G1.12)")

        independent = {item for item in IADL_ITEMS
                       if requires(f"4_daily_life_func.cognitive_iadls.{item}", "independent")}
        if independent and any(requires(f"3_cognition.domains.{dom}", "severe")
                               for dom in ("memory", "executive", "attention")):
            raise ConditionError("severe domain impairment conflicts with independent cognitive IADLs (G1.12)")
        if independent & {"appointments", "medication"} and requires("3_cognition.domains.memory", "moderate", "severe"):
            raise ConditionError("memory impairment conflicts with independent appointments or medication (G1.12)")
        shopping = locks.get("4_daily_life_func.cognitive_iadls.shopping")
        if (shopping and not shopping.match("done_by_others")
                and requires("3_cognition.domains.visuospatial", "severe")):
            raise ConditionError("severe visuospatial impairment requires delegated shopping (G1.12)")
        if requires("3_cognition.overall_vci", "mild_vci") and any(
                requires(f"4_daily_life_func.cognitive_iadls.{item}", "done_by_others")
                for item in validators.HIGH_COMPLEXITY_IADLS):
            raise ConditionError("mild VCI excludes delegated money or medication management (G1.12)")
        if requires("3_cognition.domains.verbal_language", "moderate", "severe"):
            side = locks.get("2_stroke_severity_course.hemisphere_archetype")
            if ((side and not side.match("left_hemisphere")) or requires("6_communication.aphasia", "none")
                    or requires("6_communication.follow_up", "normal")
                    or requires("6_communication.word_finding_or_repair", "rare")):
                raise ConditionError("verbal language lock conflicts with lesion side or communication (G1.13)")
        if requires("3_cognition.domains.attention", "severe") and (
                requires("6_communication.topic_maintenance", "stable")
                or requires("6_communication.conversational_stamina", "full_session")):
            raise ConditionError("severe attention impairment conflicts with stamina or topic maintenance (G1.14)")
        if (requires("2_stroke_severity_course.nihss_severity", "mild")
                and requires("2_stroke_severity_course.recurrence", "first_ever")
                and requires("4_daily_life_func.need_assistance_level", "moderate_assist", "dependent_physical")):
            raise ConditionError("first-ever mild stroke conflicts with the physical assistance lock (G1.15)")

    def _check_locks(self, ctx):
        for path, lock in ctx.locks.items():
            if not lock.match(get_path(ctx.profile, path)):
                raise Restart(path)

    def _local_redraw(self, ctx, module):
        if module == "2.mrs":
            self._sample_mrs_and_signs(ctx)
            self._block4(ctx)
            self._block7(ctx)
            return
        if module == "2.residual_signs":
            self._residual_signs(ctx)
            self._block4(ctx)
            self._block7(ctx)
            return
        if module == "3.moca":
            self._sample_moca(ctx)
            self._block6(ctx)
            self._block7(ctx)
            return
        if module == "4":
            self._block4(ctx)
            self._block7(ctx)
            return
        if module == "6":
            self._block6(ctx)
            self._block7(ctx)
            return
        if module == "7":
            self._block7(ctx)
            return
        raise Restart(f"gate1:{module}")

    def sample(self, rng: random.Random, locks: dict | None = None, *, include_audit: bool = False) -> dict:
        """Draw one profile that satisfies the locks and passes Gate 1."""
        self._check_lock_eligibility(locks or {})
        ctx = Context(rng=rng, locks=dict(locks or {}))
        max_restarts = self.vcfg["conditional_max_restarts"]
        max_local = self.vcfg["gate1_max_local_redraws"]
        max_full = self.vcfg["gate1_max_full_restarts"]
        restarts = full_restarts = 0
        while True:
            try:
                self._draw_all(ctx)
                self._check_locks(ctx)
                local = 0
                while True:
                    violations = validators.gate1(ctx.profile, self.elig, self.moca_band, self.pathway_rule)
                    if not violations:
                        break
                    for v in violations:
                        self.stats["gate1_conflicts"][v.rule] = self.stats["gate1_conflicts"].get(v.rule, 0) + 1
                    local += 1
                    if local > max_local:
                        raise Restart("gate1:max_local")
                    module = min((v.redraw for v in violations), key=validators.REDRAW_ORDER.index)
                    if module != "full":
                        self.stats["gate1_local_redraws"] += 1
                    self._local_redraw(ctx, module)
                    self._check_locks(ctx)
                if include_audit:
                    ctx.profile["provenance"] = ctx.prov
                    ctx.profile["validation"] = {"gate1": "pass", "gate1_local_redraws": local}
                return ctx.profile
            except Restart as exc:
                if str(exc).startswith("gate1"):
                    full_restarts += 1
                    self.stats["gate1_full_restarts"] += 1
                    if full_restarts > max_full:
                        raise ConditionError("Gate 1 could not be satisfied under these locks") from exc
                else:
                    restarts += 1
                    self.stats["conditional_restarts"] += 1
                if restarts > max_restarts:
                    raise ConditionError(
                        f"conditions are too improbable or contradictory ({max_restarts} restarts): "
                        + ", ".join(l.describe() for l in ctx.locks.values())) from exc


# ------------------------------------------------------------------ helpers
def _shifted(p0, terms, delta=0.0):
    if p0 <= 0.0:
        return 0.0
    if p0 >= 1.0:
        return 1.0
    return expit(logit(p0) + delta + sum(math.log(o) * x for o, x in terms))


def major_vci_pathways(b1: dict, b2: dict, rule: dict) -> list:
    """Routes to major VCI present in a profile (Pendlebury 2019 risk factors, Weaver 2021 strategic sites)."""
    out = []
    if b2["nihss_severity"] not in rule["applies_to_nihss_severity"]:
        out.append("index_stroke_moderate_or_severe")
    if b2["recurrence"] == "recurrent":
        out.append("recurrent_stroke")
    if b2["hemisphere_archetype"] == "subcortical_svd":
        out.append("small_vessel_disease")
    if b2.get("strategic_location", "none") != "none":
        out.append("strategic_infarct")
    if b1["age"] >= rule["low_reserve_age"] or b1["education_years"] <= rule["low_reserve_education_max"]:
        out.append("low_cognitive_reserve")
    return out


def _solve_delta(rows, lo=-6.0, hi=6.0, iters=60):
    """Bisection for delta so that mean expit(logit(p0)+delta+eta) equals mean p0.

    A row may carry a third element ``allowed``; a row with allowed False keeps its p0 in the target but
    contributes 0 to the calibrated mean (hard exclusion).
    """
    rows = [(r[0], r[1], r[2] if len(r) > 2 else True) for r in rows if 0.0 < r[0] < 1.0]
    if not rows or not any(a for _, _, a in rows):
        return 0.0
    target = sum(p0 for p0, _, _ in rows) / len(rows)
    for _ in range(iters):
        mid = (lo + hi) / 2
        m = sum(_shifted(p0, t, mid) for p0, t, a in rows if a) / len(rows)
        if m > target:
            hi = mid
        else:
            lo = mid
    return round((lo + hi) / 2, 4)


def _pick_component(rng, comps):
    if len(comps) == 1:
        return comps[0]
    r, acc = rng.random(), 0.0
    for w, spec in comps:
        acc += w
        if r < acc:
            return w, spec
    return comps[-1]


def _blend_probs(comps):
    out = {}
    for w, spec in comps:
        for k, v in spec["probs"].items():
            out[k] = out.get(k, 0.0) + w * v
    return out


def _cat_desc(probs):
    return "Categorical(" + ", ".join(f"{k}={v:.3f}" for k, v in probs.items()) + ")"


HINT_RULES = (
    # (priority, test, tag)
    (9, lambda p: LEVEL_RANK[p["6_communication"]["aphasia"]] >= 2, lambda p: f"6_communication.aphasia={p['6_communication']['aphasia']}"),
    (8, None, "iadl_done_by_others"),
    (7, lambda p: p["4_daily_life_func"]["need_assistance_level"] in ("moderate_assist", "dependent_physical"),
     lambda p: f"4_daily_life_func.need_assistance_level={p['4_daily_life_func']['need_assistance_level']}"),
    (7, lambda p: p["5_emotion_associated"]["depression"] == "marked", lambda p: "5_emotion_associated.depression=marked"),
    (7, lambda p: p["5_emotion_associated"]["anxiety"] == "marked", lambda p: "5_emotion_associated.anxiety=marked"),
    (7, lambda p: p["5_emotion_associated"]["fatigue"] == "marked", lambda p: "5_emotion_associated.fatigue=marked"),
    (6, lambda p: p["6_communication"]["conversational_stamina"] == "tires_quickly", lambda p: "6_communication.conversational_stamina=tires_quickly"),
    (6, lambda p: p["4_daily_life_func"]["rtw_readiness"] == "not_ready", lambda p: "4_daily_life_func.rtw_readiness=not_ready"),
    (5, lambda p: p["6_communication"]["follow_up"] == "needs_slower_or_repeated", lambda p: "6_communication.follow_up=needs_slower_or_repeated"),
    (5, lambda p: p["6_communication"]["topic_maintenance"] == "frequent_drift", lambda p: "6_communication.topic_maintenance=frequent_drift"),
    (5, lambda p: p["6_communication"]["word_finding_or_repair"] == "frequent", lambda p: "6_communication.word_finding_or_repair=frequent"),
    (4, None, "iadl_needs_reminders"),
    (3, lambda p: p["5_emotion_associated"]["depression"] == "mild", lambda p: "5_emotion_associated.depression=mild"),
    (3, lambda p: p["5_emotion_associated"]["anxiety"] == "mild", lambda p: "5_emotion_associated.anxiety=mild"),
    (3, lambda p: p["5_emotion_associated"]["sleep_disturbance"] == "present", lambda p: "5_emotion_associated.sleep_disturbance=present"),
    (2, lambda p: p["5_emotion_associated"]["fatigue"] == "mild", lambda p: "5_emotion_associated.fatigue=mild"),
    (2, lambda p: p["6_communication"]["turn_length"] == "mostly_short", lambda p: "6_communication.turn_length=mostly_short"),
    (1, lambda p: p["6_communication"]["conversational_stamina"] == "tires_second_half", lambda p: "6_communication.conversational_stamina=tires_second_half"),
)


def bottleneck_hints(profile: dict, k_max: int = 3, k_min: int = 2):
    """Structured focus tags taken from blocks 4, 5 and 6 (no invented patient wording)."""
    cands = []
    iadl = profile["4_daily_life_func"]["cognitive_iadls"]
    for prio, test, tag in HINT_RULES:
        if test is None:
            want = "done_by_others" if tag == "iadl_done_by_others" else "needs_reminders"
            for item in IADL_ITEMS:
                if iadl[item] == want:
                    cands.append((prio, f"4_daily_life_func.cognitive_iadls.{item}={want}"))
        elif test(profile):
            cands.append((prio, tag(profile)))
    cands.sort(key=lambda x: -x[0])  # stable: rule order breaks ties
    hints, blocks_used = [], set()
    for _, tag in cands:  # first pass: the strongest tag from each of blocks 4, 5, 6
        block = tag.split(".", 1)[0]
        if block not in blocks_used and len(hints) < k_max:
            hints.append(tag)
            blocks_used.add(block)
    for _, tag in cands:  # second pass: fill by priority
        if len(hints) >= k_max:
            break
        if tag not in hints:
            hints.append(tag)
    if len(hints) < k_min:
        doms = profile["3_cognition"]["domains"]
        worst = sorted(DOMAINS, key=lambda d: -LEVEL_RANK[doms[d]])
        for d in worst:
            if len(hints) >= k_min:
                break
            tag = f"3_cognition.domains.{d}={doms[d]}"
            if doms[d] != "none" and tag not in hints:
                hints.append(tag)
        if len(hints) < k_min:
            hints.append(f"6_communication.turn_length={profile['6_communication']['turn_length']}")
    return hints[:k_max]


# ------------------------------------------------------------------ generation (quota / query / natural)
def generate(bank: EvidenceBank, plan, seed: int, population_mode: str = "rehab_eligible",
             w_tyb: float | None = None, real_rows=None, id_prefix: str = "SYN", *, include_audit: bool = False):
    """Generate profiles for a plan of (cell_id, locks, n) tuples.

    Gate 2 (when ``real_rows`` is given) discards a Too Close profile entirely and redraws it from
    Layer 2 with the same locks, so a quota cell keeps its target count.
    Returns (clinical profiles, run_stats). Internal audits can explicitly request field-level traces.
    """
    rng = random.Random(seed)
    sampler = DagSampler(bank, population_mode, w_tyb)
    max_g2 = bank.validation["gate2_max_redraws_per_profile"]
    profiles, g2_rejections, cells = [], 0, []
    for cell_id, locks, n in plan:
        made = 0
        for _ in range(n):
            for attempt in range(max_g2 + 1):
                prof = sampler.sample(rng, locks, include_audit=include_audit)
                if real_rows is not None and validators.too_close(prof, real_rows):
                    g2_rejections += 1
                    continue
                break
            else:
                raise ConditionError(f"Gate 2 rejected {max_g2} redraws in cell {cell_id}")
            if include_audit:
                prof["validation"]["gate2"] = "pass" if real_rows is not None else "not_run"
            ordered = {"id": f"{id_prefix}-{len(profiles) + 1:04d}",
                       "stratum": {"cell": cell_id, "locks": [l.describe() for l in locks.values()]}}
            ordered.update(prof)
            profiles.append(ordered if include_audit else public_profile(ordered))
            made += 1
        cells.append({"cell": cell_id, "locks": [l.describe() for l in locks.values()], "target_n": n,
                      "achieved_n": made})
    stats = {
        "seed": seed,
        "population_mode": population_mode,
        "w_tyb": sampler.w_tyb,
        "cells": cells,
        "conditional_restarts": sampler.stats["conditional_restarts"],
        "gate1_conflicts_by_rule": dict(sorted(sampler.stats["gate1_conflicts"].items())),
        "gate1_local_redraws": sampler.stats["gate1_local_redraws"],
        "gate1_full_restarts": sampler.stats["gate1_full_restarts"],
        "gate2": ({"status": "run", "real_rows_compared": len(real_rows), "too_close_redraws": g2_rejections,
                   "kept_profiles_too_close": sum(validators.too_close(p, real_rows) for p in profiles)}
                  if real_rows is not None else {"status": "not_run"}),
    }
    return profiles, stats
