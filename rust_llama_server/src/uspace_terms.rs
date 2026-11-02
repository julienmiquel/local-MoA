//! Listes générées automatiquement depuis `local_llm_adk/inference/uspace_signals.py` et
//! `local_llm_adk/architectures/uspace_gate.py` (source de vérité Python, lexique officiel
//! s2labres/U-Space `data/uspace_terms.yaml`). Ne pas éditer à la main : régénérer avec
//! `scripts/gen_uspace_terms.py`.

pub(crate) const USPACE_CATEGORIES: [&str; 4] = ["ambiguity", "incompleteness", "conflicting_evidence", "general_uncertainty"];

pub(crate) const ANCHORS_AMBIGUITY: [&str; 13] = [
    "ambiguity", "ambiguous", "baffling", "bizarre", "confusing", "impossible", "incoherent",
    "incomprehensible", "perplexity", "puzzling", "unclear", "unexpected", "unpredictable",
];

pub(crate) const POLES_AMBIGUITY: [&str; 82] = [
    "achievable", "annually", "appropriately", "blocking", "bounded", "caused", "causing", "clarifies",
    "clarifying", "clarity", "classifies", "clear", "commanded", "completly", "comprises", "concise",
    "condemned", "consists", "continues", "decree", "deem", "definetly", "definite", "delivers",
    "demonstrable", "differentiates", "doable", "doubtless", "enforced", "especially", "evidently",
    "exactness", "exemplifies", "explains", "explicitly", "exposing", "extensively", "extremely", "extremly",
    "failed", "full", "fundamentally", "guided", "hugely", "illustrates", "implicitly", "inescapable",
    "inevitable", "insight", "instructing", "intrinsically", "invariable", "irrefutable", "irrefutably",
    "literally", "mandated", "mandating", "must", "often", "precision", "predictable", "quoting", "realise",
    "realising", "robbed", "seeing", "signaling", "specifying", "straightforward", "submitted", "surely",
    "tell", "telling", "thoroughly", "transparent", "transpired", "tremendously", "unchanging", "underline",
    "understood", "welldefined", "wholly",
];

pub(crate) const ANCHORS_INCOMPLETENESS: [&str; 14] = [
    "incomplete", "inconceivable", "mysteries", "mysterious", "mystery", "unanticipated", "uncharted",
    "undetermined", "undiscovered", "unexplained", "unidentified", "unknown", "unrecognized", "unusual",
];

pub(crate) const POLES_INCOMPLETENESS: [&str; 84] = [
    "accountable", "accounted", "adequately", "apologise", "attained", "attended", "certification",
    "certified", "complete", "completed", "completeness", "consequences", "corrected", "covered", "dead",
    "declare", "determined", "discarded", "distributed", "done", "enable", "enlisted", "essential",
    "everyday", "excluded", "exempted", "exists", "expected", "finalized", "finalizing", "finished",
    "fulfill", "fulfilled", "greatest", "guaranteeing", "happen", "highlighted", "hiring", "identified",
    "improvements", "indicate", "indicates", "informing", "inspecting", "institutionalized", "integral",
    "interested", "isolated", "killed", "known", "knows", "maintained", "nailed", "necessary", "never",
    "persistently", "presence", "progressed", "proving", "qualifies", "ready", "recalled", "recognize",
    "referencing", "requirements", "requires", "responded", "solved", "solves", "specifics", "superseded",
    "unavailable", "unconditional", "undeniable", "undisputed", "unmistakably", "unquestionable",
    "unquestionably", "unquestioning", "untouchable", "verification", "verifies", "verify", "verifying",
];

pub(crate) const ANCHORS_CONFLICTING_EVIDENCE: [&str; 17] = [
    "conflicting", "consensus", "contentious", "contradictory", "contrary", "controversial", "dispute",
    "fallacy", "incompatible", "inconclusive", "incongruity", "inconsistent", "irreconcilable",
    "misconception", "misleading", "paradox", "paradoxical",
];

pub(crate) const POLES_CONFLICTING_EVIDENCE: [&str; 84] = [
    "absolute", "absolutely", "absolutist", "accuracy", "adamantly", "affirmative", "aforementioned",
    "agreed", "agreement", "agrees", "analyses", "articulating", "asserted", "attacks", "captures",
    "centred", "citing", "claim", "concluded", "concludes", "conclusion", "conclusions", "conclusive",
    "condemns", "confirmed", "consensus", "consent", "convictions", "corresponds", "declared", "declares",
    "deduced", "definitive", "equates", "eradicated", "evidenced", "evidences", "exact", "exactly",
    "exclude", "exclusively", "exhibiting", "factual", "factually", "false", "imminent", "inappropriate",
    "indisputably", "indubitably", "insists", "kills", "mainly", "manifesto", "measures", "noon",
    "precisely", "predominately", "prefers", "prohibits", "proof", "published", "quantified", "referenced",
    "refuse", "reliably", "report", "researched", "resolved", "resolves", "ruling", "scored", "seconded",
    "severing", "strongest", "substantiated", "totality", "truth", "unambiguously", "unanimous",
    "undoubtedly", "verified", "witnessed", "works", "yep",
];

pub(crate) const ANCHORS_GENERAL_UNCERTAINTY: [&str; 17] = [
    "debatable", "deceptive", "doubtful", "dubious", "flaw", "implausible", "improbable", "misbelief",
    "skeptic", "surprise", "surprising", "suspect", "suspicion", "uncertain", "uncertainty", "unconvincing",
    "unreliable",
];

pub(crate) const POLES_GENERAL_UNCERTAINTY: [&str; 98] = [
    "acknowledged", "admitting", "affirm", "affirming", "afforded", "approve", "approved", "approves",
    "assisted", "assuredly", "assures", "belief", "believing", "carefully", "ceases", "certain", "certainty",
    "certify", "cognizant", "commended", "commit", "commitment", "committing", "compelled", "confident",
    "confirmations", "confirming", "confirms", "considerably", "convinces", "credible", "credibly",
    "decided", "decidedly", "decisive", "decisively", "deliberately", "denies", "dignified", "doubtlessly",
    "emphasized", "emphatic", "ensured", "establishing", "favours", "finalize", "firm", "forced", "founded",
    "granted", "guarantee", "guaranteed", "guarantees", "highly", "honestly", "ideal", "improves", "insist",
    "landed", "notably", "noticeable", "originally", "positive", "positives", "positivity", "predicated",
    "predominantly", "preferable", "proactively", "proclaiming", "promised", "promises", "proves",
    "purchases", "reaffirm", "reaffirmed", "reciprocated", "recommended", "resolute", "restored",
    "satisfies", "secured", "solidified", "solution", "stopped", "succeeded", "supportive", "testified",
    "truly", "trust", "trusted", "unequivocally", "validated", "validates", "validating", "vow", "vowed",
    "waived",
];

/// (anchors, poles) par catégorie, dans l'ordre de `USPACE_CATEGORIES`.
pub(crate) fn terms_for(cat: usize) -> (&'static [&'static str], &'static [&'static str]) {
    match cat {
        0 => (&ANCHORS_AMBIGUITY, &POLES_AMBIGUITY),
        1 => (&ANCHORS_INCOMPLETENESS, &POLES_INCOMPLETENESS),
        2 => (&ANCHORS_CONFLICTING_EVIDENCE, &POLES_CONFLICTING_EVIDENCE),
        3 => (&ANCHORS_GENERAL_UNCERTAINTY, &POLES_GENERAL_UNCERTAINTY),
        _ => (&[], &[]),
    }
}

pub(crate) const MISSING_INFO_CUES: [&str; 24] = [
    "i don't have access",
    "i do not have access",
    "i have no access",
    "i lack access",
    "i am unable to access",
    "i'm unable to access",
    "i cannot access",
    "i can't access",
    "i do not have a real-time",
    "i don't have a real-time",
    "i do not have real-time",
    "i don't have real-time",
    "i'm not connected to the internet",
    "i am not connected to the internet",
    "i cannot browse",
    "i can't browse",
    "i am unable to browse",
    "my knowledge cutoff",
    "my knowledge cut-off",
    "as of my last update",
    "as of my last knowledge",
    "je n'ai pas accès",
    "je ne dispose pas d'accès",
    "je n'ai pas d'accès",
];
