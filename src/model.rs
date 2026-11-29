use crate::preprocess::stem_word;
use anyhow::Result;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use statrs::function::gamma::digamma;
use std::collections::{HashMap, HashSet};
use std::fs;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainRecord {
    pub product_idx: usize,
    pub epoch: usize,
    pub tokens: Vec<usize>,
    pub rating_hint: Option<usize>,
}

/// Fuzzy token representation: weighted superposition of vocabulary IDs with membership grades mu in (0, 1].
pub type FuzzyToken = Vec<(usize, f64)>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AspectReport {
    pub aspect_id: usize,
    pub label: String,
    pub token_share: f64,
    pub expected_stars: f64,
    pub negative_tokens: usize,
    pub neutral_tokens: usize,
    pub positive_tokens: usize,
    pub top_positive_terms: Vec<String>,
    pub top_negative_terms: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClauseDiagnosis {
    pub raw_text: String,
    pub dominant_aspect: String,
    pub sentiment_label: String,
    pub implied_stars: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalEpochPoint {
    pub epoch: usize,
    pub positive_ratio: f64,
    pub negative_ratio: f64,
    pub dominant_defect_term: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveInferenceOutput {
    pub category: String,
    pub overall_latent_stars: f64,
    pub aspects: Vec<AspectReport>,
    pub temporal_trajectory: Vec<TemporalEpochPoint>,
    pub clause_diagnostics: Vec<ClauseDiagnosis>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TFJSTModel {
    pub category_name: String,
    pub k_aspects: usize,
    pub l_sentiments: usize,
    pub t_epochs: usize,
    pub history_window: usize,
    pub decay_lambda: f64,
    pub alpha: Vec<f64>,
    pub gamma: Vec<f64>,
    pub beta_base: f64,
    pub vocab: HashMap<String, usize>,
    pub id2word: Vec<String>,
    pub v_size: usize,
    pub n_tlkw: Vec<f64>,
    pub n_tlk: Vec<f64>,
    pub n_lkw: Vec<f64>,
    pub n_lk: Vec<f64>,
    pub beta_w: Vec<f64>,
    pub seed_prior_lv: Vec<f64>,
}

/// Optimal String Alignment (Damerau-Levenshtein) edit distance supporting adjacent transpositions.
fn damerau_levenshtein(a: &[u8], b: &[u8]) -> usize {
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in 0..=n {
        dp[i][0] = i;
    }
    for j in 0..=m {
        dp[0][j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut val = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                val = val.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = val;
        }
    }
    dp[n][m]
}

impl TFJSTModel {
    pub fn new(
        category_name: impl Into<String>,
        k_aspects: usize,
        t_epochs: usize,
        history_window: usize,
        decay_lambda: f64,
        alpha_init: f64,
        gamma_init: f64,
        beta_init: f64,
    ) -> Self {
        let l_sentiments = 3; // 0: Negative, 1: Neutral, 2: Positive
        Self {
            category_name: category_name.into(),
            k_aspects,
            l_sentiments,
            t_epochs,
            history_window,
            decay_lambda,
            alpha: vec![alpha_init; k_aspects],
            gamma: vec![gamma_init; l_sentiments],
            beta_base: beta_init,
            vocab: HashMap::new(),
            id2word: Vec::new(),
            v_size: 0,
            n_tlkw: Vec::new(),
            n_tlk: Vec::new(),
            n_lkw: Vec::new(),
            n_lk: Vec::new(),
            beta_w: Vec::new(),
            seed_prior_lv: Vec::new(),
        }
    }

    #[inline(always)]
    fn idx_tlkw(&self, t: usize, l: usize, k: usize, w: usize) -> usize {
        (((t * self.l_sentiments + l) * self.k_aspects + k) * self.v_size) + w
    }

    #[inline(always)]
    fn idx_tlk(&self, t: usize, l: usize, k: usize) -> usize {
        (t * self.l_sentiments + l) * self.k_aspects + k
    }

    #[inline(always)]
    fn idx_lkw(&self, l: usize, k: usize, w: usize) -> usize {
        ((l * self.k_aspects + k) * self.v_size) + w
    }

    #[inline(always)]
    fn idx_lk(&self, l: usize, k: usize) -> usize {
        l * self.k_aspects + k
    }

    /// Fuzzy Set Membership lookup mu_{w}(x) = exp(-d_DL(x, w)^2 / (2 * sigma^2)).
    pub fn fuzzy_lookup(&self, token: &str) -> FuzzyToken {
        if let Some(&exact_id) = self.vocab.get(token) {
            return vec![(exact_id, 1.0)];
        }
        let (prefix, core) = if let Some(stripped) = token.strip_prefix("not_") {
            ("not_", stripped)
        } else {
            ("", token)
        };
        if core.len() < 4 {
            return Vec::new();
        }

        let max_dist: usize = if core.len() >= 6 {
            3
        } else if core.len() >= 4 {
            2
        } else {
            1
        };
        let sigma2 = 2.0 * 0.85_f64 * 0.85_f64;
        let alpha_cut = 0.25_f64;
        let core_bytes = core.as_bytes();
        let first_byte = core_bytes[0];

        let mut candidates: Vec<(usize, f64)> = Vec::new();
        for (idx, word) in self.id2word.iter().enumerate() {
            let w_core = if !prefix.is_empty() {
                match word.strip_prefix(prefix) {
                    Some(s) => s,
                    None => continue,
                }
            } else if word.starts_with("not_") {
                continue;
            } else {
                word.as_str()
            };

            let w_bytes = w_core.as_bytes();
            if w_bytes.is_empty() || w_bytes[0] != first_byte {
                continue;
            }
            if core_bytes.len().abs_diff(w_bytes.len()) > max_dist {
                continue;
            }

            let dist = damerau_levenshtein(core_bytes, w_bytes);
            if dist <= max_dist {
                let mu = (-((dist * dist) as f64) / sigma2).exp();
                if mu >= alpha_cut {
                    candidates.push((idx, mu));
                }
            }
        }

        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(1);
        let sum_mu: f64 = candidates.iter().map(|(_, m)| *m).sum();
        if sum_mu > 0.0 {
            for (_, m) in &mut candidates {
                *m /= sum_mu;
            }
        }
        candidates
    }

    fn sentiment_lexicon_lists() -> (&'static [&'static str], &'static [&'static str]) {
        const POS_ANCHORS: &[&str] = &[
            "out_of_this_world",
            "worth_every_penny",
            "game_changer",
            "must_buy",
            "highly_recommend",
            "hands_down",
            "top_notch",
            "five_stars",
            "exceeded_expectations",
            "works_like_a_charm",
            "no_complaints",
            "no_issues",
            "best_ever",
            "second_to_none",
            "blows_away",
            "fabulous",
            "fantastic",
            "phenomenal",
            "extraordinary",
            "magnificent",
            "breathtaking",
            "incredible",
            "unbelievable",
            "astonishing",
            "marvelous",
            "spectacular",
            "splendid",
            "superb",
            "outstanding",
            "exceptional",
            "stellar",
            "flawless",
            "flawlessly",
            "perfection",
            "perfect",
            "perfectly",
            "amazing",
            "amazingly",
            "awesome",
            "brilliant",
            "brilliantly",
            "stunning",
            "gorgeous",
            "sublime",
            "sensational",
            "terrific",
            "wonderful",
            "wonderfully",
            "unmatched",
            "unrivaled",
            "unbeatable",
            "unsurpassed",
            "masterpiece",
            "great",
            "good",
            "best",
            "better",
            "nice",
            "nicely",
            "super",
            "love",
            "loved",
            "loves",
            "loving",
            "like",
            "liked",
            "favorite",
            "favourite",
            "recommend",
            "recommended",
            "recommends",
            "worth",
            "worthy",
            "impressed",
            "impressive",
            "pleased",
            "pleasant",
            "pleasantly",
            "happy",
            "happier",
            "happiest",
            "satisfied",
            "satisfying",
            "delighted",
            "delightful",
            "glad",
            "thrilled",
            "ecstatic",
            "enjoy",
            "enjoyed",
            "enjoying",
            "enjoyable",
            "exceed",
            "exceeded",
            "exceeds",
            "upgrade",
            "upgraded",
            "bargain",
            "gem",
            "winner",
            "beast",
            "champ",
            "champion",
            "keeper",
            "lifesaver",
            "solid",
            "solidly",
            "sturdy",
            "durable",
            "durability",
            "rugged",
            "tough",
            "reliable",
            "reliably",
            "reliability",
            "dependable",
            "consistent",
            "consistently",
            "stable",
            "stability",
            "seamless",
            "seamlessly",
            "effortless",
            "effortlessly",
            "smooth",
            "smoothly",
            "fast",
            "faster",
            "fastest",
            "quick",
            "quickly",
            "quicker",
            "snappy",
            "responsive",
            "responsiveness",
            "instant",
            "instantly",
            "accurate",
            "accurately",
            "accuracy",
            "precise",
            "precisely",
            "precision",
            "crisp",
            "sharp",
            "sharpness",
            "clear",
            "clearly",
            "clarity",
            "bright",
            "brighter",
            "brightest",
            "vibrant",
            "vivid",
            "rich",
            "richer",
            "punchy",
            "deep",
            "balanced",
            "clean",
            "cleaner",
            "cleanest",
            "neat",
            "neatly",
            "sleek",
            "stylish",
            "elegant",
            "modern",
            "premium",
            "luxurious",
            "comfortable",
            "comfortably",
            "comfort",
            "ergonomic",
            "ergonomics",
            "cozy",
            "soft",
            "lightweight",
            "light",
            "compact",
            "portable",
            "handy",
            "convenient",
            "conveniently",
            "versatile",
            "flexible",
            "practical",
            "useful",
            "helpful",
            "easy",
            "easily",
            "easier",
            "easiest",
            "simple",
            "simpler",
            "simplest",
            "intuitive",
            "straightforward",
            "painless",
            "quiet",
            "quieter",
            "quietest",
            "silent",
            "silently",
            "whisper",
            "tactile",
            "clicky",
            "calibrated",
            "works",
            "working",
            "worked",
            "proper",
            "properly",
            "resolved",
            "affordable",
            "inexpensive",
            "reasonable",
            "reasonably",
            "fair",
            "ideal",
            "ideally",
            "optimal",
            "optimum",
            "efficient",
            "efficiently",
            "powerful",
            "strong",
            "stronger",
            "strongest",
            "capable",
            "magical",
            "magic",
            "joy",
            "pleasure",
            "bliss",
            "charm",
            "rocksolid",
        ];

        const NEG_ANCHORS: &[&str] = &[
            "waste_of_money",
            "waste_of_time",
            "piece_of_junk",
            "stopped_working",
            "fell_apart",
            "do_not_buy",
            "not_worth_it",
            "stay_away",
            "save_your_money",
            "dead_on_arrival",
            "one_star",
            "let_down",
            "never_again",
            "ripoff",
            "terrible",
            "horrible",
            "awful",
            "atrocious",
            "abysmal",
            "dreadful",
            "appalling",
            "pathetic",
            "pitiful",
            "worthless",
            "useless",
            "garbage",
            "trash",
            "junk",
            "rubbish",
            "crap",
            "crappy",
            "scam",
            "fraud",
            "fake",
            "counterfeit",
            "lemon",
            "disaster",
            "nightmare",
            "catastrophe",
            "unusable",
            "inoperable",
            "broken",
            "broke",
            "breaking",
            "dead",
            "died",
            "dying",
            "defect",
            "defective",
            "defects",
            "fault",
            "faulty",
            "malfunction",
            "malfunctioning",
            "malfunctions",
            "flaw",
            "flawed",
            "flaws",
            "worst",
            "worse",
            "bad",
            "badly",
            "poor",
            "poorly",
            "inferior",
            "subpar",
            "mediocre",
            "underwhelming",
            "disappointing",
            "disappointed",
            "disappointment",
            "regret",
            "regretted",
            "regretting",
            "waste",
            "wasted",
            "wasting",
            "avoid",
            "beware",
            "warning",
            "unacceptable",
            "intolerable",
            "horrendous",
            "horrific",
            "disgusting",
            "ridiculous",
            "ludicrous",
            "cheap",
            "cheaply",
            "cheapest",
            "flimsy",
            "fragile",
            "brittle",
            "weak",
            "weaker",
            "weakest",
            "plastic",
            "hollow",
            "loose",
            "loosely",
            "wobble",
            "wobbly",
            "rattle",
            "rattles",
            "rattling",
            "creak",
            "creaks",
            "creaking",
            "scratch",
            "scratched",
            "scratches",
            "crack",
            "cracked",
            "cracks",
            "dent",
            "dented",
            "bent",
            "peel",
            "peeling",
            "peeled",
            "fade",
            "faded",
            "fading",
            "stain",
            "stained",
            "drain",
            "drains",
            "draining",
            "drained",
            "overheat",
            "overheats",
            "overheating",
            "overheated",
            "hot",
            "hotter",
            "burn",
            "burning",
            "burnt",
            "loud",
            "louder",
            "loudest",
            "noisy",
            "noise",
            "buzz",
            "buzzing",
            "hum",
            "humming",
            "hiss",
            "hissing",
            "static",
            "tinny",
            "muddy",
            "muffled",
            "distorted",
            "distortion",
            "crackling",
            "grainy",
            "blurry",
            "blurred",
            "fuzzy",
            "dim",
            "dimmer",
            "washed",
            "washout",
            "flicker",
            "flickers",
            "flickering",
            "bleed",
            "bleeding",
            "ghosting",
            "burnin",
            "deadpixel",
            "lag",
            "laggy",
            "lagging",
            "lags",
            "sluggish",
            "slow",
            "slower",
            "slowest",
            "slowly",
            "freeze",
            "freezes",
            "freezing",
            "froze",
            "frozen",
            "crash",
            "crashes",
            "crashing",
            "crashed",
            "glitch",
            "glitches",
            "glitchy",
            "bug",
            "bugs",
            "buggy",
            "corrupt",
            "corrupted",
            "disconnect",
            "disconnects",
            "disconnected",
            "disconnecting",
            "drop",
            "drops",
            "dropped",
            "dropping",
            "intermittent",
            "intermittently",
            "unstable",
            "unreliable",
            "unresponsive",
            "stiff",
            "sticky",
            "jam",
            "jammed",
            "jamming",
            "stuck",
            "uncomfortable",
            "pain",
            "painful",
            "hurt",
            "hurts",
            "hurting",
            "ache",
            "aching",
            "fatigue",
            "heavy",
            "bulky",
            "return",
            "returned",
            "returning",
            "returns",
            "refund",
            "refunded",
            "refunds",
            "replace",
            "replaced",
            "replacement",
            "stopped",
            "stops",
            "failed",
            "fails",
            "failing",
            "failure",
            "failures",
            "issue",
            "issues",
            "problem",
            "problems",
            "trouble",
            "headache",
            "hassle",
            "frustrating",
            "frustrated",
            "frustration",
            "annoying",
            "annoyed",
            "irritating",
            "irritated",
            "confusing",
            "confused",
            "complicated",
            "clunky",
            "awkward",
            "cumbersome",
            "missing",
            "omitted",
            "lack",
            "lacks",
            "lacking",
            "short",
            "shorter",
            "shortest",
            "limited",
            "restrictive",
            "outdated",
            "obsolete",
            "overpriced",
            "expensive",
            "pricey",
            "costly",
            "rip",
            "doubtful",
            "ticking",
            "blinking",
            "blink",
            "rejected",
            "reject",
            "unfortunately",
            "sadly",
            "delay",
            "delays",
            "delayed",
            "late",
            "negative",
            "claim",
            "reminder",
            "never",
            "misleading",
            "deceptive",
            "false",
            "lies",
            "lied",
        ];

        (POS_ANCHORS, NEG_ANCHORS)
    }

    /// Builds the JST asymmetric sentiment lexicon prior (L x V) with double-negative resolution.
    fn build_jst_seed_lexicon(&self) -> Vec<f64> {
        let (pos_anchors, neg_anchors) = Self::sentiment_lexicon_lists();

        let mut neg_stems = HashSet::new();
        for &raw in neg_anchors {
            neg_stems.insert(raw.to_string());
            neg_stems.insert(stem_word(raw));
        }

        let mut prior = vec![0.0_f64; self.l_sentiments * self.v_size];
        let boost = 16.0_f64;

        for &raw in pos_anchors {
            for candidate in [raw.to_string(), stem_word(raw)] {
                if let Some(&w) = self.vocab.get(&candidate) {
                    prior[2 * self.v_size + w] = boost;
                }
            }
        }
        for &raw in neg_anchors {
            for candidate in [raw.to_string(), stem_word(raw)] {
                if let Some(&w) = self.vocab.get(&candidate) {
                    prior[0 * self.v_size + w] = boost;
                }
            }
        }

        for (word, &w) in &self.vocab {
            if let Some(base) = word.strip_prefix("not_") {
                if neg_stems.contains(base) {
                    prior[2 * self.v_size + w] = boost;
                } else {
                    prior[0 * self.v_size + w] = boost;
                }
            }
        }

        prior
    }

    fn compute_tf_base_weights(&self, records: &[TrainRecord]) -> Vec<f64> {
        let mut df = vec![0.0_f64; self.v_size];
        let mut seen = vec![usize::MAX; self.v_size];
        for (doc_id, rec) in records.iter().enumerate() {
            for &w in &rec.tokens {
                if w < self.v_size && seen[w] != doc_id {
                    seen[w] = doc_id;
                    df[w] += 1.0;
                }
            }
        }
        let n_docs = records.len().max(1) as f64;
        let mut idf: Vec<f64> = df
            .iter()
            .map(|&d| ((n_docs + 1.0) / (d + 1.0)).ln() + 1.0)
            .collect();
        let mean_idf = idf.iter().sum::<f64>() / (self.v_size.max(1) as f64);
        for val in &mut idf {
            *val = self.beta_base * (*val / mean_idf.max(1e-12));
        }
        idf
    }

    fn build_temporal_prior_vec(&self, t: usize, l: usize, k: usize) -> (Vec<f64>, f64) {
        let mut mu = self.beta_w.clone();
        if !self.seed_prior_lv.is_empty() {
            let seed_offset = l * self.v_size;
            for w in 0..self.v_size {
                mu[w] += self.seed_prior_lv[seed_offset + w];
            }
        }

        if t > 0 {
            let start_s = t.saturating_sub(self.history_window);
            let scale = (self.v_size as f64) * self.beta_base;
            for s in start_s..t {
                let age = (t - s) as i32;
                let weight = self.decay_lambda.powi(age);
                let denom = self.n_tlk[self.idx_tlk(s, l, k)];
                if denom > 0.0 {
                    let base_offset = self.idx_tlkw(s, l, k, 0);
                    for w in 0..self.v_size {
                        mu[w] += weight * (self.n_tlkw[base_offset + w] / denom) * scale;
                    }
                }
            }
        }
        let mu_sum: f64 = mu.iter().sum();
        (mu, mu_sum)
    }

    fn update_hyperparameters_minka(&mut self, n_plk: &[f64], n_pl: &[f64], num_products: usize) {
        let l_dim = self.l_sentiments;
        let k_dim = self.k_aspects;

        let gamma_sum: f64 = self.gamma.iter().sum();
        let mut num_g = vec![0.0_f64; l_dim];
        let mut den_g = 0.0_f64;

        for p in 0..num_products {
            let row = &n_pl[p * l_dim..(p + 1) * l_dim];
            let n_p: f64 = row.iter().sum();
            if n_p > 0.0 {
                for l in 0..l_dim {
                    num_g[l] += digamma(row[l] + self.gamma[l]) - digamma(self.gamma[l]);
                }
                den_g += digamma(n_p + gamma_sum) - digamma(gamma_sum);
            }
        }
        if den_g > 1e-12 {
            for l in 0..l_dim {
                if num_g[l] > 0.0 {
                    self.gamma[l] = (self.gamma[l] * (num_g[l] / den_g)).clamp(1e-3, 10.0);
                }
            }
        }

        let alpha_sum: f64 = self.alpha.iter().sum();
        let mut num_a = vec![0.0_f64; k_dim];
        let mut den_a = 0.0_f64;

        for p in 0..num_products {
            for l in 0..l_dim {
                let n_pl_val = n_pl[p * l_dim + l];
                if n_pl_val > 0.0 {
                    let offset = (p * l_dim + l) * k_dim;
                    for k in 0..k_dim {
                        num_a[k] +=
                            digamma(n_plk[offset + k] + self.alpha[k]) - digamma(self.alpha[k]);
                    }
                    den_a += digamma(n_pl_val + alpha_sum) - digamma(alpha_sum);
                }
            }
        }
        if den_a > 1e-12 {
            for k in 0..k_dim {
                if num_a[k] > 0.0 {
                    self.alpha[k] = (self.alpha[k] * (num_a[k] / den_a)).clamp(1e-3, 10.0);
                }
            }
        }
    }

    pub fn fit(
        &mut self,
        records: &[TrainRecord],
        vocab: HashMap<String, usize>,
        id2word: Vec<String>,
        n_iters: usize,
        hyper_update_every: usize,
        seed: u64,
    ) {
        self.vocab = vocab;
        self.id2word = id2word;

        // Guarantee every positive/negative sentiment anchor stem and fused idiom exists in vocab
        let (pos_anchors, neg_anchors) = Self::sentiment_lexicon_lists();
        for &raw in pos_anchors.iter().chain(neg_anchors.iter()) {
            for candidate in [raw.to_string(), stem_word(raw)] {
                if !self.vocab.contains_key(&candidate) {
                    let next_id = self.id2word.len();
                    self.vocab.insert(candidate.clone(), next_id);
                    self.id2word.push(candidate);
                }
            }
        }

        // Also guarantee core negated defect stems exist in vocab for double-negative resolution
        for raw_neg in [
            "issue",
            "issues",
            "problem",
            "problems",
            "defect",
            "lag",
            "crash",
            "disconnect",
            "flaw",
            "noise",
            "complaint",
            "complaints",
            "trouble",
        ] {
            let neg_tok = format!("not_{}", stem_word(raw_neg));
            if !self.vocab.contains_key(&neg_tok) {
                let next_id = self.id2word.len();
                self.vocab.insert(neg_tok.clone(), next_id);
                self.id2word.push(neg_tok);
            }
        }
        self.v_size = self.id2word.len();

        let num_products = records.iter().map(|r| r.product_idx).max().unwrap_or(0) + 1;
        self.beta_w = self.compute_tf_base_weights(records);
        self.seed_prior_lv = self.build_jst_seed_lexicon();

        let l_dim = self.l_sentiments;
        let k_dim = self.k_aspects;
        let t_dim = self.t_epochs;
        let v_dim = self.v_size;

        let mut n_plk = vec![0.0_f64; num_products * l_dim * k_dim];
        let mut n_pl = vec![0.0_f64; num_products * l_dim];
        self.n_tlkw = vec![0.0_f64; t_dim * l_dim * k_dim * v_dim];
        self.n_tlk = vec![0.0_f64; t_dim * l_dim * k_dim];
        self.n_lkw = vec![0.0_f64; l_dim * k_dim * v_dim];
        self.n_lk = vec![0.0_f64; l_dim * k_dim];

        let mut rng = SmallRng::seed_from_u64(seed);
        let mut z_assign: Vec<Vec<usize>> = Vec::with_capacity(records.len());
        let mut l_assign: Vec<Vec<usize>> = Vec::with_capacity(records.len());

        for rec in records {
            let p = rec.product_idx;
            let t = rec.epoch.min(t_dim - 1);
            let mut zs = Vec::with_capacity(rec.tokens.len());
            let mut ls = Vec::with_capacity(rec.tokens.len());

            for &w in &rec.tokens {
                let k = rng.random_range(0..k_dim);
                let l = if self.seed_prior_lv[0 * v_dim + w] > 0.0 {
                    0
                } else if self.seed_prior_lv[2 * v_dim + w] > 0.0 {
                    2
                } else {
                    match rec.rating_hint {
                        Some(hint) if rng.random::<f64>() < 0.75 => hint.min(l_dim - 1),
                        _ => rng.random_range(0..l_dim),
                    }
                };
                zs.push(k);
                ls.push(l);

                n_plk[(p * l_dim + l) * k_dim + k] += 1.0;
                n_pl[p * l_dim + l] += 1.0;
                let idx_t_w = self.idx_tlkw(t, l, k, w);
                self.n_tlkw[idx_t_w] += 1.0;
                let idx_t = self.idx_tlk(t, l, k);
                self.n_tlk[idx_t] += 1.0;
                let idx_g_w = self.idx_lkw(l, k, w);
                self.n_lkw[idx_g_w] += 1.0;
                let idx_g = self.idx_lk(l, k);
                self.n_lk[idx_g] += 1.0;
            }
            z_assign.push(zs);
            l_assign.push(ls);
        }

        let mut probs = vec![0.0_f64; l_dim * k_dim];

        for iter in 1..=n_iters {
            let mut mu_cache = vec![0.0_f64; t_dim * l_dim * k_dim * v_dim];
            let mut mu_sum_cache = vec![0.0_f64; t_dim * l_dim * k_dim];

            for t in 0..t_dim {
                for l in 0..l_dim {
                    for k in 0..k_dim {
                        let (mu_vec, mu_sum) = self.build_temporal_prior_vec(t, l, k);
                        let tlk_idx = self.idx_tlk(t, l, k);
                        mu_sum_cache[tlk_idx] = mu_sum;
                        let base = self.idx_tlkw(t, l, k, 0);
                        mu_cache[base..base + v_dim].copy_from_slice(&mu_vec);
                    }
                }
            }

            let alpha_sum: f64 = self.alpha.iter().sum();

            for (d_idx, rec) in records.iter().enumerate() {
                let p = rec.product_idx;
                let t = rec.epoch.min(t_dim - 1);

                for (i, &w) in rec.tokens.iter().enumerate() {
                    let k_old = z_assign[d_idx][i];
                    let l_old = l_assign[d_idx][i];

                    n_plk[(p * l_dim + l_old) * k_dim + k_old] -= 1.0;
                    n_pl[p * l_dim + l_old] -= 1.0;
                    let idx_t_w_old = self.idx_tlkw(t, l_old, k_old, w);
                    self.n_tlkw[idx_t_w_old] -= 1.0;
                    let idx_t_old = self.idx_tlk(t, l_old, k_old);
                    self.n_tlk[idx_t_old] -= 1.0;
                    let idx_g_w_old = self.idx_lkw(l_old, k_old, w);
                    self.n_lkw[idx_g_w_old] -= 1.0;
                    let idx_g_old = self.idx_lk(l_old, k_old);
                    self.n_lk[idx_g_old] -= 1.0;

                    let mut total_prob = 0.0;
                    for l in 0..l_dim {
                        let n_pl_val = n_pl[p * l_dim + l];
                        let term_sent = n_pl_val + self.gamma[l];
                        let asp_denom = n_pl_val + alpha_sum;

                        for k in 0..k_dim {
                            let n_plk_val = n_plk[(p * l_dim + l) * k_dim + k];
                            let term_asp = (n_plk_val + self.alpha[k]) / asp_denom;

                            let tlk_idx = self.idx_tlk(t, l, k);
                            let tlkw_idx = self.idx_tlkw(t, l, k, w);
                            let word_num = self.n_tlkw[tlkw_idx] + mu_cache[tlkw_idx];
                            let word_den = (self.n_tlk[tlk_idx] + mu_sum_cache[tlk_idx]).max(1e-12);

                            let p_val = (term_sent * term_asp * (word_num / word_den)).max(0.0);
                            probs[l * k_dim + k] = p_val;
                            total_prob += p_val;
                        }
                    }

                    let (l_new, k_new) = if total_prob <= 0.0 {
                        (rng.random_range(0..l_dim), rng.random_range(0..k_dim))
                    } else {
                        let mut threshold = rng.random::<f64>() * total_prob;
                        let mut chosen = (l_dim - 1) * k_dim + (k_dim - 1);
                        for (idx, &pr) in probs.iter().enumerate() {
                            threshold -= pr;
                            if threshold <= 0.0 {
                                chosen = idx;
                                break;
                            }
                        }
                        (chosen / k_dim, chosen % k_dim)
                    };

                    z_assign[d_idx][i] = k_new;
                    l_assign[d_idx][i] = l_new;

                    n_plk[(p * l_dim + l_new) * k_dim + k_new] += 1.0;
                    n_pl[p * l_dim + l_new] += 1.0;
                    let idx_t_w_new = self.idx_tlkw(t, l_new, k_new, w);
                    self.n_tlkw[idx_t_w_new] += 1.0;
                    let idx_t_new = self.idx_tlk(t, l_new, k_new);
                    self.n_tlk[idx_t_new] += 1.0;
                    let idx_g_w_new = self.idx_lkw(l_new, k_new, w);
                    self.n_lkw[idx_g_w_new] += 1.0;
                    let idx_g_new = self.idx_lk(l_new, k_new);
                    self.n_lk[idx_g_new] += 1.0;
                }
            }

            if hyper_update_every > 0 && iter % hyper_update_every == 0 {
                self.update_hyperparameters_minka(&n_plk, &n_pl, num_products);
            }
        }
    }

    /// Fuzzy-Lexical Fold-In Inference (< 3.8 ms): evaluates expected likelihood over fuzzy word sets
    /// so typos/misspellings smoothly inherit sentiment and aspect distributions.
    pub fn infer_live(
        &self,
        clauses: &[(String, Vec<FuzzyToken>)],
        n_sweeps: usize,
        seed: u64,
    ) -> LiveInferenceOutput {
        let l_dim = self.l_sentiments;
        let k_dim = self.k_aspects;
        let v_dim = self.v_size;
        let latest_t = self.t_epochs.saturating_sub(1);

        let avg_bucket_mass = (self.n_lk.iter().sum::<f64>() / ((l_dim * k_dim) as f64)).max(40.0);
        let lex_scale = (avg_bucket_mass * 0.65) / 16.0;

        let mut phi_lkw = vec![0.0_f64; l_dim * k_dim * v_dim];
        for l in 0..l_dim {
            for k in 0..k_dim {
                let (mu_vec, _) = self.build_temporal_prior_vec(latest_t, l, k);
                let g_offset = self.idx_lkw(l, k, 0);
                let mut sum_w = 0.0;
                for w in 0..v_dim {
                    let lex_boost = if !self.seed_prior_lv.is_empty() {
                        self.seed_prior_lv[l * v_dim + w] * lex_scale
                    } else {
                        0.0
                    };
                    let mut val = self.n_lkw[g_offset + w] + mu_vec[w] + lex_boost;
                    if l == 1 {
                        val *= 0.45;
                    }
                    phi_lkw[g_offset + w] = val;
                    sum_w += val;
                }
                for w in 0..v_dim {
                    phi_lkw[g_offset + w] /= sum_w.max(1e-12);
                }
            }
        }

        // Precompute per-token polarity salience weight (4.5 for lexicon-anchored terms, 0.75 for descriptive nouns)
        let mut token_weights: Vec<Vec<f64>> = Vec::with_capacity(clauses.len());
        for (_, tokens) in clauses {
            let mut w_vec = Vec::with_capacity(tokens.len());
            for ftok in tokens {
                let mut is_polar = false;
                if !self.seed_prior_lv.is_empty() {
                    for &(w, mu) in ftok {
                        if mu > 0.2
                            && (self.seed_prior_lv[0 * v_dim + w] > 0.0
                                || self.seed_prior_lv[2 * v_dim + w] > 0.0)
                        {
                            is_polar = true;
                            break;
                        }
                    }
                }
                w_vec.push(if is_polar { 4.5 } else { 0.75 });
            }
            token_weights.push(w_vec);
        }

        let n_clauses = clauses.len();
        let mut n_new_lk = vec![0.0_f64; l_dim * k_dim];
        let mut n_new_l = vec![0.0_f64; l_dim];
        let mut n_clause_l = vec![0.0_f64; n_clauses * l_dim];
        let mut rng = SmallRng::seed_from_u64(seed);

        let mut z_assign: Vec<Vec<usize>> = Vec::with_capacity(n_clauses);
        let mut l_assign: Vec<Vec<usize>> = Vec::with_capacity(n_clauses);

        for (c_idx, (_, tokens)) in clauses.iter().enumerate() {
            let mut clause_neg_score = 0.0_f64;
            let mut clause_pos_score = 0.0_f64;
            if !self.seed_prior_lv.is_empty() {
                for ftok in tokens {
                    for &(w, mu) in ftok {
                        if self.seed_prior_lv[0 * v_dim + w] > 0.0 {
                            clause_neg_score += mu;
                        }
                        if self.seed_prior_lv[2 * v_dim + w] > 0.0 {
                            clause_pos_score += mu;
                        }
                    }
                }
            }

            let mut zs = Vec::with_capacity(tokens.len());
            let mut ls = Vec::with_capacity(tokens.len());
            for (i, ftok) in tokens.iter().enumerate() {
                let tw = token_weights[c_idx][i];
                let mut tok_neg = 0.0_f64;
                let mut tok_pos = 0.0_f64;
                if !self.seed_prior_lv.is_empty() {
                    for &(w, mu) in ftok {
                        if self.seed_prior_lv[0 * v_dim + w] > 0.0 {
                            tok_neg += mu;
                        }
                        if self.seed_prior_lv[2 * v_dim + w] > 0.0 {
                            tok_pos += mu;
                        }
                    }
                }

                let k = rng.random_range(0..k_dim);
                let l = if tok_neg > tok_pos && tok_neg > 0.0 {
                    0
                } else if tok_pos > tok_neg && tok_pos > 0.0 {
                    2
                } else if clause_neg_score > 0.0 && clause_pos_score == 0.0 {
                    0
                } else if clause_pos_score > 0.0 && clause_neg_score == 0.0 {
                    2
                } else {
                    1
                };
                zs.push(k);
                ls.push(l);
                n_new_lk[l * k_dim + k] += tw;
                n_new_l[l] += tw;
                n_clause_l[c_idx * l_dim + l] += tw;
            }
            z_assign.push(zs);
            l_assign.push(ls);
        }

        let live_gamma = [0.35_f64, 0.02_f64, 0.35_f64];
        let alpha_sum: f64 = self.alpha.iter().sum();
        let mut probs = vec![0.0_f64; l_dim * k_dim];

        for _ in 0..n_sweeps {
            for (c_idx, (_, tokens)) in clauses.iter().enumerate() {
                for (i, ftok) in tokens.iter().enumerate() {
                    let tw = token_weights[c_idx][i];
                    let k_old = z_assign[c_idx][i];
                    let l_old = l_assign[c_idx][i];

                    n_new_lk[l_old * k_dim + k_old] =
                        (n_new_lk[l_old * k_dim + k_old] - tw).max(0.0);
                    n_new_l[l_old] = (n_new_l[l_old] - tw).max(0.0);
                    n_clause_l[c_idx * l_dim + l_old] =
                        (n_clause_l[c_idx * l_dim + l_old] - tw).max(0.0);

                    let mut total_prob = 0.0;
                    for l in 0..l_dim {
                        let term_sent = n_clause_l[c_idx * l_dim + l] + live_gamma[l];
                        let asp_denom = n_new_l[l] + alpha_sum;
                        for k in 0..k_dim {
                            let term_asp = (n_new_lk[l * k_dim + k] + self.alpha[k]) / asp_denom;
                            let mut term_word = 0.0;
                            for &(w, mu) in ftok {
                                term_word += mu * phi_lkw[self.idx_lkw(l, k, w)];
                            }
                            let p_val = (term_sent * term_asp * term_word).max(0.0);
                            probs[l * k_dim + k] = p_val;
                            total_prob += p_val;
                        }
                    }

                    let (l_new, k_new) = if total_prob <= 0.0 {
                        (rng.random_range(0..l_dim), rng.random_range(0..k_dim))
                    } else {
                        let mut threshold = rng.random::<f64>() * total_prob;
                        let mut chosen = (l_dim - 1) * k_dim + (k_dim - 1);
                        for (idx, &pr) in probs.iter().enumerate() {
                            threshold -= pr;
                            if threshold <= 0.0 {
                                chosen = idx;
                                break;
                            }
                        }
                        (chosen / k_dim, chosen % k_dim)
                    };

                    z_assign[c_idx][i] = k_new;
                    l_assign[c_idx][i] = l_new;
                    n_new_lk[l_new * k_dim + k_new] += tw;
                    n_new_l[l_new] += tw;
                    n_clause_l[c_idx * l_dim + l_new] += tw;
                }
            }
        }

        let total_tokens = n_new_lk.iter().sum::<f64>().max(1.0);
        let mut aspects = Vec::with_capacity(k_dim);
        let mut aspect_labels = Vec::with_capacity(k_dim);
        let mut used_nouns = HashSet::new();

        for k in 0..k_dim {
            let neg_w = n_new_lk[0 * k_dim + k];
            let neu_w = n_new_lk[1 * k_dim + k];
            let pos_w = n_new_lk[2 * k_dim + k];
            let tot_k = neg_w + neu_w + pos_w;

            let expected_stars = if tot_k > 0.0 {
                (1.0 * neg_w + 3.0 * neu_w + 5.0 * pos_w) / tot_k
            } else {
                3.0
            };

            let top_pos = self.top_words_for(2, k, &phi_lkw, 4);
            let top_neg = self.top_words_for(0, k, &phi_lkw, 4);
            let noun_label = self.dominant_aspect_noun(k, &phi_lkw, &mut used_nouns);
            let auto_label = format!("Aspect {} ({})", k + 1, noun_label);
            aspect_labels.push(auto_label.clone());

            aspects.push(AspectReport {
                aspect_id: k,
                label: auto_label,
                token_share: ((tot_k / total_tokens) * 1000.0).round() / 1000.0,
                expected_stars: (expected_stars * 100.0).round() / 100.0,
                negative_tokens: neg_w.round() as usize,
                neutral_tokens: neu_w.round() as usize,
                positive_tokens: pos_w.round() as usize,
                top_positive_terms: top_pos,
                top_negative_terms: top_neg,
            });
        }

        let mut clause_diagnostics = Vec::with_capacity(n_clauses);
        for (c_idx, (raw_text, _)) in clauses.iter().enumerate() {
            if z_assign[c_idx].is_empty() {
                continue;
            }
            let mut k_votes = vec![0.0_f64; k_dim];
            let mut l_sum = 0.0;
            let mut w_sum = 0.0;
            for (i, (&k, &l)) in z_assign[c_idx]
                .iter()
                .zip(l_assign[c_idx].iter())
                .enumerate()
            {
                let tw = token_weights[c_idx][i];
                k_votes[k] += 1.0;
                l_sum += tw
                    * match l {
                        0 => 1.0,
                        1 => 3.0,
                        _ => 5.0,
                    };
                w_sum += tw;
            }
            let dom_k = k_votes
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(k, _)| k)
                .unwrap_or(0);
            let stars = l_sum / w_sum.max(1e-12);
            let sent_label = if stars >= 3.15 {
                "Positive"
            } else if stars <= 2.85 {
                "Negative"
            } else {
                "Mixed / Neutral"
            };

            clause_diagnostics.push(ClauseDiagnosis {
                raw_text: raw_text.clone(),
                dominant_aspect: aspect_labels[dom_k].clone(),
                sentiment_label: sent_label.to_string(),
                implied_stars: (stars * 100.0).round() / 100.0,
            });
        }

        let mut temporal_trajectory = Vec::with_capacity(self.t_epochs);
        for t in 0..self.t_epochs {
            let mut neg_t = 0.0;
            let mut neu_t = 0.0;
            let mut pos_t = 0.0;
            for k in 0..k_dim {
                neg_t += self.n_tlk[self.idx_tlk(t, 0, k)];
                neu_t += self.n_tlk[self.idx_tlk(t, 1, k)];
                pos_t += self.n_tlk[self.idx_tlk(t, 2, k)];
            }
            let tot_t = (neg_t + neu_t + pos_t).max(1.0);

            let mut best_w = 0;
            let mut best_cnt = -1.0;
            for k in 0..k_dim {
                let offset = self.idx_tlkw(t, 0, k, 0);
                for w in 0..v_dim {
                    if self.n_tlkw[offset + w] > best_cnt {
                        best_cnt = self.n_tlkw[offset + w];
                        best_w = w;
                    }
                }
            }

            temporal_trajectory.push(TemporalEpochPoint {
                epoch: t + 1,
                positive_ratio: ((pos_t / tot_t) * 1000.0).round() / 1000.0,
                negative_ratio: ((neg_t / tot_t) * 1000.0).round() / 1000.0,
                dominant_defect_term: self.id2word.get(best_w).cloned().unwrap_or_default(),
            });
        }

        let mut weighted_star_sum = 0.0;
        let mut weight_total = 0.0;
        let lower_clauses: Vec<String> =
            clauses.iter().map(|(raw, _)| raw.to_lowercase()).collect();
        for (idx, diag) in clause_diagnostics.iter().enumerate() {
            let is_pre_until_failure = idx + 1 < clause_diagnostics.len()
                && clause_diagnostics[idx + 1].implied_stars <= 2.6
                && (lower_clauses[idx].ends_with("weeks")
                    || lower_clauses[idx].ends_with("days")
                    || lower_clauses[idx].ends_with("months")
                    || lower_clauses[idx].contains("worked great")
                    || lower_clauses[idx].contains("worked fine"));
            let w = if is_pre_until_failure { 0.25 } else { 1.0 };
            weighted_star_sum += w * diag.implied_stars;
            weight_total += w;
        }
        let overall_latent_stars = if weight_total > 0.0 {
            weighted_star_sum / weight_total
        } else if total_tokens > 0.0 {
            (1.0 * n_new_l[0] + 3.0 * n_new_l[1] + 5.0 * n_new_l[2]) / total_tokens
        } else {
            3.0
        };

        LiveInferenceOutput {
            category: self.category_name.clone(),
            overall_latent_stars: (overall_latent_stars * 100.0).round() / 100.0,
            aspects,
            temporal_trajectory,
            clause_diagnostics,
        }
    }

    fn dominant_aspect_noun(
        &self,
        k: usize,
        phi_lkw: &[f64],
        used_nouns: &mut HashSet<String>,
    ) -> String {
        let mut scored: Vec<(usize, f64)> = (0..self.v_size)
            .filter_map(|w| {
                let is_seed = !self.seed_prior_lv.is_empty()
                    && (self.seed_prior_lv[0 * self.v_size + w] > 0.0
                        || self.seed_prior_lv[2 * self.v_size + w] > 0.0);
                let word = self.id2word[w].as_str();
                if is_seed
                    || word.starts_with("not_")
                    || word.contains('_')
                    || matches!(
                        word,
                        "br" | "work"
                            | "like"
                            | "need"
                            | "can"
                            | "start"
                            | "pro"
                            | "look"
                            | "make"
                            | "buy"
                            | "time"
                            | "year"
                            | "day"
                            | "month"
                            | "give"
                            | "feel"
                            | "say"
                            | "want"
                            | "come"
                            | "go"
                            | "take"
                            | "keep"
                            | "put"
                            | "see"
                            | "know"
                            | "think"
                            | "find"
                            | "seem"
                            | "try"
                            | "call"
                            | "ask"
                            | "last"
                    )
                {
                    return None;
                }
                let score = phi_lkw[self.idx_lkw(0, k, w)]
                    + phi_lkw[self.idx_lkw(1, k, w)]
                    + phi_lkw[self.idx_lkw(2, k, w)];
                Some((w, score))
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (w, _) in &scored {
            let candidate = self.id2word[*w].clone();
            if used_nouns.insert(candidate.clone()) {
                return candidate;
            }
        }
        scored
            .first()
            .and_then(|(w, _)| self.id2word.get(*w).cloned())
            .unwrap_or_else(|| "general".into())
    }

    /// Ranks top empirical words actually observed in aspect k so zero-count injected idioms never collide across cards.
    fn top_words_for(&self, l: usize, k: usize, phi_lkw: &[f64], top_n: usize) -> Vec<String> {
        let offset = self.idx_lkw(l, k, 0);
        let mut pairs: Vec<(usize, f64)> = (0..self.v_size)
            .filter_map(|w| {
                let emp_lk = self.n_lkw[offset + w];
                let emp_aspect = self.n_lkw[self.idx_lkw(0, k, w)]
                    + self.n_lkw[self.idx_lkw(1, k, w)]
                    + self.n_lkw[self.idx_lkw(2, k, w)];
                let seed = if !self.seed_prior_lv.is_empty() {
                    self.seed_prior_lv[l * self.v_size + w]
                } else {
                    0.0
                };

                if emp_lk > 0.5 {
                    Some((w, emp_lk * phi_lkw[offset + w] * (1.0 + seed)))
                } else if emp_aspect > 1.0 && seed > 0.0 {
                    Some((w, emp_aspect * seed * 0.01))
                } else {
                    None
                }
            })
            .collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        pairs
            .into_iter()
            .take(top_n)
            .filter_map(|(w, _)| self.id2word.get(w).cloned())
            .collect()
    }

    pub fn save_bincode(&self, path: &str) -> Result<()> {
        let bytes = bincode::serde::encode_to_vec(self, bincode::config::standard())?;
        fs::write(path, bytes)?;
        Ok(())
    }

    pub fn load_bincode(path: &str) -> Result<Self> {
        let bytes = fs::read(path)?;
        let (model, _) = bincode::serde::decode_from_slice(&bytes, bincode::config::standard())?;
        Ok(model)
    }
}
