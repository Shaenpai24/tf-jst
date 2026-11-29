use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

static CLAUSE_SPLIT_RE: OnceLock<Regex> = OnceLock::new();
static TOKEN_RE: OnceLock<Regex> = OnceLock::new();

pub fn split_sentences_and_clauses(text: &str) -> Vec<String> {
    let re = CLAUSE_SPLIT_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:[\r\n]+|\.+[ \t]+|\.+|[;!?]+|\b(?:but|however|though|although|yet|whereas|until)\b)",
        )
        .expect("valid clause regex")
    });

    static TIGHT_DOT_RE: OnceLock<Regex> = OnceLock::new();
    let tight_dot = TIGHT_DOT_RE.get_or_init(|| Regex::new(r"([a-zA-Z])\.+([a-zA-Z])").unwrap());
    let normalized = tight_dot.replace_all(text, "$1. $2");

    re.split(&normalized)
        .map(|s| {
            s.trim()
                .trim_start_matches(|c: char| {
                    c == '•' || c == '-' || c == '*' || c == '.' || c.is_whitespace()
                })
                .trim_end_matches(|c: char| c == ':' || c == '.' || c.is_whitespace())
                .trim()
                .to_string()
        })
        .filter(|s| {
            !s.is_empty()
                && !s.eq_ignore_ascii_case("pros")
                && !s.eq_ignore_ascii_case("cons")
                && !s.eq_ignore_ascii_case("verdict")
        })
        .collect()
}

fn token_regex() -> &'static Regex {
    TOKEN_RE.get_or_init(|| Regex::new(r"[a-z0-9_']+").expect("valid token regex"))
}

/// Fuses high-signal multi-word sentiment idioms before stopword removal.
fn fuse_sentiment_idioms(text: &str) -> String {
    let mut s = text.to_string();
    let idioms = [
        ("out of this world", "out_of_this_world"),
        ("worth every penny", "worth_every_penny"),
        ("worth the money", "worth_every_penny"),
        ("worth the price", "worth_every_penny"),
        ("bang for the buck", "worth_every_penny"),
        ("bang for your buck", "worth_every_penny"),
        ("value for money", "worth_every_penny"),
        ("game changer", "game_changer"),
        ("must buy", "must_buy"),
        ("must have", "must_buy"),
        ("highly recommend", "highly_recommend"),
        ("hands down", "hands_down"),
        ("top notch", "top_notch"),
        ("top-notch", "top_notch"),
        ("five stars", "five_stars"),
        ("5 stars", "five_stars"),
        ("beyond expectations", "exceeded_expectations"),
        ("exceeded expectations", "exceeded_expectations"),
        ("exceeded my expectations", "exceeded_expectations"),
        ("works like a charm", "works_like_a_charm"),
        ("like a charm", "works_like_a_charm"),
        ("no complaints", "no_complaints"),
        ("zero complaints", "no_complaints"),
        ("no issues", "no_issues"),
        ("zero issues", "no_issues"),
        ("best ever", "best_ever"),
        ("second to none", "second_to_none"),
        ("blows away", "blows_away"),
        ("blew me away", "blows_away"),
        ("waste of money", "waste_of_money"),
        ("waste of time", "waste_of_time"),
        ("piece of junk", "piece_of_junk"),
        ("piece of trash", "piece_of_junk"),
        ("piece of garbage", "piece_of_junk"),
        ("piece of crap", "piece_of_junk"),
        ("stopped working", "stopped_working"),
        ("stops working", "stopped_working"),
        ("quit working", "stopped_working"),
        ("fell apart", "fell_apart"),
        ("falls apart", "fell_apart"),
        ("falling apart", "fell_apart"),
        ("do not buy", "do_not_buy"),
        ("not worth it", "not_worth_it"),
        ("not worth the money", "not_worth_it"),
        ("not worth the price", "not_worth_it"),
        ("stay away", "stay_away"),
        ("save your money", "save_your_money"),
        ("dead on arrival", "dead_on_arrival"),
        ("one star", "one_star"),
        ("1 star", "one_star"),
        ("let down", "let_down"),
        ("letdown", "let_down"),
        ("never again", "never_again"),
        ("rip off", "ripoff"),
        ("rip-off", "ripoff"),
    ];

    for (phrase, token) in idioms {
        if s.contains(phrase) {
            s = s.replace(phrase, token);
        }
    }
    s
}

pub fn stopwords() -> HashSet<&'static str> {
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "if",
        "then",
        "else",
        "when",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "once",
        "here",
        "there",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
        "just",
        "now",
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "it",
        "its",
        "they",
        "them",
        "their",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "would",
        "should",
        "could",
        "ought",
        "of",
        "as",
        "while",
        "because",
        "product",
        "item",
        "amazon",
        "bought",
        "purchase",
        "ordered",
        "arrived",
        "received",
        "got",
        "one",
        "also",
        "really",
        "get",
        "use",
        "br",
        "quot",
        "amp",
        "pros",
        "cons",
        "verdict",
        "star",
        "stars",
        "five",
        "side",
        "india",
        "made",
        "brand",
        "price",
        "money",
        "still",
        "lot",
        "way",
        "almost",
        "already",
        "ever",
        "even",
        "much",
        "many",
        "thing",
        "things",
        "using",
        "used",
        "experienced",
        "experience",
        "found",
        "noticed",
        "seen",
        "it's",
        "little",
        "will",
        "can",
        "kid",
        "kids",
        "mode",
    ]
    .into_iter()
    .collect()
}

fn expand_negation_contractions(text: &str) -> String {
    text.replace("haven't", "have not")
        .replace("hasn't", "has not")
        .replace("hadn't", "had not")
        .replace("don't", "do not")
        .replace("doesn't", "does not")
        .replace("didn't", "did not")
        .replace("won't", "will not")
        .replace("wouldn't", "would not")
        .replace("can't", "can not")
        .replace("cannot", "can not")
        .replace("couldn't", "could not")
        .replace("isn't", "is not")
        .replace("aren't", "are not")
        .replace("wasn't", "was not")
        .replace("weren't", "were not")
        .replace("havent", "have not")
        .replace("hasnt", "has not")
        .replace("dont", "do not")
        .replace("doesnt", "does not")
        .replace("didnt", "did not")
        .replace("wont", "will not")
        .replace("cant", "can not")
        .replace("isnt", "is not")
        .replace("wasnt", "was not")
}

fn is_negator(tok: &str) -> bool {
    matches!(
        tok,
        "not"
            | "no"
            | "never"
            | "none"
            | "nothing"
            | "neither"
            | "nowhere"
            | "hardly"
            | "scarcely"
            | "barely"
            | "without"
    )
}

pub fn stem_word(word: &str) -> String {
    if word.contains('_') || word.len() <= 4 {
        return word.to_string();
    }
    if matches!(
        word,
        "super"
            | "power"
            | "charger"
            | "speaker"
            | "speakers"
            | "laser"
            | "sensor"
            | "sensors"
            | "driver"
            | "drivers"
            | "adapter"
            | "receiver"
            | "computer"
            | "router"
            | "monitor"
            | "monitors"
            | "better"
            | "never"
            | "after"
            | "water"
            | "layer"
    ) {
        return word.trim_end_matches('s').to_string();
    }
    let mut w = word.to_string();
    for suffix in [
        "ingly", "edly", "ness", "ment", "able", "ible", "tion", "sion",
    ] {
        if w.len() > suffix.len() + 3 && w.ends_with(suffix) {
            w.truncate(w.len() - suffix.len());
            return w;
        }
    }
    for suffix in ["ing", "ed", "ly", "es", "est"] {
        if w.len() > suffix.len() + 3 && w.ends_with(suffix) {
            w.truncate(w.len() - suffix.len());
            return w;
        }
    }
    if w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && w.len() > 4 {
        w.pop();
    }
    w
}

pub fn tokenize_clauses(text: &str) -> Vec<Vec<String>> {
    let lower_clean = text
        .to_lowercase()
        .replace("<br />", " ")
        .replace("<br/>", " ")
        .replace("<br>", " ")
        .replace("&quot;", " ")
        .replace("&amp;", " ")
        .replace("&#39;", "'");

    let with_idioms = fuse_sentiment_idioms(&expand_negation_contractions(&lower_clean));

    let stops = stopwords();
    let mut clauses_out = Vec::new();

    for raw_clause in split_sentences_and_clauses(&with_idioms) {
        let raw_tokens: Vec<&str> = token_regex()
            .find_iter(&raw_clause)
            .map(|m| m.as_str())
            .collect();

        if raw_tokens.is_empty() {
            continue;
        }

        let mut tokens = Vec::new();
        let mut neg_window: usize = 0;

        for tok in raw_tokens {
            if is_negator(tok) {
                neg_window = 2;
                continue;
            }
            if tok.len() < 2 || stops.contains(tok) {
                continue;
            }
            let stemmed = stem_word(tok);
            if neg_window > 0 {
                tokens.push(format!("not_{}", stemmed));
                neg_window -= 1;
            } else {
                tokens.push(stemmed);
            }
        }

        if !tokens.is_empty() {
            clauses_out.push(tokens);
        }
    }

    clauses_out
}

pub fn build_vocabulary(
    all_docs_tokens: &[Vec<String>],
    min_df: usize,
    max_vocab: usize,
) -> (HashMap<String, usize>, Vec<String>) {
    let mut df_counts: HashMap<String, usize> = HashMap::new();
    for doc in all_docs_tokens {
        let unique: HashSet<&String> = doc.iter().collect();
        for tok in unique {
            *df_counts.entry(tok.clone()).or_insert(0) += 1;
        }
    }

    let mut filtered: Vec<(String, usize)> = df_counts
        .into_iter()
        .filter(|(_, df)| *df >= min_df)
        .collect();

    filtered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    filtered.truncate(max_vocab);

    let mut word2id = HashMap::with_capacity(filtered.len());
    let mut id2word = Vec::with_capacity(filtered.len());

    for (idx, (word, _)) in filtered.into_iter().enumerate() {
        word2id.insert(word.clone(), idx);
        id2word.push(word);
    }

    (word2id, id2word)
}
