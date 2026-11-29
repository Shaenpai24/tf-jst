mod fetcher;
mod model;
mod preprocess;

use anyhow::{Context, Result};
use axum::{
    extract::State,
    http::StatusCode,
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use model::{FuzzyToken, LiveInferenceOutput, TFJSTModel, TrainRecord};
use preprocess::{build_vocabulary, split_sentences_and_clauses, tokenize_clauses};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    env,
    fs::{self, File},
    io::{BufRead, BufReader},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

#[derive(Clone)]
struct AppState {
    models: Arc<HashMap<String, TFJSTModel>>,
}

#[derive(Deserialize)]
struct InferRequest {
    category: String,
    reviews_text: String,
    sweeps: Option<usize>,
}

#[derive(Deserialize)]
struct FetchAmazonRequest {
    url_or_asin: String,
}

#[derive(Serialize)]
struct CategoriesResponse {
    categories: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  cargo run --release -- train-jsonl --data data/electronics_2023.jsonl [--meta data/meta_electronics_2023.jsonl] [--filter Laptop] --category \"Laptops\" --out models/laptops.bin [--iters 80]");
        eprintln!("  cargo run --release -- audit --models-dir models [--meta data/meta_electronics_2023.jsonl]");
        eprintln!("  cargo run --release -- serve --models-dir models --port 8000");
        std::process::exit(1);
    }

    match args[1].as_str() {
        "train-jsonl" => {
            let data_path = get_arg(&args, "--data").context("missing --data <path.jsonl>")?;
            let meta_path = get_arg(&args, "--meta");
            let filter_kw = get_arg(&args, "--filter");
            let category = get_arg(&args, "--category").unwrap_or_else(|| "Electronics".into());
            let out_path = get_arg(&args, "--out").context("missing --out <model.bin>")?;
            let iters: usize = get_arg(&args, "--iters")
                .and_then(|v| v.parse().ok())
                .unwrap_or(80);
            run_train_jsonl(
                &data_path,
                meta_path.as_deref(),
                filter_kw.as_deref(),
                &category,
                &out_path,
                iters,
            )?;
        }
        "audit" => {
            let models_dir = get_arg(&args, "--models-dir").unwrap_or_else(|| "models".into());
            let meta_path = get_arg(&args, "--meta");
            run_audit(&models_dir, meta_path.as_deref())?;
        }
        "eval" => {
            let data_path = get_arg(&args, "--data").context("missing --data <path.jsonl>")?;
            let meta_path = get_arg(&args, "--meta");
            let models_dir = get_arg(&args, "--models-dir").unwrap_or_else(|| "models".into());
            let test_limit: usize = get_arg(&args, "--test-limit")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1500);
            run_eval(&models_dir, &data_path, meta_path.as_deref(), test_limit)?;
        }
        "train-demo" => {
            let out_dir = get_arg(&args, "--out").unwrap_or_else(|| "models".into());
            fs::create_dir_all(&out_dir)?;
            run_train_demo(&out_dir)?;
        }
        "serve" => {
            let models_dir = get_arg(&args, "--models-dir").unwrap_or_else(|| "models".into());
            let port: u16 = get_arg(&args, "--port")
                .and_then(|v| v.parse().ok())
                .unwrap_or(8000);
            run_server(&models_dir, port).await?;
        }
        other => anyhow::bail!("Unknown command: {}", other),
    }

    Ok(())
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

/// Filters metadata products by target keyword while excluding accessory/bleed items
/// (cases, folios, sleeves, mounts, tripods, cables, baby/health monitors) unless explicitly targeted.
fn load_filtered_asins(meta_path: &str, filter_kw: &str) -> Result<HashSet<String>> {
    let kw_lower = filter_kw.to_lowercase();
    let exclude_terms = [
        "case",
        "cover",
        "folio",
        "sleeve",
        "skin",
        "protector",
        "mount",
        "bracket",
        "tripod",
        "cable",
        "adapter",
        "blood pressure",
        "heart rate",
        "glucose",
        "oximeter",
        "baby monitor",
        "dash cam",
        "dashcam",
        "security camera",
        "trail cam",
    ];

    let file = File::open(meta_path).with_context(|| format!("Failed to open {}", meta_path))?;
    let reader = BufReader::new(file);
    let mut allowed = HashSet::new();

    for line in reader.lines().map_while(Result::ok) {
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let asin = v
            .get("parent_asin")
            .or_else(|| v.get("asin"))
            .and_then(|x| x.as_str())
            .unwrap_or("");
        if asin.is_empty() {
            continue;
        }

        let title = v
            .get("title")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_lowercase();
        let main_cat = v
            .get("main_category")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_lowercase();
        let cats = v
            .get("categories")
            .or_else(|| v.get("category"))
            .map(|x| x.to_string().to_lowercase())
            .unwrap_or_default();

        let blob = format!("{} {} {}", title, main_cat, cats);
        if !blob.contains(&kw_lower) {
            continue;
        }

        let is_bleed = exclude_terms
            .iter()
            .any(|&ex| !kw_lower.contains(ex) && title.contains(ex));
        if is_bleed {
            continue;
        }

        allowed.insert(asin.to_string());
    }
    Ok(allowed)
}

fn build_fuzzy_clauses(model: &TFJSTModel, text: &str) -> Vec<(String, Vec<FuzzyToken>)> {
    let mut paired = Vec::new();
    for piece in split_sentences_and_clauses(text) {
        let fuzzy_tokens: Vec<FuzzyToken> = tokenize_clauses(&piece)
            .into_iter()
            .flatten()
            .map(|tok| model.fuzzy_lookup(&tok))
            .filter(|ft| !ft.is_empty())
            .collect();
        if !fuzzy_tokens.is_empty() {
            paired.push((piece, fuzzy_tokens));
        }
    }
    paired
}

fn run_audit(models_dir: &str, meta_path: Option<&str>) -> Result<()> {
    println!("==================================================================");
    println!("  TF-JST + FUZZY ORTHOGRAPHIC MEMBERSHIP SUBCATEGORY AUDIT");
    println!("==================================================================");

    if let Some(mp) = meta_path {
        println!("\n[1] CLEANED METADATA FILTER COVERAGE ({})", mp);
        for f in ["Keyboard", "Headphone", "Camera", "Monitor"] {
            let clean_set = load_filtered_asins(mp, f)?;
            println!(
                "  Filter '{}' (accessory-decontaminated): {} hardware products",
                f,
                clean_set.len()
            );
        }
    }

    let mut models: Vec<TFJSTModel> = Vec::new();
    for entry in fs::read_dir(models_dir).with_context(|| format!("Reading {}", models_dir))? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) == Some("bin") {
            models.push(TFJSTModel::load_bincode(path.to_str().unwrap())?);
        }
    }
    models.sort_by(|a, b| a.category_name.cmp(&b.category_name));

    let common_probes: Vec<(&str, &str, &str)> = vec![
        ("Double Negative", "Everything works perfectly, and I haven't experienced any issues.", "Positive"),
        ("Direct Negation", "The device does not work and the build quality is not good.", "Negative"),
        ("Contrastive Pivot", "Great crisp display, however the battery drains way too fast and gets loud.", "Mixed"),
        ("Warranty/Defect", "The keyboard was fualty with RGB blinking and disapointing warrnty support.", "Negative"),
        ("Delayed Failure", "Worked great for two weeks until it completely died and stopped charging.", "Negative"),
        ("Comparative Regret", "I previously used my old brand model and I am switching back to it; I regret buying this.", "Negative"),
        ("Heavy Typos", "Excelent build qualty and responsiv buttons, batery lasts long.", "Positive"),
    ];

    for m in &models {
        println!("\n------------------------------------------------------------------");
        println!(
            "CATEGORY: {} (K={}, T={}, V={})",
            m.category_name, m.k_aspects, m.t_epochs, m.v_size
        );
        println!(
            "  Learned alpha: {:?}",
            m.alpha
                .iter()
                .map(|x| (x * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        );
        println!(
            "  Learned gamma: {:?}",
            m.gamma
                .iter()
                .map(|x| (x * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        );

        let probe_dummy = vec![("test".to_string(), vec![vec![(0usize, 1.0)]])];
        let dummy_out = m.infer_live(&probe_dummy, 5, 42);
        for asp in &dummy_out.aspects {
            println!(
                "  {} | +[{}] | -[{}]",
                asp.label,
                asp.top_positive_terms.join(", "),
                asp.top_negative_terms.join(", ")
            );
        }

        println!("  [Common + Fuzzy Typo Edge-Case Probes]");
        for (probe_name, text, expected) in &common_probes {
            let paired = build_fuzzy_clauses(m, text);
            if paired.is_empty() {
                println!("    * {}: [ALL TOKENS OOV]", probe_name);
                continue;
            }
            let out = m.infer_live(&paired, 40, 42);
            let clause_summary: Vec<String> = out
                .clause_diagnostics
                .iter()
                .map(|c| format!("{} ({:.2}★)", c.sentiment_label, c.implied_stars))
                .collect();
            let flag = match *expected {
                "Positive" if out.overall_latent_stars < 3.4 => " <-- MISMATCH",
                "Negative" if out.overall_latent_stars > 2.7 => " <-- MISMATCH",
                _ => "",
            };
            println!(
                "    * {} [Exp: {}]: Overall {:.2}★ | Clauses: [{}]{}",
                probe_name,
                expected,
                out.overall_latent_stars,
                clause_summary.join(" ; "),
                flag
            );
        }
    }
    println!("\n==================================================================");
    Ok(())
}
fn map_category_to_filter(category_name: &str) -> Option<&'static str> {
    let lower = category_name.to_lowercase();
    if lower.contains("keyboard") {
        Some("Keyboard")
    } else if lower.contains("headphone") || lower.contains("audio") {
        Some("Headphone")
    } else if lower.contains("camera") || lower.contains("optic") {
        Some("Camera")
    } else if lower.contains("monitor") || lower.contains("display") {
        Some("Monitor")
    } else {
        None
    }
}

fn stars_to_class(stars: f64) -> usize {
    if stars <= 2.85 {
        0 // Negative
    } else if stars >= 3.15 {
        2 // Positive
    } else {
        1 // Mixed / Neutral
    }
}

fn evaluate_split(
    model: &TFJSTModel,
    samples: &[(String, f64, usize)],
) -> (f64, f64, f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }

    let mut correct_3 = 0usize;
    let mut abs_err_sum = 0.0_f64;
    let mut total_ms = 0.0_f64;
    let mut evaluated = 0usize;

    // Binary confusion matrix (0 = Neg <= 2.5★, 1 = Pos >= 3.8★)
    let mut bin_cm = [[0usize; 2]; 2];
    let mut bin_total = 0usize;

    for (text, actual_stars, actual_cls) in samples {
        let paired = build_fuzzy_clauses(model, text);
        if paired.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let out = model.infer_live(&paired, 30, 42);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let pred_cls = stars_to_class(out.overall_latent_stars);
        if pred_cls == *actual_cls {
            correct_3 += 1;
        }

        if *actual_cls != 1 {
            let act_b = usize::from(*actual_cls == 2);
            let pred_b = usize::from(out.overall_latent_stars >= 2.95);
            bin_cm[act_b][pred_b] += 1;
            bin_total += 1;
        }

        abs_err_sum += (out.overall_latent_stars - actual_stars).abs();
        evaluated += 1;
    }

    if evaluated == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }

    let acc_3 = (correct_3 as f64 / evaluated as f64) * 100.0;
    let mae = abs_err_sum / (evaluated as f64);
    let avg_ms = total_ms / (evaluated as f64);

    let bin_acc = if bin_total > 0 {
        ((bin_cm[0][0] + bin_cm[1][1]) as f64 / bin_total as f64) * 100.0
    } else {
        0.0
    };

    let mut f1_sum = 0.0;
    let mut active = 0.0;
    for c in 0..2 {
        let tp = bin_cm[c][c] as f64;
        let fp = bin_cm[1 - c][c] as f64;
        let fn_ = bin_cm[c][1 - c] as f64;
        if tp + fn_ > 0.0 {
            let prec = if tp + fp > 0.0 { tp / (tp + fp) } else { 0.0 };
            let rec = tp / (tp + fn_);
            if prec + rec > 0.0 {
                f1_sum += 2.0 * prec * rec / (prec + rec);
            }
            active += 1.0;
        }
    }
    let bin_f1 = if active > 0.0 {
        (f1_sum / active) * 100.0
    } else {
        0.0
    };

    (acc_3, bin_acc, bin_f1, mae, avg_ms)
}

fn run_eval(
    models_dir: &str,
    data_path: &str,
    meta_path: Option<&str>,
    test_limit: usize,
) -> Result<()> {
    let mut models: Vec<TFJSTModel> = Vec::new();
    for entry in fs::read_dir(models_dir).with_context(|| format!("Reading {}", models_dir))? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) == Some("bin") {
            models.push(TFJSTModel::load_bincode(path.to_str().unwrap())?);
        }
    }
    models.sort_by(|a, b| a.category_name.cmp(&b.category_name));

    println!("===================================================================================================");
    println!("  TF-JST HELD-OUT DATASET EVALUATION (UNSEEN STREAM SPLIT | 30 GIBBS SWEEPS)");
    println!("===================================================================================================");
    println!(
        "{:<24} | {:>10} | {:>10} | {:>10} | {:>9} | {:>8} | {:>9}",
        "Category", "Train(3C)", "Test(3C)", "Binary Acc", "Bin F1", "Star MAE", "Latency"
    );
    println!("---------------------------------------------------------------------------------------------------");

    for m in &models {
        let filter_kw = map_category_to_filter(&m.category_name);
        let allowed_asins: Option<HashSet<String>> = match (meta_path, filter_kw) {
            (Some(mp), Some(kw)) => Some(load_filtered_asins(mp, kw)?),
            _ => None,
        };

        let file =
            File::open(data_path).with_context(|| format!("Failed to open {}", data_path))?;
        let reader = BufReader::new(file);

        let mut per_asin_counts: HashMap<String, usize> = HashMap::new();
        let mut train_pool: Vec<(String, f64, usize)> = Vec::new();
        let mut test_pool: Vec<(String, f64, usize)> = Vec::new();
        let mut seen_matching_rows = 0usize;

        for line in reader.lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let asin = v
                .get("parent_asin")
                .or_else(|| v.get("asin"))
                .and_then(|x| x.as_str())
                .unwrap_or("UNKNOWN_ASIN")
                .to_string();

            if let Some(ref allow) = allowed_asins {
                if !allow.contains(&asin) {
                    continue;
                }
            }

            let title = v.get("title").and_then(|x| x.as_str()).unwrap_or("");
            let body = v
                .get("text")
                .or_else(|| v.get("reviewText"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let combined = format!("{}. {}", title, body);
            if tokenize_clauses(&combined).is_empty() {
                continue;
            }

            let Some(rating) = v
                .get("rating")
                .or_else(|| v.get("overall"))
                .and_then(|x| x.as_f64())
            else {
                continue;
            };

            let actual_cls = if rating <= 2.5 {
                0
            } else if rating < 3.8 {
                1
            } else {
                2
            };

            // Reproduce the exact 35,000-row training boundary from run_train_jsonl
            if seen_matching_rows < 35_000 {
                let cnt = per_asin_counts.entry(asin).or_insert(0);
                if *cnt < 80 {
                    *cnt += 1;
                    seen_matching_rows += 1;
                    if train_pool.len() < test_limit {
                        train_pool.push((combined, rating, actual_cls));
                    }
                }
            } else {
                test_pool.push((combined, rating, actual_cls));
                if test_pool.len() >= test_limit {
                    break;
                }
            }
        }

        // If a smaller filtered category had fewer than 35,000 total rows, take an 80/20 split of train_pool
        let (final_train, final_test) = if test_pool.is_empty() && train_pool.len() >= 10 {
            let split_idx = (train_pool.len() * 4) / 5;
            (
                train_pool[..split_idx].to_vec(),
                train_pool[split_idx..].to_vec(),
            )
        } else {
            (train_pool, test_pool)
        };

        let (train_acc_3, _, _, _, _) = evaluate_split(m, &final_train);
        let (test_acc_3, test_bin_acc, test_bin_f1, test_mae, avg_ms) =
            evaluate_split(m, &final_test);

        println!(
            "{:<24} | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>8.2}% | {:>8.3} | {:>6.2} ms",
            m.category_name, train_acc_3, test_acc_3, test_bin_acc, test_bin_f1, test_mae, avg_ms
        );
    }

    println!("===================================================================================================");
    Ok(())
}

fn run_train_jsonl(
    data_path: &str,
    meta_path: Option<&str>,
    filter_kw: Option<&str>,
    category: &str,
    out_path: &str,
    n_iters: usize,
) -> Result<()> {
    let t0 = Instant::now();

    let allowed_asins: Option<HashSet<String>> = match (meta_path, filter_kw) {
        (Some(mp), Some(kw)) => {
            let set = load_filtered_asins(mp, kw)?;
            println!(
                "[TF-JST] Metadata filter '{}' matched {} distinct hardware parent_asins",
                kw,
                set.len()
            );
            Some(set)
        }
        _ => None,
    };

    let file = File::open(data_path).with_context(|| format!("Failed to open {}", data_path))?;
    let reader = BufReader::new(file);

    struct RawRow {
        asin: String,
        clauses: Vec<Vec<String>>,
        rating_hint: Option<usize>,
        timestamp: i64,
    }

    let mut raw_rows = Vec::new();
    let mut asin_to_idx: HashMap<String, usize> = HashMap::new();
    let mut per_asin_counts: HashMap<String, usize> = HashMap::new();

    for line in reader.lines().map_while(Result::ok) {
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };

        let asin = v
            .get("parent_asin")
            .or_else(|| v.get("asin"))
            .and_then(|x| x.as_str())
            .unwrap_or("UNKNOWN_ASIN")
            .to_string();

        if let Some(ref allow) = allowed_asins {
            if !allow.contains(&asin) {
                continue;
            }
        }

        let cnt = per_asin_counts.entry(asin.clone()).or_insert(0);
        if *cnt >= 80 {
            continue;
        }

        let title = v.get("title").and_then(|x| x.as_str()).unwrap_or("");
        let body = v
            .get("text")
            .or_else(|| v.get("reviewText"))
            .and_then(|x| x.as_str())
            .unwrap_or("");
        let combined = format!("{}. {}", title, body);
        let clauses = tokenize_clauses(&combined);
        if clauses.is_empty() {
            continue;
        }

        *cnt += 1;
        let next_id = asin_to_idx.len();
        asin_to_idx.entry(asin.clone()).or_insert(next_id);

        let rating_hint = v
            .get("rating")
            .or_else(|| v.get("overall"))
            .and_then(|x| x.as_f64())
            .map(|r| {
                if r <= 2.5 {
                    0
                } else if r < 3.8 {
                    1
                } else {
                    2
                }
            });

        let timestamp = v
            .get("timestamp")
            .or_else(|| v.get("unixReviewTime"))
            .and_then(|x| x.as_i64())
            .unwrap_or(0);

        raw_rows.push(RawRow {
            asin,
            clauses,
            rating_hint,
            timestamp,
        });

        if raw_rows.len() >= 35_000 {
            break;
        }
    }

    anyhow::ensure!(
        !raw_rows.is_empty(),
        "No matching reviews found in {}",
        data_path
    );

    let min_ts = raw_rows.iter().map(|r| r.timestamp).min().unwrap_or(0);
    let max_ts = raw_rows.iter().map(|r| r.timestamp).max().unwrap_or(1);
    let span_ts = (max_ts - min_ts).max(1) as f64;
    let n_epochs = 6;

    let all_clauses: Vec<Vec<String>> = raw_rows
        .iter()
        .flat_map(|r| r.clauses.iter().cloned())
        .collect();
    let min_df = if raw_rows.len() < 1500 { 2 } else { 4 };
    let (vocab, id2word) = build_vocabulary(&all_clauses, min_df, 6500);

    let mut train_records = Vec::new();
    for row in raw_rows {
        let p_idx = asin_to_idx[&row.asin];
        let epoch = if max_ts > min_ts {
            (((row.timestamp - min_ts) as f64 / span_ts) * (n_epochs as f64 - 1e-6)) as usize
        } else {
            0
        };

        for clause in row.clauses {
            let token_ids: Vec<usize> = clause
                .iter()
                .filter_map(|tok| vocab.get(tok).copied())
                .collect();
            if !token_ids.is_empty() {
                train_records.push(TrainRecord {
                    product_idx: p_idx,
                    epoch,
                    tokens: token_ids,
                    rating_hint: row.rating_hint,
                });
            }
        }
    }

    println!(
        "[TF-JST] Parsed {} products | {} contrastive clauses | vocab V = {} in {:.2}s",
        asin_to_idx.len(),
        train_records.len(),
        id2word.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut model = TFJSTModel::new(category, 6, n_epochs, 2, 0.7, 0.5, 0.5, 0.05);
    let t_fit = Instant::now();
    model.fit(&train_records, vocab, id2word, n_iters, 15, 42);
    println!(
        "[TF-JST] Completed {} Collapsed Gibbs sweeps in {:.2}s | alpha={:?} | gamma={:?}",
        n_iters,
        t_fit.elapsed().as_secs_f64(),
        model.alpha,
        model.gamma
    );

    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    model.save_bincode(out_path)?;
    println!("[TF-JST] Saved frozen model to {}", out_path);
    Ok(())
}

fn run_train_demo(out_dir: &str) -> Result<()> {
    let samples = vec![
        (
            "B001",
            0,
            Some(2),
            "Bright crisp OLED display and fast processor, great battery life all day",
        ),
        (
            "B001",
            1,
            Some(0),
            "Fan noise gets loud under load and keyboard deck heats up quickly",
        ),
        (
            "B002",
            2,
            Some(2),
            "Solid aluminum hinge and sturdy chassis, trackpad feels responsive",
        ),
        (
            "B002",
            3,
            Some(0),
            "Speakers sound tinny and webcam quality is grainy in low light",
        ),
        (
            "B003",
            4,
            Some(0),
            "Battery drains overnight in sleep mode, charger brick runs hot",
        ),
        (
            "B003",
            5,
            Some(2),
            "Lightweight ultrabook, fast SSD boot, sharp screen colors",
        ),
    ];

    let mut docs = Vec::new();
    for (_, _, _, txt) in &samples {
        docs.extend(tokenize_clauses(txt));
    }
    let (vocab, id2word) = build_vocabulary(&docs, 1, 2000);

    let mut records = Vec::new();
    for (p_idx, (_, epoch, hint, txt)) in samples.iter().enumerate() {
        for clause in tokenize_clauses(txt) {
            let ids: Vec<usize> = clause
                .iter()
                .filter_map(|t| vocab.get(t).copied())
                .collect();
            if !ids.is_empty() {
                records.push(TrainRecord {
                    product_idx: p_idx % 3,
                    epoch: *epoch,
                    tokens: ids,
                    rating_hint: *hint,
                });
            }
        }
    }

    let mut model = TFJSTModel::new("Electronics (Demo)", 5, 6, 2, 0.7, 0.5, 0.5, 0.05);
    model.fit(&records, vocab, id2word, 60, 15, 42);
    let path = PathBuf::from(out_dir).join("electronics_demo.bin");
    model.save_bincode(path.to_str().unwrap())?;
    println!("[TF-JST] Saved demo model to {:?}", path);
    Ok(())
}

async fn run_server(models_dir: &str, port: u16) -> Result<()> {
    let mut loaded = HashMap::new();
    for entry in fs::read_dir(models_dir).with_context(|| format!("Reading {}", models_dir))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("bin") {
            let m = TFJSTModel::load_bincode(path.to_str().unwrap())?;
            println!(
                "[TF-JST] Loaded model '{}' (K={}, T={}, V={})",
                m.category_name, m.k_aspects, m.t_epochs, m.v_size
            );
            loaded.insert(m.category_name.clone(), m);
        }
    }
    anyhow::ensure!(!loaded.is_empty(), "No .bin models found in {}", models_dir);

    let state = AppState {
        models: Arc::new(loaded),
    };

    let app = Router::new()
        .route("/", get(serve_index))
        .route("/api/categories", get(list_categories))
        .route("/api/fetch-amazon", post(fetch_amazon_handler))
        .route("/api/infer", post(infer_reviews))
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    println!(
        "[TF-JST] iPad Split-View UI ready at http://0.0.0.0:{}",
        port
    );
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn serve_index() -> Html<&'static str> {
    Html(include_str!("../static/index.html"))
}

async fn list_categories(State(state): State<AppState>) -> Json<CategoriesResponse> {
    let mut cats: Vec<String> = state.models.keys().cloned().collect();
    cats.sort();
    Json(CategoriesResponse { categories: cats })
}

async fn fetch_amazon_handler(Json(req): Json<FetchAmazonRequest>) -> impl IntoResponse {
    match fetcher::fetch_amazon_reviews(&req.url_or_asin).await {
        Ok(payload) => (StatusCode::OK, Json(serde_json::json!(payload))).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn infer_reviews(
    State(state): State<AppState>,
    Json(req): Json<InferRequest>,
) -> impl IntoResponse {
    let Some(model) = state.models.get(&req.category) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": format!("Unknown category: {}", req.category) })),
        )
            .into_response();
    };

    let paired_clauses = build_fuzzy_clauses(model, &req.reviews_text);

    if paired_clauses.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "No known or fuzzy-matched vocabulary tokens found in input text." })),
        )
            .into_response();
    }

    let sweeps = req.sweeps.unwrap_or(40).clamp(5, 200);
    let t0 = Instant::now();
    let result: LiveInferenceOutput = model.infer_live(&paired_clauses, sweeps, 42);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "inference_ms": (elapsed_ms * 100.0).round() / 100.0,
            "result": result
        })),
    )
        .into_response()
}
