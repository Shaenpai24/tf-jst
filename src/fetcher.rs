use anyhow::{Context, Result};
use regex::Regex;
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ACCEPT_LANGUAGE, COOKIE, USER_AGENT};
use scraper::{Html, Selector};
use serde::Serialize;
use std::fs;
use std::sync::OnceLock;
use std::time::Duration;

static ASIN_RE: OnceLock<Regex> = OnceLock::new();

#[derive(Debug, Serialize)]
pub struct FetchReviewsResponse {
    pub asin: String,
    pub marketplace: String,
    pub product_title: String,
    pub suggested_category: String,
    pub review_count: usize,
    pub reviews_text: String,
    pub blocked: bool,
    pub status_message: String,
}

fn asin_regex() -> &'static Regex {
    ASIN_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:/dp/|/gp/product/|/product-reviews/|/ASIN/|^)([A-Z0-9]{10})(?:[/?&#]|$)",
        )
        .expect("valid ASIN regex")
    })
}

fn detect_marketplace(input: &str) -> &'static str {
    let lower = input.to_lowercase();
    if lower.contains("amazon.com") || lower.contains("amzn.com") {
        "www.amazon.com"
    } else {
        // Default to amazon.in for Indian URLs, amzn.in, or raw ASINs
        "www.amazon.in"
    }
}

fn load_amazon_cookie() -> Option<String> {
    if let Ok(env_val) = std::env::var("AMAZON_COOKIE") {
        let trimmed = env_val.trim().to_string();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    if let Ok(file_val) = fs::read_to_string(".amazon_cookie") {
        let trimmed = file_val.trim().to_string();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    None
}

fn infer_subcategory(title: &str, breadcrumbs: &str) -> &'static str {
    let blob = format!("{} {}", title, breadcrumbs).to_lowercase();
    if blob.contains("keyboard") || blob.contains("keycap") || blob.contains("mechanical switch") {
        "Keyboards & Peripherals"
    } else if blob.contains("headphone")
        || blob.contains("earbud")
        || blob.contains("earphone")
        || blob.contains("headset")
        || blob.contains("tws")
        || blob.contains("iem")
        || blob.contains("speaker")
    {
        "Headphones & Audio"
    } else if blob.contains("camera")
        || blob.contains("dslr")
        || blob.contains("mirrorless")
        || blob.contains("lens")
        || blob.contains("camcorder")
    {
        "Cameras & Optics"
    } else if blob.contains("monitor")
        || blob.contains("display")
        || blob.contains("ultrawide")
        || blob.contains("refresh rate")
    {
        "Monitors & Displays"
    } else {
        "Electronics (General)"
    }
}

fn parse_product_page(html_text: &str, asin: &str) -> (String, String, Vec<String>) {
    let doc = Html::parse_document(html_text);

    let title_sel = Selector::parse("#productTitle").unwrap();
    let crumb_sel = Selector::parse("#wayfinding-breadcrumbs_feature_div").unwrap();
    let rev_body_sel = Selector::parse(
        "div[data-hook='review'] span[data-hook='review-body'] span, span[data-hook='review-body']",
    )
    .unwrap();
    let rev_title_sel = Selector::parse(
        "div[data-hook='review'] a[data-hook='review-title'] span:last-child, span[data-hook='review-title']",
    )
    .unwrap();

    let product_title = doc
        .select(&title_sel)
        .next()
        .map(|el| el.text().collect::<String>().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("Amazon Product ({})", asin));

    let breadcrumbs = doc
        .select(&crumb_sel)
        .next()
        .map(|el| el.text().collect::<String>())
        .unwrap_or_default();

    let suggested_category = infer_subcategory(&product_title, &breadcrumbs).to_string();

    let mut extracted_reviews: Vec<String> = Vec::new();
    let titles: Vec<String> = doc
        .select(&rev_title_sel)
        .map(|el| el.text().collect::<String>().trim().to_string())
        .filter(|s| !s.is_empty() && !s.contains("out of 5 stars"))
        .collect();

    for (idx, body_el) in doc.select(&rev_body_sel).enumerate() {
        let body = body_el
            .text()
            .collect::<String>()
            .replace("Read more", "")
            .trim()
            .to_string();
        if body.len() < 12 {
            continue;
        }
        let combined = if let Some(t) = titles.get(idx) {
            format!("{}. {}", t, body)
        } else {
            body
        };
        if !extracted_reviews.contains(&combined) {
            extracted_reviews.push(combined);
        }
        if extracted_reviews.len() >= 15 {
            break;
        }
    }

    (product_title, suggested_category, extracted_reviews)
}

fn parse_reviews_page(rev_html: &str) -> Vec<String> {
    let rev_doc = Html::parse_document(rev_html);
    let rev_body_sel = Selector::parse(
        "div[data-hook='review'] span[data-hook='review-body'] span, span[data-hook='review-body']",
    )
    .unwrap();
    let rev_title_sel = Selector::parse(
        "div[data-hook='review'] a[data-hook='review-title'] span:last-child, span[data-hook='review-title']",
    )
    .unwrap();

    let mut extracted_reviews: Vec<String> = Vec::new();
    let r_titles: Vec<String> = rev_doc
        .select(&rev_title_sel)
        .map(|el| el.text().collect::<String>().trim().to_string())
        .filter(|s| !s.is_empty() && !s.contains("out of 5 stars"))
        .collect();

    for (idx, body_el) in rev_doc.select(&rev_body_sel).enumerate() {
        let body = body_el
            .text()
            .collect::<String>()
            .replace("Read more", "")
            .trim()
            .to_string();
        if body.len() < 12 {
            continue;
        }
        let combined = if let Some(t) = r_titles.get(idx) {
            format!("{}. {}", t, body)
        } else {
            body
        };
        if !extracted_reviews.contains(&combined) {
            extracted_reviews.push(combined);
        }
        if extracted_reviews.len() >= 15 {
            break;
        }
    }

    extracted_reviews
}

pub async fn fetch_amazon_reviews(raw_input: &str) -> Result<FetchReviewsResponse> {
    let trimmed = raw_input.trim();
    anyhow::ensure!(!trimmed.is_empty(), "Empty URL or ASIN provided.");

    let mut headers = HeaderMap::new();
    headers.insert(
        USER_AGENT,
        HeaderValue::from_static(
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        ),
    );
    headers.insert(
        ACCEPT,
        HeaderValue::from_static("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
    );
    headers.insert(
        ACCEPT_LANGUAGE,
        HeaderValue::from_static("en-IN,en-GB;q=0.9,en-US;q=0.8,en;q=0.7"),
    );

    if let Some(cookie_str) = load_amazon_cookie() {
        if let Ok(val) = HeaderValue::from_str(&cookie_str) {
            headers.insert(COOKIE, val);
        }
    }

    let client = reqwest::Client::builder()
        .default_headers(headers)
        .cookie_store(true)
        .timeout(Duration::from_secs(12))
        .build()
        .context("Failed to build HTTP client")?;

    let mut resolved_url = trimmed.to_string();
    if (trimmed.starts_with("http://") || trimmed.starts_with("https://"))
        && (trimmed.contains("amzn.in") || trimmed.contains("amzn.to"))
    {
        if let Ok(resp) = client.get(trimmed).send().await {
            resolved_url = resp.url().to_string();
        }
    }

    let asin = asin_regex()
        .captures(&resolved_url)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_uppercase())
        .context("Could not extract a valid 10-character Amazon ASIN from the input.")?;

    let marketplace = detect_marketplace(&resolved_url);
    let product_url = format!("https://{}/dp/{}", marketplace, asin);

    let resp = client
        .get(&product_url)
        .send()
        .await
        .with_context(|| format!("Network error fetching {}", product_url))?;
    let html_text = resp.text().await.unwrap_or_default();
    let lower_html = html_text.to_lowercase();

    let is_captcha = lower_html.contains("validatecaptcha")
        || lower_html.contains("api-services-support@amazon.com")
        || lower_html.contains("enter the characters you see below");

    // Synchronous call: Html and Selector drop immediately on return
    let (product_title, suggested_category, mut extracted_reviews) =
        parse_product_page(&html_text, &asin);

    if !is_captcha && extracted_reviews.is_empty() {
        let reviews_url = format!(
            "https://{}/product-reviews/{}/?sortBy=recent",
            marketplace, asin
        );
        if let Ok(rev_resp) = client.get(&reviews_url).send().await {
            let final_url = rev_resp.url().to_string();
            if !final_url.contains("/ap/signin") {
                if let Ok(rev_html) = rev_resp.text().await {
                    extracted_reviews = parse_reviews_page(&rev_html);
                }
            }
        }
    }

    if is_captcha || extracted_reviews.is_empty() {
        let reason = if is_captcha {
            format!(
                "Amazon bot-check triggered for ASIN {} on {}. Paste customer reviews directly below to run instant fold-in inference.",
                asin, marketplace
            )
        } else {
            format!(
                "Fetched '{}' ({}), but Amazon rendered reviews dynamically behind sign-in. Paste 2–5 reviews below to analyze.",
                product_title, asin
            )
        };
        return Ok(FetchReviewsResponse {
            asin,
            marketplace: marketplace.to_string(),
            product_title,
            suggested_category,
            review_count: 0,
            reviews_text: String::new(),
            blocked: true,
            status_message: reason,
        });
    }

    let count = extracted_reviews.len();
    let joined = extracted_reviews.join("\n\n");

    Ok(FetchReviewsResponse {
        asin: asin.clone(),
        marketplace: marketplace.to_string(),
        product_title: product_title.clone(),
        suggested_category: suggested_category.clone(),
        review_count: count,
        reviews_text: joined,
        blocked: false,
        status_message: format!(
            "Fetched {} verified customer reviews for '{}' ({}) → Routed to {}",
            count, product_title, asin, suggested_category
        ),
    })
}
