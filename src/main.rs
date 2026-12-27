use axum::{
    extract::DefaultBodyLimit,
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use base64::Engine;
use serde_json::{json, Value};
use std::time::Duration;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;

const HF_PRIMARY: &str = "https://router.huggingface.co/hf-inference/models/";
const HF_FALLBACK: &str = "https://router.huggingface.co/fal-ai/";
const PROMPT: &str = include_str!("../public/prompt.txt");

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    let app = Router::new()
        .route("/api/health", get(health))
        .route("/api/generate", post(generate))
        .fallback_service(ServeDir::new("public"))
        .layer(CorsLayer::permissive())
        .layer(DefaultBodyLimit::max(25 * 1024 * 1024));
    let listener = tokio::net::TcpListener::bind("0.0.0.0:5001").await.unwrap();
    println!("test-53 listening on http://0.0.0.0:5001");
    axum::serve(listener, app).await.unwrap();
}

async fn health() -> impl IntoResponse {
    Json(json!({"status": "ok", "service": "test-53"}))
}

fn is_t2i(model: &str) -> bool {
    model == "black-forest-labs/FLUX.1-dev"
}

fn hf_token() -> Result<String, StatusCode> {
    std::env::var("HF_TOKEN")
        .ok()
        .filter(|t| !t.trim().is_empty())
        .ok_or(StatusCode::UNAUTHORIZED)
}

fn hf_headers(token: &str) -> HeaderMap {
    let mut h = HeaderMap::new();
    let _ = h.insert("Authorization", format!("Bearer {token}").parse().unwrap());
    let _ = h.insert("x-wait-for-model", "true".parse().unwrap());
    h
}

fn strip_data_prefix(uri: &str) -> &str {
    if uri.starts_with("data:") {
        if let Some(pos) = uri.find(',') {
            return &uri[pos + 1..];
        }
    }
    uri
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn json_image(data: &Value) -> Option<String> {
    if let Some(u) = data.pointer("/images/0/url").and_then(|v| v.as_str()) {
        return Some(u.to_string());
    }
    if let Some(arr) = data.get("images").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(u) = item.as_str() {
                return Some(u.to_string());
            }
            for k in ["b64_json", "base64", "image_base64"] {
                if let Some(b) = item.get(k).and_then(|v| v.as_str()) {
                    return Some(format!("data:image/jpeg;base64,{b}"));
                }
            }
            if let Some(u) = item.get("url").and_then(|v| v.as_str()) {
                return Some(u.to_string());
            }
        }
    }
    if let Some(img) = data.get("image") {
        if let Some(u) = img.as_str() {
            return Some(u.to_string());
        }
        if let Some(u) = img.get("url").and_then(|v| v.as_str()) {
            return Some(u.to_string());
        }
    }
    for k in ["b64_json", "base64", "image_base64", "url"] {
        if let Some(v) = data.get(k).and_then(|v| v.as_str()) {
            return Some(v.to_string());
        }
    }
    None
}

async fn url_to_data_uri(client: &reqwest::Client, url: &str) -> String {
    if let Ok(resp) = client.get(url).timeout(Duration::from_secs(90)).send().await {
        if let Ok(bytes) = resp.bytes().await {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            return format!("data:image/jpeg;base64,{b64}");
        }
    }
    String::new()
}

async fn hf_attempt(
    client: &reqwest::Client,
    url: &str,
    token: &str,
    body: &Value,
) -> (u16, Result<String, String>) {
    let resp = match client
        .post(url)
        .headers(hf_headers(token))
        .timeout(Duration::from_secs(90))
        .json(body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return (0, Err(e.to_string())),
    };
    let status = resp.status().as_u16();
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !resp.status().is_success() {
        let msg = resp.text().await.unwrap_or_default();
        return (status, Err(truncate(&msg, 300)));
    }
    if ct.starts_with("image/") {
        let bytes = match resp.bytes().await {
            Ok(b) => b,
            Err(e) => return (status, Err(e.to_string())),
        };
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        return (status, Ok(format!("data:image/jpeg;base64,{b64}")));
    }
    match resp.json::<Value>().await {
        Ok(data) => match json_image(&data) {
            Some(img) => {
                if img.starts_with("data:") {
                    (status, Ok(img))
                } else if img.starts_with("http") {
                    let uri = url_to_data_uri(client, &img).await;
                    if uri.is_empty() {
                        (status, Err(format!("could not fetch image url: {img}")))
                    } else {
                        (status, Ok(uri))
                    }
                } else {
                    (status, Ok(format!("data:image/jpeg;base64,{img}")))
                }
            }
            None => (status, Err("no image in provider response".to_string())),
        },
        Err(e) => (status, Err(e.to_string())),
    }
}

async fn hf_call(
    client: &reqwest::Client,
    url: &str,
    token: &str,
    body: &Value,
) -> (u16, Result<String, String>) {
    let (status, res) = hf_attempt(client, url, token, body).await;
    if status == 503 {
        tokio::time::sleep(Duration::from_secs(5)).await;
        return hf_attempt(client, url, token, body).await;
    }
    (status, res)
}

fn err_json(code: u16, msg: &str) -> (StatusCode, Json<Value>) {
    (
        StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
        Json(json!({"error": {"message": msg, "code": code}})),
    )
}

async fn generate(Json(payload): Json<Value>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let token = hf_token().map_err(|_| err_json(401, "HF_TOKEN not configured"))?;
    let model = payload
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("Qwen/Qwen-Image-Edit")
        .to_string();
    let image = payload
        .get("image")
        .and_then(|i| i.as_str())
        .map(|s| s.to_string());
    let t2i = is_t2i(&model);
    if !t2i && image.is_none() {
        return Err(err_json(400, "missing image"));
    }
    let image = image.unwrap_or_default();

    let client = reqwest::Client::new();
    let primary_body = if t2i {
        json!({"inputs": PROMPT})
    } else {
        json!({"inputs": strip_data_prefix(&image), "parameters": {"prompt": PROMPT}})
    };

    let (status, res) = hf_call(&client, &format!("{HF_PRIMARY}{model}"), &token, &primary_body).await;

    let (status, res) = if matches!(status, 400 | 404 | 422) {
        let fal_body = if t2i {
            json!({"prompt": PROMPT})
        } else {
            json!({"prompt": PROMPT, "image_url": image})
        };
        hf_call(&client, &format!("{HF_FALLBACK}{model}"), &token, &fal_body).await
    } else {
        (status, res)
    };

    match res {
        Ok(uri) => Ok(Json(json!({"image": uri}))),
        Err(e) => {
            let code = if status == 0 { 502 } else { status };
            Err(err_json(code, &truncate(&format!("HF error ({status}): {e}"), 400)))
        }
    }
}
