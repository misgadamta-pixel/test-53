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

const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const OPENROUTER_IMAGES_URL: &str = "https://openrouter.ai/api/v1/images";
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

fn api_key() -> Result<String, StatusCode> {
    std::env::var("OPENROUTER_API_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .ok_or(StatusCode::UNAUTHORIZED)
}

fn auth_headers(key: &str) -> HeaderMap {
    let mut h = HeaderMap::new();
    let _ = h.insert("Authorization", format!("Bearer {key}").parse().unwrap());
    let _ = h.insert("HTTP-Referer", "http://localhost:5001".parse().unwrap());
    let _ = h.insert("X-Title", "Test 53".parse().unwrap());
    h
}

fn is_image_url(u: &str) -> bool {
    u.contains(".png") || u.contains(".jpg") || u.contains(".jpeg")
        || u.contains(".webp") || u.contains("image")
}

fn extract_image(data: &Value) -> Option<String> {
    if let Some(choices) = data.get("choices").and_then(|c| c.as_array()) {
        for choice in choices {
            if let Some(msg) = choice.get("message") {
                if let Some(arr) = msg.get("images").and_then(|i| i.as_array()) {
                    for img in arr {
                        if let Some(u) = img.get("image_url").and_then(|u| u.as_str()) {
                            return Some(u.to_string());
                        }
                    }
                }
                if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
                    for part in content.split(|c: char| c.is_whitespace() || c == '"' || c == '\'' || c == '(' || c == ')') {
                        if part.starts_with("http") && is_image_url(part) {
                            return Some(part.to_string());
                        }
                    }
                }
            }
        }
    }
    if let Some(arr) = data.get("data").and_then(|d| d.as_array()) {
        for item in arr {
            if let Some(b) = item.get("b64_json").and_then(|b| b.as_str()) {
                return Some(format!("data:image/jpeg;base64,{b}"));
            }
            if let Some(u) = item.get("url").and_then(|u| u.as_str()).filter(|u| u.starts_with("http")) {
                return Some(u.to_string());
            }
        }
    }
    None
}

async fn to_data_uri(client: &reqwest::Client, url_or_data: String) -> String {
    if url_or_data.starts_with("data:") {
        return url_or_data;
    }
    let url = url_or_data.trim().trim_end_matches('"').trim_end_matches(')');
    if let Ok(resp) = client.get(url).timeout(Duration::from_secs(90)).send().await {
        if let Ok(bytes) = resp.bytes().await {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            return format!("data:image/jpeg;base64,{b64}");
        }
    }
    String::new()
}

async fn post_json(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    body: Value,
) -> Result<Value, String> {
    let resp = client
        .post(url)
        .headers(auth_headers(key))
        .timeout(Duration::from_secs(90))
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status();
    let data: Value = resp.json().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!(
            "status {}: {}",
            status.as_u16(),
            data.get("error").and_then(|e| e.get("message")).and_then(|m| m.as_str()).unwrap_or("upstream error")
        ));
    }
    Ok(data)
}

fn err_json(code: u16, msg: &str) -> (StatusCode, Json<Value>) {
    (
        StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
        Json(json!({"error": {"message": msg, "code": code}})),
    )
}

async fn generate(Json(payload): Json<Value>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let key = api_key().map_err(|_| err_json(401, "OPENROUTER_API_KEY not configured"))?;
    let image = payload
        .get("image")
        .and_then(|i| i.as_str())
        .ok_or(err_json(400, "missing image"))?
        .to_string();
    let model = payload
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("google/gemini-3.1-flash-image-preview")
        .to_string();

    let client = reqwest::Client::new();
    let chat_body = json!({
        "model": model,
        "modalities": ["image", "text"],
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": image}}
            ]
        }]
    });

    let result = match post_json(&client, OPENROUTER_URL, &key, chat_body).await {
        Ok(data) => Ok(data),
        Err(e) => {
            let img_body = json!({"model": model, "prompt": PROMPT, "image": image});
            match post_json(&client, OPENROUTER_IMAGES_URL, &key, img_body).await {
                Ok(data) => Ok(data),
                Err(_) => Err(e),
            }
        }
    };

    match result {
        Ok(data) => {
            if let Some(img) = extract_image(&data) {
                let uri = to_data_uri(&client, img).await;
                if !uri.is_empty() {
                    return Ok(Json(json!({"image": uri})));
                }
            }
            let text = data
                .pointer("/choices/0/message/content")
                .and_then(|c| c.as_str())
                .unwrap_or("");
            Err(err_json(502, if text.len() > 500 { &text[..500] } else { text }))
        }
        Err(e) => Err(err_json(502, &e)),
    }
}
