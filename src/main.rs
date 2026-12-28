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
        .route("/api/stable-hair-connect", post(stable_hair_connect))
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

async fn get_json(client: &reqwest::Client, url: &str) -> Result<(u16, Value), String> {
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let txt = resp.text().await.map_err(|e| e.to_string())?;
    let v = serde_json::from_str(&txt).unwrap_or(Value::Null);
    Ok((status, v))
}

async fn post_json_raw(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
) -> Result<(u16, Value), String> {
    let resp = client
        .post(url)
        .timeout(Duration::from_secs(30))
        .json(body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let txt = resp.text().await.map_err(|e| e.to_string())?;
    let v = serde_json::from_str(&txt).unwrap_or(Value::Null);
    Ok((status, v))
}

async fn upload_gradio_file(
    client: &reqwest::Client,
    api_base: &str,
    name: &str,
    b64: &str,
) -> Result<String, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| e.to_string())?;
    let part = reqwest::multipart::Part::bytes(bytes)
        .file_name(name.to_string())
        .mime_str("image/jpeg")
        .map_err(|e| e.to_string())?;
    let form = reqwest::multipart::Form::new().part("files", part);
    let resp = client
        .post(format!("{api_base}/upload"))
        .timeout(Duration::from_secs(60))
        .multipart(form)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("upload status {}", resp.status().as_u16()));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let arr = v.as_array().ok_or("upload response not an array")?;
    let first = arr.first().ok_or("empty upload response")?;
    first
        .as_str()
        .map(|s| s.to_string())
        .or_else(|| {
            first
                .get("path")
                .and_then(|p| p.as_str())
                .map(|s| s.to_string())
        })
        .ok_or_else(|| "no path in upload response".to_string())
}

fn sse_output(txt: &str) -> Option<String> {
    let mut ev = String::new();
    for line in txt.lines() {
        let line = line.trim();
        if let Some(e) = line.strip_prefix("event:") {
            ev = e.trim().to_string();
        } else if let Some(d) = line.strip_prefix("data:") {
            if ev == "complete" {
                let v: Value = serde_json::from_str(d.trim()).ok()?;
                let item = v.as_array().and_then(|a| a.first()).unwrap_or(&v);
                if let Some(s) = item.as_str() {
                    return Some(s.to_string());
                }
                if let Some(u) = item.get("url").and_then(|x| x.as_str()) {
                    return Some(u.to_string());
                }
                if let Some(p) = item.get("path").and_then(|x| x.as_str()) {
                    return Some(p.to_string());
                }
            }
        }
    }
    None
}

async fn stable_hair_connect(
    Json(payload): Json<Value>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let base = payload
        .get("colab_url")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .trim_end_matches('/')
        .to_string();
    if base.is_empty() {
        return Err(err_json(400, "missing colab_url"));
    }
    let src_b64 = payload
        .get("source_image")
        .and_then(|v| v.as_str())
        .ok_or_else(|| err_json(400, "missing source_image"))?
        .to_string();
    let ref_b64 = payload
        .get("reference_image")
        .and_then(|v| v.as_str())
        .ok_or_else(|| err_json(400, "missing reference_image"))?
        .to_string();
    let gs = payload
        .get("guidance_scale")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.5);
    let steps = payload
        .get("steps")
        .and_then(|v| v.as_f64())
        .unwrap_or(30.0);

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(150))
        .build()
        .map_err(|e| err_json(502, &e.to_string()))?;

    let mut api_base = base.clone();
    let mut endpoint = "/predict".to_string();
    let mut found = false;
    for cand in [base.clone(), format!("{base}/gradio_api")] {
        if let Ok((st, info)) = get_json(&client, &format!("{cand}/info")).await {
            if st == 200 {
                if let Some(ne) = info.get("named_endpoints").and_then(|v| v.as_object()) {
                    if let Some((k, _)) = ne.iter().next() {
                        endpoint = k.clone();
                    }
                }
                api_base = cand;
                found = true;
                break;
            }
        }
    }
    if !found {
        return Err(err_json(410, "stable-hair instance unreachable or expired"));
    }

    let src_path = upload_gradio_file(&client, &api_base, "source.jpg", strip_data_prefix(&src_b64))
        .await
        .map_err(|e| err_json(410, &format!("source upload failed: {e}")))?;
    let ref_path = upload_gradio_file(&client, &api_base, "reference.jpg", strip_data_prefix(&ref_b64))
        .await
        .map_err(|e| err_json(410, &format!("reference upload failed: {e}")))?;

    let call_body = json!({
        "data": [
            {"path": src_path, "meta": {"_type": "gradio.FileData"}},
            {"path": ref_path, "meta": {"_type": "gradio.FileData"}},
            gs,
            steps
        ]
    });
    let (st, v) = post_json_raw(&client, &format!("{api_base}/call{endpoint}"), &call_body)
        .await
        .map_err(|e| err_json(504, &format!("call failed: {e}")))?;
    if st != 200 {
        return Err(err_json(502, &format!("call status {st}")));
    }
    let event_id = v
        .get("event_id")
        .and_then(|x| x.as_str())
        .ok_or_else(|| err_json(502, "no event_id from gradio"))?
        .to_string();

    let sse_url = format!("{api_base}/call{endpoint}/{event_id}");
    let resp = client
        .get(&sse_url)
        .header("accept", "text/event-stream")
        .send()
        .await
        .map_err(|e| err_json(504, &e.to_string()))?;
    if !resp.status().is_success() {
        return Err(err_json(502, &format!("sse status {}", resp.status().as_u16())));
    }
    let txt = resp
        .text()
        .await
        .map_err(|e| err_json(504, &e.to_string()))?;
    let out = sse_output(&txt).ok_or_else(|| err_json(502, "no output from stable-hair"))?;

    let img_url = if out.starts_with("http") {
        out
    } else if out.starts_with("/file=") {
        format!("{api_base}{out}")
    } else if out.starts_with('/') {
        format!("{api_base}/file={out}")
    } else {
        format!("{api_base}/file=/{out}")
    };

    let bresp = client
        .get(&img_url)
        .timeout(Duration::from_secs(90))
        .send()
        .await
        .map_err(|e| err_json(410, &e.to_string()))?;
    if !bresp.status().is_success() {
        return Err(err_json(410, &format!("output fetch status {}", bresp.status().as_u16())));
    }
    let bytes = bresp.bytes().await.map_err(|e| err_json(502, &e.to_string()))?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(Json(json!({"image": format!("data:image/jpeg;base64,{b64}")})))
}
