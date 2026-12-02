//! Exercise actual Axum extraction and final HTTP responses, not just helpers.
use super::*;
use axum::extract::DefaultBodyLimit;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tower::ServiceExt;

#[derive(Deserialize)]
struct Input {
    status: u16,
}

fn app(calls: Arc<AtomicUsize>) -> Router {
    Router::new()
        .route(
            "/",
            post(move |RequestJson(input): RequestJson<Input>| {
                let calls = calls.clone();
                async move {
                    calls.fetch_add(1, Ordering::Relaxed);
                    let status = StatusCode::from_u16(input.status).unwrap();
                    let mut response = (
                        status,
                        Json(ErrorMessage {
                            message: "safe message".into(),
                            error_type: "test".into(),
                            code: input.status,
                            details: None,
                            metric_error_type: None,
                        }),
                    )
                        .into_response();
                    response
                        .headers_mut()
                        .insert("x-request-id", "trace-id".parse().unwrap());
                    response
                        .headers_mut()
                        .insert("retry-after", "7".parse().unwrap());
                    response.extensions_mut().insert(123_u64);
                    response
                }
            }),
        )
        .layer(DefaultBodyLimit::max(128))
}

fn request(body: &str, content_type: bool) -> Request<Body> {
    let mut request = Request::builder().method("POST").uri("/");
    if content_type {
        request = request.header("content-type", "application/json");
    }
    request.body(Body::from(body.to_owned())).unwrap()
}

#[tokio::test]
async fn json_data_rejection_is_400_before_handler_runs() {
    let calls = Arc::new(AtomicUsize::new(0));
    let response = app(calls.clone())
        .oneshot(request(r#"{"status":"bad"}"#, true))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let body = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["code"], 400);
    assert!(json["message"].as_str().unwrap().contains("status"));
}

#[tokio::test]
async fn syntax_content_type_and_body_limit_keep_existing_status() {
    for (body, content_type, expected) in [
        ("{".to_string(), true, 400),
        (r#"{"status":200}"#.to_string(), false, 415),
        (" ".repeat(256), true, 413),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let response = app(calls.clone())
            .oneshot(request(&body, content_type))
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), expected);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }
}

#[tokio::test]
async fn handler_status_body_headers_and_extensions_survive() {
    for status in [200, 400, 401, 403, 404, 409, 413, 415, 422, 429, 500, 503] {
        let calls = Arc::new(AtomicUsize::new(0));
        let response = app(calls.clone())
            .oneshot(request(&format!(r#"{{"status":{status}}}"#), true))
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), status);
        assert_eq!(response.headers()["x-request-id"], "trace-id");
        assert_eq!(response.headers()["retry-after"], "7");
        assert_eq!(response.extensions().get::<u64>(), Some(&123));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], status);
        assert_eq!(json["message"], "safe message");
    }
}

#[tokio::test]
async fn non_json_business_422_is_not_a_request_rejection() {
    let app = Router::new().route(
        "/",
        post(|RequestJson(_): RequestJson<Input>| async {
            (StatusCode::UNPROCESSABLE_ENTITY, "business rejection")
        }),
    );
    let response = app
        .oneshot(request(r#"{"status":422}"#, true))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap(),
        "business rejection"
    );
}

#[tokio::test]
async fn streaming_response_is_not_buffered_or_reclassified() {
    let app = Router::new().route(
        "/",
        post(|RequestJson(_): RequestJson<Input>| async {
            let body =
                Body::from_stream(futures::stream::pending::<Result<Bytes, std::io::Error>>());
            Response::builder()
                .header("content-type", "text/event-stream")
                .body(body)
                .unwrap()
        }),
    );
    let response = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        app.oneshot(request(r#"{"status":200}"#, true)),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
}

#[tokio::test]
async fn worker_media_error_keeps_semantics_through_final_route() {
    use dynamo_runtime::protocols::maybe_error::MaybeError;
    let app = Router::new().route(
        "/",
        post(|| async {
            let worker = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .diagnostic(r#"{"code":422,"message":"secret media URL and credentials"}"#)
                .build();
            let event = Annotated::<serde_json::Value>::from_err(worker);
            let error = extract_backend_error_if_present(&event).unwrap();
            assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
            assert!(error.semantic.is_some());
            backend_error_response(error, false).into_response()
        }),
    );
    let response = app.oneshot(request("{}", true)).await.unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["code"], 422);
    assert_eq!(json["message"], "Invalid request");
    assert!(!String::from_utf8_lossy(&body).contains("secret"));
}
