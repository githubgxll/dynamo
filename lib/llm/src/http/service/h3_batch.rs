// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use std::{
    convert::Infallible,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    http::HeaderMap,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use dynamo_runtime::pipeline::Context;
use futures::{Stream, StreamExt, stream};
use serde::Serialize;

use super::{
    openai::{ErrorMessage, ErrorResponse, context_from_headers, dispatch_images},
    service_v2::State,
};
use crate::{
    discovery::image_edits::{ImageEngineSelection, SNAPSHOT_KEY},
    protocols::openai::images::{ImageOutputFormat, NvCreateImageRequest, NvImagesResponse},
};

pub(super) fn validate_image(response: &NvImagesResponse) -> Result<(), ErrorResponse> {
    if response.data.len() != 1
        || response.data[0]
            .b64_json
            .as_ref()
            .is_none_or(String::is_empty)
        || response.size.is_none()
        || response.output_format.is_none()
    {
        return Err(ErrorMessage::internal_server_error_with_details(
            "Incomplete H3 worker response",
            "expected one image, size and output format",
        ));
    }
    Ok(())
}

#[derive(Serialize)]
struct Image {
    b64_json: String,
    size: String,
    output_format: ImageOutputFormat,
    revised_prompt: String,
}

impl Image {
    fn from_worker(
        mut response: NvImagesResponse,
        request_size: &str,
        format: ImageOutputFormat,
        prompt: String,
    ) -> Result<Self, ErrorResponse> {
        validate_image(&response)?;
        let b64_json = response.data.pop().unwrap().b64_json.unwrap();
        let size = response.size.unwrap();
        let output_format = response.output_format.unwrap();
        // The prevalidated request fixes total output pixels. Also bound actual bytes
        // retained from each worker, including a generous container/metadata allowance.
        let area = request_size
            .split_once('x')
            .and_then(|(w, h)| w.parse::<usize>().ok()?.checked_mul(h.parse().ok()?))
            .unwrap_or(0);
        if size != request_size
            || output_format != format
            || b64_json.len() > area.saturating_mul(8).saturating_add(1 << 20)
        {
            return Err(ErrorMessage::internal_server_error_with_details(
                "Invalid H3 candidate",
                "unexpected image size, encoding or byte length",
            ));
        }
        Ok(Self {
            b64_json,
            size,
            output_format,
            revised_prompt: prompt,
        })
    }
}

type Outcome = (u8, Result<Image, ErrorResponse>);

pub(super) async fn respond(
    state: Arc<State>,
    headers: HeaderMap,
    parent: Context<NvCreateImageRequest>,
    selection: ImageEngineSelection,
    metric_model: String,
    prefix: &'static str,
) -> Result<Response, ErrorResponse> {
    let id = parent.id().to_string();
    let (template, _) = parent.into_parts();
    let count = template.n.unwrap_or(1);
    let streaming = template.stream.unwrap_or(false);
    let slots = selection
        .snapshot
        .as_ref()
        .map_or(1, |s| s.worker_ids.len())
        .clamp(1, usize::from(count));
    let child_prefix = id.clone();
    let original_size = template.size.clone().unwrap_or_default();
    let format = template.output_format.unwrap_or(ImageOutputFormat::Jpeg);
    let size = original_size.clone();
    let outcomes = stream::iter(0..count)
        .map(move |index| {
            let mut child = template.clone();
            child.n = Some(1);
            child.stream = Some(false);
            let ext = child.nvext.get_or_insert_with(Default::default);
            ext.seed = Some(match ext.seed {
                Some(seed) => seed + i64::from(index), // overflow checked during admission
                None => i64::from(rand::random::<u32>()),
            });
            let prompt = child.prompt.clone();
            let candidate_id = format!("{child_prefix}-{index}");
            let context = context_from_headers(child, candidate_id.clone(), &headers);
            let snapshot = selection.snapshot.clone();
            let engine = selection.engine.clone();
            let state = state.clone();
            let metric_model = metric_model.clone();
            let size = size.clone();
            async move {
                let outcome = async {
                    let mut context = context?;
                    if let Some(snapshot) = snapshot {
                        context.insert(SNAPSHOT_KEY, snapshot);
                    }
                    let response = dispatch_images(&state, context, &engine, &metric_model).await?;
                    Image::from_worker(response, &size, format, prompt)
                }
                .await;
                tracing::info!(request_id = %candidate_id, image_index = index, succeeded = outcome.is_ok(), "H3 candidate finished");
                (index, outcome)
            }
        })
        .buffer_unordered(slots);

    if streaming {
        let mut response = Sse::new(events(outcomes, id, prefix))
            .keep_alive(KeepAlive::default())
            .into_response();
        response
            .headers_mut()
            .insert("x-accel-buffering", "no".parse().unwrap());
        Ok(response)
    } else {
        collect(outcomes, id, original_size, format).await
    }
}

#[derive(Serialize)]
struct Item<T> {
    image_index: u8,
    #[serde(flatten)]
    value: T,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ItemValue {
    Image(Image),
    Failure { error: ErrorMessage },
}

async fn collect(
    outcomes: impl Stream<Item = Outcome>,
    request_id: String,
    size: String,
    output_format: ImageOutputFormat,
) -> Result<Response, ErrorResponse> {
    futures::pin_mut!(outcomes);
    let mut data = Vec::new();
    let mut first_failure = None;
    let mut succeeded = 0usize;
    while let Some((image_index, outcome)) = outcomes.next().await {
        let value = match outcome {
            Ok(image) => {
                succeeded += 1;
                ItemValue::Image(image)
            }
            Err((status, Json(error))) => {
                first_failure.get_or_insert(status);
                ItemValue::Failure { error }
            }
        };
        data.push(Item { image_index, value });
    }
    if succeeded == 0 {
        if let Some(Item {
            value: ItemValue::Failure { error },
            ..
        }) = data.into_iter().next()
        {
            return Err((first_failure.unwrap(), Json(error)));
        }
        return Err(ErrorMessage::internal_server_error_with_details(
            "Empty H3 batch",
            "expected at least one candidate",
        ));
    }
    data.sort_unstable_by_key(|item| item.image_index);
    #[derive(Serialize)]
    struct Batch {
        created: u64,
        request_id: String,
        size: String,
        output_format: ImageOutputFormat,
        data: Vec<Item<ItemValue>>,
    }
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    Ok(Json(Batch {
        created,
        request_id,
        size,
        output_format,
        data,
    })
    .into_response())
}

fn events(
    outcomes: impl Stream<Item = Outcome> + Send + 'static,
    id: String,
    prefix: &'static str,
) -> impl Stream<Item = Result<Event, Infallible>> + Send {
    async_stream::stream! {
        futures::pin_mut!(outcomes);
        let mut succeeded = 0;
        let mut failed = 0;
        while let Some((image_index, outcome)) = outcomes.next().await {
            let (name, value) = match outcome {
                Ok(image) => { succeeded += 1; ("partial_succeeded", ItemValue::Image(image)) }
                Err((_, Json(error))) => { failed += 1; ("partial_failed", ItemValue::Failure { error }) }
            };
            #[derive(Serialize)]
            struct Payload<'a> { request_id: &'a str, #[serde(flatten)] item: Item<ItemValue> }
            let payload = Payload { request_id: &id, item: Item { image_index, value } };
            let event = Event::default().event(format!("{prefix}.{name}")).json_data(payload)
                .expect("event contains only serializable fields");
            yield Ok(event);
        }
        let terminal = if succeeded == 0 { "error" } else { "completed" };
        let summary = serde_json::json!({"request_id":id,"succeeded":succeeded,"failed":failed});
        yield Ok(Event::default().event(format!("{prefix}.{terminal}")).json_data(summary).unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::to_bytes, http::StatusCode};
    use futures::stream;

    fn image() -> Image {
        Image {
            b64_json: "YWJj".into(),
            size: "1024x1024".into(),
            output_format: ImageOutputFormat::Png,
            revised_prompt: "x".into(),
        }
    }
    fn failure() -> ErrorResponse {
        crate::http::service::image_edits::error(StatusCode::SERVICE_UNAVAILABLE, "unavailable")
    }
    #[tokio::test]
    async fn sync_restores_order_and_reports_http_failure_if_all_failed() {
        let results = stream::iter([(2, Ok(image())), (0, Err(failure())), (1, Ok(image()))]);
        let format = ImageOutputFormat::Png;
        let response = collect(results, "req".into(), "1024x1024".into(), format)
            .await
            .unwrap();
        let raw = to_bytes(response.into_body(), 10240).await.unwrap();
        let data: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(data["data"][0]["error"]["code"], 503);
        assert_eq!(data["data"][1]["image_index"], 1);
        assert_eq!(data["data"][2]["b64_json"], "YWJj");
        let empty = stream::iter([(0, Err(failure())), (1, Err(failure()))]);
        assert_eq!(
            collect(empty, "req".into(), "1024x1024".into(), format)
                .await
                .unwrap_err()
                .0,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn sse_preserves_completion_order_and_does_not_repeat_images() {
        let results = stream::iter([(2, Ok(image())), (0, Err(failure())), (1, Ok(image()))]);
        let response = Sse::new(events(results, "req".into(), "image_edit")).into_response();
        let raw = to_bytes(response.into_body(), 10240).await.unwrap();
        let text = std::str::from_utf8(&raw).unwrap();
        assert!(text.find("\"image_index\":2").unwrap() < text.find("\"image_index\":0").unwrap());
        assert_eq!(text.matches("image_edit.completed").count(), 1);
        assert_eq!(text.matches("partial_failed").count(), 1);
        assert_eq!(text.matches("b64_json").count(), 2);
        let failed = stream::iter([(0, Err(failure()))]);
        let response = Sse::new(events(failed, "req".into(), "image_edit")).into_response();
        let raw = to_bytes(response.into_body(), 10240).await.unwrap();
        let text = std::str::from_utf8(&raw).unwrap();
        assert_eq!(text.matches("image_edit.error").count(), 1);
        assert!(!text.contains("completed"));
    }
}
