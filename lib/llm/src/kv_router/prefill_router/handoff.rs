// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keep consuming prefill while decode runs, and return failures to the caller.

use std::{future::Future, sync::Arc};

use dynamo_runtime::{
    pipeline::{AsyncEngineContext, AsyncEngineContextProvider, ManyOut, ResponseStream},
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};
use futures::StreamExt;
use tokio::task::JoinHandle;
use tracing::Instrument;

use super::PrefillError;
use crate::protocols::common::llm_backend::{FinishReason, LLMEngineOutput};

/// Dropping the observer detaches the task: client disconnects must not abort a
/// prefill whose KV transfer may still be needed by the decode worker.
pub(super) struct PrefillTask(JoinHandle<Result<Option<serde_json::Value>, PrefillError>>);

impl PrefillTask {
    /// Spawn the prefill drain. The future resolves to the engine's
    /// cache-write receipt (`engine_data.kv_cache_write` on the final prefill
    /// chunk) when the worker reported one, or `None` when it reported
    /// nothing — the response layer must then claim no protected writes.
    pub(super) fn spawn(
        future: impl Future<Output = Result<Option<serde_json::Value>, PrefillError>> + Send + 'static,
    ) -> Self {
        Self(tokio::spawn(
            async move {
                let result = future.await;
                if let Err(error) = &result {
                    // Keep evidence even if the client has already disconnected.
                    tracing::warn!(%error, "Prefill background task failed");
                }
                result
            }
            .instrument(tracing::Span::current()),
        ))
    }

    pub(super) async fn wait(self) -> Result<Option<serde_json::Value>, PrefillError> {
        self.0.await.map_err(|error| {
            PrefillError::PrefillError(
                format!("Prefill background task did not complete: {error}"),
                Some(Box::new(error)),
            )
        })?
    }

    pub(super) fn check_output(output: &Annotated<LLMEngineOutput>) -> Result<(), PrefillError> {
        if let Some(error) = output.err() {
            return Err(PrefillError::PrefillError(
                format!("Prefill router returned error in output stream: {error}"),
                Some(Box::new(error)),
            ));
        }
        match output
            .data
            .as_ref()
            .and_then(|data| data.finish_reason.as_ref())
        {
            Some(FinishReason::Error(message)) => Err(PrefillError::PrefillError(
                format!("Prefill backend failed: {message}"),
                None,
            )),
            Some(FinishReason::Cancelled) => Err(PrefillError::PrefillError(
                "Prefill backend cancelled before completing the handoff".to_string(),
                None,
            )),
            _ => Ok(()),
        }
    }

    /// One receipt chunk, built from the engine's verbatim report.
    fn receipt_chunk(receipt: serde_json::Value) -> Annotated<LLMEngineOutput> {
        Annotated::from_data(LLMEngineOutput {
            token_ids: Vec::new(),
            engine_data: Some(serde_json::json!({
                "kv_cache_write": receipt,
            })),
            ..Default::default()
        })
    }

    pub(super) fn prepend_receipt(
        mut response: ManyOut<Annotated<LLMEngineOutput>>,
        receipt: Option<serde_json::Value>,
    ) -> ManyOut<Annotated<LLMEngineOutput>> {
        let Some(receipt) = receipt else {
            return response;
        };
        let context = response.context();
        let stream = async_stream::stream! {
            yield Self::receipt_chunk(receipt);
            while let Some(output) = response.next().await {
                yield output;
            }
        };
        ResponseStream::new(Box::pin(stream), context)
    }

    /// Always hold terminal success for prefill. Only requests with an admitted
    /// cache policy need to hold the first token for the response headers.
    pub(super) async fn forward_decode(
        self,
        decode: impl Future<Output = anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>>>,
        request_context: Arc<dyn AsyncEngineContext>,
        wait_for_meter: bool,
    ) -> anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let mut completion = Box::pin(self.wait());
        tokio::pin!(decode);
        let mut response = tokio::select! {
            biased;
            result = &mut completion => {
                let receipt = result.map_err(|error| {
                    request_context.stop_generating();
                    error.into_dynamo()
                })?;
                return Ok(Self::prepend_receipt(decode.await?, receipt));
            }
            result = &mut decode => result?,
        };
        // Move the completion future into the response stream. The task itself
        // keeps running if this stream is dropped during client cancellation.
        let context = response.context();
        let stream_context = context.clone();
        let stream = async_stream::stream! {
            loop {
                tokio::select! {
                    biased;
                    result = &mut completion => {
                        // Completion resolves exactly once; the loop returns
                        // in every arm that observes it.
                        let receipt = match result {
                            Ok(receipt) => receipt,
                            Err(error) => {
                                request_context.stop_generating();
                                stream_context.stop_generating();
                                yield Annotated::from_err(error.into_dynamo());
                                return;
                            }
                        };
                        if let Some(receipt) = receipt {
                            yield Self::receipt_chunk(receipt);
                        }
                        while let Some(output) = response.next().await {
                            yield output;
                        }
                        return;
                    }
                    output = response.next() => {
                        if output.as_ref().is_some_and(|output| {
                            output.err().is_some() || matches!(
                                output.data.as_ref().and_then(|data| data.finish_reason.as_ref()),
                                Some(FinishReason::Error(_) | FinishReason::Cancelled)
                            )
                        }) {
                            // Decode errors surface immediately; do not wait
                            // for prefill to finish first.
                            yield output.unwrap();
                            return;
                        }
                        let terminal = output.as_ref().is_none_or(|output| {
                            output.data.as_ref().is_some_and(|data| data.finish_reason.is_some())
                        });
                        if wait_for_meter || terminal {
                            match completion.as_mut().await {
                                Ok(Some(receipt)) => yield Self::receipt_chunk(receipt),
                                Ok(None) => {}
                                Err(error) => {
                                    request_context.stop_generating();
                                    stream_context.stop_generating();
                                    yield Annotated::from_err(error.into_dynamo());
                                    return;
                                }
                            }
                            if let Some(output) = output {
                                yield output;
                                if !terminal {
                                    while let Some(output) = response.next().await {
                                        yield output;
                                    }
                                }
                            }
                            return;
                        }
                        match output {
                            Some(output) => yield output,
                            None => return,
                        }
                        // Unmetered non-terminal output: keep watching prefill.
                    }
                }
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::pipeline::context::Controller;
    use futures::{FutureExt, stream};
    use tokio::sync::oneshot;

    #[tokio::test]
    async fn worker_status_survives_prefill_failure_after_decode_starts() {
        use dynamo_runtime::error::{DynamoError, ErrorClass};
        for code in [400, 415, 422, 429, 500, 503] {
            let worker = DynamoError::builder()
                .class(if code < 500 {
                    ErrorClass::InvalidRequest
                } else {
                    ErrorClass::Internal
                })
                .diagnostic(serde_json::json!({"code": code, "message": "private URL"}).to_string())
                .build();
            let (tx, task) = pending_prefill();
            let context = Arc::new(Controller::default());
            let decode: ManyOut<Annotated<LLMEngineOutput>> =
                ResponseStream::new(Box::pin(stream::pending()), context.clone());
            let mut response = task
                .forward_decode(async { Ok(decode) }, context, false)
                .await
                .unwrap();
            tx.send(Err(PrefillError::PrefillError(
                "prefill failed".into(),
                Some(Box::new(worker.clone())),
            )))
            .unwrap();
            let result = response.next().await.unwrap().err().unwrap();
            assert_eq!(
                serde_json::to_value(result).unwrap(),
                serde_json::to_value(worker).unwrap()
            );
            assert!(response.next().await.is_none());
        }
    }

    fn pending_prefill() -> (oneshot::Sender<Result<(), PrefillError>>, PrefillTask) {
        let (tx, rx) = oneshot::channel::<Result<(), PrefillError>>();
        let task = PrefillTask::spawn(async move { rx.await.unwrap().map(|_| None) });
        (tx, task)
    }

    fn pending_prefill_with_receipt(
        receipt: serde_json::Value,
    ) -> (oneshot::Sender<Result<(), PrefillError>>, PrefillTask) {
        let (tx, rx) = oneshot::channel::<Result<(), PrefillError>>();
        let task = PrefillTask::spawn(async move { rx.await.unwrap().map(|_| Some(receipt)) });
        (tx, task)
    }

    fn failure() -> Result<(), PrefillError> {
        Err(PrefillError::PrefillError(
            "prefill connection lost".to_string(),
            None,
        ))
    }

    #[tokio::test]
    async fn failure_interrupts_pending_decode_dispatch() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let mut response =
            Box::pin(task.forward_decode(std::future::pending(), context.clone(), false));
        assert!(response.as_mut().now_or_never().is_none());
        tx.send(failure()).unwrap();
        let error = tokio::time::timeout(std::time::Duration::from_secs(1), response)
            .await
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("prefill connection lost"));
        assert!(context.is_stopped());
    }

    #[tokio::test]
    async fn failure_interrupts_wait_for_decode_tokens() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> =
            ResponseStream::new(Box::pin(stream::pending()), context.clone());
        let mut response = task
            .forward_decode(async { Ok(decode) }, context.clone(), false)
            .await
            .unwrap();
        tx.send(failure()).unwrap();
        let output = tokio::time::timeout(std::time::Duration::from_secs(1), response.next())
            .await
            .unwrap()
            .unwrap();
        assert!(
            output
                .err()
                .unwrap()
                .to_string()
                .contains("prefill connection lost")
        );
        assert!(context.is_stopped());
        assert!(response.next().await.is_none());
    }

    #[tokio::test]
    async fn tokens_flow_while_prefill_is_pending_but_success_waits() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let token = LLMEngineOutput {
            token_ids: vec![42],
            ..Default::default()
        };
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([
                Annotated::from_data(token),
                Annotated::from_data(LLMEngineOutput::length()),
            ])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(async { Ok(decode) }, context.clone(), false)
            .await
            .unwrap();
        assert_eq!(response.next().await.unwrap().data.unwrap().token_ids, [42]);
        assert!(response.next().now_or_never().is_none());
        tx.send(Ok(())).unwrap();
        assert_eq!(
            response.next().await.unwrap().data.unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        assert!(response.next().await.is_none());
        assert!(!context.is_stopped());
    }

    #[tokio::test]
    async fn late_prefill_failure_replaces_decode_success() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([Annotated::from_data(
                LLMEngineOutput::length(),
            )])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(async { Ok(decode) }, context, false)
            .await
            .unwrap();
        assert!(response.next().now_or_never().is_none());
        tx.send(failure()).unwrap();
        assert!(
            response
                .next()
                .await
                .unwrap()
                .err()
                .unwrap()
                .to_string()
                .contains("prefill connection lost")
        );
        assert!(response.next().await.is_none());
    }

    #[tokio::test]
    async fn decode_failure_does_not_wait_for_prefill() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([Annotated::from_error("decode failed")])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(async { Ok(decode) }, context, true)
            .await
            .unwrap();
        assert!(
            response
                .next()
                .now_or_never()
                .unwrap()
                .unwrap()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        tx.send(Ok(())).unwrap();
    }

    #[tokio::test]
    async fn completed_prefill_leaves_decode_stream_unchanged() {
        let (tx, task) = pending_prefill();
        tx.send(Ok(())).unwrap();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([Annotated::from_data(
                LLMEngineOutput::length(),
            )])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(async { Ok(decode) }, context.clone(), false)
            .await
            .unwrap();
        assert_eq!(
            response.next().await.unwrap().data.unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        assert!(response.next().await.is_none());
        assert!(!context.is_stopped());
    }

    #[tokio::test]
    async fn disconnected_client_does_not_drop_prefill_transfer() {
        let (release_tx, release_rx) = oneshot::channel();
        let (finished_tx, finished_rx) = oneshot::channel();
        let task = PrefillTask::spawn(async move {
            release_rx.await.unwrap();
            finished_tx.send(()).unwrap();
            Ok(None)
        });
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> =
            ResponseStream::new(Box::pin(stream::pending()), context.clone());
        let response = task
            .forward_decode(async { Ok(decode) }, context.clone(), false)
            .await
            .unwrap();
        context.stop_generating();
        drop(response);
        // Even the dropped response observer must leave prefill able to finish.
        release_tx.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), finished_rx)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn receipt_precedes_first_decode_token_when_prefill_lands_late() {
        let receipt = serde_json::json!({
            "prompt_tokens": 300,
            "cached_tokens": 128,
            "cache_write_tokens": 160,
            "cache_write_ttl_s": 1800,
        });
        let (tx, task) = pending_prefill_with_receipt(receipt.clone());
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![7],
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput::length()),
            ])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(async { Ok(decode) }, context.clone(), true)
            .await
            .unwrap();
        // First surfaced chunk must be the receipt, not the decode token:
        // the HTTP layer needs W/C/a before the first SSE byte.
        assert!(response.next().now_or_never().is_none());
        tx.send(Ok(())).unwrap();
        let first = response.next().await.unwrap().data.unwrap();
        assert!(first.token_ids.is_empty());
        assert_eq!(
            first.engine_data.as_ref().unwrap().get("kv_cache_write"),
            Some(&receipt)
        );
        assert_eq!(response.next().await.unwrap().data.unwrap().token_ids, [7]);
    }

    #[tokio::test]
    async fn absent_receipt_yields_no_protection_chunk() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![7],
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput::length()),
            ])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(async { Ok(decode) }, context.clone(), true)
            .await
            .unwrap();
        tx.send(Ok(())).unwrap();
        let first = response.next().await.unwrap().data.unwrap();
        assert_eq!(first.token_ids, [7]);
        assert!(
            first
                .engine_data
                .as_ref()
                .is_none_or(|data| data.get("kv_cache_write").is_none())
        );
    }
}
