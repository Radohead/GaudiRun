pub mod anthropic;
pub mod responses;

use axum::body::Body;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontendProtocol {
    OpenAiChat,
    OpenAiCompletions,
    AnthropicMessages,
    OpenAiResponses,
}

impl FrontendProtocol {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai_chat",
            Self::OpenAiCompletions => "openai_completions",
            Self::AnthropicMessages => "anthropic_messages",
            Self::OpenAiResponses => "openai_responses",
        }
    }

    pub fn upstream_path(self) -> &'static str {
        match self {
            Self::OpenAiCompletions => "/v1/completions",
            Self::OpenAiChat | Self::AnthropicMessages | Self::OpenAiResponses => {
                "/v1/chat/completions"
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolError {
    pub status: StatusCode,
    pub error_type: &'static str,
    pub code: &'static str,
    pub message: String,
}

impl ProtocolError {
    pub fn bad_request(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code,
            message: message.into(),
        }
    }

    pub fn bad_gateway(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            error_type: "api_error",
            code,
            message: message.into(),
        }
    }
}

/// Maps HTTP status & error metadata into the native wire error format for each protocol.
pub fn format_protocol_error_response(
    protocol: FrontendProtocol,
    status: StatusCode,
    req_id: &str,
    err_type: &str,
    code: &str,
    message: &str,
    extra_headers: &[(&'static str, String)],
) -> Response {
    let payload = match protocol {
        FrontendProtocol::AnthropicMessages => {
            let anthropic_type = map_status_to_anthropic_error_type(status, err_type);
            json!({
                "type": "error",
                "error": {
                    "type": anthropic_type,
                    "message": message,
                }
            })
        }
        FrontendProtocol::OpenAiChat
        | FrontendProtocol::OpenAiCompletions
        | FrontendProtocol::OpenAiResponses => {
            json!({
                "error": {
                    "message": message,
                    "type": err_type,
                    "code": code,
                }
            })
        }
    };

    let mut resp = Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("x-request-id", req_id);
    for (k, v) in extra_headers {
        resp = resp.header(*k, v.as_str());
    }
    resp.body(Body::from(payload.to_string()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

pub fn map_status_to_anthropic_error_type(status: StatusCode, fallback: &str) -> &'static str {
    match status.as_u16() {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        502 | 503 | 504 | 529 => "overloaded_error",
        500..=599 => "api_error",
        _ => match fallback {
            "invalid_request_error" => "invalid_request_error",
            "authentication_error" => "authentication_error",
            "permission_error" => "permission_error",
            "rate_limit_error" => "rate_limit_error",
            _ => "api_error",
        },
    }
}

/// Byte-safe SSE line splitter that buffers raw bytes until `\n` (0x0A) so multi-byte
/// UTF-8 sequences split across arbitrary TCP chunk boundaries are NEVER corrupted.
#[derive(Debug, Default)]
pub struct Utf8SseLineBuffer {
    buf: Vec<u8>,
}

impl Utf8SseLineBuffer {
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(chunk);
        let mut lines = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut raw: Vec<u8> = self.buf.drain(..=pos).collect();
            // Strip trailing '\n' and optional '\r'
            if raw.last() == Some(&b'\n') {
                raw.pop();
            }
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
            let line = String::from_utf8(raw)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
            lines.push(line);
        }
        lines
    }

    pub fn flush(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let mut raw = std::mem::take(&mut self.buf);
        if raw.last() == Some(&b'\r') {
            raw.pop();
        }
        Some(
            String::from_utf8(raw)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_safe_sse_buffer_handles_one_byte_splits_of_multibyte_utf8() {
        let mut lb = Utf8SseLineBuffer::default();
        let src = "data: {\"text\":\"你好世界🚀\"}\n\n".as_bytes();
        let mut out = Vec::new();
        for b in src {
            out.extend(lb.push_bytes(&[*b]));
        }
        assert_eq!(out, vec!["data: {\"text\":\"你好世界🚀\"}", ""]);
    }
}
