//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` AWS IMDSv2,
//! OIDC, and Amazon S3 adapters bridging [`MetalHttpClient`] and [`MetalWallClock`]
//! directly to [`cloud_auth_core`] and [`s3_core`].
//!
//! Enables bare-metal Glommio unikernels on AWS EC2 Nitro (or local QEMU /
//! MinIO / RustFS test environments) to fetch EC2 instance-role credentials via
//! IMDSv2 (`PUT /latest/api/token`), read EC2 instance `user-data` cluster seeds,
//! and execute SigV4-signed S3 `PUT`/`GET`/`Range`/`HEAD`/`ListObjectsV2`/
//! multipart/`DeleteObjects` operations over TLS 1.3 with zero Linux kernel.

#![forbid(unsafe_code)]

use alloc::{collections::BTreeMap, format, string::String};
use core::time::Duration;

use cloud_auth_core::{
    AuthClock, AuthHttpClient, AuthHttpRequest, AuthHttpResponse, HttpMethod as AuthHttpMethod,
};
use glommio_metal_runtime::sleep;
pub use s3_core::cloud_auth::{
    AwsTokenRefresher, aws_credentials_reader_to_s3_provider, aws_credentials_to_s3_provider,
};
use s3_core::{ObjectStoreError, S3Clock, S3HttpClient, S3HttpRequest, S3HttpResponse};

use crate::http_client::{HttpClientError, MetalHttpClient, MetalHttpRequest, MetalWallClock};

/// Reactive [`s3_core::S3TokenRefresher`] backed by [`cloud_auth_core::AwsCredentialsClient`]
/// (backwards-compatible alias for [`s3_core::cloud_auth::AwsTokenRefresher`]).
pub type MetalAwsTokenRefresher<H, C = MetalWallClock> = AwsTokenRefresher<H, C>;

impl AuthClock for MetalWallClock {
    #[inline]
    fn monotonic_now(&self) -> Duration {
        MetalWallClock::monotonic_now(self)
    }

    #[inline]
    fn unix_now_secs(&self) -> u64 {
        MetalWallClock::unix_now_secs(self)
    }
}

impl S3Clock for MetalWallClock {
    async fn sleep(&self, duration: Duration) {
        sleep(duration).await;
    }

    #[inline]
    fn unix_now_secs(&self) -> u64 {
        MetalWallClock::unix_now_secs(self)
    }
}

impl AuthHttpClient for MetalHttpClient {
    async fn send(&self, req: AuthHttpRequest) -> Result<AuthHttpResponse, String> {
        let method = match req.method {
            AuthHttpMethod::Get => "GET",
            AuthHttpMethod::Post => "POST",
            AuthHttpMethod::Put => "PUT",
        };
        let resp = MetalHttpClient::send(
            self,
            MetalHttpRequest {
                method: String::from(method),
                url: req.url.clone(),
                headers: req.headers.clone(),
                body: req.body.clone().unwrap_or_default(),
                timeout: req.timeout,
                max_response_bytes: req.max_response_bytes,
            },
        )
        .await
        .map_err(|err| format!("{err}"))?;
        Ok(AuthHttpResponse {
            status: resp.status,
            body: resp.body,
        })
    }
}

impl S3HttpClient for MetalHttpClient {
    async fn send(&self, req: S3HttpRequest) -> Result<S3HttpResponse, ObjectStoreError> {
        let resp = MetalHttpClient::send(
            self,
            MetalHttpRequest {
                method: String::from(req.method.as_str()),
                url: req.url,
                headers: req.headers,
                body: req.body,
                timeout: req.timeout,
                max_response_bytes: req.max_response_bytes,
            },
        )
        .await
        .map_err(map_http_client_error)?;
        Ok(S3HttpResponse {
            status: resp.status,
            headers: resp.headers,
            body: resp.body,
        })
    }
}

/// Converts a [`HttpClientError`] into an [`ObjectStoreError`], preserving
/// transient retry classification for DNS, connect, timeout, and I/O errors.
pub fn map_http_client_error(err: HttpClientError) -> ObjectStoreError {
    match err {
        HttpClientError::InvalidUrl(msg) | HttpClientError::InvalidRequest(msg) => {
            ObjectStoreError::InvalidConfig(msg)
        }
        HttpClientError::ResponseTooLarge(msg) | HttpClientError::MalformedResponse(msg) => {
            ObjectStoreError::CorruptData(msg)
        }
        HttpClientError::Timeout => ObjectStoreError::Transient(String::from("S3 HTTP timeout")),
        HttpClientError::DnsFailed(msg)
        | HttpClientError::ConnectFailed(msg)
        | HttpClientError::Io(msg) => ObjectStoreError::Transient(msg),
        HttpClientError::TlsError(msg) => ObjectStoreError::Io(format!("TLS error: {msg}")),
    }
}

/// Calibrates `clock` from an HTTP response `date` header if present, returning
/// the calibrated Unix epoch seconds.
pub fn calibrate_clock_from_response_date(
    clock: &MetalWallClock,
    headers: &BTreeMap<String, String>,
) -> Option<u64> {
    let date_hdr = headers.get("date")?;
    clock.calibrate_from_http_date(date_hdr)
}
