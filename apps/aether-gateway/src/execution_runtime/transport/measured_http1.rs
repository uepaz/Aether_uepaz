//! The default streaming transport uses HTTP/1. A checked-out HTTP/1 connection has
//! one writer, so its successful flush can be attributed to the body that armed it.
use super::*;
use crate::request_diagnostics::HttpUpload;
use http_body::{Body, Frame, SizeHint};
use hyper::rt::{Read, ReadBufCursor, Write};
use hyper_util::client::legacy::connect::{
    capture_connection, CaptureConnection, Connected, Connection,
};
use std::{convert::Infallible, io};
use tower::Service;

type Https = hyper_rustls::HttpsConnector<HttpConnector<ExecutionSafeHyperDnsResolver>>;
type Io = <Https as Service<http::Uri>>::Response;
pub(super) type Client = HyperLegacyClient<Connector, UploadBody>;

#[derive(Clone, Default)]
struct FlushSlot(Arc<StdMutex<Option<Arc<HttpUpload>>>>);

#[derive(Clone)]
pub(super) struct Connector {
    inner: Https,
    connect_timeout: Option<Duration>,
}

pub(super) struct ConnectionIo<T> {
    inner: T,
    slot: FlushSlot,
}

impl Service<http::Uri> for Connector {
    type Response = ConnectionIo<Io>;
    type Error = <Https as Service<http::Uri>>::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, uri: http::Uri) -> Self::Future {
        let connecting = self.inner.call(uri);
        let timeout = self.connect_timeout;
        Box::pin(async move {
            let inner = match timeout {
                Some(limit) => tokio::time::timeout(limit, connecting)
                    .await
                    .map_err(|_| {
                        io::Error::new(io::ErrorKind::TimedOut, "upstream connect timed out")
                    })??,
                None => connecting.await?,
            };
            Ok(ConnectionIo {
                inner,
                slot: FlushSlot::default(),
            })
        })
    }
}

impl<T: Connection> Connection for ConnectionIo<T> {
    fn connected(&self) -> Connected {
        self.inner.connected().extra(self.slot.clone())
    }
}

impl<T: Read + Unpin> Read for ConnectionIo<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<T: Write + Unpin> Write for ConnectionIo<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }
    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        std::task::ready!(Pin::new(&mut self.inner).poll_flush(cx))?;
        let upload = self.slot.0.lock().expect("HTTP/1 upload slot").take();
        if let Some(upload) = upload {
            upload.flushed();
        }
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

pub(super) struct UploadBody {
    body: Full<Bytes>,
    connection: CaptureConnection,
    upload: Arc<HttpUpload>,
}

impl Body for UploadBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        Pin::new(&mut self.body).poll_frame(cx)
    }
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
    fn is_end_stream(&self) -> bool {
        let end = self.body.is_end_stream();
        if end {
            // The HTTP/1 writer checks end-of-body before encoding the last frame (or
            // the head for an empty body). Arm only that connection's next full flush.
            if let Some(conn) = self.connection.connection_metadata().as_ref() {
                let mut ext = http::Extensions::new();
                conn.get_extras(&mut ext);
                if let Some(slot) = ext.get::<FlushSlot>() {
                    *slot.0.lock().expect("HTTP/1 upload slot") = Some(Arc::clone(&self.upload));
                }
            }
        }
        end
    }
}

pub(super) fn client(key: &DirectReqwestClientCacheKey) -> Client {
    // Share the existing pool partition, eviction and shard selection policy.
    let cell = DIRECT_REQWEST_CLIENT_CACHE
        .lock()
        .ok()
        .and_then(|mut cache| {
            let entry = cache.get_mut(key)?;
            let count = entry.len();
            entry.measured_http1.resize_with(count, Default::default);
            let index = entry.next_measured_http1 % count;
            entry.next_measured_http1 = entry.next_measured_http1.wrapping_add(1);
            Some(Arc::clone(&entry.measured_http1[index]))
        })
        .unwrap_or_default();
    cell.get_or_init(|| {
        let mut tcp = HttpConnector::new_with_resolver(ExecutionSafeHyperDnsResolver);
        tcp.enforce_http(false);
        tcp.set_nodelay(true);
        tcp.set_connect_timeout(key.connect_timeout_ms.map(Duration::from_millis));
        let _ = rustls::crypto::ring::default_provider().install_default();
        let https = Https::from((tcp, Arc::new(build_best_effort_transport_tls_config(true))));
        HyperLegacyClient::builder(TokioExecutor::new())
            .pool_timer(TokioTimer::new())
            .pool_idle_timeout(Duration::from_millis(upstream_pool_idle_timeout_ms()))
            .pool_max_idle_per_host(direct_reqwest_pool_max_idle_per_host())
            .build(Connector {
                inner: https,
                connect_timeout: key.connect_timeout_ms.map(Duration::from_millis),
            })
    })
    .clone()
}

pub(super) async fn send(
    client: Client,
    method: http::Method,
    url: &str,
    mut headers: HeaderMap,
    body: Vec<u8>,
    upload: Arc<HttpUpload>,
    timeout: Option<Duration>,
) -> Result<hyper::Response<HyperIncomingBody>, ExecutionRuntimeTransportError> {
    let url = validate_execution_upstream_url(url)?;
    let mut request = http::Request::builder()
        .method(method)
        .uri(url.as_str())
        .body(())
        .map_err(|e| ExecutionRuntimeTransportError::UpstreamRequest(e.to_string()))?;
    headers
        .entry(http::header::ACCEPT)
        .or_insert(HeaderValue::from_static("*/*"));
    *request.headers_mut() = headers;
    let connection = capture_connection(&mut request);
    let sending = client.request(request.map(|_| UploadBody {
        body: Full::new(Bytes::from(body)),
        connection,
        upload,
    }));
    let response = match timeout {
        Some(limit) => tokio::time::timeout(limit, sending).await.map_err(|_| {
            ExecutionRuntimeTransportError::UpstreamRequest(stream_first_byte_timeout_message(
                limit,
            ))
        })?,
        None => sending.await,
    };
    response
        .map_err(|e| ExecutionRuntimeTransportError::UpstreamRequest(format_hyper_error_chain(&e)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn pooled_connection_attributes_empty_and_nonempty_uploads_before_response_headers() {
        use axum::{extract::ConnectInfo, routing::post, Router};
        let listener = crate::test_support::bind_loopback_listener().await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let (received, mut requests) = tokio::sync::mpsc::channel(2);
        let gate = Arc::new(tokio::sync::Notify::new());
        let reply_gate = Arc::clone(&gate);
        let app = Router::new().route(
            "/",
            post(
                move |ConnectInfo(peer): ConnectInfo<SocketAddr>, body: Bytes| {
                    let received = received.clone();
                    let gate = Arc::clone(&reply_gate);
                    async move {
                        received.send((peer, body.len())).await.unwrap();
                        gate.notified().await;
                        "ok"
                    }
                },
            ),
        );
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .unwrap();
        });
        let controls = ExecutionTransportControls {
            http1_only: true,
            ..Default::default()
        };
        let key = direct_reqwest_client_cache_key(&url, "test", None, None, None, controls);
        build_client(&url, "test", None, None, None, controls).unwrap();
        let pooled = client(&key);
        crate::request_diagnostics::scope_request_diagnostics(async {
            crate::request_diagnostics::record_request_accepted_at(Instant::now());
            let diagnostics = crate::request_diagnostics::current_request_diagnostics().unwrap();
            diagnostics.set_http_timing_publisher(|_| {});
            let mut previous = None;
            for size in [0, 4096] {
                let upload = diagnostics
                    .start_http_forward(Instant::now(), true)
                    .unwrap();
                let signal = Arc::clone(&upload);
                let (url, pooled) = (url.clone(), pooled.clone());
                let task = tokio::spawn(async move {
                    send(
                        pooled,
                        http::Method::POST,
                        &url,
                        HeaderMap::new(),
                        vec![0; size],
                        signal,
                        None,
                    )
                    .await
                    .unwrap()
                });
                let (peer, len) = tokio::time::timeout(Duration::from_secs(3), requests.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(len, size);
                if let Some(prior) = previous {
                    assert_eq!(peer, prior);
                }
                previous = Some(peer);
                tokio::time::timeout(Duration::from_secs(3), async {
                    while upload.sent_at().is_none() {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("mark upload even with response headers withheld");
                gate.notify_one();
                let response = task.await.unwrap();
                assert_eq!(
                    response.into_body().collect().await.unwrap().to_bytes(),
                    "ok"
                );
            }
        })
        .await;
        server.abort();
    }

    #[tokio::test]
    async fn upload_waits_for_local_flush_under_backpressure_and_ignores_failed_writes() {
        crate::request_diagnostics::scope_request_diagnostics(async {
            crate::request_diagnostics::record_request_accepted_at(Instant::now());
            let diagnostics = crate::request_diagnostics::current_request_diagnostics().unwrap();
            diagnostics.set_http_timing_publisher(|_| {});
            for disconnect in [false, true] {
                let upload = diagnostics
                    .start_http_forward(Instant::now(), true)
                    .unwrap();
                let (socket, mut peer) = tokio::io::duplex(32);
                let mut io = TokioIo::new(ConnectionIo {
                    inner: TokioIo::new(tokio::io::BufWriter::with_capacity(4096, socket)),
                    slot: FlushSlot(Arc::new(StdMutex::new(Some(Arc::clone(&upload))))),
                });
                let bytes = [42; 2048];
                io.write_all(&bytes).await.unwrap();
                let flush = tokio::spawn(async move { io.flush().await });
                let mut prefix = [0; 8];
                peer.read_exact(&mut prefix).await.unwrap();
                assert!(
                    upload.sent_at().is_none(),
                    "only part of the body has been written"
                );
                if disconnect {
                    drop(peer);
                    assert!(flush.await.unwrap().is_err());
                    assert!(upload.sent_at().is_none());
                } else {
                    let mut rest = [0; 2040];
                    peer.read_exact(&mut rest).await.unwrap();
                    flush.await.unwrap().unwrap();
                    assert!(upload.sent_at().is_some());
                }
            }
        })
        .await;
    }
}
