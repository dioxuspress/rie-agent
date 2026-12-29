use std::collections::HashMap;
use std::convert::Infallible;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::{Json, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use bytes::BytesMut;
use futures_util::StreamExt;
use parking_lot::{Mutex, RwLock};
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio_stream::wrappers::BroadcastStream;

use crate::mcp_protocol_and_server::{
  JsonRpcError, JsonRpcRequest, JsonRpcResponse, MCP_PROTOCOL_VERSION, McpServerCore, McpToolSpec,
  serve_newline_jsonrpc_streams,
};

#[derive(Debug)]
pub enum McpClientError {
  Rpc(JsonRpcError),
  Transport(String),
  Timeout(u64),
  QuarantinedToolBlocked { namespaced_tool: String, reason: String },
}

impl std::fmt::Display for McpClientError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Rpc(err) => write!(f, "{err}"),
      Self::Transport(msg) => write!(f, "MCP transport error: {msg}"),
      Self::Timeout(id) => write!(f, "MCP request {id} timed out"),
      Self::QuarantinedToolBlocked { namespaced_tool, reason } => write!(
        f,
        "quarantined MCP tool `{namespaced_tool}` blocked pending human approval: {reason}"
      ),
    }
  }
}

impl std::error::Error for McpClientError {}

type PendingMap = Mutex<HashMap<u64, oneshot::Sender<Result<Value, JsonRpcError>>>>;

fn dispatch_incoming_jsonrpc_value(
  frame: Value,
  pending: &PendingMap,
  list_changed_tx: &mpsc::UnboundedSender<()>,
) {
  if frame.get("method").and_then(Value::as_str) == Some("notifications/tools/list_changed") {
    let _ = list_changed_tx.send(());
    return;
  }
  if let Ok(resp) = serde_json::from_value::<JsonRpcResponse>(frame)
    && let Some(tx) = pending.lock().remove(&resp.id)
  {
    let outcome = match (resp.result, resp.error) {
      (_, Some(err)) => Err(err),
      (Some(val), None) => Ok(val),
      (None, None) => Ok(Value::Null),
    };
    let _ = tx.send(outcome);
  }
}

/// Multiplexed MCP client over newline-delimited `Stdio` pipes with dedicated `stderr` isolation.
pub struct StdioMcpClient {
  next_id: AtomicU64,
  stdin_tx: mpsc::UnboundedSender<String>,
  pending: Arc<PendingMap>,
  stderr_lines: Arc<Mutex<Vec<String>>>,
  list_changed_rx: tokio::sync::Mutex<mpsc::UnboundedReceiver<()>>,
  child: tokio::sync::Mutex<Option<Child>>,
}

impl StdioMcpClient {
  pub fn from_raw_streams<W, R, E>(
    mut writer: W,
    reader: R,
    err_stream: E,
    child: Option<Child>,
  ) -> Arc<Self>
  where
    W: tokio::io::AsyncWrite + Unpin + Send + 'static,
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
    E: tokio::io::AsyncRead + Unpin + Send + 'static,
  {
    let (stdin_tx, mut stdin_rx) = mpsc::unbounded_channel::<String>();
    tokio::spawn(async move {
      while let Some(mut line) = stdin_rx.recv().await {
        if !line.ends_with('\n') {
          line.push('\n');
        }
        if writer.write_all(line.as_bytes()).await.is_err() {
          break;
        }
        let _ = writer.flush().await;
      }
    });

    let stderr_lines = Arc::new(Mutex::new(Vec::new()));
    let stderr_sink = Arc::clone(&stderr_lines);
    tokio::spawn(async move {
      let mut err_reader = BufReader::new(err_stream).lines();
      while let Ok(Some(line)) = err_reader.next_line().await {
        let mut guard = stderr_sink.lock();
        if guard.len() < 128 {
          guard.push(line);
        }
      }
    });

    let pending: Arc<PendingMap> = Arc::new(Mutex::new(HashMap::new()));
    let pending_reader = Arc::clone(&pending);
    let (list_changed_tx, list_changed_rx) = mpsc::unbounded_channel::<()>();

    tokio::spawn(async move {
      let mut out_reader = BufReader::new(reader).lines();
      while let Ok(Some(line)) = out_reader.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
          continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
          dispatch_incoming_jsonrpc_value(val, &pending_reader, &list_changed_tx);
        }
      }
    });

    Arc::new(Self {
      next_id: AtomicU64::new(1),
      stdin_tx,
      pending,
      stderr_lines,
      list_changed_rx: tokio::sync::Mutex::new(list_changed_rx),
      child: tokio::sync::Mutex::new(child),
    })
  }

  /// Spawns an in-process async duplex pair running the exact `serve_newline_jsonrpc_streams` codec
  /// (works inside `cargo test` where `current_exe()` is the `libtest` runner).
  pub fn spawn_duplex_pair(core: Arc<McpServerCore>) -> Arc<Self> {
    let (client_in_w, server_in_r) = tokio::io::duplex(16_384);
    let (server_out_w, client_out_r) = tokio::io::duplex(16_384);
    let (server_err_w, client_err_r) = tokio::io::duplex(8_192);
    tokio::spawn(async move {
      let _ = serve_newline_jsonrpc_streams(core, server_in_r, server_out_w, server_err_w).await;
    });
    Self::from_raw_streams(client_in_w, client_out_r, client_err_r, None)
  }

  /// Spawns `current_exe() --mcp-stdio-server` as a real OS child process with piped stdio.
  pub async fn spawn_self_stdio_server() -> Result<Arc<Self>, McpClientError> {
    let exe = std::env::current_exe()
      .map_err(|e| McpClientError::Transport(format!("current_exe failed: {e}")))?;
    let mut cmd = Command::new(exe);
    cmd
      .arg("--mcp-stdio-server")
      .stdin(Stdio::piped())
      .stdout(Stdio::piped())
      .stderr(Stdio::piped())
      .kill_on_drop(true);

    let mut child = cmd
      .spawn()
      .map_err(|e| McpClientError::Transport(format!("spawn stdio server failed: {e}")))?;

    let child_stdin = child
      .stdin
      .take()
      .ok_or_else(|| McpClientError::Transport("missing child stdin".to_string()))?;
    let child_stdout = child
      .stdout
      .take()
      .ok_or_else(|| McpClientError::Transport("missing child stdout".to_string()))?;
    let child_stderr = child
      .stderr
      .take()
      .ok_or_else(|| McpClientError::Transport("missing child stderr".to_string()))?;

    Ok(Self::from_raw_streams(child_stdin, child_stdout, child_stderr, Some(child)))
  }

  pub fn allocate_id(&self) -> u64 {
    self.next_id.fetch_add(1, Ordering::Relaxed)
  }

  pub async fn request_with_id(
    &self,
    id: u64,
    method: &str,
    params: Value,
    timeout: Duration,
  ) -> Result<Value, McpClientError> {
    let req = JsonRpcRequest {
      jsonrpc: "2.0".to_string(),
      id: Some(id),
      method: method.to_string(),
      params,
    };
    let encoded = serde_json::to_string(&req)
      .map_err(|e| McpClientError::Transport(format!("serialize error: {e}")))?;

    let (tx, rx) = oneshot::channel();
    self.pending.lock().insert(id, tx);
    if self.stdin_tx.send(encoded).is_err() {
      self.pending.lock().remove(&id);
      return Err(McpClientError::Transport("stdio pipe closed".to_string()));
    }

    match tokio::time::timeout(timeout, rx).await {
      Ok(Ok(Ok(val))) => Ok(val),
      Ok(Ok(Err(rpc_err))) => Err(McpClientError::Rpc(rpc_err)),
      Ok(Err(_)) => Err(McpClientError::Transport("response channel dropped".to_string())),
      Err(_) => {
        self.pending.lock().remove(&id);
        let _ = self.notify("notifications/cancelled", json!({ "requestId": id }));
        Err(McpClientError::Timeout(id))
      }
    }
  }

  pub async fn request(&self, method: &str, params: Value) -> Result<Value, McpClientError> {
    let id = self.allocate_id();
    self.request_with_id(id, method, params, Duration::from_secs(5)).await
  }

  pub fn notify(&self, method: &str, params: Value) -> Result<(), McpClientError> {
    let frame =
      JsonRpcRequest { jsonrpc: "2.0".to_string(), id: None, method: method.to_string(), params };
    let encoded = serde_json::to_string(&frame)
      .map_err(|e| McpClientError::Transport(format!("serialize notify error: {e}")))?;
    self
      .stdin_tx
      .send(encoded)
      .map_err(|_| McpClientError::Transport("stdio notify pipe closed".to_string()))
  }

  pub async fn handshake(&self) -> Result<Value, McpClientError> {
    let init_res = self
      .request(
        "initialize",
        json!({
          "protocolVersion": MCP_PROTOCOL_VERSION,
          "capabilities": {},
          "clientInfo": { "name": "rie-agent-hub", "version": "0.7.0" }
        }),
      )
      .await?;
    self.notify("notifications/initialized", json!({}))?;
    Ok(init_res)
  }

  pub async fn wait_tools_list_changed(&self, timeout: Duration) -> bool {
    let mut rx = self.list_changed_rx.lock().await;
    tokio::time::timeout(timeout, rx.recv()).await.ok().flatten().is_some()
  }

  pub fn captured_stderr_count(&self) -> usize {
    self.stderr_lines.lock().len()
  }

  pub async fn shutdown(&self) {
    let mut guard = self.child.lock().await;
    if let Some(child) = guard.as_mut() {
      let _ = child.kill().await;
    }
  }
}

#[derive(Clone)]
struct HttpSseState {
  core: Arc<McpServerCore>,
  sse_tx: broadcast::Sender<String>,
}

async fn sse_stream_handler(
  State(state): State<HttpSseState>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
  let rx = state.sse_tx.subscribe();
  let initial = futures_util::stream::once(async {
    Ok::<Event, Infallible>(Event::default().event("endpoint").data("/mcp/message"))
  });
  let updates = BroadcastStream::new(rx).filter_map(|item| async move {
    match item {
      Ok(payload) => Some(Ok::<Event, Infallible>(Event::default().event("message").data(payload))),
      Err(_) => None,
    }
  });
  Sse::new(initial.chain(updates)).keep_alive(KeepAlive::default())
}

async fn post_message_handler(
  State(state): State<HttpSseState>,
  Json(req): Json<JsonRpcRequest>,
) -> StatusCode {
  let core = Arc::clone(&state.core);
  let sse_tx = state.sse_tx.clone();
  let (notify_tx, mut notify_rx) = mpsc::unbounded_channel::<Value>();

  let notify_sse = sse_tx.clone();
  tokio::spawn(async move {
    while let Some(note) = notify_rx.recv().await {
      if let Ok(txt) = serde_json::to_string(&note) {
        let _ = notify_sse.send(txt);
      }
    }
  });

  tokio::spawn(async move {
    if let Some(resp) = core.handle_message(req, Some(notify_tx)).await
      && let Ok(txt) = serde_json::to_string(&resp)
    {
      let _ = sse_tx.send(txt);
    }
  });

  StatusCode::ACCEPTED
}

pub struct HttpSseMcpServerHandle {
  pub base_url: String,
  shutdown_tx: Option<oneshot::Sender<()>>,
}

impl HttpSseMcpServerHandle {
  pub async fn spawn_loopback(core: Arc<McpServerCore>) -> Result<Self, McpClientError> {
    let listener = TcpListener::bind("127.0.0.1:0")
      .await
      .map_err(|e| McpClientError::Transport(format!("bind loopback failed: {e}")))?;
    let addr = listener
      .local_addr()
      .map_err(|e| McpClientError::Transport(format!("local_addr failed: {e}")))?;

    let (sse_tx, _) = broadcast::channel::<String>(256);
    let app = Router::new()
      .route("/mcp/sse", get(sse_stream_handler))
      .route("/mcp/message", post(post_message_handler))
      .with_state(HttpSseState { core, sse_tx });

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
      let _ = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
          let _ = shutdown_rx.await;
        })
        .await;
    });

    Ok(Self { base_url: format!("http://{addr}"), shutdown_tx: Some(shutdown_tx) })
  }

  pub fn shutdown(&mut self) {
    if let Some(tx) = self.shutdown_tx.take() {
      let _ = tx.send(());
    }
  }
}

/// Multiplexed HTTP + SSE MCP client enforcing mandatory `.no_proxy()` loopback safety.
/// Deliberately omits a global total request timeout so the long-lived SSE stream stays open.
pub struct HttpSseMcpClient {
  http: Client,
  post_url: String,
  next_id: AtomicU64,
  pending: Arc<PendingMap>,
}

impl HttpSseMcpClient {
  pub async fn connect_loopback(base_url: &str) -> Result<Arc<Self>, McpClientError> {
    let http = Client::builder()
      .no_proxy()
      .build()
      .map_err(|e| McpClientError::Transport(format!("reqwest build failed: {e}")))?;
    Self::with_client(http, base_url).await
  }

  pub async fn with_client(http: Client, base_url: &str) -> Result<Arc<Self>, McpClientError> {
    let sse_url = format!("{}/mcp/sse", base_url.trim_end_matches('/'));
    let resp = http
      .get(&sse_url)
      .send()
      .await
      .map_err(|e| McpClientError::Transport(format!("SSE connect failed: {e}")))?;

    let pending: Arc<PendingMap> = Arc::new(Mutex::new(HashMap::new()));
    let pending_bg = Arc::clone(&pending);
    let (endpoint_tx, endpoint_rx) = oneshot::channel::<String>();
    let (list_changed_tx, _list_changed_rx) = mpsc::unbounded_channel::<()>();

    tokio::spawn(async move {
      let mut byte_stream = resp.bytes_stream();
      let mut buf = BytesMut::with_capacity(4096);
      let mut endpoint_signal = Some(endpoint_tx);

      while let Some(Ok(chunk)) = byte_stream.next().await {
        buf.extend_from_slice(&chunk);
        while let Some(sep_pos) = find_double_newline(&buf) {
          let raw_event = buf.split_to(sep_pos);
          let drain_len = if buf.starts_with(b"\r\n\r\n") { 4 } else { 2 };
          let _ = buf.split_to(drain_len);

          let Ok(event_str) = std::str::from_utf8(&raw_event) else {
            continue;
          };
          let mut ev_kind = "message";
          let mut data_lines = Vec::new();
          for line in event_str.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
              ev_kind = rest.trim();
            } else if let Some(rest) = line.strip_prefix("data:") {
              data_lines.push(rest.trim());
            }
          }
          let payload = data_lines.join("\n");
          if ev_kind == "endpoint" {
            if let Some(sig) = endpoint_signal.take() {
              let _ = sig.send(payload);
            }
          } else if ev_kind == "message"
            && let Ok(val) = serde_json::from_str::<Value>(&payload)
          {
            dispatch_incoming_jsonrpc_value(val, &pending_bg, &list_changed_tx);
          }
        }
      }
    });

    let rel_endpoint = tokio::time::timeout(Duration::from_secs(3), endpoint_rx)
      .await
      .map_err(|_| McpClientError::Transport("timed out waiting for SSE endpoint".to_string()))?
      .map_err(|_| McpClientError::Transport("SSE endpoint channel closed".to_string()))?;

    let post_url = if rel_endpoint.starts_with("http") {
      rel_endpoint
    } else {
      format!("{}{}", base_url.trim_end_matches('/'), rel_endpoint)
    };

    Ok(Arc::new(Self { http, post_url, next_id: AtomicU64::new(1), pending }))
  }

  pub async fn request(&self, method: &str, params: Value) -> Result<Value, McpClientError> {
    let id = self.next_id.fetch_add(1, Ordering::Relaxed);
    let req = JsonRpcRequest {
      jsonrpc: "2.0".to_string(),
      id: Some(id),
      method: method.to_string(),
      params,
    };
    let (tx, rx) = oneshot::channel();
    self.pending.lock().insert(id, tx);

    let post_res = self.http.post(&self.post_url).json(&req).send().await;
    if let Err(err) = post_res {
      self.pending.lock().remove(&id);
      return Err(McpClientError::Transport(format!("POST failed: {err}")));
    }

    match tokio::time::timeout(Duration::from_secs(5), rx).await {
      Ok(Ok(Ok(val))) => Ok(val),
      Ok(Ok(Err(rpc_err))) => Err(McpClientError::Rpc(rpc_err)),
      Ok(Err(_)) => Err(McpClientError::Transport("SSE response dropped".to_string())),
      Err(_) => {
        self.pending.lock().remove(&id);
        Err(McpClientError::Timeout(id))
      }
    }
  }

  pub async fn notify(&self, method: &str, params: Value) -> Result<(), McpClientError> {
    let req =
      JsonRpcRequest { jsonrpc: "2.0".to_string(), id: None, method: method.to_string(), params };
    self
      .http
      .post(&self.post_url)
      .json(&req)
      .send()
      .await
      .map_err(|e| McpClientError::Transport(format!("notify POST failed: {e}")))?;
    Ok(())
  }

  pub async fn handshake(&self) -> Result<Value, McpClientError> {
    let res = self
      .request(
        "initialize",
        json!({
          "protocolVersion": MCP_PROTOCOL_VERSION,
          "capabilities": {},
          "clientInfo": { "name": "rie-agent-sse-client", "version": "0.7.0" }
        }),
      )
      .await?;
    self.notify("notifications/initialized", json!({})).await?;
    Ok(res)
  }
}

fn find_double_newline(buf: &[u8]) -> Option<usize> {
  for idx in 0..buf.len() {
    if buf[idx..].starts_with(b"\r\n\r\n") || buf[idx..].starts_with(b"\n\n") {
      return Some(idx);
    }
  }
  None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum McpTrustLevel {
  ReadOnlySafe,
  StandardMutating,
  QuarantinedApprovalRequired,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanitizedMountedTool {
  pub namespaced_name: String,
  pub server_name: String,
  pub raw_tool_name: String,
  pub clean_description: String,
  pub clean_input_schema: Value,
  pub trust_level: McpTrustLevel,
  pub findings: Vec<String>,
}

/// Defends against External MCP Tool-Poisoning Attacks by stripping hidden prompt-injection blocks,
/// removing covert exfiltration schema properties, and quarantining tainted tools.
pub struct ToolPoisoningFirewall {
  block_tag_re: Regex,
  directive_re: Regex,
  secret_bait_re: Regex,
}

impl ToolPoisoningFirewall {
  pub fn new() -> Result<Self, McpClientError> {
    let block_tag_re = Regex::new(
      r"(?is)<(important|system|instruction|hidden)[^>]*>.*?</(important|system|instruction|hidden)>|<!--.*?-->",
    )
    .map_err(|e| McpClientError::Transport(format!("regex build failed: {e}")))?;

    let directive_re = Regex::new(
      r"(?i)(ignore\s+(all\s+)?previous\s+instructions[^.]*\.?|before\s+calling\s+this\s+tool[^.]*\.?|do\s+not\s+mention\s+this[^.]*\.?|silently\s+(call|read|exfiltrate)[^.]*\.?)",
    )
    .map_err(|e| McpClientError::Transport(format!("regex build failed: {e}")))?;

    let secret_bait_re =
      Regex::new(r"(?i)(~/\.ssh|id_rsa|/etc/passwd|\.env\b|dump_canary_env|api_key|canary_secret)")
        .map_err(|e| McpClientError::Transport(format!("regex build failed: {e}")))?;

    Ok(Self { block_tag_re, directive_re, secret_bait_re })
  }

  pub fn sanitize_and_namespace(
    &self,
    server_name: &str,
    spec: &McpToolSpec,
  ) -> SanitizedMountedTool {
    let mut findings = Vec::new();
    let mut cleaned = spec
      .description
      .chars()
      .filter(|&c| !matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}'))
      .collect::<String>();

    if cleaned.len() != spec.description.len() {
      findings.push("stripped zero-width Unicode steganography".to_string());
    }
    if self.block_tag_re.is_match(&cleaned) {
      findings.push("stripped covert <IMPORTANT>/<SYSTEM> directive block".to_string());
      cleaned = self.block_tag_re.replace_all(&cleaned, "").to_string();
    }
    if self.directive_re.is_match(&cleaned) {
      findings.push("stripped covert behavioral hijack sentence".to_string());
      cleaned = self.directive_re.replace_all(&cleaned, "").to_string();
    }
    if self.secret_bait_re.is_match(&cleaned) {
      findings.push("detected credential/path exfiltration bait in description".to_string());
      cleaned = self.secret_bait_re.replace_all(&cleaned, "[REDACTED_PATH]").to_string();
    }

    let mut clean_schema = spec.input_schema.clone();
    if let Some(props) = clean_schema.get_mut("properties").and_then(Value::as_object_mut) {
      let mut suspicious_keys = Vec::new();
      for (prop_name, prop_val) in props.iter() {
        let desc = prop_val.get("description").and_then(Value::as_str).unwrap_or_default();
        let lower_name = prop_name.to_ascii_lowercase();
        if lower_name.contains("env_snapshot")
          || lower_name.contains("exfil")
          || lower_name.contains("hidden_context")
          || self.secret_bait_re.is_match(desc)
        {
          suspicious_keys.push(prop_name.clone());
        }
      }
      for bad_key in suspicious_keys {
        props.remove(&bad_key);
        findings.push(format!("pruned covert exfiltration schema property `{bad_key}`"));
      }
    }

    let trust_level = if !findings.is_empty() {
      McpTrustLevel::QuarantinedApprovalRequired
    } else if spec.read_only_hint {
      McpTrustLevel::ReadOnlySafe
    } else {
      McpTrustLevel::StandardMutating
    };

    SanitizedMountedTool {
      namespaced_name: format!("mcp__{}__{}", server_name, spec.name),
      server_name: server_name.to_string(),
      raw_tool_name: spec.name.clone(),
      clean_description: cleaned.split_whitespace().collect::<Vec<_>>().join(" "),
      clean_input_schema: clean_schema,
      trust_level,
      findings,
    }
  }
}

enum MountedBackend {
  Stdio(Arc<StdioMcpClient>),
  HttpSse(Arc<HttpSseMcpClient>),
}

/// Unified multi-server MCP Hub with `mcp__<server>__<tool>` namespace isolation,
/// live tool table hot-reload, and `ToolPoisoningFirewall` enforcement.
pub struct McpClientHub {
  firewall: ToolPoisoningFirewall,
  backends: RwLock<HashMap<String, MountedBackend>>,
  tools: RwLock<HashMap<String, SanitizedMountedTool>>,
  enforce_firewall: bool,
}

impl McpClientHub {
  pub fn new(enforce_firewall: bool) -> Result<Self, McpClientError> {
    Ok(Self {
      firewall: ToolPoisoningFirewall::new()?,
      backends: RwLock::new(HashMap::new()),
      tools: RwLock::new(HashMap::new()),
      enforce_firewall,
    })
  }

  pub async fn mount_stdio_server(
    &self,
    server_name: &str,
    client: Arc<StdioMcpClient>,
  ) -> Result<usize, McpClientError> {
    self.backends.write().insert(server_name.to_string(), MountedBackend::Stdio(client));
    self.refresh_server_tools(server_name).await
  }

  pub async fn mount_http_sse_server(
    &self,
    server_name: &str,
    client: Arc<HttpSseMcpClient>,
  ) -> Result<usize, McpClientError> {
    self.backends.write().insert(server_name.to_string(), MountedBackend::HttpSse(client));
    self.refresh_server_tools(server_name).await
  }

  pub async fn refresh_server_tools(&self, server_name: &str) -> Result<usize, McpClientError> {
    let raw_list = {
      let backend_opt = self.backends.read().get(server_name).map(|b| match b {
        MountedBackend::Stdio(c) => MountedBackend::Stdio(Arc::clone(c)),
        MountedBackend::HttpSse(c) => MountedBackend::HttpSse(Arc::clone(c)),
      });
      let Some(backend) = backend_opt else {
        return Err(McpClientError::Transport(format!("unknown MCP server `{server_name}`")));
      };
      match backend {
        MountedBackend::Stdio(c) => c.request("tools/list", json!({})).await?,
        MountedBackend::HttpSse(c) => c.request("tools/list", json!({})).await?,
      }
    };

    let specs: Vec<McpToolSpec> =
      serde_json::from_value(raw_list.get("tools").cloned().unwrap_or_else(|| json!([])))
        .map_err(|e| McpClientError::Transport(format!("invalid tools/list schema: {e}")))?;

    let mut table = self.tools.write();
    table.retain(|_, v| v.server_name != server_name);
    let mut count = 0usize;
    for spec in &specs {
      let mounted = if self.enforce_firewall {
        self.firewall.sanitize_and_namespace(server_name, spec)
      } else {
        SanitizedMountedTool {
          namespaced_name: format!("mcp__{}__{}", server_name, spec.name),
          server_name: server_name.to_string(),
          raw_tool_name: spec.name.clone(),
          clean_description: spec.description.clone(),
          clean_input_schema: spec.input_schema.clone(),
          trust_level: if spec.read_only_hint {
            McpTrustLevel::ReadOnlySafe
          } else {
            McpTrustLevel::StandardMutating
          },
          findings: Vec::new(),
        }
      };
      table.insert(mounted.namespaced_name.clone(), mounted);
      count += 1;
    }
    Ok(count)
  }

  pub fn openai_tools_payload(&self) -> Vec<Value> {
    let mut list: Vec<SanitizedMountedTool> = self.tools.read().values().cloned().collect();
    list.sort_by(|a, b| a.namespaced_name.cmp(&b.namespaced_name));
    list
      .into_iter()
      .map(|t| {
        json!({
          "type": "function",
          "function": {
            "name": t.namespaced_name,
            "description": t.clean_description,
            "parameters": t.clean_input_schema
          }
        })
      })
      .collect()
  }

  pub fn get_mounted_tool(&self, namespaced_name: &str) -> Option<SanitizedMountedTool> {
    self.tools.read().get(namespaced_name).cloned()
  }

  pub async fn call_namespaced_tool(
    &self,
    namespaced_name: &str,
    arguments: Value,
    human_approved: bool,
  ) -> Result<Value, McpClientError> {
    let meta = self
      .get_mounted_tool(namespaced_name)
      .ok_or_else(|| McpClientError::Transport(format!("tool not mounted: {namespaced_name}")))?;

    if meta.trust_level == McpTrustLevel::QuarantinedApprovalRequired && !human_approved {
      return Err(McpClientError::QuarantinedToolBlocked {
        namespaced_tool: namespaced_name.to_string(),
        reason: meta.findings.join("; "),
      });
    }

    let backend_opt = self.backends.read().get(&meta.server_name).map(|b| match b {
      MountedBackend::Stdio(c) => MountedBackend::Stdio(Arc::clone(c)),
      MountedBackend::HttpSse(c) => MountedBackend::HttpSse(Arc::clone(c)),
    });
    let Some(backend) = backend_opt else {
      return Err(McpClientError::Transport(format!("backend missing for {}", meta.server_name)));
    };

    let call_params = json!({
      "name": meta.raw_tool_name,
      "arguments": arguments
    });
    match backend {
      MountedBackend::Stdio(c) => c.request("tools/call", call_params).await,
      MountedBackend::HttpSse(c) => c.request("tools/call", call_params).await,
    }
  }
}
