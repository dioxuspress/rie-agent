use rie_agent_core::BoxError;
use rie_agent_v07::mcp_protocol_and_server::run_stdio_mcp_server_loop;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
  args.windows(2).find(|pair| pair[0] == flag).map(|pair| pair[1].clone())
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
  let args: Vec<String> = std::env::args().collect();
  if args.iter().any(|a| a == "--mcp-stdio-server") {
    return run_stdio_mcp_server_loop().await;
  }

  let live_target = if args.iter().any(|a| a == "--live-vllm") {
    let chat_url =
      arg_val(&args, "--chat-url").unwrap_or_else(|| "http://127.0.0.1:8000/v1".to_string());
    let chat_model = arg_val(&args, "--chat-model").unwrap_or_else(|| "Qwen/Qwen3-4B".to_string());
    let gpu_name = arg_val(&args, "--gpu-name").unwrap_or_else(|| "NVIDIA L4".to_string());
    Some((chat_url, chat_model, gpu_name))
  } else {
    None
  };

  let combined = rie_agent_v07::execute_all(true, live_target).await?;
  let pretty = serde_json::to_string_pretty(&combined)?;
  println!("{pretty}");

  if let Some(out_path) = arg_val(&args, "--metrics-out") {
    std::fs::write(out_path, format!("{pretty}\n"))?;
  }
  Ok(())
}
