use rie_agent_core::BoxError;
use rie_agent_v06::LiveVllmMemoryTarget;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
  args.windows(2).find(|pair| pair[0] == flag).map(|pair| pair[1].clone())
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
  let args: Vec<String> = std::env::args().collect();
  let live_target = if args.iter().any(|a| a == "--live-vllm") {
    Some(LiveVllmMemoryTarget {
      embed_url: arg_val(&args, "--embed-url")
        .unwrap_or_else(|| "http://127.0.0.1:8001/v1".to_string()),
      embed_model: arg_val(&args, "--embed-model")
        .unwrap_or_else(|| "Qwen/Qwen3-Embedding-0.6B".to_string()),
      chat_url: arg_val(&args, "--chat-url")
        .unwrap_or_else(|| "http://127.0.0.1:8000/v1".to_string()),
      chat_model: arg_val(&args, "--chat-model").unwrap_or_else(|| "Qwen/Qwen3-4B".to_string()),
      gpu_name: arg_val(&args, "--gpu-name").unwrap_or_else(|| "NVIDIA L4".to_string()),
    })
  } else {
    None
  };

  let combined = rie_agent_v06::execute_all(live_target).await?;
  let pretty = serde_json::to_string_pretty(&combined)?;
  println!("{pretty}");

  if let Some(out_path) = arg_val(&args, "--metrics-out") {
    std::fs::write(out_path, format!("{pretty}\n"))?;
  }
  Ok(())
}
