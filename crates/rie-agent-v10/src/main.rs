use rie_agent_core::BoxError;
use rie_agent_v10::LiveCh10Config;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
  args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
  let args: Vec<String> = std::env::args().collect();

  if args.iter().any(|a| a == "--live-vllm") {
    let cfg = LiveCh10Config {
      small_url: arg_val(&args, "--small-url")
        .unwrap_or_else(|| "http://127.0.0.1:8001/v1".to_string()),
      small_model: arg_val(&args, "--small-model").unwrap_or_else(|| "Qwen/Qwen3-0.6B".to_string()),
      flagship_url: arg_val(&args, "--flagship-url")
        .unwrap_or_else(|| "http://127.0.0.1:8000/v1".to_string()),
      flagship_model: arg_val(&args, "--flagship-model")
        .unwrap_or_else(|| "Qwen/Qwen3-4B".to_string()),
      hardware_label: arg_val(&args, "--hardware")
        .unwrap_or_else(|| "NVIDIA L4 (24GB)".to_string()),
      trials: arg_val(&args, "--trials").and_then(|s| s.parse().ok()).unwrap_or(5),
    };
    let payload = rie_agent_v10::execute_live(&cfg).await?;
    let pretty = serde_json::to_string_pretty(&payload)?;
    let out_path = arg_val(&args, "--metrics-out")
      .or_else(|| arg_val(&args, "--out"))
      .unwrap_or_else(|| "colab_metrics.json".to_string());
    std::fs::write(out_path, format!("{pretty}\n"))?;
    println!("{pretty}");
    return Ok(());
  }

  let out = rie_agent_v10::execute_offline().await?;
  let pretty = serde_json::to_string_pretty(&out)?;
  println!("{pretty}");
  if let Some(out_path) = arg_val(&args, "--metrics-out").or_else(|| arg_val(&args, "--out")) {
    std::fs::write(out_path, format!("{pretty}\n"))?;
  }
  Ok(())
}
