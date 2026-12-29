use rie_agent_core::BoxError;
use rie_agent_v09::LiveCh09Config;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
  args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

#[tokio::main]
async fn main() -> Result<(), BoxError> {
  let args: Vec<String> = std::env::args().collect();

  if let Some(w_out) = arg_val(&args, "--dump-canonical-weights") {
    let dump = rie_agent_v09::dump_canonical_weights_json()?;
    std::fs::write(&w_out, dump)?;
    return Ok(());
  }

  if args.iter().any(|a| a == "--live-vllm") {
    let cfg = LiveCh09Config {
      small_url: arg_val(&args, "--small-url")
        .unwrap_or_else(|| "http://127.0.0.1:8001/v1".to_string()),
      small_model: arg_val(&args, "--small-model").unwrap_or_else(|| "Qwen/Qwen3-0.6B".to_string()),
      flagship_url: arg_val(&args, "--flagship-url")
        .unwrap_or_else(|| "http://127.0.0.1:8000/v1".to_string()),
      flagship_model: arg_val(&args, "--flagship-model")
        .unwrap_or_else(|| "Qwen/Qwen3-4B".to_string()),
      pytorch_fixture_path: arg_val(&args, "--pytorch-fixture"),
      hardware_label: arg_val(&args, "--hardware")
        .unwrap_or_else(|| "NVIDIA L4 (24GB)".to_string()),
    };
    let report = rie_agent_v09::run_live_vllm_benchmark(&cfg).await?;
    let pretty = serde_json::to_string_pretty(&report)?;
    if let Some(out_path) = arg_val(&args, "--metrics-out").or_else(|| arg_val(&args, "--out")) {
      std::fs::write(out_path, format!("{pretty}\n"))?;
    }
    println!("{pretty}");
    return Ok(());
  }

  let report = rie_agent_v09::execute_offline().await?;
  let pretty = serde_json::to_string_pretty(&report)?;
  println!("{pretty}");
  if let Some(out_path) = arg_val(&args, "--metrics-out").or_else(|| arg_val(&args, "--out")) {
    std::fs::write(out_path, format!("{pretty}\n"))?;
  }
  Ok(())
}
