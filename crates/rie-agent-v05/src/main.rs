use rie_agent_core::{BenchmarkCliArgs, BoxError};

#[tokio::main]
async fn main() -> Result<(), BoxError> {
  let cli = BenchmarkCliArgs::parse_from_env();
  let combined = rie_agent_v05::execute_all(cli.live_target()).await?;
  let pretty = serde_json::to_string_pretty(&combined)?;
  println!("{pretty}");

  if let Some(out_path) = cli.metrics_out {
    std::fs::write(out_path, format!("{pretty}\n"))?;
  }
  if let Some(live) = &combined.live_l4_vllm
    && !live.two_bug_repair_solved
  {
    return Err("live L4 autonomous two-bug repair did not converge to Completed".into());
  }
  Ok(())
}
