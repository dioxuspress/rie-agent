use rie_agent_core::{BenchmarkCliArgs, BoxError};

#[cfg(unix)]
#[tokio::main]
async fn main() -> Result<(), BoxError> {
  let cli = BenchmarkCliArgs::parse_from_env();
  let combined = rie_agent_v04::execute_all(cli.live_target()).await?;
  let pretty = serde_json::to_string_pretty(&combined)?;
  println!("{pretty}");

  if let Some(out_path) = cli.metrics_out {
    std::fs::write(out_path, format!("{pretty}\n"))?;
  }
  if let Some(live) = &combined.live_l4_vllm
    && !live.task_solved
  {
    return Err("live L4 sandbox coding benchmark did not pass verification".into());
  }
  Ok(())
}

#[cfg(not(unix))]
fn main() -> Result<(), BoxError> {
  Err("rie-agent-v04 Unix -pgid sandbox suite requires a Unix platform".into())
}
