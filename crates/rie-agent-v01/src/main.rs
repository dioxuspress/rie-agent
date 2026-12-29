use rie_agent_core::{BenchmarkCliArgs, BoxError};

#[tokio::main]
async fn main() -> Result<(), BoxError> {
  let cli = BenchmarkCliArgs::parse_from_env();
  let report = rie_agent_v01::execute_all(cli.live_target()).await?;
  let pretty = serde_json::to_string_pretty(&report)?;
  println!("{pretty}");
  if let Some(out_path) = cli.metrics_out {
    std::fs::write(out_path, format!("{pretty}\n"))?;
  }
  Ok(())
}
