use std::collections::BTreeMap;

use schemars::{JsonSchema, schema_for};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolEffect {
  /// Pure observation: safe to execute concurrently within a bounded `JoinSet` wave
  /// and safe to deduplicate identical `(tool_name, canonical_args)` calls.
  ReadOnly,
  /// Mutates workspace files or database state: requires an exclusive sequential barrier.
  WorkspaceMutating,
  /// High-blast-radius operation: must suspend execution and request human/policy approval.
  ApprovalRequired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchScope {
  CrateSrc,
  TestsOnly,
  AllTargets,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadFileArgs {
  /// Workspace-relative file path, e.g. "crates/gateway/src/lib.rs"
  pub path: String,
  pub start_line: Option<u32>,
  pub end_line: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchSymbolArgs {
  /// Exact Rust identifier or regex pattern to locate
  pub symbol: String,
  pub scope: SearchScope,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditBlockArgs {
  pub path: String,
  pub old_text: String,
  pub new_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DropProductionTableArgs {
  pub table_name: String,
  pub confirm_irreversible: bool,
}

/// Derives a canonical, `BTreeMap`-sorted OpenAI/vLLM Strict JSON Schema from any
/// `T: JsonSchema` type, recursively sealing every object node with `"additionalProperties": false`.
pub fn derive_strict_schema<T: JsonSchema>() -> Result<Value, serde_json::Error> {
  let root = schema_for!(T);
  let mut raw = serde_json::to_value(&root)?;
  if let Some(obj) = raw.as_object_mut() {
    obj.remove("$schema");
    obj.remove("title");
  }
  let defs = raw.get("definitions").and_then(Value::as_object).cloned().unwrap_or_default();
  if let Some(obj) = raw.as_object_mut() {
    obj.remove("definitions");
  }
  let inlined = inline_local_refs(&raw, &defs);
  Ok(seal_and_sort_schema(&inlined))
}

fn inline_local_refs(v: &Value, defs: &Map<String, Value>) -> Value {
  match v {
    Value::Object(map) => {
      if let Some(ref_str) = map.get("$ref").and_then(Value::as_str)
        && let Some(def_name) = ref_str.strip_prefix("#/definitions/")
        && let Some(target) = defs.get(def_name)
      {
        return inline_local_refs(target, defs);
      }
      if map.len() == 1
        && let Some(arr) = map.get("allOf").and_then(Value::as_array)
        && arr.len() == 1
      {
        return inline_local_refs(&arr[0], defs);
      }
      let mut out = Map::new();
      for (k, val) in map {
        out.insert(k.clone(), inline_local_refs(val, defs));
      }
      Value::Object(out)
    }
    Value::Array(arr) => Value::Array(arr.iter().map(|x| inline_local_refs(x, defs)).collect()),
    other => other.clone(),
  }
}

fn seal_and_sort_schema(v: &Value) -> Value {
  match v {
    Value::Object(map) => {
      let mut sorted: BTreeMap<String, Value> =
        map.iter().map(|(k, val)| (k.clone(), seal_and_sort_schema(val))).collect();
      let is_obj_type = match sorted.get("type") {
        Some(Value::String(t)) => t == "object",
        _ => sorted.contains_key("properties"),
      };
      if is_obj_type {
        sorted.insert("additionalProperties".to_owned(), Value::Bool(false));
      }
      let mut out = Map::new();
      for (k, val) in sorted {
        out.insert(k, val);
      }
      Value::Object(out)
    }
    Value::Array(arr) => Value::Array(arr.iter().map(seal_and_sort_schema).collect()),
    other => other.clone(),
  }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolContractError {
  pub tool_name: String,
  pub line: usize,
  pub column: usize,
  pub raw_serde_error: String,
  pub self_healing_prompt: String,
}

/// Parses `raw_json` into strongly-typed `T`, or constructs an actionable
/// schema-grounded diagnostic message so the model repairs its call in a single turn.
pub fn parse_strict_args<T: DeserializeOwned>(
  tool_name: &str,
  raw_json: &str,
  strict_schema: &Value,
) -> Result<T, ToolContractError> {
  serde_json::from_str::<T>(raw_json).map_err(|err| {
    let allowed_props: Vec<String> = strict_schema
      .get("properties")
      .and_then(Value::as_object)
      .map(|m| m.keys().cloned().collect())
      .unwrap_or_default();
    let required_props: Vec<String> = strict_schema
      .get("required")
      .and_then(Value::as_array)
      .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_owned).collect())
      .unwrap_or_default();

    let schema_compact = serde_json::to_string(strict_schema).unwrap_or_default();
    let prompt = format!(
      "[TOOL_CONTRACT_VIOLATION tool=\"{tool_name}\" at line {}, col {}]\n\
       - Parser Error: {err}\n\
       - Allowed Properties (additionalProperties=false): {allowed_props:?}\n\
       - Required Properties: {required_props:?}\n\
       - Exact JSON Schema: {schema_compact}\n\
       Fix ONLY the JSON arguments to match the schema above and invoke `{tool_name}` again.",
      err.line(),
      err.column()
    );

    ToolContractError {
      tool_name: tool_name.to_owned(),
      line: err.line(),
      column: err.column(),
      raw_serde_error: err.to_string(),
      self_healing_prompt: prompt,
    }
  })
}

pub fn export_openai_tool_spec(name: &str, description: &str, strict_schema: &Value) -> Value {
  json!({
    "type": "function",
    "function": {
      "name": name,
      "description": description,
      "strict": true,
      "parameters": strict_schema,
    }
  })
}
