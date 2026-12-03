// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DI: DeepSeek V4.1 tool-call structural tags, as vLLM builds them for `--tool-strict-level=function`.
//!
//! vLLM's `structural_tag_registry.get_model_structural_tag("deepseek_v4_1", ..., reasoning=False,
//! strict_level=FUNCTION)` constrains the DSML tool-call envelope of every request with tools: `auto` may answer in
//! text or open a `<｜DSML｜ calls>` block, `required` must open one with at least one invoke, a named choice must
//! call that tool. Arguments are pinned to the tool's schema only for `strict: true` tools. The worker's reasoning
//! parser holds the grammar until `</think>`, so the tag covers the answer only. The goldens in the tests are that
//! function's output.

use dynamo_parsers::tool_calling::{ToolChoice, ToolDefinition};
use serde_json::{Value, json};

const CALLS_TRIGGER: &str = "<｜DSML｜ calls>";
const CALLS_BEGIN: &str = "<｜DSML｜ calls>\n";
const CALLS_END: &str = "</｜DSML｜ calls>";
const CALLS_PREFIX: &str = "\n\n";
const INVOKE_END: &str = "</｜DSML｜ invoke>\n";
const ARGUMENT_STYLE: &str = "deepseek_v4_1_xml";

/// The `guided_decoding.structural_tag` for a request with tools; `None` when no tag applies (`tool_choice=none`,
/// no tools, or a named tool that is not among them, which the caller rejects).
pub(crate) fn structural_tag(
    tool_choice: &ToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
) -> Option<Value> {
    if tools.is_empty() {
        return None;
    }
    let stop_after_first = parallel_tool_calls == Some(false);
    let format = match tool_choice {
        ToolChoice::None => return None,
        ToolChoice::Auto => json!({
            "type": "triggered_tags",
            "triggers": [CALLS_TRIGGER],
            "tags": [{
                "type": "tag",
                "begin": CALLS_BEGIN,
                "content": invokes(tools, stop_after_first),
                "end": CALLS_END,
            }],
            "at_least_one": false,
            "stop_after_first": false,
            "excludes": ["<think>", "</think>"],
        }),
        ToolChoice::Required => calls_block(invokes(tools, stop_after_first)),
        ToolChoice::Named(name) => {
            let tool = tools.iter().find(|tool| &tool.name == name)?;
            calls_block(invoke(tool))
        }
    };
    Some(json!({"type": "structural_tag", "format": format}))
}

fn calls_block(content: Value) -> Value {
    let opener = [CALLS_PREFIX, CALLS_BEGIN].concat();
    json!({
        "type": "sequence",
        "elements": [
            {"type": "const_string", "value": opener},
            content,
            {"type": "const_string", "value": CALLS_END},
        ],
    })
}

fn invokes(tools: &[ToolDefinition], stop_after_first: bool) -> Value {
    json!({
        "type": "tags_with_separator",
        "tags": tools.iter().map(invoke).collect::<Vec<_>>(),
        "separator": "",
        "at_least_one": true,
        "stop_after_first": stop_after_first,
    })
}

/// Keys whose values are data, not schemas: a `$ref` key inside them is not a reference.
const LITERAL_KEYS: [&str; 5] = ["const", "enum", "default", "examples", "example"];

/// DI: `schema` with every `$ref` written so that xgrammar can follow it. vLLM passes the schema through as is.
///
/// xgrammar (0.2.8) looks a `$ref` up by its raw path segments: it decodes neither the JSON-pointer escapes `~0`/`~1`
/// nor the URI escapes `%XX`, so `#/$defs/billing~1Invoice%20id` fails to compile ("Cannot find field"). vLLM's auto
/// backend then falls back to guidance, which cannot read this structural tag at all, and the request is answered
/// with `400 Invalid grammar specification: 'triggers'`. When a schema has such a reference, the `$defs`/`definitions`
/// entries whose names are not plain identifiers are renamed and the references to them rewritten; other escaped
/// references are written with only the escapes a JSON pointer needs. A schema without escaped references is
/// returned unchanged.
fn xgrammar_refs(schema: &Value) -> Value {
    if !has_escaped_ref(schema) {
        return schema.clone();
    }
    let mut schema = schema.clone();
    let mut renames: Vec<(&str, String, String)> = Vec::new();
    if let Some(root) = schema.as_object_mut() {
        for holder in ["$defs", "definitions"] {
            let Some(Value::Object(definitions)) = root.get_mut(holder) else {
                continue;
            };
            let odd: Vec<String> = definitions.keys().filter(|name| !is_plain_name(name)).cloned().collect();
            for old in odd {
                let base: String = old.chars().map(|c| if is_plain_char(c) { c } else { '_' }).collect();
                let mut new = base.clone();
                let mut suffix = 1;
                while new.is_empty() || definitions.contains_key(&new) {
                    suffix += 1;
                    new = format!("{base}_{suffix}");
                }
                if let Some(definition) = definitions.remove(&old) {
                    definitions.insert(new.clone(), definition);
                }
                renames.push((holder, old, new));
            }
        }
    }
    rewrite_refs(&mut schema, &renames);
    schema
}

fn is_plain_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')
}

fn is_plain_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(is_plain_char)
}

fn has_escaped_ref(node: &Value) -> bool {
    match node {
        Value::Object(object) => object.iter().any(|(key, value)| match (key.as_str(), value) {
            ("$ref", Value::String(reference)) => reference.contains(['~', '%']),
            (key, _) if LITERAL_KEYS.contains(&key) => false,
            (_, value) => has_escaped_ref(value),
        }),
        Value::Array(items) => items.iter().any(has_escaped_ref),
        _ => false,
    }
}

fn rewrite_refs(node: &mut Value, renames: &[(&str, String, String)]) {
    match node {
        Value::Object(object) => {
            for (key, value) in object.iter_mut() {
                match (key.as_str(), value) {
                    ("$ref", Value::String(reference)) => {
                        if let Some(rewritten) = rewrite_ref(reference, renames) {
                            *reference = rewritten;
                        }
                    }
                    (key, _) if LITERAL_KEYS.contains(&key) => {}
                    (_, value) => rewrite_refs(value, renames),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| rewrite_refs(item, renames)),
        _ => {}
    }
}

/// The new text of a document-local `$ref`, or `None` when it stays as written.
fn rewrite_ref(reference: &str, renames: &[(&str, String, String)]) -> Option<String> {
    let path = reference.strip_prefix("#/")?;
    let mut segments: Vec<String> = path
        .split('/')
        .map(|segment| percent_decode(segment).replace("~1", "/").replace("~0", "~"))
        .collect();
    let renamed = match segments.as_slice() {
        [holder, name, ..] => renames
            .iter()
            .find(|(in_holder, old, _)| *in_holder == holder.as_str() && old == name)
            .map(|(_, _, new)| new.clone()),
        _ => None,
    };
    if let Some(new) = renamed {
        segments[1] = new;
    } else if !reference.contains(['~', '%']) {
        return None;
    }
    let mut rewritten = String::from("#");
    for segment in &segments {
        rewritten.push('/');
        rewritten.push_str(&segment.replace('~', "~0").replace('/', "~1"));
    }
    Some(rewritten)
}

/// A URI fragment's `%XX` escapes decoded; malformed escapes are kept as they are.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = (bytes[i] == b'%')
            .then(|| text.get(i + 1..i + 3))
            .flatten()
            .and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match hex {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

fn invoke(tool: &ToolDefinition) -> Value {
    let schema = if tool.strict == Some(true) {
        tool.parameters.as_ref().map_or_else(|| json!({"type": "object", "properties": {}}), xgrammar_refs)
    } else {
        Value::Bool(true)
    };
    json!({
        "type": "tag",
        "begin": format!("<｜DSML｜ invoke name=\"{}\">\n", tool.name),
        "content": {
            "type": "json_schema",
            "json_schema": schema,
            "style": ARGUMENT_STYLE,
            "any_order": false,
            "max_whitespace_cnt": null,
            "excludes": [],
        },
        "end": INVOKE_END,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn golden() -> Value {
        serde_json::from_str(include_str!("deepseek_v41_tool_tag_golden.json")).unwrap()
    }

    fn tools() -> Vec<ToolDefinition> {
        golden()["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| ToolDefinition {
                name: tool["function"]["name"].as_str().unwrap().to_string(),
                parameters: tool["function"].get("parameters").cloned(),
                strict: tool["function"].get("strict").and_then(Value::as_bool),
            })
            .collect()
    }

    #[test]
    fn tags_match_vllm_for_every_tool_choice() {
        let golden = golden();
        let cases = [
            ("auto", ToolChoice::Auto),
            ("required", ToolChoice::Required),
            ("named", ToolChoice::Named("calculate".to_string())),
        ];
        for (label, choice) in cases {
            assert_eq!(structural_tag(&choice, &tools(), None).unwrap(), golden["cases"][label], "{label}");
        }
    }

    #[test]
    fn no_tag_without_tools_for_none_or_for_an_unknown_named_tool() {
        assert!(structural_tag(&ToolChoice::Required, &[], None).is_none());
        assert!(structural_tag(&ToolChoice::None, &tools(), None).is_none());
        assert!(structural_tag(&ToolChoice::Named("missing".to_string()), &tools(), None).is_none());
    }

    /// DI: xgrammar cannot follow a `$ref` that needs JSON-pointer or URI escapes; the definition is renamed.
    /// The expected schemas were compiled with the worker image's xgrammar 0.2.8.
    #[test]
    fn escaped_refs_are_rewritten_for_xgrammar() {
        let schema = json!({
            "type": "object",
            "properties": {
                "invoice_id": {"$ref": "#/$defs/billing~1Invoice~0v2%20id"},
                "note": {"$ref": "#/$defs/note"},
                "nested": {"$ref": "#/definitions/a%2Fb/properties/x"},
                "literal": {"const": {"$ref": "#/$defs/billing~1Invoice~0v2%20id"}}
            },
            "$defs": {
                "billing/Invoice~v2 id": {"type": "integer"},
                "billing_Invoice_v2_id": {"type": "string"},
                "note": {"anyOf": [{"$ref": "#/$defs/billing~1Invoice~0v2 id"}, {"type": "null"}]}
            },
            "definitions": {"a/b": {"type": "object", "properties": {"x": {"type": "boolean"}}}}
        });
        assert_eq!(
            xgrammar_refs(&schema),
            json!({
                "type": "object",
                "properties": {
                    "invoice_id": {"$ref": "#/$defs/billing_Invoice_v2_id_2"},
                    "note": {"$ref": "#/$defs/note"},
                    "nested": {"$ref": "#/definitions/a_b/properties/x"},
                    "literal": {"const": {"$ref": "#/$defs/billing~1Invoice~0v2%20id"}}
                },
                "$defs": {
                    "billing_Invoice_v2_id_2": {"type": "integer"},
                    "billing_Invoice_v2_id": {"type": "string"},
                    "note": {"anyOf": [{"$ref": "#/$defs/billing_Invoice_v2_id_2"}, {"type": "null"}]}
                },
                "definitions": {"a_b": {"type": "object", "properties": {"x": {"type": "boolean"}}}}
            })
        );

        // an escaped reference that is not to a renamed definition keeps only the escapes a pointer needs
        let property = json!({
            "type": "object",
            "properties": {"a b": {"type": "integer"}, "copy": {"$ref": "#/properties/a%20b"}}
        });
        assert_eq!(xgrammar_refs(&property)["properties"]["copy"]["$ref"], json!("#/properties/a b"));

        // no escaped reference: the schema is passed through as vLLM does, odd definition names included
        let plain = json!({
            "type": "object",
            "properties": {"q": {"$ref": "#/$defs/my type"}},
            "$defs": {"my type": {"type": "string"}}
        });
        assert_eq!(xgrammar_refs(&plain), plain);
    }

    #[test]
    fn a_strict_tool_gets_the_rewritten_schema_in_its_tag() {
        let tools = [ToolDefinition {
            name: "get_invoice_status".to_string(),
            parameters: Some(json!({
                "type": "object",
                "properties": {"invoice_id": {"$ref": "#/$defs/billing~1Invoice"}},
                "$defs": {"billing/Invoice": {"type": "integer"}}
            })),
            strict: Some(true),
        }];
        let tag = structural_tag(&ToolChoice::Named("get_invoice_status".to_string()), &tools, None).unwrap();
        assert_eq!(
            tag["format"]["elements"][1]["content"]["json_schema"],
            json!({
                "type": "object",
                "properties": {"invoice_id": {"$ref": "#/$defs/billing_Invoice"}},
                "$defs": {"billing_Invoice": {"type": "integer"}}
            })
        );
    }

    #[test]
    fn parallel_tool_calls_false_stops_after_the_first_invoke() {
        let tag = structural_tag(&ToolChoice::Required, &tools(), Some(false)).unwrap();
        assert_eq!(tag["format"]["elements"][1]["stop_after_first"], json!(true));
    }
}
