// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DI: DeepSeek V4.1 tool-call arguments exactly as vLLM's `deepseek_v41` parser builds them.
//!
//! vLLM turns an invoke body into the client's `arguments` string in three steps, all ported here:
//! `_dsml_arg_converter` (parameter regex, `string="true"` or else `json.loads`), `_unwrap_wrapper_args`
//! (a lone `arguments`/`input` wrapper the schema does not declare), and `ParserEngine._fix_arg_types`
//! (`coerce_to_schema_type` against the tool's JSON schema). Values are Python objects ([`Py`]) rather than
//! `serde_json::Value` so integers of any size, `NaN`/`Infinity` and float-vs-int survive to `json.dumps`.

use serde_json::{Map, Value};

use crate::tool_calling::traits::Tool;

const PARAMETER_START: &str = "<｜DSML｜ parameter";
const PARAMETER_END: &str = "</｜DSML｜ parameter>";

/// A Python JSON value. `Int` holds the canonical decimal text, so it has no size limit.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Py {
    None,
    Bool(bool),
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<Py>),
    Dict(Vec<(String, Py)>),
}

impl Py {
    fn dict_insert(entries: &mut Vec<(String, Py)>, key: String, value: Py) {
        match entries.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = value,
            None => entries.push((key, value)),
        }
    }

    fn is_finite(&self) -> bool {
        match self {
            Py::Float(f) => f.is_finite(),
            Py::List(items) => items.iter().all(Py::is_finite),
            Py::Dict(entries) => entries.iter().all(|(_, v)| v.is_finite()),
            _ => true,
        }
    }
}

/// The `arguments` string vLLM returns for a call to `name` whose invoke body (between the
/// `">` of the header and the invoke close, or the end of output for a truncated call) is `body`.
pub(crate) fn invoke_arguments(body: &str, name: &str, tools: &[Tool]) -> String {
    let mut args = Py::Dict(dsml_parameters(body));
    if let Some(root) = tool_schema(tools, name) {
        let properties = resolve(root, root)
            .get("properties")
            .and_then(Value::as_object)
            .filter(|p| !p.is_empty());
        if let Some(properties) = properties {
            args = unwrap_wrapper(args, properties);
            if let Py::Dict(entries) = &mut args {
                restore_property_names(entries, properties);
            }
        }
        // DI: vLLM coerces only when `parameters.properties` is a non-empty object. A root that is a
        // `$ref` or a combinator has no such key, so its properties are looked up through the schema.
        if (properties.is_some() || has_indirect_properties(root))
            && let Py::Dict(entries) = &mut args
        {
            coerce_dict(entries, root, root);
        }
    }
    dumps(&args)
}

/// `find_tool_properties`: the first tool named `name`, its `parameters` schema.
fn tool_schema<'a>(tools: &'a [Tool], name: &str) -> Option<&'a Value> {
    tools
        .iter()
        .find(|tool| tool.name == name)
        .map(|tool| &tool.parameters)
}

/// Longest `$ref` chain followed, and deepest combinator nesting searched, before giving up.
const SCHEMA_DEPTH: usize = 16;

/// DI: the target of a document-local `$ref` (`#`, `#/$defs/x`, `#/definitions/a~1b`).
fn ref_target<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    if pointer.is_empty() {
        return Some(root);
    }
    root.pointer(&percent_decode(pointer))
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

/// DI: `schema` with its `$ref` chain followed. A schema that is not a reference is returned as is.
fn resolve<'a>(schema: &'a Value, root: &'a Value) -> &'a Value {
    let mut current = schema;
    for _ in 0..SCHEMA_DEPTH {
        let target = current
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| ref_target(reference, root));
        match target {
            Some(target) => current = target,
            None => break,
        }
    }
    current
}

/// Whether the root declares properties somewhere other than its own `properties` key.
fn has_indirect_properties(root: &Value) -> bool {
    root.get("$ref").is_some()
        || ["allOf", "anyOf", "oneOf"]
            .iter()
            .any(|field| root.get(field).is_some_and(Value::is_array))
}

/// What an object schema says about one of its keys.
enum PropertySchema<'a> {
    Found(&'a Value),
    /// `anyOf`/`oneOf` members describe the key differently (a tagged union); which one applies depends on
    /// the rest of the object, so the value is left as the model wrote it.
    Ambiguous,
    Missing,
}

/// DI: the schema that applies to `key` of an object described by `schema`: its own `properties`, the
/// `properties` of an `allOf` member or of the `anyOf`/`oneOf` members when they agree, or an
/// `additionalProperties` schema.
fn property_schema<'a>(
    schema: &'a Value,
    key: &str,
    root: &'a Value,
    depth: usize,
) -> PropertySchema<'a> {
    if depth > SCHEMA_DEPTH {
        return PropertySchema::Missing;
    }
    let schema = resolve(schema, root);
    if let Some(found) = schema
        .get("properties")
        .and_then(Value::as_object)
        .and_then(|properties| properties.get(key))
    {
        return PropertySchema::Found(found);
    }
    if let Some(Value::Array(members)) = schema.get("allOf") {
        for member in members {
            match property_schema(member, key, root, depth + 1) {
                PropertySchema::Missing => {}
                known => return known,
            }
        }
    }
    for field in ["anyOf", "oneOf"] {
        let Some(Value::Array(members)) = schema.get(field) else {
            continue;
        };
        let mut found: Option<&'a Value> = None;
        for member in members {
            match property_schema(member, key, root, depth + 1) {
                PropertySchema::Missing => {}
                PropertySchema::Ambiguous => return PropertySchema::Ambiguous,
                PropertySchema::Found(candidate) => match found {
                    Some(first) if first != candidate => return PropertySchema::Ambiguous,
                    _ => found = Some(candidate),
                },
            }
        }
        if let Some(found) = found {
            return PropertySchema::Found(found);
        }
    }
    match schema.get("additionalProperties") {
        Some(additional) if additional.is_object() => PropertySchema::Found(additional),
        _ => PropertySchema::Missing,
    }
}

/// `_dsml_arg_converter(raw, partial=False)`: every parameter matched by vLLM's regex
/// `<｜DSML｜ parameter\s+name="([^"]+)"(?:\s+string="([^"]*)")?\s*>(.*?)(?:</｜DSML｜ parameter>|(?=<｜DSML｜ parameter\s+name=))`.
pub(crate) fn dsml_parameters(raw: &str) -> Vec<(String, Py)> {
    let mut params = Vec::new();
    let mut pos = 0;
    while let Some(found) = raw[pos..].find(PARAMETER_START) {
        let at = pos + found;
        let Some((name, string, value_start)) = parameter_head(raw, at) else {
            pos = at + PARAMETER_START.len();
            continue;
        };
        let rest = &raw[value_start..];
        let close = rest.find(PARAMETER_END);
        let next = next_parameter_head(rest);
        let (value_end, resume) = match (close, next) {
            (Some(c), Some(n)) if n < c => (n, value_start + n),
            (Some(c), _) => (c, value_start + c + PARAMETER_END.len()),
            (None, Some(n)) => (n, value_start + n),
            (None, None) => break,
        };
        let value = &rest[..value_end];
        let value = if string == Some("true") {
            Py::Str(value.to_string())
        } else {
            loads(value).unwrap_or_else(|| Py::Str(value.to_string()))
        };
        Py::dict_insert(&mut params, name.to_string(), value);
        pos = resume;
    }
    params
}

fn skip_ws(text: &str, from: usize) -> usize {
    text[from..]
        .char_indices()
        .find(|(_, c)| !c.is_whitespace())
        .map_or(text.len(), |(i, _)| from + i)
}

/// The header at `at`: name, optional `string` attribute and the offset where the value starts.
fn parameter_head(raw: &str, at: usize) -> Option<(&str, Option<&str>, usize)> {
    let mut pos = at + PARAMETER_START.len();
    let after_ws = skip_ws(raw, pos);
    if after_ws == pos {
        return None;
    }
    pos = after_ws;
    let rest = raw[pos..].strip_prefix("name=\"")?;
    let name_len = rest.find('"')?;
    if name_len == 0 {
        return None;
    }
    let name = &rest[..name_len];
    pos = raw.len() - rest.len() + name_len + 1;
    let mut string = None;
    let after_ws = skip_ws(raw, pos);
    if after_ws > pos
        && let Some(attr) = raw[after_ws..].strip_prefix("string=\"")
        && let Some(len) = attr.find('"')
    {
        string = Some(&attr[..len]);
        pos = raw.len() - attr.len() + len + 1;
    }
    pos = skip_ws(raw, pos);
    raw[pos..]
        .starts_with('>')
        .then_some((name, string, pos + 1))
}

/// Offset of the lookahead `<｜DSML｜ parameter\s+name=` in `text`, if any.
fn next_parameter_head(text: &str) -> Option<usize> {
    let mut pos = 0;
    while let Some(found) = text[pos..].find(PARAMETER_START) {
        let at = pos + found;
        let after = at + PARAMETER_START.len();
        let ws_end = skip_ws(text, after);
        if ws_end > after && text[ws_end..].starts_with("name=") {
            return Some(at);
        }
        pos = after;
    }
    None
}

/// `_unwrap_wrapper_args`: `{"arguments": {...}}` / `{"input": "{...}"}` → the inner object when the
/// schema does not declare the wrapper and declares every inner key.
fn unwrap_wrapper(args: Py, properties: &Map<String, Value>) -> Py {
    let Py::Dict(entries) = &args else {
        return args;
    };
    for wrapper in ["arguments", "input"] {
        if entries.len() != 1 || entries[0].0 != wrapper || properties.contains_key(wrapper) {
            continue;
        }
        let inner = match &entries[0].1 {
            Py::Str(text) => match loads(text) {
                Some(inner) => inner,
                None => return args,
            },
            other => other.clone(),
        };
        if let Py::Dict(inner_entries) = &inner
            && inner_entries
                .iter()
                .all(|(k, _)| properties.contains_key(k))
        {
            return inner;
        }
    }
    args
}

/// DI: without a grammar the model writes a parameter named `reminder-minutes` as `reminder_minutes` in the
/// DSML `name` attribute. A key the schema does not declare is renamed to the one declared property that
/// differs from it only in `-`/`_`, unless the call already has that property. vLLM returns the key as written.
fn restore_property_names(entries: &mut [(String, Py)], properties: &Map<String, Value>) {
    let fold = |name: &str| name.replace('-', "_");
    for index in 0..entries.len() {
        let key = &entries[index].0;
        if properties.contains_key(key) {
            continue;
        }
        let folded = fold(key);
        let mut matches = properties.keys().filter(|name| fold(name) == folded);
        let (Some(declared), None) = (matches.next(), matches.next()) else {
            continue;
        };
        if entries.iter().any(|(name, _)| name == declared) {
            continue;
        }
        entries[index].0 = declared.clone();
    }
}

/// Coerces every entry whose key `schema` describes; `root` is the tool's whole `parameters` schema.
fn coerce_dict(entries: &mut [(String, Py)], schema: &Value, root: &Value) -> bool {
    let mut changed = false;
    for (key, value) in entries.iter_mut() {
        if let PropertySchema::Found(schema) = property_schema(schema, key, root, 0)
            && schema.is_object()
        {
            changed |= coerce_value(value, schema, root);
        }
    }
    changed
}

/// `ParserEngine._coerce_value`; returns whether the value changed.
///
/// DI: differs from vLLM where the schema names no type for the value (a `$ref`, a `const`, `{}`, `not`).
/// vLLM reads such a schema as `string` and turns a parsed number, boolean or `null` into its text. Here
/// `$ref` and `const` are resolved to their types, and a value whose schema still names no type is kept as
/// the model wrote it.
fn coerce_value(value: &mut Py, schema: &Value, root: &Value) -> bool {
    match value {
        Py::Str(text) => {
            let SchemaTypes { mut declared, open } = schema_types(schema, root);
            // a string stays a string unless the schema names another type it can be read as
            if (open || declared.is_empty()) && !declared.iter().any(|t| t == "string") {
                declared.push("string".to_string());
            }
            match coerce_to_schema_type(text, &declared) {
                Some(coerced) => {
                    *value = coerced;
                    true
                }
                None => false,
            }
        }
        Py::Dict(entries) => coerce_dict(entries, schema, root),
        Py::List(items) => {
            let schema = resolve(schema, root);
            let items_schema = schema.get("items").filter(|s| s.is_object());
            let prefix = schema.get("prefixItems").and_then(Value::as_array);
            let mut changed = false;
            for (index, item) in items.iter_mut().enumerate() {
                let item_schema = prefix
                    .and_then(|prefix| prefix.get(index))
                    .filter(|s| s.is_object())
                    .or(items_schema);
                if let Some(item_schema) = item_schema {
                    changed |= coerce_value(item, item_schema, root);
                }
            }
            changed
        }
        _ => {
            let SchemaTypes { declared, open } = schema_types(schema, root);
            if declared.is_empty() || open {
                // nothing says the model's JSON value is the wrong type
                return false;
            }
            let as_str = dumps(value);
            let coerced = coerce_to_schema_type(&as_str, &declared).unwrap_or(Py::Str(as_str));
            if coerced == *value {
                false
            } else {
                *value = coerced;
                true
            }
        }
    }
}

/// The JSON types a schema names, and whether it also admits values it does not name a type for.
struct SchemaTypes {
    declared: Vec<String>,
    open: bool,
}

/// `extract_types_from_schema`, without vLLM's `string` default for a schema that names no type.
fn schema_types(schema: &Value, root: &Value) -> SchemaTypes {
    let mut types = SchemaTypes {
        declared: Vec::new(),
        open: false,
    };
    collect_schema_types(schema, root, &mut types, 0);
    types
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_f64() => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Adds the types `schema` names to `types`; a schema (or union member) that names none marks it open.
fn collect_schema_types(schema: &Value, root: &Value, types: &mut SchemaTypes, depth: usize) {
    let Some(object) = schema.as_object() else {
        types.open = true;
        return;
    };
    if depth > SCHEMA_DEPTH {
        types.open = true;
        return;
    }
    let before = types.declared.len();
    let mut named = false;
    let add = |t: &str, declared: &mut Vec<String>| {
        if !declared.iter().any(|known| known == t) {
            declared.push(t.to_string());
        }
    };
    match object.get("type") {
        Some(Value::String(t)) => {
            add(t, &mut types.declared);
            named = true;
        }
        Some(Value::Array(list)) => {
            for t in list.iter().filter_map(Value::as_str) {
                add(t, &mut types.declared);
                named = true;
            }
        }
        _ => {}
    }
    if let Some(Value::Array(values)) = object.get("enum") {
        for value in values {
            add(json_type_name(value), &mut types.declared);
            named = true;
        }
    }
    if let Some(value) = object.get("const") {
        add(json_type_name(value), &mut types.declared);
        named = true;
    }
    if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
        match ref_target(reference, root) {
            Some(target) => collect_schema_types(target, root, types, depth + 1),
            None => types.open = true,
        }
        named = true;
    }
    for choice_field in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(choices)) = object.get(choice_field) {
            for choice in choices {
                collect_schema_types(choice, root, types, depth + 1);
                named = true;
            }
        }
    }
    if !named && types.declared.len() == before {
        types.open = true;
    }
}

fn type_alias(name: &str) -> &str {
    match name {
        "str" | "text" | "varchar" | "char" | "enum" => "string",
        "int" | "int32" | "int64" | "uint" | "uint32" | "uint64" | "long" | "short"
        | "unsigned" => "integer",
        "float" | "float32" | "float64" | "double" => "number",
        "bool" => "boolean",
        "dict" => "object",
        "arr" | "list" | "sequence" => "array",
        other => other,
    }
}

/// `coerce_to_schema_type`; `None` means the input string itself is returned.
fn coerce_to_schema_type(value: &str, types: &[String]) -> Option<Py> {
    let normalized: Vec<String> = types
        .iter()
        .map(|t| type_alias(&t.trim().to_lowercase()).to_string())
        .collect();
    let has = |t: &str| normalized.iter().any(|n| n == t);
    for candidate in [
        "null", "integer", "number", "boolean", "object", "array", "string",
    ] {
        if !has(candidate) {
            continue;
        }
        match candidate {
            "null" => {
                if value.to_lowercase() == "null" {
                    return Some(Py::None);
                }
            }
            "string" => return None,
            "integer" => {
                if let Some(int) = py_int(value) {
                    return Some(Py::Int(int));
                }
            }
            "number" => {
                if let Some(int) = py_int(value) {
                    return Some(Py::Int(int));
                }
                if let Some(float) = py_float(value).filter(|f| f.is_finite()) {
                    return Some(if float.fract() != 0.0 {
                        Py::Float(float)
                    } else {
                        Py::Int(integral_float_text(float))
                    });
                }
            }
            "boolean" => match value.trim().to_lowercase().as_str() {
                "true" | "1" => return Some(Py::Bool(true)),
                "false" | "0" => return Some(Py::Bool(false)),
                _ => {}
            },
            _ => {
                if let Some(parsed) = loads(value).filter(Py::is_finite) {
                    return Some(parsed);
                }
            }
        }
    }
    loads(value).filter(Py::is_finite)
}

fn canonical_int(negative: bool, digits: &str) -> String {
    let digits = digits.trim_start_matches('0');
    match (digits.is_empty(), negative) {
        (true, _) => "0".to_string(),
        (false, true) => format!("-{digits}"),
        (false, false) => digits.to_string(),
    }
}

fn integral_float_text(value: f64) -> String {
    let text = format!("{value:.0}");
    match text.strip_prefix('-') {
        Some(digits) => canonical_int(true, digits),
        None => canonical_int(false, &text),
    }
}

/// Digits with Python's single underscores between digits removed; `None` if malformed.
fn py_digits(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(text.len());
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'0'..=b'9' => out.push(b as char),
            b'_' if i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit() => {}
            _ => return None,
        }
    }
    Some(out)
}

/// Python `int(text)` for base 10, as canonical decimal text.
fn py_int(text: &str) -> Option<String> {
    let text = text.trim();
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    Some(canonical_int(negative, &py_digits(digits)?))
}

/// Python `float(text)`.
fn py_float(text: &str) -> Option<f64> {
    let text = text.trim();
    let (sign, body) = match text.as_bytes().first()? {
        b'-' => ("-", &text[1..]),
        b'+' => ("", &text[1..]),
        _ => ("", text),
    };
    let lower = body.to_ascii_lowercase();
    if matches!(lower.as_str(), "inf" | "infinity" | "nan") {
        return format!("{sign}{lower}").parse().ok();
    }
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (mantissa, None),
    };
    let int_digits = if int_part.is_empty() {
        String::new()
    } else {
        py_digits(int_part)?
    };
    let frac_digits = match frac_part {
        Some(f) if !f.is_empty() => py_digits(f)?,
        _ => String::new(),
    };
    if int_digits.is_empty() && frac_digits.is_empty() {
        return None;
    }
    let mut normalized = format!(
        "{sign}{}.{}",
        if int_digits.is_empty() {
            "0"
        } else {
            &int_digits
        },
        if frac_digits.is_empty() {
            "0"
        } else {
            &frac_digits
        }
    );
    if let Some(exponent) = exponent {
        let (exp_sign, exp_digits) = match exponent.as_bytes().first()? {
            b'-' => ("-", &exponent[1..]),
            b'+' => ("", &exponent[1..]),
            _ => ("", exponent),
        };
        normalized.push('e');
        normalized.push_str(exp_sign);
        normalized.push_str(&py_digits(exp_digits)?);
    }
    normalized.parse().ok()
}

/// Python `json.loads` (strict): `None` on any error.
pub(crate) fn loads(text: &str) -> Option<Py> {
    let mut parser = JsonParser {
        text: text.as_bytes(),
        src: text,
        pos: 0,
    };
    parser.ws();
    let value = parser.value()?;
    parser.ws();
    (parser.pos == parser.text.len()).then_some(value)
}

struct JsonParser<'a> {
    text: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl JsonParser<'_> {
    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.text.get(self.pos) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, literal: &str) -> bool {
        if self.src[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Option<Py> {
        match *self.text.get(self.pos)? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => self.string().map(Py::Str),
            b'n' if self.eat("null") => Some(Py::None),
            b't' if self.eat("true") => Some(Py::Bool(true)),
            b'f' if self.eat("false") => Some(Py::Bool(false)),
            b'N' if self.eat("NaN") => Some(Py::Float(f64::NAN)),
            b'I' if self.eat("Infinity") => Some(Py::Float(f64::INFINITY)),
            b'-' if self.eat("-Infinity") => Some(Py::Float(f64::NEG_INFINITY)),
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.pos;
        while self.text.get(self.pos).is_some_and(u8::is_ascii_digit) {
            self.pos += 1;
        }
        self.pos - start
    }

    fn number(&mut self) -> Option<Py> {
        let start = self.pos;
        let negative = self.text[self.pos] == b'-';
        if negative {
            self.pos += 1;
        }
        let int_start = self.pos;
        match self.text.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return None,
        }
        let int_end = self.pos;
        let mut is_float = false;
        if self.text.get(self.pos) == Some(&b'.')
            && self.text.get(self.pos + 1).is_some_and(u8::is_ascii_digit)
        {
            self.pos += 1;
            self.digits();
            is_float = true;
        }
        if let Some(b'e' | b'E') = self.text.get(self.pos) {
            let save = self.pos;
            self.pos += 1;
            if let Some(b'+' | b'-') = self.text.get(self.pos) {
                self.pos += 1;
            }
            if self.digits() == 0 {
                self.pos = save;
            } else {
                is_float = true;
            }
        }
        if is_float {
            self.src[start..self.pos].parse().ok().map(Py::Float)
        } else {
            Some(Py::Int(canonical_int(
                negative,
                &self.src[int_start..int_end],
            )))
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let hex = self.src.get(self.pos..self.pos + 4)?;
        let value = u32::from_str_radix(hex, 16).ok()?;
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.pos += 4;
        Some(value)
    }

    fn string(&mut self) -> Option<String> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let rest = &self.src[self.pos..];
            let stop = rest.find(|c: char| c == '"' || c == '\\' || (c as u32) < 0x20)?;
            out.push_str(&rest[..stop]);
            self.pos += stop;
            match self.text[self.pos] {
                b'"' => {
                    self.pos += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let escape = *self.text.get(self.pos)?;
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let high = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&high)
                                && self.src[self.pos..].starts_with("\\u")
                            {
                                let save = self.pos;
                                self.pos += 2;
                                match self.hex4() {
                                    Some(low) if (0xDC00..0xE000).contains(&low) => {
                                        0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
                                    }
                                    _ => {
                                        self.pos = save;
                                        high
                                    }
                                }
                            } else {
                                high
                            };
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
    }

    fn array(&mut self) -> Option<Py> {
        self.pos += 1;
        let mut items = Vec::new();
        self.ws();
        if self.eat("]") {
            return Some(Py::List(items));
        }
        loop {
            self.ws();
            items.push(self.value()?);
            self.ws();
            if self.eat("]") {
                return Some(Py::List(items));
            }
            if !self.eat(",") {
                return None;
            }
        }
    }

    fn object(&mut self) -> Option<Py> {
        self.pos += 1;
        let mut entries = Vec::new();
        self.ws();
        if self.eat("}") {
            return Some(Py::Dict(entries));
        }
        loop {
            self.ws();
            if self.text.get(self.pos) != Some(&b'"') {
                return None;
            }
            let key = self.string()?;
            self.ws();
            if !self.eat(":") {
                return None;
            }
            self.ws();
            let value = self.value()?;
            Py::dict_insert(&mut entries, key, value);
            self.ws();
            if self.eat("}") {
                return Some(Py::Dict(entries));
            }
            if !self.eat(",") {
                return None;
            }
        }
    }
}

/// Python `json.dumps(value, ensure_ascii=False)`.
pub(crate) fn dumps(value: &Py) -> String {
    let mut out = String::new();
    dump_into(value, &mut out);
    out
}

fn dump_into(value: &Py, out: &mut String) {
    match value {
        Py::None => out.push_str("null"),
        Py::Bool(true) => out.push_str("true"),
        Py::Bool(false) => out.push_str("false"),
        Py::Int(digits) => out.push_str(digits),
        Py::Float(f) if f.is_nan() => out.push_str("NaN"),
        Py::Float(f) if f.is_infinite() => {
            out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" })
        }
        Py::Float(f) => out.push_str(&super::python_float_repr(*f)),
        Py::Str(text) => dump_str(text, out),
        Py::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_into(item, out);
            }
            out.push(']');
        }
        Py::Dict(entries) => {
            out.push('{');
            for (i, (key, item)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_str(key, out);
                out.push_str(": ");
                dump_into(item, out);
            }
            out.push('}');
        }
    }
}

fn dump_str(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn probe_tools() -> Vec<Tool> {
        vec![Tool {
            name: "f".into(),
            description: None,
            parameters: json!({"type": "object", "properties": {
                "s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"},
                "b": {"type": "boolean"}, "o": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "string"}}},
                "a": {"type": "array", "items": {"type": "number"}}, "any": {"description": "untyped"},
                "nul": {"type": ["string", "null"]}, "e": {"enum": [1, 2]},
                "u": {"anyOf": [{"type": "integer"}, {"type": "string"}]}, "fl": {"type": "float"},
                "ob": {"type": "object"}, "ar": {"type": "array"}, "nn": {"type": "null"}}}),
            strict: None,
        }]
    }

    fn param(name: &str, value: &str, string: Option<&str>) -> String {
        let attr = string
            .map(|s| format!(" string=\"{s}\""))
            .unwrap_or_default();
        format!("<｜DSML｜ parameter name=\"{name}\"{attr}>{value}</｜DSML｜ parameter>")
    }

    /// Expected outputs recorded from vLLM's deepseek_v41 parser in the prod image (tk3 `u` corpus).
    #[test]
    fn arguments_are_coerced_to_the_tool_schema_like_vllm() {
        let tools = probe_tools();
        for (name, value, string, expected) in [
            ("n", "4.0", Some("false"), r#"{"n": 4}"#),
            ("n", "4.0", Some("true"), r#"{"n": 4}"#),
            ("n", "1.5", Some("true"), r#"{"n": 1.5}"#),
            ("n", "1e3", Some("true"), r#"{"n": 1000}"#),
            ("n", "inf", Some("true"), r#"{"n": "inf"}"#),
            ("n", "nan", Some("true"), r#"{"n": "nan"}"#),
            (
                "n",
                "1e21",
                Some("false"),
                r#"{"n": 1000000000000000000000}"#,
            ),
            ("n", "1e-07", Some("false"), r#"{"n": 1e-07}"#),
            ("n", "-0.0", Some("false"), r#"{"n": 0}"#),
            ("n", "true", Some("false"), r#"{"n": true}"#),
            ("n", "1_000", Some("true"), r#"{"n": 1000}"#),
            ("n", " 2.50 ", Some("true"), r#"{"n": 2.5}"#),
            ("i", "12", Some("true"), r#"{"i": 12}"#),
            ("i", "4.0", Some("false"), r#"{"i": 4.0}"#),
            ("i", " 12 ", Some("true"), r#"{"i": 12}"#),
            ("i", "+7", Some("true"), r#"{"i": 7}"#),
            ("i", "1_0", Some("true"), r#"{"i": 10}"#),
            ("i", "abc", Some("true"), r#"{"i": "abc"}"#),
            ("i", "abc", None, r#"{"i": "abc"}"#),
            ("i", "[1, 2]", Some("true"), r#"{"i": [1, 2]}"#),
            (
                "i",
                "123456789012345678901234",
                Some("true"),
                r#"{"i": 123456789012345678901234}"#,
            ),
            ("s", "5", Some("false"), r#"{"s": "5"}"#),
            ("s", "null", Some("false"), r#"{"s": "null"}"#),
            ("s", "1e-07", Some("false"), r#"{"s": "1e-07"}"#),
            ("s", "true", Some("false"), r#"{"s": "true"}"#),
            ("s", r#"{"k": 1}"#, Some("false"), r#"{"s": {"k": 1}}"#),
            ("s", "[1, 2.0]", Some("false"), r#"{"s": [1, 2.0]}"#),
            ("b", "true", Some("true"), r#"{"b": true}"#),
            ("b", "1", Some("false"), r#"{"b": true}"#),
            ("b", "0", Some("true"), r#"{"b": false}"#),
            ("b", "yes", Some("true"), r#"{"b": "yes"}"#),
            ("b", " TRUE ", Some("true"), r#"{"b": true}"#),
            (
                "o",
                r#"{"x": "3", "y": 4, "z": "5"}"#,
                Some("false"),
                r#"{"o": {"x": 3, "y": "4", "z": "5"}}"#,
            ),
            ("o", r#"{"x": "3"}"#, Some("true"), r#"{"o": {"x": "3"}}"#),
            (
                "a",
                r#"["1", 2.0, "x", 3.5]"#,
                Some("false"),
                r#"{"a": [1, 2, "x", 3.5]}"#,
            ),
            ("a", "[1, 2]", Some("true"), r#"{"a": [1, 2]}"#),
            // DI: vLLM returns "7" here; an untyped schema no longer turns a number into text
            ("any", "7", Some("false"), r#"{"any": 7}"#),
            ("any", "7", Some("true"), r#"{"any": "7"}"#),
            ("any", r#"{"a": 1}"#, Some("false"), r#"{"any": {"a": 1}}"#),
            ("nul", "null", Some("false"), r#"{"nul": null}"#),
            ("nul", "null", Some("true"), r#"{"nul": null}"#),
            ("nul", "3", Some("false"), r#"{"nul": "3"}"#),
            ("e", "2", Some("true"), r#"{"e": 2}"#),
            ("u", "7", Some("true"), r#"{"u": 7}"#),
            ("u", "seven", Some("true"), r#"{"u": "seven"}"#),
            ("fl", "3.0", Some("false"), r#"{"fl": 3}"#),
            ("ob", "5", Some("true"), r#"{"ob": 5}"#),
            ("ar", r#"[1, "a"]"#, Some("true"), r#"{"ar": [1, "a"]}"#),
            ("nn", "NULL", Some("true"), r#"{"nn": null}"#),
            ("zz", "1.0", Some("false"), r#"{"zz": 1.0}"#),
        ] {
            let body = format!("\n{}\n", param(name, value, string));
            assert_eq!(
                invoke_arguments(&body, "f", &tools),
                expected,
                "{name}={value:?} string={string:?}"
            );
        }
        let body = param("n", "4.0", Some("false"));
        assert_eq!(
            invoke_arguments(&body, "nope", &tools),
            r#"{"n": 4.0}"#,
            "unknown tool"
        );
        assert_eq!(
            invoke_arguments(&body, "f", &[]),
            r#"{"n": 4.0}"#,
            "no tools"
        );
    }

    fn tool_with(parameters: Value) -> Vec<Tool> {
        vec![Tool {
            name: "f".into(),
            description: None,
            parameters,
            strict: None,
        }]
    }

    /// DI: a property whose type is not written on it keeps the JSON value the model produced, and a
    /// `$ref` or `const` is read for its type. These are the shapes OpenRouter's tool-call schema fuzz
    /// benchmark sends (`$ref`, `$defs`/`definitions`, `const`, `{}`, `not`, nullable `const`).
    #[test]
    fn values_keep_their_json_type_when_the_schema_type_is_indirect() {
        let tools = tool_with(json!({
            "type": "object",
            "$defs": {
                "qty": {"type": "integer"},
                "flag": {"type": "boolean"},
                "nothing": {"type": "null"},
                "chain": {"$ref": "#/$defs/qty"},
                "a/b": {"type": "number"},
                "timer": {"type": "object", "properties": {"stop_after": {"$ref": "#/$defs/nothing"}}},
                "node": {"type": "object", "properties": {
                    "value": {"type": "integer"}, "next": {"$ref": "#/$defs/node"}}}
            },
            "definitions": {"version": {"const": 1.5}, "cached": {"const": false}},
            "properties": {
                "ref_int": {"$ref": "#/$defs/qty"},
                "ref_chain": {"$ref": "#/$defs/chain"},
                "ref_bool": {"$ref": "#/$defs/flag"},
                "ref_escaped": {"$ref": "#/$defs/a~1b"},
                "ref_encoded": {"$ref": "#/$defs/a%7E1b"},
                "ref_missing": {"$ref": "#/$defs/absent"},
                "ref_described": {"$ref": "#/$defs/qty", "description": "with a sibling"},
                "ref_object": {"$ref": "#/$defs/timer"},
                "list": {"$ref": "#/$defs/node"},
                "const_number": {"$ref": "#/definitions/version"},
                "const_bool": {"$ref": "#/definitions/cached"},
                "const_int": {"const": -1},
                "nullable_const": {"anyOf": [{"const": -1}, {"type": "null"}]},
                "not_string": {"not": {"type": "string"}},
                "untyped": {},
                "described": {"description": "no type"},
                "open_union": {"anyOf": [{"type": "integer"}, {}]},
                "untyped_object": {"type": "object", "properties": {"amount": {}}},
                "untyped_items": {"type": "array", "items": {}},
                "tuple": {"type": "array", "prefixItems": [{"type": "string"}, {"$ref": "#/$defs/qty"}]},
                "map": {"type": "object", "additionalProperties": {"$ref": "#/$defs/qty"}},
                "merged": {"allOf": [
                    {"type": "object", "properties": {"count": {"type": "integer"}}},
                    {"type": "object", "properties": {"label": {"type": "string"}}}]}
            }
        }));
        for (name, value, string, expected) in [
            // the model writes JSON (string="false"): nothing is turned into text
            (
                "ref_int",
                "735774675",
                Some("false"),
                r#"{"ref_int": 735774675}"#,
            ),
            (
                "ref_chain",
                "-4250",
                Some("false"),
                r#"{"ref_chain": -4250}"#,
            ),
            ("ref_bool", "false", Some("false"), r#"{"ref_bool": false}"#),
            (
                "ref_escaped",
                "125.75",
                Some("false"),
                r#"{"ref_escaped": 125.75}"#,
            ),
            ("ref_missing", "7", Some("false"), r#"{"ref_missing": 7}"#),
            (
                "ref_described",
                "3",
                Some("false"),
                r#"{"ref_described": 3}"#,
            ),
            (
                "ref_object",
                r#"{"stop_after": null}"#,
                Some("false"),
                r#"{"ref_object": {"stop_after": null}}"#,
            ),
            (
                "const_number",
                "1.5",
                Some("false"),
                r#"{"const_number": 1.5}"#,
            ),
            (
                "const_bool",
                "false",
                Some("false"),
                r#"{"const_bool": false}"#,
            ),
            ("const_int", "-1", Some("false"), r#"{"const_int": -1}"#),
            (
                "nullable_const",
                "-1",
                Some("false"),
                r#"{"nullable_const": -1}"#,
            ),
            (
                "nullable_const",
                "null",
                Some("false"),
                r#"{"nullable_const": null}"#,
            ),
            (
                "not_string",
                "-2500",
                Some("false"),
                r#"{"not_string": -2500}"#,
            ),
            ("untyped", "-31", Some("false"), r#"{"untyped": -31}"#),
            ("untyped", "null", Some("false"), r#"{"untyped": null}"#),
            ("untyped", "true", Some("false"), r#"{"untyped": true}"#),
            ("described", "0.5", Some("false"), r#"{"described": 0.5}"#),
            (
                "open_union",
                "true",
                Some("false"),
                r#"{"open_union": true}"#,
            ),
            (
                "untyped_object",
                r#"{"amount": -31}"#,
                Some("false"),
                r#"{"untyped_object": {"amount": -31}}"#,
            ),
            (
                "untyped_items",
                "[1843920175529104, null, false]",
                Some("false"),
                r#"{"untyped_items": [1843920175529104, null, false]}"#,
            ),
            // the model writes text (string="true"): a resolved type still converts it
            (
                "ref_int",
                "735774675",
                Some("true"),
                r#"{"ref_int": 735774675}"#,
            ),
            ("ref_bool", "false", Some("true"), r#"{"ref_bool": false}"#),
            (
                "ref_encoded",
                "125.75",
                Some("true"),
                r#"{"ref_encoded": 125.75}"#,
            ),
            (
                "const_number",
                "1.5",
                Some("true"),
                r#"{"const_number": 1.5}"#,
            ),
            (
                "const_bool",
                "false",
                Some("true"),
                r#"{"const_bool": false}"#,
            ),
            (
                "nullable_const",
                "-1",
                Some("true"),
                r#"{"nullable_const": -1}"#,
            ),
            ("open_union", "7", Some("true"), r#"{"open_union": 7}"#),
            (
                "open_union",
                "seven",
                Some("true"),
                r#"{"open_union": "seven"}"#,
            ),
            // text stays text where the schema names no other type
            ("untyped", "-31", Some("true"), r#"{"untyped": "-31"}"#),
            (
                "not_string",
                "abc",
                Some("true"),
                r#"{"not_string": "abc"}"#,
            ),
            ("ref_missing", "7", Some("true"), r#"{"ref_missing": "7"}"#),
            // nested schemas are followed through $ref, prefixItems, additionalProperties and allOf
            (
                "ref_object",
                r#"{"stop_after": "null"}"#,
                Some("false"),
                r#"{"ref_object": {"stop_after": null}}"#,
            ),
            (
                "list",
                r#"{"value": "1", "next": {"value": "2", "next": {"value": 3}}}"#,
                Some("false"),
                r#"{"list": {"value": 1, "next": {"value": 2, "next": {"value": 3}}}}"#,
            ),
            (
                "tuple",
                r#"[5, "6"]"#,
                Some("false"),
                r#"{"tuple": ["5", 6]}"#,
            ),
            (
                "map",
                r#"{"x_signups": "-12", "x_refunds": 340}"#,
                Some("false"),
                r#"{"map": {"x_signups": -12, "x_refunds": 340}}"#,
            ),
            (
                "merged",
                r#"{"count": "2", "label": 3}"#,
                Some("false"),
                r#"{"merged": {"count": 2, "label": "3"}}"#,
            ),
        ] {
            let body = format!("\n{}\n", param(name, value, string));
            assert_eq!(
                invoke_arguments(&body, "f", &tools),
                expected,
                "{name}={value:?} string={string:?}"
            );
        }
    }

    /// DI: a root schema that is a `$ref` or an `allOf` has no `properties` key of its own.
    #[test]
    fn root_properties_are_found_through_a_ref_or_a_combinator() {
        let by_ref = tool_with(json!({
            "$ref": "#/$defs/args",
            "$defs": {"args": {"type": "object", "properties": {"count": {"type": "integer"}}}}
        }));
        let by_all_of = tool_with(json!({
            "allOf": [{"type": "object", "properties": {"count": {"type": "integer"}}}]
        }));
        let body = param("count", "12", Some("true"));
        assert_eq!(invoke_arguments(&body, "f", &by_ref), r#"{"count": 12}"#);
        assert_eq!(invoke_arguments(&body, "f", &by_all_of), r#"{"count": 12}"#);
        // a self-referencing schema ends the walk instead of looping
        let looping = tool_with(json!({
            "type": "object",
            "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}},
            "properties": {"x": {"$ref": "#/$defs/a"}}
        }));
        let body = param("x", "5", Some("false"));
        assert_eq!(invoke_arguments(&body, "f", &looping), r#"{"x": 5}"#);
    }

    /// DI: in a tagged union the same key has a different type in each branch, so no branch is picked and
    /// the value keeps the JSON type the model gave it. Branches that agree are still used.
    #[test]
    fn a_key_typed_differently_by_union_branches_is_left_alone() {
        let tools = tool_with(json!({
            "type": "object",
            "$defs": {"qty": {"type": "integer"}},
            "properties": {
                "entry": {"oneOf": [
                    {"type": "object", "properties": {
                        "type": {"const": "note"}, "value": {"type": "string"}}},
                    {"type": "object", "properties": {
                        "type": {"const": "adjustment_cents"}, "value": {"type": "integer"}}},
                    {"type": "object", "properties": {
                        "type": {"const": "yes_no"}, "value": {"type": "boolean"}}},
                    {"type": "object", "properties": {
                        "type": {"const": "divider"}, "value": {"type": "null"}}}
                ]},
                "nullable": {"anyOf": [
                    {"type": "object", "properties": {"count": {"type": "integer"}}},
                    {"type": "null"}]},
                "agreeing": {"anyOf": [
                    {"type": "object", "properties": {"count": {"$ref": "#/$defs/qty"}, "a": {}}},
                    {"type": "object", "properties": {"count": {"$ref": "#/$defs/qty"}, "b": {}}}]},
                "nested": {"allOf": [{"oneOf": [
                    {"type": "object", "properties": {"value": {"type": "string"}}},
                    {"type": "object", "properties": {"value": {"type": "integer"}}}]}],
                    "additionalProperties": {"type": "string"}}
            }
        }));
        for (name, value, expected) in [
            (
                "entry",
                r#"{"type": "adjustment_cents", "value": 125000}"#,
                r#"{"entry": {"type": "adjustment_cents", "value": 125000}}"#,
            ),
            (
                "entry",
                r#"{"type": "yes_no", "value": true}"#,
                r#"{"entry": {"type": "yes_no", "value": true}}"#,
            ),
            (
                "entry",
                r#"{"type": "divider", "value": null}"#,
                r#"{"entry": {"type": "divider", "value": null}}"#,
            ),
            (
                "entry",
                r#"{"type": "note", "value": "125000"}"#,
                r#"{"entry": {"type": "note", "value": "125000"}}"#,
            ),
            // one branch describes the key, or every branch describes it the same way: coerced as before
            (
                "nullable",
                r#"{"count": "3"}"#,
                r#"{"nullable": {"count": 3}}"#,
            ),
            (
                "agreeing",
                r#"{"count": "3"}"#,
                r#"{"agreeing": {"count": 3}}"#,
            ),
            // an ambiguous key does not fall back to `additionalProperties`
            ("nested", r#"{"value": 7}"#, r#"{"nested": {"value": 7}}"#),
        ] {
            let body = format!("\n{}\n", param(name, value, Some("false")));
            assert_eq!(
                invoke_arguments(&body, "f", &tools),
                expected,
                "{name}={value:?}"
            );
        }
    }

    /// DI: `-` and `_` in a top-level parameter name are restored to the schema's spelling.
    #[test]
    fn a_parameter_name_written_with_the_other_separator_is_restored() {
        let tools = tool_with(json!({
            "type": "object",
            "properties": {
                "reminder-minutes": {"type": ["integer", "null"]},
                "X-Target-Temp-C": {"type": "number"},
                "plain_name": {"type": "string"},
                "a-b": {"type": "integer"},
                "a_b": {"type": "string"},
                "taken": {"type": "integer"},
                "ta-ken": {"type": "integer"}
            }
        }));
        for (params, expected) in [
            (
                param("reminder_minutes", "null", Some("false")),
                r#"{"reminder-minutes": null}"#,
            ),
            // the restored name is the one whose schema coerces the value
            (
                param("X_Target_Temp_C", "21.5", Some("true")),
                r#"{"X-Target-Temp-C": 21.5}"#,
            ),
            (
                param("plain-name", "x", Some("true")),
                r#"{"plain_name": "x"}"#,
            ),
            // a declared name is never touched, also when another property differs only by separator
            (param("a_b", "7", Some("true")), r#"{"a_b": "7"}"#),
            (param("a-b", "7", Some("true")), r#"{"a-b": 7}"#),
            // no declared property matches, or the match is already in the call: left as written
            (param("un_known", "1", Some("false")), r#"{"un_known": 1}"#),
            (
                format!(
                    "{}\n{}",
                    param("ta_ken", "1", Some("false")),
                    param("ta-ken", "2", Some("false"))
                ),
                r#"{"ta_ken": 1, "ta-ken": 2}"#,
            ),
        ] {
            assert_eq!(invoke_arguments(&params, "f", &tools), expected, "{params}");
        }
    }

    #[test]
    fn wrapper_arguments_are_unwrapped_like_vllm() {
        let tools = probe_tools();
        for (params, expected) in [
            (
                param("arguments", r#"{"s": "x", "n": 2.0}"#, Some("false")),
                r#"{"s": "x", "n": 2}"#,
            ),
            (
                param("input", r#"{"s": "y"}"#, Some("true")),
                r#"{"s": "y"}"#,
            ),
            (
                param("arguments", r#"{"zz": 1}"#, Some("false")),
                r#"{"arguments": {"zz": 1}}"#,
            ),
            (
                param("input", "{nope", Some("true")),
                r#"{"input": "{nope"}"#,
            ),
            (
                param("arguments", r#"{"s": "x"}"#, Some("false")) + &param("s", "y", Some("true")),
                r#"{"arguments": {"s": "x"}, "s": "y"}"#,
            ),
        ] {
            assert_eq!(invoke_arguments(&params, "f", &tools), expected, "{params}");
        }
    }

    #[test]
    fn parameters_follow_vllms_regex() {
        let open = "<｜DSML｜ parameter name=\"city\" string=\"true\">";
        for (body, expected) in [
            (
                format!(
                    "{open}Paris\n<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>"
                ),
                r#"{"city": "Paris\n", "days": 2}"#,
            ),
            (format!("{open}Par"), "{}"),
            (
                "<｜DSML｜ parameter name=\"days\" string=\"false\">1\n".to_string(),
                "{}",
            ),
            (
                "<｜DSML｜ parameter  name=\"city\"  string=\"true\" >Rome</｜DSML｜ parameter>"
                    .to_string(),
                r#"{"city": "Rome"}"#,
            ),
            (
                format!("junk {}more", param("city", "Oslo", Some("true"))),
                r#"{"city": "Oslo"}"#,
            ),
            (
                param("city", "A", Some("true"))
                    + &param("days", "1", Some("false"))
                    + &param("city", "B", Some("true")),
                r#"{"city": "B", "days": 1}"#,
            ),
            ("<｜DSML｜ parameter name=\"ci".to_string(), "{}"),
            (param("v", "NaN", None), r#"{"v": NaN}"#),
            (
                param("v", "\"a\\u00e9\\ud83d\\ude00\\n\"", Some("false")),
                "{\"v\": \"aé😀\\n\"}",
            ),
            (param("v", "\u{1}x", Some("true")), r#"{"v": "\u0001x"}"#),
        ] {
            assert_eq!(
                dumps(&Py::Dict(dsml_parameters(&body))),
                expected,
                "{body:?}"
            );
        }
    }
}
