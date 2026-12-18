//! Pure-Rust ONNX float32 -> float16 conversion for `birefnet-general-fp16`.
//!
//! The public entry points take an ONNX model and return a converted model
//! where FLOAT initializers become FLOAT16 while graph inputs and outputs stay
//! FLOAT (casts are inserted at the graph boundary).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use crate::error::{RembgError, Result};
use prost::Message;

#[allow(clippy::all, clippy::pedantic, missing_docs)]
mod proto {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

use proto::{
    AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
    attribute_proto::AttributeType, tensor_proto::DataType, type_proto,
};

const FLOAT: i32 = DataType::Float as i32;
const FLOAT16: i32 = DataType::Float16 as i32;
const ATTR_INT: i32 = AttributeType::Int as i32;
const ATTR_TENSOR: i32 = AttributeType::Tensor as i32;

/// Convert a float32 ONNX file and write the float16 model to `target`.
///
/// The converted model is written to a temporary file in the target directory
/// and then renamed into place, so an interrupted conversion never leaves a
/// partial target file.
pub fn convert_float_to_float16_file(source: &Path, target: &Path) -> Result<()> {
    let bytes = std::fs::read(source)?;
    let converted = convert_float_to_float16(&bytes)?;

    let parent = target.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent {
        std::fs::create_dir_all(parent)?;
    }
    let temp_dir = parent.unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(temp_dir)?;
    temp.write_all(&converted)?;
    temp.as_file().sync_all()?;
    temp.persist(target)
        .map_err(|err| RembgError::Io(err.error))?;
    Ok(())
}

/// Convert float32 ONNX bytes and return the float16 model bytes.
pub fn convert_float_to_float16(input: &[u8]) -> Result<Vec<u8>> {
    let mut model = ModelProto::decode(input)
        .map_err(|err| RembgError::InvalidInput(format!("invalid ONNX protobuf: {err}")))?;
    let graph = model
        .graph
        .as_mut()
        .ok_or_else(|| RembgError::InvalidInput("ONNX model is missing a graph".to_owned()))?;
    convert_graph(graph)?;
    Ok(model.encode_to_vec())
}

/// Convert to float16 after clamping to the safe range, matching
/// `onnxconverter_common`'s clamping before casting so weights never become inf.
fn to_f16(value: f32) -> half::f16 {
    if !value.is_finite() {
        return half::f16::from_f32(value);
    }
    let mut clamped = value.clamp(-10_000.0, 10_000.0);
    if clamped != 0.0 && clamped.abs() < 1e-7 {
        clamped = clamped.signum() * 1e-7;
    }
    half::f16::from_f32(clamped)
}

fn convert_graph(graph: &mut GraphProto) -> Result<()> {
    convert_graph_internal(graph)?;

    // In IR <= 3 an initializer may also appear in graph.input; it has already
    // been converted to FLOAT16, so it must not get an input Cast.
    let initializer_names: HashSet<String> = graph
        .initializer
        .iter()
        .filter(|tensor| !tensor.name.is_empty())
        .map(|tensor| tensor.name.clone())
        .collect();
    let float_inputs: Vec<String> = graph
        .input
        .iter()
        .filter(|info| {
            !info.name.is_empty()
                && is_float_value_info(info)
                && !initializer_names.contains(&info.name)
        })
        .map(|info| info.name.clone())
        .collect();
    let float_outputs: Vec<String> = graph
        .output
        .iter()
        .filter(|info| !info.name.is_empty() && is_float_value_info(info))
        .map(|info| info.name.clone())
        .collect();

    let mut used_names = HashSet::new();
    let mut node_names = HashSet::new();
    for info in graph
        .input
        .iter()
        .chain(graph.output.iter())
        .chain(graph.value_info.iter())
    {
        if !info.name.is_empty() {
            used_names.insert(info.name.clone());
        }
    }
    for init in &graph.initializer {
        if !init.name.is_empty() {
            used_names.insert(init.name.clone());
        }
    }
    for sparse in &graph.sparse_initializer {
        if let Some(values) = &sparse.values {
            if !values.name.is_empty() {
                used_names.insert(values.name.clone());
            }
        }
    }
    for node in &graph.node {
        for input in &node.input {
            if !input.is_empty() {
                used_names.insert(input.clone());
            }
        }
        for output in &node.output {
            if !output.is_empty() {
                used_names.insert(output.clone());
            }
        }
        if !node.name.is_empty() {
            node_names.insert(node.name.clone());
        }
    }

    // Cast each FLOAT graph input to FLOAT16 and point internal consumers at
    // the cast output. The new Cast nodes themselves are added afterwards so
    // their input keeps referring to the original graph input name.
    let mut input_map: HashMap<String, String> = HashMap::new();
    let mut input_casts = Vec::new();
    for name in &float_inputs {
        if input_map.contains_key(name) {
            continue;
        }
        let fp16_name = unique_name(&format!("{name}__fp16"), &mut used_names);
        let cast_name = unique_name(&format!("{name}__to_fp16"), &mut node_names);
        input_map.insert(name.clone(), fp16_name.clone());
        input_casts.push(make_cast_node(&cast_name, name, &fp16_name, FLOAT16));
    }
    for node in &mut graph.node {
        for input in &mut node.input {
            if let Some(replacement) = input_map.get(input) {
                *input = replacement.clone();
            }
        }
    }

    // Rename the internal producer of each FLOAT graph output to FLOAT16 and
    // cast it back to FLOAT under the original output name.
    let mut output_casts = Vec::new();
    for name in &float_outputs {
        let mut producer = None;
        for (node_idx, node) in graph.node.iter().enumerate() {
            if let Some(out_idx) = node.output.iter().position(|output| output == name) {
                producer = Some((node_idx, out_idx));
                break;
            }
        }

        let fp16_source = if let Some((node_idx, out_idx)) = producer {
            let fp16_name = unique_name(&format!("{name}__fp16"), &mut used_names);
            graph.node[node_idx].output[out_idx] = fp16_name.clone();
            for (idx, node) in graph.node.iter_mut().enumerate() {
                if idx == node_idx {
                    continue;
                }
                for input in &mut node.input {
                    if input == name {
                        *input = fp16_name.clone();
                    }
                }
            }
            fp16_name
        } else if let Some(source) = input_map.get(name) {
            // Graph output directly aliases a graph input; the input cast
            // already produces the float16 value.
            source.clone()
        } else if initializer_names.contains(name) {
            // Graph output is an initializer; rename the converted initializer
            // and cast it back to FLOAT under the original output name.
            let fp16_name = unique_name(&format!("{name}__fp16"), &mut used_names);
            if let Some(initializer) = graph
                .initializer
                .iter_mut()
                .find(|tensor| tensor.name == *name)
            {
                initializer.name = fp16_name.clone();
            }
            for node in &mut graph.node {
                for input in &mut node.input {
                    if input == name {
                        *input = fp16_name.clone();
                    }
                }
            }
            fp16_name
        } else {
            return Err(RembgError::InvalidInput(format!(
                "graph output '{name}' has no producer"
            )));
        };

        let cast_name = unique_name(&format!("{name}__to_fp32"), &mut node_names);
        output_casts.push(make_cast_node(&cast_name, &fp16_source, name, FLOAT));
    }

    input_casts.append(&mut graph.node);
    input_casts.extend(output_casts);
    graph.node = input_casts;
    Ok(())
}

/// Convert tensor data, Constant/Cast attributes and nested graphs. Boundary
/// casts are only inserted for the top-level graph.
fn convert_graph_internal(graph: &mut GraphProto) -> Result<()> {
    for initializer in &mut graph.initializer {
        convert_tensor(initializer)?;
    }
    for sparse in &mut graph.sparse_initializer {
        if let Some(values) = sparse.values.as_mut() {
            convert_tensor(values)?;
        }
    }
    for node in &mut graph.node {
        convert_node(node)?;
    }

    let io_names: HashSet<String> = graph
        .input
        .iter()
        .chain(graph.output.iter())
        .map(|info| info.name.clone())
        .collect();
    for info in &mut graph.value_info {
        if !io_names.contains(&info.name) && is_float_value_info(info) {
            set_tensor_elem_type(info, FLOAT16);
        }
    }
    Ok(())
}

fn convert_node(node: &mut NodeProto) -> Result<()> {
    let is_onnx = node.domain.is_empty() || node.domain == "ai.onnx";
    let is_constant = is_onnx && node.op_type == "Constant";
    let is_cast = is_onnx && node.op_type == "Cast";

    for attr in &mut node.attribute {
        if attr.name == "value" {
            if let Some(tensor) = attr.t.as_mut() {
                convert_tensor(tensor)?;
            }
        }
        if is_constant && attr.name == "value_float" {
            let value = attr.f;
            attr.name = "value".to_owned();
            attr.r#type = ATTR_TENSOR;
            attr.f = 0.0;
            attr.floats.clear();
            attr.t = Some(TensorProto {
                dims: Vec::new(),
                data_type: FLOAT16,
                raw_data: to_f16(value).to_le_bytes().to_vec(),
                ..Default::default()
            });
        } else if is_constant && attr.name == "value_floats" {
            let values = std::mem::take(&mut attr.floats);
            let mut raw_data = Vec::with_capacity(values.len() * 2);
            for value in &values {
                raw_data.extend_from_slice(&to_f16(*value).to_le_bytes());
            }
            attr.name = "value".to_owned();
            attr.r#type = ATTR_TENSOR;
            attr.t = Some(TensorProto {
                dims: vec![values.len() as i64],
                data_type: FLOAT16,
                raw_data,
                ..Default::default()
            });
        }
        if is_cast && attr.name == "to" && attr.i == i64::from(FLOAT) {
            attr.i = i64::from(FLOAT16);
        }
        if let Some(subgraph) = attr.g.as_mut() {
            convert_graph_internal(subgraph)?;
        }
        for subgraph in &mut attr.graphs {
            convert_graph_internal(subgraph)?;
        }
        if let Some(sparse) = attr.sparse_tensor.as_mut() {
            if let Some(values) = sparse.values.as_mut() {
                convert_tensor(values)?;
            }
        }
        for sparse in &mut attr.sparse_tensors {
            if let Some(values) = sparse.values.as_mut() {
                convert_tensor(values)?;
            }
        }
    }
    Ok(())
}

fn convert_tensor(tensor: &mut TensorProto) -> Result<()> {
    if tensor.data_type != FLOAT {
        return Ok(());
    }
    if !tensor.external_data.is_empty() {
        return Err(RembgError::InvalidInput(format!(
            "external tensor data is not supported for FLOAT tensor '{}'",
            tensor.name
        )));
    }
    if !tensor.raw_data.is_empty() && tensor.raw_data.len() % 4 != 0 {
        return Err(RembgError::InvalidInput(format!(
            "FLOAT tensor '{}' raw_data length {} is not a multiple of 4",
            tensor.name,
            tensor.raw_data.len()
        )));
    }

    tensor.data_type = FLOAT16;
    if !tensor.raw_data.is_empty() {
        let raw = std::mem::take(&mut tensor.raw_data);
        let mut converted = Vec::with_capacity(raw.len() / 2);
        for chunk in raw.chunks_exact(4) {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            converted.extend_from_slice(&to_f16(value).to_le_bytes());
        }
        tensor.raw_data = converted;
        tensor.float_data.clear();
    } else if !tensor.float_data.is_empty() {
        let values = std::mem::take(&mut tensor.float_data);
        let mut converted = Vec::with_capacity(values.len() * 2);
        for value in values {
            converted.extend_from_slice(&to_f16(value).to_le_bytes());
        }
        tensor.raw_data = converted;
    }
    Ok(())
}

fn is_float_value_info(info: &ValueInfoProto) -> bool {
    matches!(
        info.r#type.as_ref().and_then(|ty| ty.value.as_ref()),
        Some(type_proto::Value::TensorType(tensor)) if tensor.elem_type == FLOAT
    )
}

fn set_tensor_elem_type(info: &mut ValueInfoProto, elem_type: i32) -> bool {
    if let Some(type_proto::Value::TensorType(tensor)) =
        info.r#type.as_mut().and_then(|ty| ty.value.as_mut())
    {
        tensor.elem_type = elem_type;
        true
    } else {
        false
    }
}

fn make_cast_node(name: &str, input: &str, output: &str, to: i32) -> NodeProto {
    NodeProto {
        input: vec![input.to_owned()],
        output: vec![output.to_owned()],
        name: name.to_owned(),
        op_type: "Cast".to_owned(),
        attribute: vec![AttributeProto {
            name: "to".to_owned(),
            r#type: ATTR_INT,
            i: i64::from(to),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn unique_name(base: &str, used: &mut HashSet<String>) -> String {
    if used.insert(base.to_owned()) {
        return base.to_owned();
    }
    let mut suffix = 1u32;
    loop {
        let candidate = format!("{base}_{suffix}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}
