//! Pure-Rust ONNX float32 -> float16 conversion for `birefnet-general-fp16`.
//!
//! The public entry points take an ONNX model and return a converted model
//! where FLOAT initializers become FLOAT16 while graph inputs and outputs stay
//! FLOAT (casts are inserted at the graph boundary). Operators that cannot run
//! in float16 (matching `onnxconverter_common`'s default block list) and
//! float-only operator inputs (such as Resize's `scales`) stay float32, with
//! casts inserted where needed to keep the graph type-consistent.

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
    AttributeProto, GraphProto, ModelProto, NodeProto, SparseTensorProto, TensorProto,
    ValueInfoProto, attribute_proto::AttributeType, tensor_proto::DataType, type_proto,
};

const FLOAT: i32 = DataType::Float as i32;
const FLOAT16: i32 = DataType::Float16 as i32;
const INT32: i32 = DataType::Int32 as i32;
const INT64: i32 = DataType::Int64 as i32;
const UINT8: i32 = DataType::Uint8 as i32;
const BOOL: i32 = DataType::Bool as i32;
const STRING: i32 = DataType::String as i32;
const ATTR_INT: i32 = AttributeType::Int as i32;
const ATTR_TENSOR: i32 = AttributeType::Tensor as i32;

/// Maximum supported input ONNX model size in bytes (2 GiB).
///
/// This bounds the memory amplification of the converter's decode/re-encode
/// pipeline. Use [`convert_float_to_float16_with_limit`] for a custom limit.
pub const MAX_MODEL_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Operators that `onnxconverter_common` / ONNX Runtime's float16 converter
/// leaves in float32 by default.
const DEFAULT_OP_BLOCK_LIST: &[&str] = &[
    "ArrayFeatureExtractor",
    "Binarizer",
    "CastMap",
    "CategoryMapper",
    "DictVectorizer",
    "FeatureVectorizer",
    "Imputer",
    "LabelEncoder",
    "LinearClassifier",
    "LinearRegressor",
    "Normalizer",
    "OneHotEncoder",
    "RandomUniformLike",
    "SVMClassifier",
    "SVMRegressor",
    "Scaler",
    "TreeEnsembleClassifier",
    "TreeEnsembleRegressor",
    "TreeEnsemble",
    "ZipMap",
    "NonMaxSuppression",
    "TopK",
    "RoiAlign",
    "Range",
    "CumSum",
    "Min",
    "Max",
    "Upsample",
];

/// Convert a float32 ONNX file and write the float16 model to `target`.
///
/// The converted model is written to a temporary file in the target directory
/// and then renamed into place, so an interrupted conversion never leaves a
/// partial target file.
pub fn convert_float_to_float16_file(source: &Path, target: &Path) -> Result<()> {
    let metadata = std::fs::metadata(source)?;
    if metadata.len() > MAX_MODEL_BYTES as u64 {
        return Err(RembgError::InvalidInput(format!(
            "ONNX model file '{}' is {} bytes, exceeding the maximum supported size of {} bytes",
            source.display(),
            metadata.len(),
            MAX_MODEL_BYTES
        )));
    }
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
    convert_float_to_float16_with_limit(input, MAX_MODEL_BYTES)
}

/// Convert float32 ONNX bytes with an explicit maximum input size.
///
/// Inputs larger than `max_bytes` are rejected before protobuf decoding.
pub fn convert_float_to_float16_with_limit(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    if input.len() > max_bytes {
        return Err(RembgError::InvalidInput(format!(
            "ONNX model is {} bytes, exceeding the maximum supported size of {} bytes",
            input.len(),
            max_bytes
        )));
    }
    let mut model = ModelProto::decode(input)
        .map_err(|err| RembgError::InvalidInput(format!("invalid ONNX protobuf: {err}")))?;
    validate_no_external_data(&model)?;
    let graph = model
        .graph
        .as_mut()
        .ok_or_else(|| RembgError::InvalidInput("ONNX model is missing a graph".to_owned()))?;
    let opset = model
        .opset_import
        .iter()
        .filter(|opset| opset.domain.is_empty() || opset.domain == "ai.onnx")
        .map(|opset| opset.version)
        .max()
        .unwrap_or(11);
    let outer_values = OuterValues::new();
    convert_graph(graph, opset, true, &outer_values)?;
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

#[derive(Clone)]
struct OuterValue {
    name: String,
    elem_type: i32,
}

type OuterValues = HashMap<String, OuterValue>;

fn is_onnx_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

fn is_blocked_op(op_type: &str) -> bool {
    DEFAULT_OP_BLOCK_LIST.contains(&op_type)
}

fn is_always_float_op(op_type: &str) -> bool {
    matches!(op_type, "Resize" | "GroupNorm" | "SkipGroupNorm")
}

/// Input indices whose type is fixed to float32 by the operator schema.
///
/// Resize-10 has `[X, scales]`; Resize-11+ has `[X, roi, scales, sizes]`.
fn always_float_input_indices(op_type: &str, opset: i64) -> &'static [usize] {
    match op_type {
        "Resize" => {
            if opset <= 10 {
                &[1]
            } else {
                &[2]
            }
        }
        "GroupNorm" | "SkipGroupNorm" => &[1, 2],
        _ => &[],
    }
}

fn validate_tensor_no_external(tensor: &TensorProto) -> Result<()> {
    if !tensor.external_data.is_empty() {
        return Err(RembgError::InvalidInput(format!(
            "external tensor data is not supported for tensor '{}'",
            tensor.name
        )));
    }
    Ok(())
}

fn validate_sparse_tensors(sparse: &SparseTensorProto) -> Result<()> {
    if let Some(values) = sparse.values.as_ref() {
        validate_tensor_no_external(values)?;
    }
    if let Some(indices) = sparse.indices.as_ref() {
        validate_tensor_no_external(indices)?;
    }
    Ok(())
}

fn validate_attribute_tensors(attribute: &AttributeProto) -> Result<()> {
    if let Some(tensor) = attribute.t.as_ref() {
        validate_tensor_no_external(tensor)?;
    }
    for tensor in &attribute.tensors {
        validate_tensor_no_external(tensor)?;
    }
    if let Some(sparse) = attribute.sparse_tensor.as_ref() {
        validate_sparse_tensors(sparse)?;
    }
    for sparse in &attribute.sparse_tensors {
        validate_sparse_tensors(sparse)?;
    }
    if let Some(graph) = attribute.g.as_ref() {
        validate_graph_tensors(graph)?;
    }
    for graph in &attribute.graphs {
        validate_graph_tensors(graph)?;
    }
    Ok(())
}

fn validate_node_tensors(node: &NodeProto) -> Result<()> {
    for attribute in &node.attribute {
        validate_attribute_tensors(attribute)?;
    }
    Ok(())
}

fn validate_graph_tensors(graph: &GraphProto) -> Result<()> {
    for initializer in &graph.initializer {
        validate_tensor_no_external(initializer)?;
    }
    for sparse in &graph.sparse_initializer {
        validate_sparse_tensors(sparse)?;
    }
    for node in &graph.node {
        validate_node_tensors(node)?;
    }
    Ok(())
}

/// Reject external-data tensors everywhere, regardless of element type.
fn validate_no_external_data(model: &ModelProto) -> Result<()> {
    if let Some(graph) = model.graph.as_ref() {
        validate_graph_tensors(graph)?;
    }
    for training in &model.training_info {
        if let Some(graph) = training.initialization.as_ref() {
            validate_graph_tensors(graph)?;
        }
        if let Some(graph) = training.algorithm.as_ref() {
            validate_graph_tensors(graph)?;
        }
    }
    for function in &model.functions {
        for attribute in &function.attribute_proto {
            validate_attribute_tensors(attribute)?;
        }
        for node in &function.node {
            validate_node_tensors(node)?;
        }
    }
    Ok(())
}

fn value_info_elem_type(info: &ValueInfoProto) -> Option<i32> {
    match info.r#type.as_ref()?.value.as_ref()? {
        type_proto::Value::TensorType(tensor) => Some(tensor.elem_type),
        _ => None,
    }
}

fn known_type(types: &HashMap<String, i32>, name: &str) -> Option<i32> {
    types.get(name).copied().filter(|&elem_type| elem_type != 0)
}

fn set_type_if_absent(types: &mut HashMap<String, i32>, name: &str, elem_type: i32) {
    if name.is_empty() || elem_type == 0 {
        return;
    }
    if known_type(types, name).is_none() {
        types.insert(name.to_owned(), elem_type);
    }
}

fn find_attribute<'a>(node: &'a NodeProto, name: &str) -> Option<&'a AttributeProto> {
    node.attribute.iter().find(|attr| attr.name == name)
}

fn constant_output_type(node: &NodeProto) -> Option<i32> {
    for attr in &node.attribute {
        match attr.name.as_str() {
            "value" => {
                if let Some(tensor) = attr.t.as_ref() {
                    return Some(tensor.data_type);
                }
            }
            "sparse_value" => {
                if let Some(values) = attr
                    .sparse_tensor
                    .as_ref()
                    .and_then(|sparse| sparse.values.as_ref())
                {
                    return Some(values.data_type);
                }
            }
            "value_float" | "value_floats" => return Some(FLOAT),
            "value_int" | "value_ints" => return Some(INT64),
            "value_string" | "value_strings" => return Some(STRING),
            _ => {}
        }
    }
    None
}

fn subgraph_output_types(node: &NodeProto) -> Vec<Option<i32>> {
    let graph = node
        .attribute
        .iter()
        .find(|attr| attr.name == "then_branch" || attr.name == "else_branch")
        .and_then(|attr| attr.g.as_ref());
    graph
        .map(|graph| graph.output.iter().map(value_info_elem_type).collect())
        .unwrap_or_default()
}

fn infer_control_flow_types(node: &NodeProto, types: &mut HashMap<String, i32>) {
    match node.op_type.as_str() {
        "If" => {
            let branch_types = subgraph_output_types(node);
            for (index, output) in node.output.iter().enumerate() {
                if let Some(Some(elem_type)) = branch_types.get(index) {
                    set_type_if_absent(types, output, *elem_type);
                }
            }
        }
        "Loop" => {
            let body = find_attribute(node, "body").and_then(|attr| attr.g.as_ref());
            let loop_carried = node.input.len().saturating_sub(2);
            for (index, output) in node.output.iter().enumerate() {
                let elem_type = if index < loop_carried {
                    node.input
                        .get(index + 2)
                        .and_then(|name| known_type(types, name))
                        .or_else(|| {
                            body.and_then(|graph| {
                                graph.input.get(index + 2).and_then(value_info_elem_type)
                            })
                        })
                } else {
                    body.and_then(|graph| {
                        graph
                            .output
                            .get(1 + loop_carried + (index - loop_carried))
                            .and_then(value_info_elem_type)
                    })
                };
                if let Some(elem_type) = elem_type {
                    set_type_if_absent(types, output, elem_type);
                }
            }
        }
        "Scan" => {
            let body = find_attribute(node, "body").and_then(|attr| attr.g.as_ref());
            for (index, output) in node.output.iter().enumerate() {
                let elem_type = body.and_then(|graph| {
                    graph
                        .output
                        .get(index)
                        .and_then(value_info_elem_type)
                        .or_else(|| graph.input.get(index).and_then(value_info_elem_type))
                });
                if let Some(elem_type) = elem_type {
                    set_type_if_absent(types, output, elem_type);
                }
            }
        }
        _ => {}
    }
}

fn infer_node_types(node: &NodeProto, types: &mut HashMap<String, i32>) {
    let is_onnx = is_onnx_domain(&node.domain);
    match node.op_type.as_str() {
        "Constant" if is_onnx => {
            if let (Some(output), Some(elem_type)) =
                (node.output.first(), constant_output_type(node))
            {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "Cast" if is_onnx => {
            if let (Some(output), Some(to)) = (
                node.output.first(),
                find_attribute(node, "to").map(|attr| attr.i as i32),
            ) {
                set_type_if_absent(types, output, to);
            }
            return;
        }
        "CastLike" => {
            let elem_type = node
                .input
                .get(1)
                .and_then(|name| known_type(types, name))
                .or_else(|| node.input.first().and_then(|name| known_type(types, name)));
            if let (Some(output), Some(elem_type)) = (node.output.first(), elem_type) {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "ConstantOfShape" => {
            let elem_type = find_attribute(node, "value")
                .and_then(|attr| attr.t.as_ref())
                .map_or(FLOAT, |tensor| tensor.data_type);
            if let Some(output) = node.output.first() {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "EyeLike" => {
            let elem_type = find_attribute(node, "dtype")
                .map(|attr| attr.i as i32)
                .filter(|&elem_type| elem_type != 0)
                .or_else(|| node.input.first().and_then(|name| known_type(types, name)));
            if let (Some(output), Some(elem_type)) = (node.output.first(), elem_type) {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "RandomNormal" | "RandomUniform" => {
            let elem_type = find_attribute(node, "dtype")
                .map(|attr| attr.i as i32)
                .filter(|&elem_type| elem_type != 0)
                .unwrap_or(FLOAT);
            if let Some(output) = node.output.first() {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "RandomNormalLike" | "RandomUniformLike" => {
            let elem_type = find_attribute(node, "dtype")
                .map(|attr| attr.i as i32)
                .filter(|&elem_type| elem_type != 0)
                .or_else(|| node.input.first().and_then(|name| known_type(types, name)));
            if let (Some(output), Some(elem_type)) = (node.output.first(), elem_type) {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "Bernoulli" => {
            if let (Some(output), Some(elem_type)) = (
                node.output.first(),
                node.input.first().and_then(|name| known_type(types, name)),
            ) {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "Multinomial" => {
            let elem_type = find_attribute(node, "dtype")
                .map(|attr| attr.i as i32)
                .filter(|&elem_type| elem_type != 0)
                .unwrap_or(INT32);
            if let Some(output) = node.output.first() {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "Shape" | "Size" | "ArgMax" | "ArgMin" | "NonMaxSuppression" | "NonZero"
        | "SequenceLength" => {
            if let Some(output) = node.output.first() {
                set_type_if_absent(types, output, INT64);
            }
            return;
        }
        "Equal" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" | "Not" | "And" | "Or"
        | "Xor" | "IsNaN" | "IsInf" => {
            if let Some(output) = node.output.first() {
                set_type_if_absent(types, output, BOOL);
            }
            return;
        }
        "Where" => {
            let elem_type = node
                .input
                .get(1)
                .and_then(|name| known_type(types, name))
                .or_else(|| node.input.get(2).and_then(|name| known_type(types, name)));
            if let (Some(output), Some(elem_type)) = (node.output.first(), elem_type) {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "OneHot" => {
            let elem_type = node
                .input
                .get(2)
                .and_then(|name| known_type(types, name))
                .or_else(|| node.output.first().and_then(|name| known_type(types, name)));
            if let (Some(output), Some(elem_type)) = (node.output.first(), elem_type) {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "QuantizeLinear" => {
            let elem_type = node
                .input
                .get(2)
                .and_then(|name| known_type(types, name))
                .unwrap_or(UINT8);
            if let Some(output) = node.output.first() {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "DequantizeLinear" => {
            let elem_type = node
                .input
                .get(1)
                .and_then(|name| known_type(types, name))
                .unwrap_or(FLOAT);
            if let Some(output) = node.output.first() {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "DynamicQuantizeLinear" => {
            let output_types = [UINT8, FLOAT, UINT8];
            for (output, elem_type) in node.output.iter().zip(output_types) {
                set_type_if_absent(types, output, elem_type);
            }
            return;
        }
        "TopK" => {
            if let Some(output) = node.output.first()
                && let Some(elem_type) = node.input.first().and_then(|name| known_type(types, name))
            {
                set_type_if_absent(types, output, elem_type);
            }
            if let Some(output) = node.output.get(1) {
                set_type_if_absent(types, output, INT64);
            }
            return;
        }
        "MaxPool" => {
            if let Some(output) = node.output.first()
                && let Some(elem_type) = node.input.first().and_then(|name| known_type(types, name))
            {
                set_type_if_absent(types, output, elem_type);
            }
            if let Some(output) = node.output.get(1) {
                set_type_if_absent(types, output, INT64);
            }
            return;
        }
        "Dropout" => {
            if let Some(output) = node.output.first()
                && let Some(elem_type) = node.input.first().and_then(|name| known_type(types, name))
            {
                set_type_if_absent(types, output, elem_type);
            }
            if let Some(output) = node.output.get(1) {
                set_type_if_absent(types, output, BOOL);
            }
            return;
        }
        "Unique" => {
            if let Some(output) = node.output.first()
                && let Some(elem_type) = node.input.first().and_then(|name| known_type(types, name))
            {
                set_type_if_absent(types, output, elem_type);
            }
            for output in node.output.iter().skip(1) {
                set_type_if_absent(types, output, INT64);
            }
            return;
        }
        "If" | "Loop" | "Scan" => {
            infer_control_flow_types(node, types);
            return;
        }
        op_type
            if op_type.starts_with("Sequence")
                || op_type == "SplitToSequence"
                || op_type == "ConcatFromSequence"
                || op_type.starts_with("Optional") =>
        {
            return;
        }
        _ => {}
    }

    let elem_type = node
        .input
        .iter()
        .filter(|name| !name.is_empty())
        .find_map(|name| known_type(types, name));
    if let Some(elem_type) = elem_type {
        for output in &node.output {
            set_type_if_absent(types, output, elem_type);
        }
    }
}

fn infer_original_types(graph: &GraphProto, outer: &OuterValues) -> HashMap<String, i32> {
    let mut types = HashMap::new();
    let mut local_defined = HashSet::new();
    for info in graph
        .input
        .iter()
        .chain(graph.output.iter())
        .chain(graph.value_info.iter())
    {
        if !info.name.is_empty()
            && let Some(elem_type) = value_info_elem_type(info)
        {
            types.entry(info.name.clone()).or_insert(elem_type);
        }
    }
    for info in &graph.input {
        if !info.name.is_empty() {
            local_defined.insert(info.name.clone());
        }
    }
    for initializer in &graph.initializer {
        if !initializer.name.is_empty() {
            types.insert(initializer.name.clone(), initializer.data_type);
            local_defined.insert(initializer.name.clone());
        }
    }
    for sparse in &graph.sparse_initializer {
        if let Some(values) = sparse.values.as_ref()
            && !values.name.is_empty()
        {
            types.insert(values.name.clone(), values.data_type);
            local_defined.insert(values.name.clone());
        }
    }
    for node in &graph.node {
        for output in &node.output {
            if !output.is_empty() {
                local_defined.insert(output.clone());
            }
        }
    }
    for (name, outer_value) in outer {
        if !local_defined.contains(name) && outer_value.elem_type != 0 {
            types.insert(name.clone(), outer_value.elem_type);
        }
    }
    for node in &graph.node {
        infer_node_types(node, &mut types);
    }
    types
}

fn convert_graph(
    graph: &mut GraphProto,
    opset: i64,
    keep_io_types: bool,
    inherited_outer: &OuterValues,
) -> Result<()> {
    let original_types = infer_original_types(graph, inherited_outer);
    let node_blocked: Vec<bool> = graph
        .node
        .iter()
        .map(|node| is_blocked_op(&node.op_type))
        .collect();

    let mut fp16_consumers = HashSet::new();
    let mut fp32_consumers = HashSet::new();
    for (node_idx, node) in graph.node.iter().enumerate() {
        let always_float = always_float_input_indices(&node.op_type, opset);
        let blocked = node_blocked[node_idx];
        for (input_idx, input) in node.input.iter().enumerate() {
            if input.is_empty() {
                continue;
            }
            if blocked || always_float.contains(&input_idx) {
                fp32_consumers.insert(input.clone());
            } else {
                fp16_consumers.insert(input.clone());
            }
        }
    }

    let float_outputs: Vec<String> = graph
        .output
        .iter()
        .filter(|info| !info.name.is_empty() && is_float_value_info(info))
        .map(|info| info.name.clone())
        .collect();
    let float_output_set: HashSet<String> = float_outputs.iter().cloned().collect();

    let convert_initializer: HashMap<String, bool> = graph
        .initializer
        .iter()
        .filter(|tensor| tensor.data_type == FLOAT && !tensor.name.is_empty())
        .map(|tensor| {
            let name = &tensor.name;
            let convert = fp16_consumers.contains(name)
                || float_output_set.contains(name)
                || !fp32_consumers.contains(name);
            (name.clone(), convert)
        })
        .collect();

    let convert_sparse: Vec<bool> = graph
        .sparse_initializer
        .iter()
        .map(|sparse| {
            let Some(values) = sparse.values.as_ref() else {
                return false;
            };
            if values.data_type != FLOAT || values.name.is_empty() {
                return false;
            }
            let name = &values.name;
            fp16_consumers.contains(name)
                || float_output_set.contains(name)
                || !fp32_consumers.contains(name)
        })
        .collect();

    let mut convert_constant = vec![false; graph.node.len()];
    for (node_idx, node) in graph.node.iter().enumerate() {
        if !is_onnx_domain(&node.domain) || node.op_type != "Constant" {
            continue;
        }
        let Some(output_name) = node.output.first().filter(|name| !name.is_empty()) else {
            continue;
        };
        let output_type =
            known_type(&original_types, output_name).or_else(|| constant_output_type(node));
        if output_type != Some(FLOAT) {
            continue;
        }
        convert_constant[node_idx] = fp16_consumers.contains(output_name)
            || float_output_set.contains(output_name)
            || !fp32_consumers.contains(output_name);
    }

    for initializer in &mut graph.initializer {
        if convert_initializer
            .get(&initializer.name)
            .copied()
            .unwrap_or(false)
        {
            convert_tensor(initializer)?;
        }
    }
    for (index, sparse) in graph.sparse_initializer.iter_mut().enumerate() {
        if convert_sparse.get(index).copied().unwrap_or(false)
            && let Some(values) = sparse.values.as_mut()
        {
            convert_tensor(values)?;
        }
    }

    let mut final_type: HashMap<String, i32> = HashMap::new();
    for info in &graph.input {
        if info.name.is_empty() {
            continue;
        }
        if is_float_value_info(info) {
            let elem_type = if keep_io_types { FLOAT } else { FLOAT16 };
            final_type.insert(info.name.clone(), elem_type);
        } else if let Some(elem_type) = value_info_elem_type(info) {
            final_type.insert(info.name.clone(), elem_type);
        }
    }
    for initializer in &graph.initializer {
        if initializer.name.is_empty() {
            continue;
        }
        let elem_type = if initializer.data_type == FLOAT
            && convert_initializer
                .get(&initializer.name)
                .copied()
                .unwrap_or(false)
        {
            FLOAT16
        } else {
            initializer.data_type
        };
        final_type.insert(initializer.name.clone(), elem_type);
    }
    for (index, sparse) in graph.sparse_initializer.iter().enumerate() {
        if let Some(values) = sparse.values.as_ref()
            && !values.name.is_empty()
        {
            let elem_type = if values.data_type == FLOAT
                && convert_sparse.get(index).copied().unwrap_or(false)
            {
                FLOAT16
            } else {
                values.data_type
            };
            final_type.insert(values.name.clone(), elem_type);
        }
    }
    for (node_idx, node) in graph.node.iter().enumerate() {
        let is_onnx = is_onnx_domain(&node.domain);
        for output_name in &node.output {
            if output_name.is_empty() {
                continue;
            }
            let original = known_type(&original_types, output_name);
            let elem_type = if node_blocked[node_idx] {
                original.unwrap_or(0)
            } else if is_onnx && node.op_type == "Constant" {
                if original == Some(FLOAT) && convert_constant[node_idx] {
                    FLOAT16
                } else {
                    original.unwrap_or(0)
                }
            } else if is_onnx && node.op_type == "Cast" {
                if original == Some(FLOAT) {
                    FLOAT16
                } else {
                    original.unwrap_or(0)
                }
            } else if original == Some(FLOAT) {
                FLOAT16
            } else {
                original.unwrap_or(0)
            };
            final_type.insert(output_name.clone(), elem_type);
        }
    }

    let initializer_names: HashSet<String> = graph
        .initializer
        .iter()
        .filter(|tensor| !tensor.name.is_empty())
        .map(|tensor| tensor.name.clone())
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
    for initializer in &graph.initializer {
        if !initializer.name.is_empty() {
            used_names.insert(initializer.name.clone());
        }
    }
    for sparse in &graph.sparse_initializer {
        if let Some(values) = sparse.values.as_ref()
            && !values.name.is_empty()
        {
            used_names.insert(values.name.clone());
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
    for key in inherited_outer.keys() {
        used_names.insert(key.clone());
    }
    for value in inherited_outer.values() {
        if !value.name.is_empty() {
            used_names.insert(value.name.clone());
        }
    }

    let mut input_map: HashMap<String, String> = HashMap::new();
    let mut input_casts = Vec::new();
    if keep_io_types {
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
        for name in &float_inputs {
            if input_map.contains_key(name) {
                continue;
            }
            let fp16_name = unique_name(&format!("{name}__fp16"), &mut used_names);
            let cast_name = unique_name(&format!("{name}__to_fp16"), &mut node_names);
            input_map.insert(name.clone(), fp16_name.clone());
            final_type.insert(fp16_name.clone(), FLOAT16);
            input_casts.push(make_cast_node(&cast_name, name, &fp16_name, FLOAT16));
        }
    }

    let mut output_casts = Vec::new();
    let mut renamed_values: HashMap<String, OuterValue> = HashMap::new();
    let mut handled_outputs = HashSet::new();
    for name in &float_outputs {
        if !handled_outputs.insert(name.clone()) {
            continue;
        }
        let target_type = if keep_io_types { FLOAT } else { FLOAT16 };
        let producer = graph.node.iter().enumerate().find_map(|(node_idx, node)| {
            node.output
                .iter()
                .position(|output| output == name)
                .map(|output_idx| (node_idx, output_idx))
        });
        if let Some((node_idx, output_idx)) = producer {
            let producer_type = known_type(&final_type, name)
                .or_else(|| known_type(&original_types, name))
                .unwrap_or(FLOAT);
            if producer_type == target_type {
                final_type.insert(name.clone(), target_type);
            } else {
                let base = if producer_type == FLOAT16 {
                    format!("{name}__fp16")
                } else {
                    format!("{name}__fp32")
                };
                let intermediate = unique_name(&base, &mut used_names);
                graph.node[node_idx].output[output_idx] = intermediate.clone();
                for (index, node) in graph.node.iter_mut().enumerate() {
                    if index == node_idx {
                        continue;
                    }
                    for input in &mut node.input {
                        if input == name {
                            *input = intermediate.clone();
                        }
                    }
                }
                renamed_values.insert(
                    name.clone(),
                    OuterValue {
                        name: intermediate.clone(),
                        elem_type: producer_type,
                    },
                );
                final_type.insert(intermediate.clone(), producer_type);
                final_type.insert(name.clone(), target_type);
                let cast_name = unique_name(
                    &if target_type == FLOAT {
                        format!("{name}__to_fp32")
                    } else {
                        format!("{name}__to_fp16")
                    },
                    &mut node_names,
                );
                output_casts.push(make_cast_node(&cast_name, &intermediate, name, target_type));
            }
        } else if let Some(fp16_name) = input_map.get(name) {
            let cast_name = unique_name(&format!("{name}__to_fp32"), &mut node_names);
            output_casts.push(make_cast_node(&cast_name, fp16_name, name, target_type));
            final_type.insert(name.clone(), target_type);
        } else if let Some(initializer_idx) = graph
            .initializer
            .iter()
            .position(|tensor| tensor.name == *name)
        {
            let producer_type = known_type(&final_type, name)
                .or_else(|| known_type(&original_types, name))
                .unwrap_or(FLOAT16);
            if producer_type == target_type {
                final_type.insert(name.clone(), target_type);
            } else {
                let base = if producer_type == FLOAT16 {
                    format!("{name}__fp16")
                } else {
                    format!("{name}__fp32")
                };
                let intermediate = unique_name(&base, &mut used_names);
                graph.initializer[initializer_idx].name = intermediate.clone();
                for node in &mut graph.node {
                    for input in &mut node.input {
                        if input == name {
                            *input = intermediate.clone();
                        }
                    }
                }
                renamed_values.insert(
                    name.clone(),
                    OuterValue {
                        name: intermediate.clone(),
                        elem_type: producer_type,
                    },
                );
                final_type.insert(intermediate.clone(), producer_type);
                final_type.insert(name.clone(), target_type);
                let cast_name = unique_name(
                    &if target_type == FLOAT {
                        format!("{name}__to_fp32")
                    } else {
                        format!("{name}__to_fp16")
                    },
                    &mut node_names,
                );
                output_casts.push(make_cast_node(&cast_name, &intermediate, name, target_type));
            }
        } else if let Some(outer) = inherited_outer.get(name) {
            let source = outer.name.clone();
            let source_type = outer.elem_type;
            if source != *name || source_type != target_type {
                let cast_name = unique_name(
                    &format!(
                        "{name}__to_fp{}",
                        if target_type == FLOAT16 { 16 } else { 32 }
                    ),
                    &mut node_names,
                );
                if source_type == target_type {
                    output_casts.push(make_identity_node(&cast_name, &source, name));
                } else {
                    output_casts.push(make_cast_node(&cast_name, &source, name, target_type));
                }
            }
            final_type.insert(name.clone(), target_type);
        } else {
            return Err(RembgError::InvalidInput(format!(
                "graph output '{name}' has no producer"
            )));
        }
    }

    let mut outer_values = inherited_outer.clone();
    for (name, elem_type) in &final_type {
        if name.is_empty() || *elem_type == 0 {
            continue;
        }
        let value = if let Some(renamed) = renamed_values.get(name) {
            renamed.clone()
        } else {
            OuterValue {
                name: name.clone(),
                elem_type: *elem_type,
            }
        };
        outer_values.insert(name.clone(), value);
    }
    for renamed in renamed_values.values() {
        outer_values.insert(renamed.name.clone(), renamed.clone());
    }

    let old_nodes = std::mem::take(&mut graph.node);
    let mut new_nodes = Vec::with_capacity(old_nodes.len());
    let mut cast_cache: HashMap<(String, i32), String> = HashMap::new();
    {
        let mut context = NodeContext {
            used_names: &mut used_names,
            node_names: &mut node_names,
            final_type: &mut final_type,
            outer_values: &outer_values,
            input_map: &input_map,
            cast_cache: &mut cast_cache,
        };
        for (node_idx, mut node) in old_nodes.into_iter().enumerate() {
            let blocked = node_blocked[node_idx];
            let is_constant = is_onnx_domain(&node.domain) && node.op_type == "Constant";
            let mixed = !blocked && is_always_float_op(&node.op_type);
            let always_float = always_float_input_indices(&node.op_type, opset);
            let mut casts_before = Vec::new();

            for (input_idx, input) in node.input.iter_mut().enumerate() {
                if input.is_empty() {
                    continue;
                }
                let original_name = input.clone();
                let (mut source_name, mut source_type) =
                    if let Some(elem_type) = known_type(context.final_type, &original_name) {
                        (original_name.clone(), elem_type)
                    } else if let Some(outer) = context.outer_values.get(&original_name) {
                        (outer.name.clone(), outer.elem_type)
                    } else {
                        (original_name.clone(), 0)
                    };
                if source_type == FLOAT || source_type == FLOAT16 {
                    let needs_fp32 = blocked || always_float.contains(&input_idx);
                    let target_type = if needs_fp32 { FLOAT } else { FLOAT16 };
                    if target_type == FLOAT16
                        && source_type == FLOAT
                        && let Some(fp16_name) = context.input_map.get(&source_name)
                    {
                        source_name = fp16_name.clone();
                        source_type = FLOAT16;
                    }
                    if source_type != target_type {
                        let cast_output =
                            insert_cast(&mut context, &source_name, target_type, &mut casts_before);
                        *input = cast_output;
                    } else {
                        *input = source_name;
                    }
                } else if source_name != original_name {
                    *input = source_name;
                }
            }

            convert_node_attributes(
                &mut node,
                blocked,
                mixed,
                is_constant,
                convert_constant[node_idx],
                opset,
                &outer_values,
            )?;
            new_nodes.extend(casts_before);
            new_nodes.push(node);
        }
    }

    input_casts.extend(new_nodes);
    input_casts.extend(output_casts);
    graph.node = input_casts;

    for info in &mut graph.input {
        if !keep_io_types && is_float_value_info(info) {
            set_tensor_elem_type(info, FLOAT16);
        }
    }
    for info in &mut graph.output {
        if !keep_io_types && is_float_value_info(info) {
            set_tensor_elem_type(info, FLOAT16);
        }
    }

    let top_io_names: HashSet<String> = if keep_io_types {
        graph
            .input
            .iter()
            .chain(graph.output.iter())
            .filter(|info| !info.name.is_empty())
            .map(|info| info.name.clone())
            .collect()
    } else {
        HashSet::new()
    };
    for info in &mut graph.value_info {
        if !is_float_value_info(info) {
            continue;
        }
        let new_type = if let Some(elem_type) = known_type(&final_type, &info.name) {
            elem_type
        } else if let Some(outer) = outer_values.get(&info.name) {
            outer.elem_type
        } else if top_io_names.contains(&info.name) {
            FLOAT
        } else {
            FLOAT16
        };
        if new_type != FLOAT {
            set_tensor_elem_type(info, new_type);
        }
    }
    Ok(())
}

struct NodeContext<'a> {
    used_names: &'a mut HashSet<String>,
    node_names: &'a mut HashSet<String>,
    final_type: &'a mut HashMap<String, i32>,
    outer_values: &'a OuterValues,
    input_map: &'a HashMap<String, String>,
    cast_cache: &'a mut HashMap<(String, i32), String>,
}

fn insert_cast(
    context: &mut NodeContext<'_>,
    source: &str,
    target_type: i32,
    before_nodes: &mut Vec<NodeProto>,
) -> String {
    let key = (source.to_owned(), target_type);
    if let Some(existing) = context.cast_cache.get(&key) {
        return existing.clone();
    }
    let suffix = if target_type == FLOAT16 {
        "fp16"
    } else {
        "fp32"
    };
    let output_base = format!("{source}__{suffix}");
    let output_name = unique_name(&output_base, context.used_names);
    let node_base = format!("{source}__to_{suffix}");
    let node_name = unique_name(&node_base, context.node_names);
    before_nodes.push(make_cast_node(
        &node_name,
        source,
        &output_name,
        target_type,
    ));
    context.final_type.insert(output_name.clone(), target_type);
    context.cast_cache.insert(key, output_name.clone());
    output_name
}

fn dtype_convertible_op(op_type: &str) -> bool {
    matches!(
        op_type,
        "EyeLike"
            | "Multinomial"
            | "RandomNormal"
            | "RandomNormalLike"
            | "RandomUniform"
            | "RandomUniformLike"
            | "SequenceEmpty"
            | "Bernoulli"
    )
}

fn convert_node_attributes(
    node: &mut NodeProto,
    blocked: bool,
    mixed: bool,
    is_constant: bool,
    convert_constant: bool,
    opset: i64,
    outer_values: &OuterValues,
) -> Result<()> {
    let is_onnx = is_onnx_domain(&node.domain);
    let allow_tensor_conversion = !blocked && !mixed;
    let convert_constant_attrs = is_onnx && node.op_type == "Constant" && convert_constant;
    let mut has_dtype = false;

    for attribute in &mut node.attribute {
        if let Some(subgraph) = attribute.g.as_mut() {
            convert_graph(subgraph, opset, false, outer_values)?;
        }
        for subgraph in &mut attribute.graphs {
            convert_graph(subgraph, opset, false, outer_values)?;
        }
        if !allow_tensor_conversion {
            continue;
        }
        if is_constant {
            if convert_constant_attrs {
                if attribute.name == "value"
                    && let Some(tensor) = attribute.t.as_mut()
                {
                    convert_tensor(tensor)?;
                }
                if attribute.name == "value_float" {
                    let value = attribute.f;
                    attribute.name = "value".to_owned();
                    attribute.r#type = ATTR_TENSOR;
                    attribute.f = 0.0;
                    attribute.floats.clear();
                    attribute.t = Some(TensorProto {
                        dims: Vec::new(),
                        data_type: FLOAT16,
                        raw_data: to_f16(value).to_le_bytes().to_vec(),
                        ..Default::default()
                    });
                } else if attribute.name == "value_floats" {
                    let values = std::mem::take(&mut attribute.floats);
                    let mut raw_data = Vec::with_capacity(values.len() * 2);
                    for value in &values {
                        raw_data.extend_from_slice(&to_f16(*value).to_le_bytes());
                    }
                    attribute.name = "value".to_owned();
                    attribute.r#type = ATTR_TENSOR;
                    attribute.t = Some(TensorProto {
                        dims: vec![values.len() as i64],
                        data_type: FLOAT16,
                        raw_data,
                        ..Default::default()
                    });
                }
                if let Some(sparse) = attribute.sparse_tensor.as_mut()
                    && let Some(values) = sparse.values.as_mut()
                {
                    convert_tensor(values)?;
                }
                for sparse in &mut attribute.sparse_tensors {
                    if let Some(values) = sparse.values.as_mut() {
                        convert_tensor(values)?;
                    }
                }
            }
            continue;
        }

        if let Some(tensor) = attribute.t.as_mut() {
            convert_tensor(tensor)?;
        }
        for tensor in &mut attribute.tensors {
            convert_tensor(tensor)?;
        }
        if let Some(sparse) = attribute.sparse_tensor.as_mut()
            && let Some(values) = sparse.values.as_mut()
        {
            convert_tensor(values)?;
        }
        for sparse in &mut attribute.sparse_tensors {
            if let Some(values) = sparse.values.as_mut() {
                convert_tensor(values)?;
            }
        }
        if is_onnx
            && node.op_type == "Cast"
            && attribute.name == "to"
            && attribute.i == i64::from(FLOAT)
        {
            attribute.i = i64::from(FLOAT16);
        }
        if attribute.name == "dtype" {
            has_dtype = true;
            if dtype_convertible_op(&node.op_type) && attribute.i == i64::from(FLOAT) {
                attribute.i = i64::from(FLOAT16);
            }
        }
    }

    if allow_tensor_conversion
        && !is_constant
        && is_onnx
        && matches!(
            node.op_type.as_str(),
            "RandomNormal" | "RandomUniform" | "SequenceEmpty"
        )
        && !has_dtype
    {
        node.attribute.push(AttributeProto {
            name: "dtype".to_owned(),
            r#type: ATTR_INT,
            i: i64::from(FLOAT16),
            ..Default::default()
        });
    }
    Ok(())
}

fn convert_tensor(tensor: &mut TensorProto) -> Result<()> {
    validate_tensor_no_external(tensor)?;
    if tensor.data_type != FLOAT {
        return Ok(());
    }
    if !tensor.raw_data.is_empty() && !tensor.raw_data.len().is_multiple_of(4) {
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
        for chunk in raw.as_chunks::<4>().0 {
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

fn make_identity_node(name: &str, input: &str, output: &str) -> NodeProto {
    NodeProto {
        input: vec![input.to_owned()],
        output: vec![output.to_owned()],
        name: name.to_owned(),
        op_type: "Identity".to_owned(),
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
