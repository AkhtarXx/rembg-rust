#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use prost::Message;
use rembg_core::RembgError;
use rembg_core::onnx_convert::{
    MAX_MODEL_BYTES, convert_float_to_float16, convert_float_to_float16_file,
    convert_float_to_float16_with_limit,
};

#[allow(clippy::all, clippy::pedantic, missing_docs)]
mod onnx {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

use onnx::attribute_proto::AttributeType;
use onnx::tensor_proto::DataType;
use onnx::tensor_shape_proto::dimension::Value as DimensionValue;
use onnx::type_proto::Value as TypeValue;
use onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, SparseTensorProto,
    StringStringEntryProto, TensorProto, TensorShapeProto, TypeProto, ValueInfoProto,
};

const FLOAT: i32 = DataType::Float as i32;
const FLOAT16: i32 = DataType::Float16 as i32;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn make_tensor_value_info(name: &str, elem_type: i32, dims: &[i64]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_owned(),
        r#type: Some(TypeProto {
            value: Some(TypeValue::TensorType(onnx::type_proto::Tensor {
                elem_type,
                shape: Some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&dim| onnx::tensor_shape_proto::Dimension {
                            value: Some(DimensionValue::DimValue(dim)),
                            ..Default::default()
                        })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn elem_type(info: &ValueInfoProto) -> Option<i32> {
    match info.r#type.as_ref()?.value.as_ref()? {
        TypeValue::TensorType(tensor) => Some(tensor.elem_type),
        _ => None,
    }
}

fn make_model(graph: GraphProto) -> ModelProto {
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(graph),
        ..Default::default()
    }
}

fn cast_to(node: &NodeProto) -> Option<i64> {
    node.attribute
        .iter()
        .find(|attr| attr.name == "to")
        .map(|attr| attr.i)
}

fn tiny_conv_model() -> (ModelProto, Vec<f32>) {
    let weights: Vec<f32> = (0..27).map(|i| (i as f32 - 13.0) / 8.0).collect();
    let weight = TensorProto {
        dims: vec![1, 3, 3, 3],
        data_type: FLOAT,
        name: "w".to_owned(),
        doc_string: "weights".to_owned(),
        raw_data: f32_bytes(&weights),
        ..Default::default()
    };
    let graph = GraphProto {
        name: "tiny".to_owned(),
        node: vec![NodeProto {
            input: vec!["x".to_owned(), "w".to_owned()],
            output: vec!["y".to_owned()],
            name: "conv0".to_owned(),
            op_type: "Conv".to_owned(),
            attribute: vec![AttributeProto {
                name: "pads".to_owned(),
                r#type: AttributeType::Ints as i32,
                ints: vec![1, 1, 1, 1],
                ..Default::default()
            }],
            ..Default::default()
        }],
        initializer: vec![weight],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 3, 8, 8])],
        output: vec![make_tensor_value_info("y", FLOAT, &[1, 1, 8, 8])],
        ..Default::default()
    };
    (make_model(graph), weights)
}

#[test]
fn converts_conv_weights_but_keeps_float_io() {
    let (model, weights) = tiny_conv_model();
    let input = model.encode_to_vec();
    let output = convert_float_to_float16(&input).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.as_ref().expect("graph");

    assert_eq!(graph.initializer.len(), 1);
    let weight = &graph.initializer[0];
    assert_eq!(weight.data_type, FLOAT16);
    assert_eq!(weight.dims, vec![1, 3, 3, 3]);
    assert_eq!(weight.name, "w");
    assert_eq!(weight.doc_string, "weights");
    assert!(weight.float_data.is_empty());
    assert_eq!(weight.raw_data.len(), 27 * 2);
    for (idx, expected) in weights.iter().enumerate() {
        let raw = [weight.raw_data[idx * 2], weight.raw_data[idx * 2 + 1]];
        let got = half::f16::from_le_bytes(raw).to_f32();
        let want = half::f16::from_f32(*expected).to_f32();
        assert_eq!(got.to_bits(), want.to_bits(), "weight {idx}");
    }

    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
    assert_eq!(graph.node.len(), 3);

    let input_cast = &graph.node[0];
    assert_eq!(input_cast.op_type, "Cast");
    assert_eq!(input_cast.name, "x__to_fp16");
    assert_eq!(input_cast.input, vec!["x"]);
    assert_eq!(input_cast.output, vec!["x__fp16"]);
    assert_eq!(cast_to(input_cast), Some(i64::from(FLOAT16)));

    let conv = &graph.node[1];
    assert_eq!(conv.op_type, "Conv");
    assert_eq!(conv.input, vec!["x__fp16", "w"]);
    assert_eq!(conv.output, vec!["y__fp16"]);

    let output_cast = &graph.node[2];
    assert_eq!(output_cast.op_type, "Cast");
    assert_eq!(output_cast.name, "y__to_fp32");
    assert_eq!(output_cast.input, vec!["y__fp16"]);
    assert_eq!(output_cast.output, vec!["y"]);
    assert_eq!(cast_to(output_cast), Some(i64::from(FLOAT)));
}

#[test]
fn file_conversion_creates_parent_and_overwrites() {
    let dir = tempfile::tempdir().expect("tempdir");
    let source = dir.path().join("fp32.onnx");
    let target = dir.path().join("nested").join("model.onnx");
    let (model, _) = tiny_conv_model();
    let source_bytes = model.encode_to_vec();
    std::fs::write(&source, &source_bytes).expect("write source");

    convert_float_to_float16_file(&source, &target).expect("first conversion");
    let first = std::fs::read(&target).expect("read target");
    let decoded = ModelProto::decode(first.as_slice()).expect("valid first model");
    assert_eq!(
        decoded.graph.expect("graph").initializer[0].data_type,
        FLOAT16
    );

    // A second call must overwrite the existing target cleanly.
    convert_float_to_float16_file(&source, &target).expect("second conversion");
    let second = std::fs::read(&target).expect("read target again");
    assert_eq!(first, second);

    let entries: Vec<String> = std::fs::read_dir(target.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["model.onnx"]);
}

#[test]
fn failed_file_conversion_leaves_existing_target_untouched() {
    let dir = tempfile::tempdir().expect("tempdir");
    let source = dir.path().join("bad.onnx");
    let target = dir.path().join("out.onnx");
    std::fs::write(&source, [0x0f]).expect("write invalid source");
    std::fs::write(&target, b"existing").expect("write existing target");

    let err = convert_float_to_float16_file(&source, &target).expect_err("invalid input");
    assert!(matches!(err, RembgError::InvalidInput(_)));
    assert_eq!(std::fs::read(&target).expect("read target"), b"existing");

    let missing_target = dir.path().join("missing.onnx");
    assert!(convert_float_to_float16_file(&source, &missing_target).is_err());
    assert!(!missing_target.exists());
}

#[test]
fn invalid_protobuf_missing_graph_and_malformed_raw_data_are_rejected() {
    let err = convert_float_to_float16(&[0x0f]).expect_err("invalid protobuf");
    assert!(matches!(err, RembgError::InvalidInput(_)));

    let err = convert_float_to_float16(&[]).expect_err("missing graph");
    assert!(matches!(err, RembgError::InvalidInput(_)));
    assert!(err.to_string().contains("graph"));

    let (mut model, _) = tiny_conv_model();
    model.graph.as_mut().expect("graph").initializer[0].raw_data = vec![0; 5];
    let err = convert_float_to_float16(&model.encode_to_vec()).expect_err("malformed raw_data");
    assert!(matches!(err, RembgError::InvalidInput(_)));
}

#[test]
fn converts_float_data_initializers_to_raw_f16() {
    let values = vec![1.0_f32, -2.5, 0.5, 3.25];
    let weight = TensorProto {
        dims: vec![4],
        data_type: FLOAT,
        name: "w".to_owned(),
        float_data: values.clone(),
        ..Default::default()
    };
    let graph = GraphProto {
        name: "add".to_owned(),
        node: vec![NodeProto {
            input: vec!["x".to_owned(), "w".to_owned()],
            output: vec!["y".to_owned()],
            op_type: "Add".to_owned(),
            ..Default::default()
        }],
        initializer: vec![weight],
        input: vec![make_tensor_value_info("x", FLOAT, &[4])],
        output: vec![make_tensor_value_info("y", FLOAT, &[4])],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let weight = &converted.graph.expect("graph").initializer[0];
    assert_eq!(weight.data_type, FLOAT16);
    assert!(weight.float_data.is_empty());
    assert_eq!(weight.raw_data.len(), values.len() * 2);
    for (idx, value) in values.iter().enumerate() {
        let raw = [weight.raw_data[idx * 2], weight.raw_data[idx * 2 + 1]];
        assert_eq!(
            half::f16::from_le_bytes(raw).to_f32(),
            half::f16::from_f32(*value).to_f32()
        );
    }
}

#[test]
fn converts_constant_tensors_cast_attributes_and_value_info() {
    let constant_values = [0.5_f32, -1.25];
    let graph = GraphProto {
        name: "const_cast".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Constant".to_owned(),
                output: vec!["c".to_owned()],
                name: "const0".to_owned(),
                attribute: vec![AttributeProto {
                    name: "value".to_owned(),
                    r#type: AttributeType::Tensor as i32,
                    t: Some(TensorProto {
                        dims: vec![2],
                        data_type: FLOAT,
                        name: "c_val".to_owned(),
                        raw_data: f32_bytes(&constant_values),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            },
            NodeProto {
                op_type: "Cast".to_owned(),
                input: vec!["c".to_owned()],
                output: vec!["c_cast".to_owned()],
                name: "cast0".to_owned(),
                attribute: vec![AttributeProto {
                    name: "to".to_owned(),
                    r#type: AttributeType::Int as i32,
                    i: i64::from(FLOAT),
                    ..Default::default()
                }],
                ..Default::default()
            },
            NodeProto {
                op_type: "Add".to_owned(),
                input: vec!["x".to_owned(), "c_cast".to_owned()],
                output: vec!["y".to_owned()],
                ..Default::default()
            },
        ],
        input: vec![make_tensor_value_info("x", FLOAT, &[2])],
        output: vec![make_tensor_value_info("y", FLOAT, &[2])],
        value_info: vec![
            make_tensor_value_info("c", FLOAT, &[2]),
            make_tensor_value_info("x", FLOAT, &[2]),
        ],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_eq!(graph.node.len(), 5);
    let constant = graph
        .node
        .iter()
        .find(|node| node.op_type == "Constant")
        .expect("constant node");
    let tensor = constant.attribute[0].t.as_ref().expect("constant tensor");
    assert_eq!(tensor.data_type, FLOAT16);
    assert_eq!(tensor.raw_data.len(), 4);
    for (idx, value) in constant_values.iter().enumerate() {
        let raw = [tensor.raw_data[idx * 2], tensor.raw_data[idx * 2 + 1]];
        assert_eq!(
            half::f16::from_le_bytes(raw).to_f32(),
            half::f16::from_f32(*value).to_f32()
        );
    }

    let cast = graph
        .node
        .iter()
        .find(|node| node.name == "cast0")
        .expect("internal cast");
    assert_eq!(cast_to(cast), Some(i64::from(FLOAT16)));

    let add = graph
        .node
        .iter()
        .find(|node| node.op_type == "Add")
        .expect("add node");
    assert_eq!(add.input, vec!["x__fp16", "c_cast"]);
    assert_eq!(add.output, vec!["y__fp16"]);

    let value_c = graph
        .value_info
        .iter()
        .find(|info| info.name == "c")
        .expect("value_info c");
    assert_eq!(elem_type(value_c), Some(FLOAT16));
    let value_x = graph
        .value_info
        .iter()
        .find(|info| info.name == "x")
        .expect("value_info x");
    assert_eq!(elem_type(value_x), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
}

#[test]
fn converts_constant_scalar_attributes() {
    let graph = GraphProto {
        name: "scalar_constants".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Constant".to_owned(),
                output: vec!["a".to_owned()],
                attribute: vec![AttributeProto {
                    name: "value_float".to_owned(),
                    r#type: AttributeType::Float as i32,
                    f: 1.5,
                    ..Default::default()
                }],
                ..Default::default()
            },
            NodeProto {
                op_type: "Constant".to_owned(),
                output: vec!["b".to_owned()],
                attribute: vec![AttributeProto {
                    name: "value_floats".to_owned(),
                    r#type: AttributeType::Floats as i32,
                    floats: vec![0.25, -0.5],
                    ..Default::default()
                }],
                ..Default::default()
            },
        ],
        output: vec![
            make_tensor_value_info("a", FLOAT, &[]),
            make_tensor_value_info("b", FLOAT, &[2]),
        ],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    let scalar = graph
        .node
        .iter()
        .find(|node| node.output == vec!["a__fp16"])
        .expect("scalar constant");
    let scalar_attr = &scalar.attribute[0];
    assert_eq!(scalar_attr.name, "value");
    assert_eq!(scalar_attr.r#type, AttributeType::Tensor as i32);
    let scalar_tensor = scalar_attr.t.as_ref().expect("scalar tensor");
    assert_eq!(scalar_tensor.data_type, FLOAT16);
    assert!(scalar_tensor.dims.is_empty());
    assert_eq!(
        half::f16::from_le_bytes([scalar_tensor.raw_data[0], scalar_tensor.raw_data[1]]).to_f32(),
        1.5
    );

    let vector = graph
        .node
        .iter()
        .find(|node| node.output == vec!["b__fp16"])
        .expect("vector constant");
    let vector_attr = &vector.attribute[0];
    assert_eq!(vector_attr.name, "value");
    assert_eq!(vector_attr.r#type, AttributeType::Tensor as i32);
    let vector_tensor = vector_attr.t.as_ref().expect("vector tensor");
    assert_eq!(vector_tensor.data_type, FLOAT16);
    assert_eq!(vector_tensor.dims, vec![2]);
    assert_eq!(vector_tensor.raw_data.len(), 4);
    for (idx, value) in [0.25_f32, -0.5].iter().enumerate() {
        let raw = [
            vector_tensor.raw_data[idx * 2],
            vector_tensor.raw_data[idx * 2 + 1],
        ];
        assert_eq!(
            half::f16::from_le_bytes(raw).to_f32(),
            half::f16::from_f32(*value).to_f32()
        );
    }
    assert_eq!(graph.node.len(), 4);
}

#[test]
fn multiple_inputs_outputs_and_unique_names() {
    let graph = GraphProto {
        name: "multi".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Add".to_owned(),
                name: "add0".to_owned(),
                input: vec!["x1".to_owned(), "x2".to_owned()],
                output: vec!["y1".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Sub".to_owned(),
                name: "x1__to_fp16".to_owned(),
                input: vec!["x1".to_owned(), "x2".to_owned()],
                output: vec!["y2".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Relu".to_owned(),
                name: "relu0".to_owned(),
                input: vec!["y1".to_owned()],
                output: vec!["y3".to_owned()],
                ..Default::default()
            },
        ],
        initializer: vec![TensorProto {
            name: "x1__fp16".to_owned(),
            dims: vec![1],
            data_type: DataType::Int64 as i32,
            raw_data: vec![0; 8],
            ..Default::default()
        }],
        input: vec![
            make_tensor_value_info("x1", FLOAT, &[2]),
            make_tensor_value_info("x2", FLOAT, &[2]),
            make_tensor_value_info("ids", DataType::Int64 as i32, &[2]),
        ],
        output: vec![
            make_tensor_value_info("y1", FLOAT, &[2]),
            make_tensor_value_info("y2", FLOAT, &[2]),
            make_tensor_value_info("y3", FLOAT, &[2]),
        ],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[1]), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[2]), Some(DataType::Int64 as i32));
    for output in &graph.output {
        assert_eq!(elem_type(output), Some(FLOAT));
    }
    assert_eq!(graph.initializer[0].data_type, DataType::Int64 as i32);

    // Two input casts, three original nodes, three output casts.
    assert_eq!(graph.node.len(), 8);
    let input_cast_x1 = &graph.node[0];
    assert_eq!(input_cast_x1.input, vec!["x1"]);
    assert_eq!(input_cast_x1.output, vec!["x1__fp16_1"]);
    assert_eq!(input_cast_x1.name, "x1__to_fp16_1");
    assert_eq!(cast_to(input_cast_x1), Some(i64::from(FLOAT16)));

    let input_cast_x2 = &graph.node[1];
    assert_eq!(input_cast_x2.input, vec!["x2"]);
    assert_eq!(input_cast_x2.output, vec!["x2__fp16"]);
    assert_eq!(input_cast_x2.name, "x2__to_fp16");
    assert_eq!(cast_to(input_cast_x2), Some(i64::from(FLOAT16)));

    let add = &graph.node[2];
    assert_eq!(add.input, vec!["x1__fp16_1", "x2__fp16"]);
    assert_eq!(add.output, vec!["y1__fp16"]);

    let sub = &graph.node[3];
    assert_eq!(sub.input, vec!["x1__fp16_1", "x2__fp16"]);
    assert_eq!(sub.output, vec!["y2__fp16"]);

    let relu = &graph.node[4];
    assert_eq!(relu.input, vec!["y1__fp16"]);
    assert_eq!(relu.output, vec!["y3__fp16"]);

    let expected_casts = [("y1__fp16", "y1"), ("y2__fp16", "y2"), ("y3__fp16", "y3")];
    for (offset, (input, output)) in expected_casts.iter().enumerate() {
        let cast = &graph.node[5 + offset];
        assert_eq!(cast.op_type, "Cast");
        assert_eq!(cast.input, vec![*input]);
        assert_eq!(cast.output, vec![*output]);
        assert_eq!(cast_to(cast), Some(i64::from(FLOAT)));
    }
}

#[test]
fn handles_alias_and_initializer_graph_outputs() {
    // Graph output directly aliases a graph input.
    let alias_graph = GraphProto {
        name: "alias".to_owned(),
        input: vec![make_tensor_value_info("x", FLOAT, &[2])],
        output: vec![make_tensor_value_info("x", FLOAT, &[2])],
        ..Default::default()
    };
    let output = convert_float_to_float16(&make_model(alias_graph).encode_to_vec())
        .expect("alias conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");
    assert_eq!(graph.node.len(), 2);
    assert_eq!(graph.node[0].input, vec!["x"]);
    assert_eq!(graph.node[0].output, vec!["x__fp16"]);
    assert_eq!(cast_to(&graph.node[0]), Some(i64::from(FLOAT16)));
    assert_eq!(graph.node[1].input, vec!["x__fp16"]);
    assert_eq!(graph.node[1].output, vec!["x"]);
    assert_eq!(cast_to(&graph.node[1]), Some(i64::from(FLOAT)));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));

    // Graph output is an initializer with no producing node.
    let values = [1.5_f32, -0.75];
    let init_graph = GraphProto {
        name: "init_output".to_owned(),
        initializer: vec![TensorProto {
            name: "w".to_owned(),
            dims: vec![2],
            data_type: FLOAT,
            raw_data: f32_bytes(&values),
            ..Default::default()
        }],
        output: vec![make_tensor_value_info("w", FLOAT, &[2])],
        ..Default::default()
    };
    let output = convert_float_to_float16(&make_model(init_graph).encode_to_vec())
        .expect("initializer output conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");
    assert_eq!(graph.initializer.len(), 1);
    let initializer = &graph.initializer[0];
    assert_eq!(initializer.data_type, FLOAT16);
    assert_eq!(initializer.name, "w__fp16");
    assert_eq!(graph.node.len(), 1);
    assert_eq!(graph.node[0].input, vec!["w__fp16"]);
    assert_eq!(graph.node[0].output, vec!["w"]);
    assert_eq!(cast_to(&graph.node[0]), Some(i64::from(FLOAT)));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
}

fn assert_graph_type_consistent(graph: &GraphProto) {
    let mut types: HashMap<String, i32> = HashMap::new();
    for info in &graph.input {
        if let Some(elem_type) = elem_type(info) {
            types.insert(info.name.clone(), elem_type);
        }
    }
    for initializer in &graph.initializer {
        types.insert(initializer.name.clone(), initializer.data_type);
    }
    for sparse in &graph.sparse_initializer {
        if let Some(values) = &sparse.values {
            types.insert(values.name.clone(), values.data_type);
        }
    }

    for node in &graph.node {
        for (input_idx, input) in node.input.iter().enumerate() {
            if input.is_empty() {
                continue;
            }
            let input_type = *types.get(input).unwrap_or_else(|| {
                panic!("node '{}' input '{input}' has no known type", node.name)
            });
            if node.op_type == "Resize" && input_idx == 2 {
                assert_eq!(
                    input_type, FLOAT,
                    "Resize scales input '{input}' must stay FLOAT"
                );
            }
        }

        match node.op_type.as_str() {
            "Cast" => {
                let to = cast_to(node).expect("Cast node has to attribute") as i32;
                types.insert(node.output[0].clone(), to);
            }
            "Constant" => {
                let tensor = node
                    .attribute
                    .iter()
                    .find(|attr| attr.name == "value")
                    .and_then(|attr| attr.t.as_ref())
                    .expect("Constant value tensor");
                types.insert(node.output[0].clone(), tensor.data_type);
            }
            "TopK" => {
                let input_type = *types.get(&node.input[0]).expect("TopK input type");
                types.insert(node.output[0].clone(), input_type);
                types.insert(node.output[1].clone(), DataType::Int64 as i32);
            }
            "NonMaxSuppression" => {
                types.insert(node.output[0].clone(), DataType::Int64 as i32);
            }
            "If" => {
                let branch_type = node
                    .attribute
                    .iter()
                    .find(|attr| attr.name == "then_branch" || attr.name == "else_branch")
                    .and_then(|attr| attr.g.as_ref())
                    .and_then(|graph| graph.output.first())
                    .and_then(elem_type)
                    .expect("If branch output type");
                for output in &node.output {
                    if !output.is_empty() {
                        types.insert(output.clone(), branch_type);
                    }
                }
            }
            "Resize" | "Relu" | "Abs" | "Identity" | "Conv" | "Add" | "Sub" => {
                let input_type = *types.get(&node.input[0]).expect("node input type");
                for output in &node.output {
                    if !output.is_empty() {
                        types.insert(output.clone(), input_type);
                    }
                }
            }
            other => {
                let input_type = node
                    .input
                    .iter()
                    .filter(|name| !name.is_empty())
                    .find_map(|name| types.get(name).copied());
                if let Some(input_type) = input_type {
                    for output in &node.output {
                        if !output.is_empty() {
                            types.entry(output.clone()).or_insert(input_type);
                        }
                    }
                } else {
                    panic!("unhandled op type {other}");
                }
            }
        }
    }

    for info in &graph.value_info {
        if let Some(expected) = types.get(&info.name) {
            assert_eq!(
                elem_type(info),
                Some(*expected),
                "value_info '{}' has inconsistent type",
                info.name
            );
        }
    }
    for output in &graph.output {
        let expected = types
            .get(&output.name)
            .unwrap_or_else(|| panic!("graph output '{}' has no known type", output.name));
        assert_eq!(
            elem_type(output),
            Some(*expected),
            "graph output '{}' has inconsistent type",
            output.name
        );
    }
}

fn resize_model_with_scales_initializer() -> (ModelProto, Vec<f32>) {
    let scales = vec![1.0_f32, 1.0, 2.0, 2.0];
    let graph = GraphProto {
        name: "resize_initializer".to_owned(),
        node: vec![NodeProto {
            op_type: "Resize".to_owned(),
            name: "resize0".to_owned(),
            input: vec!["x".to_owned(), String::new(), "scales".to_owned()],
            output: vec!["y".to_owned()],
            ..Default::default()
        }],
        initializer: vec![TensorProto {
            name: "scales".to_owned(),
            dims: vec![4],
            data_type: FLOAT,
            raw_data: f32_bytes(&scales),
            ..Default::default()
        }],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 3, 4, 4])],
        output: vec![make_tensor_value_info("y", FLOAT, &[1, 3, 8, 8])],
        value_info: vec![make_tensor_value_info("scales", FLOAT, &[4])],
        ..Default::default()
    };
    (make_model(graph), scales)
}

fn resize_model_with_scales_constant() -> (ModelProto, Vec<f32>) {
    let scales = vec![1.0_f32, 1.0, 2.0, 2.0];
    let graph = GraphProto {
        name: "resize_constant".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Constant".to_owned(),
                name: "const_scales".to_owned(),
                output: vec!["scales_c".to_owned()],
                attribute: vec![AttributeProto {
                    name: "value".to_owned(),
                    r#type: AttributeType::Tensor as i32,
                    t: Some(TensorProto {
                        name: "scales_val".to_owned(),
                        dims: vec![4],
                        data_type: FLOAT,
                        raw_data: f32_bytes(&scales),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            },
            NodeProto {
                op_type: "Resize".to_owned(),
                name: "resize0".to_owned(),
                input: vec!["x".to_owned(), String::new(), "scales_c".to_owned()],
                output: vec!["y".to_owned()],
                ..Default::default()
            },
        ],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 3, 4, 4])],
        output: vec![make_tensor_value_info("y", FLOAT, &[1, 3, 8, 8])],
        value_info: vec![make_tensor_value_info("scales_c", FLOAT, &[4])],
        ..Default::default()
    };
    (make_model(graph), scales)
}

#[test]
fn resize_scales_initializer_stays_float32() {
    let (model, scales) = resize_model_with_scales_initializer();
    let output = convert_float_to_float16(&model.encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);
    assert_eq!(graph.node.len(), 3);

    let scales_init = &graph.initializer[0];
    assert_eq!(scales_init.name, "scales");
    assert_eq!(scales_init.data_type, FLOAT);
    assert_eq!(scales_init.raw_data, f32_bytes(&scales));

    let input_cast = &graph.node[0];
    assert_eq!(input_cast.op_type, "Cast");
    assert_eq!(input_cast.input, vec!["x"]);
    assert_eq!(input_cast.output, vec!["x__fp16"]);
    assert_eq!(cast_to(input_cast), Some(i64::from(FLOAT16)));

    let resize = &graph.node[1];
    assert_eq!(resize.op_type, "Resize");
    assert_eq!(resize.input, vec!["x__fp16", "", "scales"]);
    assert_eq!(resize.output, vec!["y__fp16"]);

    let output_cast = &graph.node[2];
    assert_eq!(output_cast.op_type, "Cast");
    assert_eq!(output_cast.input, vec!["y__fp16"]);
    assert_eq!(output_cast.output, vec!["y"]);
    assert_eq!(cast_to(output_cast), Some(i64::from(FLOAT)));

    let scales_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "scales")
        .expect("scales value_info");
    assert_eq!(elem_type(scales_info), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
}

#[test]
fn resize_constant_scales_stays_float32() {
    let (model, scales) = resize_model_with_scales_constant();
    let output = convert_float_to_float16(&model.encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);
    assert_eq!(graph.node.len(), 4);

    let constant = graph
        .node
        .iter()
        .find(|node| node.op_type == "Constant")
        .expect("constant node");
    let tensor = constant.attribute[0].t.as_ref().expect("constant tensor");
    assert_eq!(tensor.data_type, FLOAT);
    assert_eq!(tensor.raw_data, f32_bytes(&scales));

    let resize = graph
        .node
        .iter()
        .find(|node| node.op_type == "Resize")
        .expect("resize node");
    assert_eq!(resize.input, vec!["x__fp16", "", "scales_c"]);
    assert_eq!(resize.output, vec!["y__fp16"]);

    // No Cast is inserted around the already-float32 Constant scales.
    assert_eq!(
        graph
            .node
            .iter()
            .filter(|node| node.op_type == "Cast")
            .count(),
        2
    );
    let scales_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "scales_c")
        .expect("scales value_info");
    assert_eq!(elem_type(scales_info), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
}

#[test]
fn resize_scales_from_fp16_producer_gets_cast_to_float32() {
    let scales = vec![1.0_f32, 1.0, 2.0, 2.0];
    let graph = GraphProto {
        name: "resize_producer".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Constant".to_owned(),
                name: "const_scales".to_owned(),
                output: vec!["base_scales".to_owned()],
                attribute: vec![AttributeProto {
                    name: "value".to_owned(),
                    r#type: AttributeType::Tensor as i32,
                    t: Some(TensorProto {
                        name: "scales_val".to_owned(),
                        dims: vec![4],
                        data_type: FLOAT,
                        raw_data: f32_bytes(&scales),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            },
            NodeProto {
                op_type: "Identity".to_owned(),
                name: "identity0".to_owned(),
                input: vec!["base_scales".to_owned()],
                output: vec!["scales".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Resize".to_owned(),
                name: "resize0".to_owned(),
                input: vec!["x".to_owned(), String::new(), "scales".to_owned()],
                output: vec!["y".to_owned()],
                ..Default::default()
            },
        ],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 3, 4, 4])],
        output: vec![make_tensor_value_info("y", FLOAT, &[1, 3, 8, 8])],
        value_info: vec![make_tensor_value_info("scales", FLOAT, &[4])],
        ..Default::default()
    };
    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);

    let resize = graph
        .node
        .iter()
        .find(|node| node.op_type == "Resize")
        .expect("resize node");
    assert_eq!(resize.input[0], "x__fp16");
    assert_ne!(resize.input[2], "scales");
    let scales_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec![resize.input[2].clone()])
        .expect("cast feeding Resize scales");
    assert_eq!(scales_cast.op_type, "Cast");
    assert_eq!(scales_cast.input, vec!["scales"]);
    assert_eq!(cast_to(scales_cast), Some(i64::from(FLOAT)));

    let identity = graph
        .node
        .iter()
        .find(|node| node.name == "identity0")
        .expect("identity node");
    assert_eq!(identity.output, vec!["scales"]);
    let scales_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "scales")
        .expect("scales value_info");
    assert_eq!(elem_type(scales_info), Some(FLOAT16));
}

fn blocked_topk_model() -> ModelProto {
    let graph = GraphProto {
        name: "blocked_topk".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Relu".to_owned(),
                name: "relu0".to_owned(),
                input: vec!["x".to_owned()],
                output: vec!["h".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "TopK".to_owned(),
                name: "topk0".to_owned(),
                input: vec!["h".to_owned(), "k".to_owned()],
                output: vec!["v".to_owned(), "idx".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Abs".to_owned(),
                name: "abs0".to_owned(),
                input: vec!["v".to_owned()],
                output: vec!["a".to_owned()],
                ..Default::default()
            },
        ],
        initializer: vec![TensorProto {
            name: "k".to_owned(),
            dims: vec![1],
            data_type: DataType::Int64 as i32,
            raw_data: 2_i64.to_le_bytes().to_vec(),
            ..Default::default()
        }],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 4])],
        output: vec![make_tensor_value_info("a", FLOAT, &[1, 2])],
        value_info: vec![
            make_tensor_value_info("h", FLOAT, &[1, 4]),
            make_tensor_value_info("v", FLOAT, &[1, 2]),
            make_tensor_value_info("idx", DataType::Int64 as i32, &[1, 2]),
        ],
        ..Default::default()
    };
    make_model(graph)
}

#[test]
fn blocked_op_stays_float32_and_casts_around_it() {
    let model = blocked_topk_model();
    let output = convert_float_to_float16(&model.encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);
    assert_eq!(graph.node.len(), 7);

    let k = &graph.initializer[0];
    assert_eq!(k.data_type, DataType::Int64 as i32);
    assert_eq!(k.raw_data, 2_i64.to_le_bytes().to_vec());

    let topk = graph
        .node
        .iter()
        .find(|node| node.op_type == "TopK")
        .expect("TopK node");
    assert_eq!(topk.input[1], "k");
    assert_eq!(topk.output, vec!["v", "idx"]);

    let input_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec![topk.input[0].clone()])
        .expect("cast feeding TopK data input");
    assert_eq!(input_cast.op_type, "Cast");
    assert_eq!(input_cast.input, vec!["h"]);
    assert_eq!(cast_to(input_cast), Some(i64::from(FLOAT)));

    let relu = graph
        .node
        .iter()
        .find(|node| node.op_type == "Relu")
        .expect("relu node");
    assert_eq!(relu.input, vec!["x__fp16"]);
    assert_eq!(relu.output, vec!["h"]);

    let abs = graph
        .node
        .iter()
        .find(|node| node.op_type == "Abs")
        .expect("abs node");
    let output_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec![abs.input[0].clone()])
        .expect("cast consuming TopK value output");
    assert_eq!(output_cast.op_type, "Cast");
    assert_eq!(output_cast.input, vec!["v"]);
    assert_eq!(cast_to(output_cast), Some(i64::from(FLOAT16)));
    assert_eq!(abs.output, vec!["a__fp16"]);

    let h_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "h")
        .expect("h value_info");
    assert_eq!(elem_type(h_info), Some(FLOAT16));
    let v_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "v")
        .expect("v value_info");
    assert_eq!(elem_type(v_info), Some(FLOAT));
    let idx_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "idx")
        .expect("idx value_info");
    assert_eq!(elem_type(idx_info), Some(DataType::Int64 as i32));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
}

#[test]
fn blocked_roi_align_stays_float32_with_casts_around_it() {
    let graph = GraphProto {
        name: "blocked_roi_align".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Relu".to_owned(),
                name: "relu0".to_owned(),
                input: vec!["x".to_owned()],
                output: vec!["h".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "RoiAlign".to_owned(),
                name: "roi0".to_owned(),
                input: vec![
                    "h".to_owned(),
                    "rois".to_owned(),
                    "batch_indices".to_owned(),
                ],
                output: vec!["y".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Abs".to_owned(),
                name: "abs0".to_owned(),
                input: vec!["y".to_owned()],
                output: vec!["a".to_owned()],
                ..Default::default()
            },
        ],
        input: vec![
            make_tensor_value_info("x", FLOAT, &[1, 3, 8, 8]),
            make_tensor_value_info("rois", FLOAT, &[2, 4]),
            make_tensor_value_info("batch_indices", DataType::Int64 as i32, &[2]),
        ],
        output: vec![make_tensor_value_info("a", FLOAT, &[2, 3, 2, 2])],
        value_info: vec![
            make_tensor_value_info("h", FLOAT, &[1, 3, 8, 8]),
            make_tensor_value_info("y", FLOAT, &[2, 3, 2, 2]),
        ],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);

    let roi = graph
        .node
        .iter()
        .find(|node| node.op_type == "RoiAlign")
        .expect("RoiAlign node");
    assert_eq!(roi.name, "roi0");
    assert_eq!(roi.output, vec!["y"]);
    assert_eq!(roi.input[1], "rois");
    assert_eq!(roi.input[2], "batch_indices");

    let data_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec![roi.input[0].clone()])
        .expect("cast feeding RoiAlign data input");
    assert_eq!(data_cast.op_type, "Cast");
    assert_eq!(data_cast.input, vec!["h"]);
    assert_eq!(cast_to(data_cast), Some(i64::from(FLOAT)));

    let abs = graph
        .node
        .iter()
        .find(|node| node.op_type == "Abs")
        .expect("abs node");
    let post_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec![abs.input[0].clone()])
        .expect("cast consuming RoiAlign output");
    assert_eq!(post_cast.op_type, "Cast");
    assert_eq!(post_cast.input, vec!["y"]);
    assert_eq!(cast_to(post_cast), Some(i64::from(FLOAT16)));
    assert_eq!(abs.output, vec!["a__fp16"]);

    let output_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec!["a"])
        .expect("graph output cast");
    assert_eq!(output_cast.op_type, "Cast");
    assert_eq!(output_cast.input, vec!["a__fp16"]);
    assert_eq!(cast_to(output_cast), Some(i64::from(FLOAT)));

    let h_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "h")
        .expect("h value_info");
    assert_eq!(elem_type(h_info), Some(FLOAT16));
    let y_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "y")
        .expect("y value_info");
    assert_eq!(elem_type(y_info), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[1]), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[2]), Some(DataType::Int64 as i32));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
}

#[test]
fn blocked_non_max_suppression_stays_float32_and_outputs_int64() {
    let iou_threshold = [0.5_f32];
    let score_threshold = [0.25_f32];
    let graph = GraphProto {
        name: "blocked_nms".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Relu".to_owned(),
                name: "boxes0".to_owned(),
                input: vec!["x".to_owned()],
                output: vec!["boxes_h".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Abs".to_owned(),
                name: "scores0".to_owned(),
                input: vec!["x".to_owned()],
                output: vec!["scores_h".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "NonMaxSuppression".to_owned(),
                name: "nms0".to_owned(),
                input: vec![
                    "boxes_h".to_owned(),
                    "scores_h".to_owned(),
                    "max_output_per_class".to_owned(),
                    "iou_threshold".to_owned(),
                    "score_threshold".to_owned(),
                ],
                output: vec!["selected_indices".to_owned()],
                ..Default::default()
            },
        ],
        initializer: vec![
            TensorProto {
                name: "max_output_per_class".to_owned(),
                dims: vec![1],
                data_type: DataType::Int64 as i32,
                raw_data: 3_i64.to_le_bytes().to_vec(),
                ..Default::default()
            },
            TensorProto {
                name: "iou_threshold".to_owned(),
                dims: vec![1],
                data_type: FLOAT,
                raw_data: f32_bytes(&iou_threshold),
                ..Default::default()
            },
            TensorProto {
                name: "score_threshold".to_owned(),
                dims: vec![1],
                data_type: FLOAT,
                raw_data: f32_bytes(&score_threshold),
                ..Default::default()
            },
        ],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 4, 4])],
        output: vec![make_tensor_value_info(
            "selected_indices",
            DataType::Int64 as i32,
            &[3, 3],
        )],
        value_info: vec![
            make_tensor_value_info("boxes_h", FLOAT, &[1, 4, 4]),
            make_tensor_value_info("scores_h", FLOAT, &[1, 4, 4]),
        ],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);

    let nms = graph
        .node
        .iter()
        .find(|node| node.op_type == "NonMaxSuppression")
        .expect("NonMaxSuppression node");
    assert_eq!(nms.name, "nms0");
    assert_eq!(nms.output, vec!["selected_indices"]);
    assert_eq!(nms.input[2], "max_output_per_class");
    assert_eq!(nms.input[3], "iou_threshold");
    assert_eq!(nms.input[4], "score_threshold");

    let boxes_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec![nms.input[0].clone()])
        .expect("cast feeding NMS boxes");
    assert_eq!(boxes_cast.op_type, "Cast");
    assert_eq!(boxes_cast.input, vec!["boxes_h"]);
    assert_eq!(cast_to(boxes_cast), Some(i64::from(FLOAT)));

    let scores_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec![nms.input[1].clone()])
        .expect("cast feeding NMS scores");
    assert_eq!(scores_cast.op_type, "Cast");
    assert_eq!(scores_cast.input, vec!["scores_h"]);
    assert_eq!(cast_to(scores_cast), Some(i64::from(FLOAT)));

    let max_output = graph
        .initializer
        .iter()
        .find(|tensor| tensor.name == "max_output_per_class")
        .expect("max_output_per_class initializer");
    assert_eq!(max_output.data_type, DataType::Int64 as i32);
    assert_eq!(max_output.raw_data, 3_i64.to_le_bytes().to_vec());

    for (name, expected) in [
        ("iou_threshold", iou_threshold.as_slice()),
        ("score_threshold", score_threshold.as_slice()),
    ] {
        let tensor = graph
            .initializer
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("missing initializer {name}"));
        assert_eq!(tensor.data_type, FLOAT, "{name} must stay float32");
        assert_eq!(tensor.raw_data, f32_bytes(expected), "{name} raw data");
    }

    let boxes_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "boxes_h")
        .expect("boxes_h value_info");
    assert_eq!(elem_type(boxes_info), Some(FLOAT16));
    let scores_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "scores_h")
        .expect("scores_h value_info");
    assert_eq!(elem_type(scores_info), Some(FLOAT16));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(DataType::Int64 as i32));
}

#[test]
fn group_norm_and_skip_group_norm_keep_float_parameters_float32() {
    let scale = [1.0_f32, 2.0, 3.0, 4.0];
    let bias = [0.5_f32, -0.5, 0.25, -0.25];
    let initializer = |name: &str, values: &[f32]| TensorProto {
        name: name.to_owned(),
        dims: vec![values.len() as i64],
        data_type: FLOAT,
        raw_data: f32_bytes(values),
        ..Default::default()
    };
    let graph = GraphProto {
        name: "group_norm".to_owned(),
        node: vec![
            NodeProto {
                op_type: "GroupNorm".to_owned(),
                name: "gn0".to_owned(),
                input: vec!["x".to_owned(), "gn_scale".to_owned(), "gn_bias".to_owned()],
                output: vec!["gn_y".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "SkipGroupNorm".to_owned(),
                name: "sgn0".to_owned(),
                input: vec![
                    "x".to_owned(),
                    "sgn_scale".to_owned(),
                    "sgn_bias".to_owned(),
                ],
                output: vec!["sgn_y".to_owned()],
                ..Default::default()
            },
        ],
        initializer: vec![
            initializer("gn_scale", &scale),
            initializer("gn_bias", &bias),
            initializer("sgn_scale", &scale),
            initializer("sgn_bias", &bias),
        ],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 4, 8, 8])],
        output: vec![
            make_tensor_value_info("gn_y", FLOAT, &[1, 4, 8, 8]),
            make_tensor_value_info("sgn_y", FLOAT, &[1, 4, 8, 8]),
        ],
        value_info: vec![
            make_tensor_value_info("gn_y", FLOAT, &[1, 4, 8, 8]),
            make_tensor_value_info("sgn_y", FLOAT, &[1, 4, 8, 8]),
        ],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);

    for (op_type, node_name, param_prefix, output_name) in [
        ("GroupNorm", "gn0", "gn", "gn_y"),
        ("SkipGroupNorm", "sgn0", "sgn", "sgn_y"),
    ] {
        let node = graph
            .node
            .iter()
            .find(|node| node.op_type == op_type)
            .unwrap_or_else(|| panic!("missing {op_type} node"));
        assert_eq!(node.name, node_name);
        assert_eq!(node.input[0], "x__fp16", "{op_type} X input");
        assert_eq!(
            node.input[1],
            format!("{param_prefix}_scale"),
            "{op_type} scale input"
        );
        assert_eq!(
            node.input[2],
            format!("{param_prefix}_bias"),
            "{op_type} bias input"
        );
        assert_eq!(node.output, vec![format!("{output_name}__fp16")]);

        for (suffix, values) in [("scale", scale.as_slice()), ("bias", bias.as_slice())] {
            let name = format!("{param_prefix}_{suffix}");
            let tensor = graph
                .initializer
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap_or_else(|| panic!("missing initializer {name}"));
            assert_eq!(tensor.data_type, FLOAT, "{name} must stay float32");
            assert_eq!(tensor.raw_data, f32_bytes(values), "{name} raw data");
        }

        let output_cast = graph
            .node
            .iter()
            .find(|node| node.output == vec![output_name.to_owned()])
            .unwrap_or_else(|| panic!("missing output cast for {output_name}"));
        assert_eq!(output_cast.op_type, "Cast");
        assert_eq!(output_cast.input, vec![format!("{output_name}__fp16")]);
        assert_eq!(cast_to(output_cast), Some(i64::from(FLOAT)));
    }

    let x_cast = graph
        .node
        .iter()
        .find(|node| node.name == "x__to_fp16")
        .expect("input cast");
    assert_eq!(x_cast.output, vec!["x__fp16"]);
    assert_eq!(cast_to(x_cast), Some(i64::from(FLOAT16)));
    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[1]), Some(FLOAT));
}

#[test]
fn nested_if_subgraphs_convert_captured_outer_tensors_and_branch_outputs() {
    let const_values = [0.5_f32, -1.25];
    let then_branch = GraphProto {
        name: "then_branch".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Constant".to_owned(),
                name: "const0".to_owned(),
                output: vec!["c".to_owned()],
                attribute: vec![AttributeProto {
                    name: "value".to_owned(),
                    r#type: AttributeType::Tensor as i32,
                    t: Some(TensorProto {
                        name: "c_val".to_owned(),
                        dims: vec![2],
                        data_type: FLOAT,
                        raw_data: f32_bytes(&const_values),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            },
            NodeProto {
                op_type: "Add".to_owned(),
                name: "add0".to_owned(),
                input: vec!["h".to_owned(), "c".to_owned()],
                output: vec!["then_out".to_owned()],
                ..Default::default()
            },
        ],
        output: vec![make_tensor_value_info("then_out", FLOAT, &[2])],
        value_info: vec![make_tensor_value_info("then_out", FLOAT, &[2])],
        ..Default::default()
    };
    let else_branch = GraphProto {
        name: "else_branch".to_owned(),
        node: vec![
            NodeProto {
                op_type: "TopK".to_owned(),
                name: "topk0".to_owned(),
                input: vec!["h".to_owned(), "k".to_owned()],
                output: vec!["values".to_owned(), "indices".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Abs".to_owned(),
                name: "abs0".to_owned(),
                input: vec!["values".to_owned()],
                output: vec!["else_out".to_owned()],
                ..Default::default()
            },
        ],
        initializer: vec![TensorProto {
            name: "k".to_owned(),
            dims: vec![1],
            data_type: DataType::Int64 as i32,
            raw_data: 2_i64.to_le_bytes().to_vec(),
            ..Default::default()
        }],
        output: vec![make_tensor_value_info("else_out", FLOAT, &[2])],
        value_info: vec![
            make_tensor_value_info("values", FLOAT, &[2]),
            make_tensor_value_info("indices", DataType::Int64 as i32, &[2]),
            make_tensor_value_info("else_out", FLOAT, &[2]),
        ],
        ..Default::default()
    };
    let graph = GraphProto {
        name: "nested_if".to_owned(),
        node: vec![
            NodeProto {
                op_type: "Relu".to_owned(),
                name: "relu0".to_owned(),
                input: vec!["x".to_owned()],
                output: vec!["h".to_owned()],
                ..Default::default()
            },
            NodeProto {
                op_type: "If".to_owned(),
                name: "if0".to_owned(),
                input: vec!["cond".to_owned()],
                output: vec!["out".to_owned()],
                attribute: vec![
                    AttributeProto {
                        name: "then_branch".to_owned(),
                        r#type: AttributeType::Graph as i32,
                        g: Some(then_branch),
                        ..Default::default()
                    },
                    AttributeProto {
                        name: "else_branch".to_owned(),
                        r#type: AttributeType::Graph as i32,
                        g: Some(else_branch),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        ],
        input: vec![
            make_tensor_value_info("cond", DataType::Bool as i32, &[]),
            make_tensor_value_info("x", FLOAT, &[2]),
        ],
        output: vec![make_tensor_value_info("out", FLOAT, &[2])],
        value_info: vec![
            make_tensor_value_info("h", FLOAT, &[2]),
            make_tensor_value_info("out", FLOAT, &[2]),
        ],
        ..Default::default()
    };

    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);

    let relu = graph
        .node
        .iter()
        .find(|node| node.op_type == "Relu")
        .expect("Relu node");
    assert_eq!(relu.input, vec!["x__fp16"]);
    assert_eq!(relu.output, vec!["h"]);

    let if_node = graph
        .node
        .iter()
        .find(|node| node.op_type == "If")
        .expect("If node");
    assert_eq!(if_node.input, vec!["cond"]);
    assert_eq!(if_node.output, vec!["out__fp16"]);

    let output_cast = graph
        .node
        .iter()
        .find(|node| node.output == vec!["out"])
        .expect("graph output cast");
    assert_eq!(output_cast.op_type, "Cast");
    assert_eq!(output_cast.input, vec!["out__fp16"]);
    assert_eq!(cast_to(output_cast), Some(i64::from(FLOAT)));

    let h_info = graph
        .value_info
        .iter()
        .find(|info| info.name == "h")
        .expect("h value_info");
    assert_eq!(elem_type(h_info), Some(FLOAT16));

    let converted_then = if_node
        .attribute
        .iter()
        .find(|attr| attr.name == "then_branch")
        .and_then(|attr| attr.g.as_ref())
        .expect("then_branch graph");
    assert_eq!(elem_type(&converted_then.output[0]), Some(FLOAT16));
    let then_value = converted_then
        .value_info
        .iter()
        .find(|info| info.name == "then_out")
        .expect("then_out value_info");
    assert_eq!(elem_type(then_value), Some(FLOAT16));
    let constant = converted_then
        .node
        .iter()
        .find(|node| node.op_type == "Constant")
        .expect("then Constant");
    let tensor = constant.attribute[0].t.as_ref().expect("constant tensor");
    assert_eq!(tensor.data_type, FLOAT16);
    assert_eq!(tensor.raw_data.len(), 4);
    let add = converted_then
        .node
        .iter()
        .find(|node| node.op_type == "Add")
        .expect("then Add");
    assert_eq!(add.input, vec!["h", "c"]);
    assert_eq!(add.output, vec!["then_out"]);
    assert!(
        converted_then
            .node
            .iter()
            .all(|node| node.op_type != "Cast"),
        "captured fp16 outer tensor and fp16 constant need no casts in then branch"
    );

    let converted_else = if_node
        .attribute
        .iter()
        .find(|attr| attr.name == "else_branch")
        .and_then(|attr| attr.g.as_ref())
        .expect("else_branch graph");
    assert_eq!(elem_type(&converted_else.output[0]), Some(FLOAT16));
    let else_value = converted_else
        .value_info
        .iter()
        .find(|info| info.name == "else_out")
        .expect("else_out value_info");
    assert_eq!(elem_type(else_value), Some(FLOAT16));

    let topk = converted_else
        .node
        .iter()
        .find(|node| node.op_type == "TopK")
        .expect("else TopK");
    assert_eq!(topk.input[1], "k");
    assert_eq!(topk.output, vec!["values", "indices"]);
    let outer_cast = converted_else
        .node
        .iter()
        .find(|node| node.output == vec![topk.input[0].clone()])
        .expect("cast feeding TopK from captured outer tensor");
    assert_eq!(outer_cast.op_type, "Cast");
    assert_eq!(outer_cast.input, vec!["h"]);
    assert_eq!(cast_to(outer_cast), Some(i64::from(FLOAT)));

    let abs = converted_else
        .node
        .iter()
        .find(|node| node.op_type == "Abs")
        .expect("else Abs");
    let values_cast = converted_else
        .node
        .iter()
        .find(|node| node.output == vec![abs.input[0].clone()])
        .expect("cast consuming TopK output");
    assert_eq!(values_cast.op_type, "Cast");
    assert_eq!(values_cast.input, vec!["values"]);
    assert_eq!(cast_to(values_cast), Some(i64::from(FLOAT16)));
    assert_eq!(abs.output, vec!["else_out"]);

    for info in &converted_else.value_info {
        match info.name.as_str() {
            "values" => assert_eq!(elem_type(info), Some(FLOAT)),
            "indices" => assert_eq!(elem_type(info), Some(DataType::Int64 as i32)),
            "else_out" => assert_eq!(elem_type(info), Some(FLOAT16)),
            other => panic!("unexpected else value_info {other}"),
        }
    }
    assert_eq!(elem_type(&graph.input[0]), Some(DataType::Bool as i32));
    assert_eq!(elem_type(&graph.input[1]), Some(FLOAT));
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
}

#[test]
fn blocked_graph_output_stays_float32_without_boundary_cast() {
    let graph = GraphProto {
        name: "blocked_output".to_owned(),
        node: vec![NodeProto {
            op_type: "TopK".to_owned(),
            name: "topk0".to_owned(),
            input: vec!["x".to_owned(), "k".to_owned()],
            output: vec!["values".to_owned(), "indices".to_owned()],
            ..Default::default()
        }],
        initializer: vec![TensorProto {
            name: "k".to_owned(),
            dims: vec![1],
            data_type: DataType::Int64 as i32,
            raw_data: 1_i64.to_le_bytes().to_vec(),
            ..Default::default()
        }],
        input: vec![make_tensor_value_info("x", FLOAT, &[1, 4])],
        output: vec![
            make_tensor_value_info("values", FLOAT, &[1, 1]),
            make_tensor_value_info("indices", DataType::Int64 as i32, &[1, 1]),
        ],
        ..Default::default()
    };
    let output =
        convert_float_to_float16(&make_model(graph).encode_to_vec()).expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_graph_type_consistent(&graph);
    assert_eq!(graph.node.len(), 2);
    let topk = graph
        .node
        .iter()
        .find(|node| node.op_type == "TopK")
        .expect("TopK node");
    assert_eq!(topk.input, vec!["x", "k"]);
    assert_eq!(topk.output, vec!["values", "indices"]);
    assert_eq!(graph.output[0].name, "values");
    assert_eq!(elem_type(&graph.output[0]), Some(FLOAT));
    assert_eq!(graph.output[1].name, "indices");
    assert_eq!(elem_type(&graph.output[1]), Some(DataType::Int64 as i32));
}

#[test]
fn rejects_external_data_for_all_tensor_dtypes_and_locations() {
    let external = vec![StringStringEntryProto {
        key: "location".to_owned(),
        value: "weights.bin".to_owned(),
    }];

    let int64_init_graph = GraphProto {
        name: "external_int64_init".to_owned(),
        initializer: vec![TensorProto {
            name: "ids".to_owned(),
            dims: vec![1],
            data_type: DataType::Int64 as i32,
            external_data: external.clone(),
            ..Default::default()
        }],
        input: vec![make_tensor_value_info("x", FLOAT, &[1])],
        output: vec![make_tensor_value_info("x", FLOAT, &[1])],
        ..Default::default()
    };
    let err = convert_float_to_float16(&make_model(int64_init_graph).encode_to_vec())
        .expect_err("external INT64 initializer must be rejected");
    assert!(matches!(err, RembgError::InvalidInput(_)));
    assert!(err.to_string().contains("external"));

    let uint8_constant_graph = GraphProto {
        name: "external_uint8_constant".to_owned(),
        node: vec![NodeProto {
            op_type: "Constant".to_owned(),
            output: vec!["c".to_owned()],
            attribute: vec![AttributeProto {
                name: "value".to_owned(),
                r#type: AttributeType::Tensor as i32,
                t: Some(TensorProto {
                    name: "c_val".to_owned(),
                    dims: vec![1],
                    data_type: DataType::Uint8 as i32,
                    external_data: external.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        }],
        output: vec![make_tensor_value_info("c", DataType::Uint8 as i32, &[1])],
        ..Default::default()
    };
    let err = convert_float_to_float16(&make_model(uint8_constant_graph).encode_to_vec())
        .expect_err("external UINT8 Constant tensor must be rejected");
    assert!(matches!(err, RembgError::InvalidInput(_)));
    assert!(err.to_string().contains("external"));

    let sparse_indices_graph = GraphProto {
        name: "external_sparse_indices".to_owned(),
        sparse_initializer: vec![SparseTensorProto {
            values: Some(TensorProto {
                name: "sparse_w".to_owned(),
                dims: vec![1],
                data_type: DataType::Int64 as i32,
                raw_data: 1_i64.to_le_bytes().to_vec(),
                ..Default::default()
            }),
            indices: Some(TensorProto {
                name: "sparse_idx".to_owned(),
                dims: vec![1],
                data_type: DataType::Int64 as i32,
                external_data: external,
                ..Default::default()
            }),
            dims: vec![1],
        }],
        input: vec![make_tensor_value_info("x", FLOAT, &[1])],
        output: vec![make_tensor_value_info("x", FLOAT, &[1])],
        ..Default::default()
    };
    let err = convert_float_to_float16(&make_model(sparse_indices_graph).encode_to_vec())
        .expect_err("external sparse indices tensor must be rejected");
    assert!(matches!(err, RembgError::InvalidInput(_)));
    assert!(err.to_string().contains("external"));
}

#[test]
fn rejects_oversized_input_with_configurable_limit() {
    assert!(MAX_MODEL_BYTES >= 1024 * 1024 * 1024);
    let (model, _) = tiny_conv_model();
    let bytes = model.encode_to_vec();

    let err = convert_float_to_float16_with_limit(&bytes, bytes.len() - 1)
        .expect_err("input larger than limit must be rejected");
    assert!(matches!(err, RembgError::InvalidInput(_)));
    assert!(err.to_string().contains("maximum supported size"));

    let converted =
        convert_float_to_float16_with_limit(&bytes, bytes.len()).expect("exact limit succeeds");
    let decoded = ModelProto::decode(converted.as_slice()).expect("valid converted model");
    assert_eq!(
        decoded.graph.expect("graph").initializer[0].data_type,
        FLOAT16
    );
}
