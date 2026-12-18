#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use prost::Message;
use rembg_core::RembgError;
use rembg_core::onnx_convert::{convert_float_to_float16, convert_float_to_float16_file};

#[allow(clippy::all, clippy::pedantic, missing_docs)]
mod onnx {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

use onnx::attribute_proto::AttributeType;
use onnx::tensor_proto::DataType;
use onnx::tensor_shape_proto::dimension::Value as DimensionValue;
use onnx::type_proto::Value as TypeValue;
use onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    TensorShapeProto, TypeProto, ValueInfoProto,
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
    model
        .graph
        .as_mut()
        .expect("graph")
        .initializer[0]
        .raw_data = vec![0; 5];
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

    let output = convert_float_to_float16(&make_model(graph).encode_to_vec())
        .expect("conversion succeeds");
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

    let output = convert_float_to_float16(&make_model(graph).encode_to_vec())
        .expect("conversion succeeds");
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

    let output = convert_float_to_float16(&make_model(graph).encode_to_vec())
        .expect("conversion succeeds");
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

    let output = convert_float_to_float16(&make_model(graph).encode_to_vec())
        .expect("conversion succeeds");
    let converted = ModelProto::decode(output.as_slice()).expect("valid model protobuf");
    let graph = converted.graph.expect("graph");

    assert_eq!(elem_type(&graph.input[0]), Some(FLOAT));
    assert_eq!(elem_type(&graph.input[1]), Some(FLOAT));
    assert_eq!(
        elem_type(&graph.input[2]),
        Some(DataType::Int64 as i32)
    );
    for output in &graph.output {
        assert_eq!(elem_type(output), Some(FLOAT));
    }
    assert_eq!(
        graph.initializer[0].data_type,
        DataType::Int64 as i32
    );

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

    let expected_casts = [
        ("y1__fp16", "y1"),
        ("y2__fp16", "y2"),
        ("y3__fp16", "y3"),
    ];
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
