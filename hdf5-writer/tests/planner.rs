use hdf5_core::{Datatype, StringEncoding, StringPadding, StringSize};
use hdf5_writer::{AttributeBuilder, DatasetBuilder, Hdf5Builder};

#[test]
fn validates_basic_contiguous_dataset_plan() {
    let plan = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<f32>("temperature", vec![2, 3]))
        .into_plan()
        .unwrap();

    assert_eq!(plan.datasets().len(), 1);
    assert_eq!(plan.datasets()[0].shape(), &[2, 3]);
}

#[test]
fn validates_group_attribute_plan() {
    let plan = Hdf5Builder::new()
        .group_attribute(
            "science",
            AttributeBuilder::fixed_string("title", "profile"),
        )
        .into_plan()
        .unwrap();

    assert_eq!(plan.group_attributes().len(), 1);
    assert_eq!(plan.group_attributes()[0].path(), "science");
    assert_eq!(plan.group_attributes()[0].attribute().name(), "title");
}

#[test]
fn rejects_duplicate_group_attributes() {
    let err = Hdf5Builder::new()
        .group_attribute("science", AttributeBuilder::fixed_string("title", "one"))
        .group_attribute("science", AttributeBuilder::fixed_string("title", "two"))
        .into_plan()
        .unwrap_err();

    assert!(err.to_string().contains("duplicate attribute"));
}

#[test]
fn rejects_filters_on_non_chunked_dataset() {
    let err = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed::<f32>("temperature", vec![2, 3]).filter(
                hdf5_writer::FilterDescription {
                    id: hdf5_writer::FILTER_DEFLATE,
                    name: None,
                    client_data: vec![6],
                },
            ),
        )
        .into_plan()
        .unwrap_err();

    assert!(err.to_string().contains("filtered HDF5 datasets"));
}

#[test]
fn rejects_resizable_non_chunked_dataset() {
    let err = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<f32>("temperature", vec![2, 3]).max_shape(vec![4, 3]))
        .into_plan()
        .unwrap_err();

    assert!(err.to_string().contains("must use chunked layout"));
}

#[test]
fn rejects_fill_value_with_wrong_element_size() {
    let err = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<i32>("temperature", vec![2, 3]).fill_value(vec![0]))
        .into_plan()
        .unwrap_err();

    assert!(err.to_string().contains("fill value byte length"));
}

#[test]
fn wrong_length_data_returns_structured_mismatch() {
    // Writing fewer values than the shape requires yields a matchable
    // DataLengthMismatch, not an opaque string error. The numeric data path
    // reports byte counts (6 elements * 4 bytes expected, 3 * 4 supplied).
    let err = DatasetBuilder::typed_data("grid", vec![2, 3], &[0_i32, 1, 2]).unwrap_err();
    assert!(matches!(
        err,
        hdf5_writer::Error::DataLengthMismatch {
            expected: 24,
            actual: 12,
            ..
        }
    ));
}

#[test]
fn rejects_zero_sized_datatypes() {
    let datatypes = [
        Datatype::Opaque {
            size: 0,
            tag: String::new(),
        },
        Datatype::String {
            size: StringSize::Fixed(0),
            encoding: StringEncoding::Ascii,
            padding: StringPadding::NullPad,
        },
        Datatype::Array {
            base: Box::new(Datatype::FixedPoint {
                size: 1,
                signed: false,
                byte_order: hdf5_core::ByteOrder::LittleEndian,
            }),
            dims: vec![0],
        },
    ];

    for datatype in datatypes {
        let err = Hdf5Builder::new()
            .dataset(DatasetBuilder::new("invalid", datatype, vec![1]))
            .into_plan()
            .unwrap_err();
        assert!(matches!(err, hdf5_writer::Error::InvalidDefinition(_)));
    }
}

#[test]
fn dataset_rank_is_limited_to_hdf5_max_rank() {
    let plan = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<u8>(
            "at_limit",
            vec![1; hdf5_writer::MAX_RANK],
        ))
        .into_plan();
    assert!(plan.is_ok());

    let err = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<u8>(
            "past_limit",
            vec![1; hdf5_writer::MAX_RANK + 1],
        ))
        .into_plan()
        .unwrap_err();
    assert!(
        matches!(&err, hdf5_writer::Error::InvalidDefinition(message)
            if message.contains("maximum rank of 32")),
        "{err}"
    );
}
