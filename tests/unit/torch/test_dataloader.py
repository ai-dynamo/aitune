# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import datasets
import numpy as np
import pytest
import torch
from tokenizers.pre_tokenizers import ByteLevel
from transformers import GPT2Tokenizer
from transformers.data.data_collator import DataCollatorWithPadding

from aitune.exceptions import AITuneUserInputError
from aitune.torch.dataloader import (
    DataLoaderFactory,
    DatasetLike,
    DynamicShapeDataset,
    InputConfig,
    MinMaxRandomDataset,
    _map_data_collator,
    ensure_enough_samples,
    samples_generator,
)


def simulate_tuning_loop(dataset: DatasetLike, batch_sizes: list[int]):
    """Prepare dataset for tuning.

    Steps:
    1. Create a dataloader from the dataset
    2. Extract the batches with collated samples from the dataloader

    Args:
        dataset: DatasetLike
        batch_sizes: list of batch sizes to use in the tuning loop, for tests it should be a list with a single element

    Returns:
        list of batches to assert in the tests and additional params
    """
    return [*samples_generator(dataset, batch_sizes)]


def test_simple_sequence_map():
    dataset = [{"input": torch.randn(3, 24, 24), "labels": torch.randint(0, 10, (1,))} for _ in range(10)]
    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    assert len(samples) == 2

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 2

    assert kwargs["input"].shape == (4, 3, 24, 24)
    assert kwargs["labels"].shape == (4, 1)


def test_simple_sequence_tensors():
    dataset = [torch.randn(3, 24, 24) for _ in range(10)]
    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    assert len(samples) == 2

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(kwargs) == 0
    assert len(args) == 1
    assert args[0].shape == (4, 3, 24, 24)


@pytest.mark.parametrize("sample_type", [tuple, list])
@pytest.mark.parametrize("num_args", [0, 1, 2])
def test_mixed_call_samples_preserve_every_batch_row(sample_type, num_args):
    dataset = [
        sample_type((
            [torch.tensor([index + offset * 10]) for offset in range(num_args)],
            {"input": torch.tensor([index + 100]), "prompt": f"sample-{index}"},
        ))
        for index in range(4)
    ]

    samples = simulate_tuning_loop(dataset, batch_sizes=[2])

    assert len(samples) == 2
    for batch_index, (batch_size, args, kwargs) in enumerate(samples):
        indices = torch.tensor([[batch_index * 2], [batch_index * 2 + 1]])
        assert batch_size == 2
        assert len(args) == num_args
        for offset, arg in enumerate(args):
            torch.testing.assert_close(arg, indices + offset * 10)
        torch.testing.assert_close(kwargs["input"], indices + 100)
        assert kwargs["prompt"] == [f"sample-{index}" for index in indices.flatten().tolist()]


def test_mixed_call_samples_with_no_keyword_arguments():
    dataset = [([torch.tensor([index])], {}) for index in range(4)]

    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    assert len(samples) == 1
    batch_size, args, kwargs = samples[0]
    assert batch_size == 4
    assert len(args) == 1
    torch.testing.assert_close(args[0], torch.arange(4).reshape(4, 1))
    assert kwargs == {}


def test_simple_sequence_strings():
    dataset = ["random string" for _ in range(10)]
    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    assert len(samples) == 2

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(kwargs) == 0
    assert len(args) == 1
    assert len(args[0]) == 4


def test_simple_mapping_strings():
    dataset = [{"input": "random string"} for _ in range(10)]
    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    assert len(samples) == 2

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs["input"]) == 4


def test_resnet_dataset_synthetic():
    synthetic_dataset = [
        {
            "pixel_values": torch.rand(3, 224, 224),  # Random RGB image tensor
            "labels": torch.randint(0, 1000, (1,)).item(),  # Random label (ImageNet has 1000 classes)
        }
        for _ in range(100)
    ]

    samples = simulate_tuning_loop(synthetic_dataset, batch_sizes=[4])

    assert len(samples) == 25

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 2

    assert len(kwargs["pixel_values"]) == 4
    assert kwargs["pixel_values"].shape == (4, 3, 224, 224)
    assert kwargs["labels"].shape == (4,)


def test_dynamic_shapes():
    dataset = MinMaxRandomDataset(
        25,
        [
            InputConfig(min_input=(3, 24, 24), max_input=(3, 48, 48), kwarg_name="input"),
            InputConfig(min_input=(1,), max_input=(1,), kwarg_name="labels"),
        ],
        include_min_max_shapes=False,
    )

    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    assert len(samples) == 25

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 2

    assert len(kwargs["input"]) == 4
    assert kwargs["input"].shape[0] == 4
    assert kwargs["input"].shape[1] == 3
    possible_shapes = list(range(24, 49))
    assert kwargs["input"].shape[2] in possible_shapes
    assert kwargs["input"].shape[3] in possible_shapes
    assert kwargs["labels"].shape[0] == 4


def test_dynamic_shapes_with_min_max_only():
    dataset = MinMaxRandomDataset(
        2,
        [
            InputConfig(min_input=(3, 24, 24), max_input=(3, 48, 48), kwarg_name="input"),
            InputConfig(min_input=(1,), max_input=(1,), kwarg_name="labels"),
        ],
        include_min_max_shapes=True,
    )

    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    assert len(samples) == 2

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 2

    assert len(kwargs["input"]) == 4
    assert kwargs["input"].shape[0] == 4
    assert kwargs["input"].shape[1] == 3
    assert kwargs["input"].shape[2] == 24
    assert kwargs["input"].shape[3] == 24

    assert kwargs["labels"].shape[0] == 4

    bs, args, kwargs = samples[1]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 2

    assert len(kwargs["input"]) == 4
    assert kwargs["input"].shape[0] == 4
    assert kwargs["input"].shape[1] == 3
    assert kwargs["input"].shape[2] == 48
    assert kwargs["input"].shape[3] == 48


def test_dynamic_shapes_number_of_samples_fails():
    MinMaxRandomDataset(
        1,
        [InputConfig(min_input=(3, 24, 24), max_input=(3, 48, 48), kwarg_name="input")],
        include_min_max_shapes=False,
    )

    with pytest.raises(ValueError, match="num_samples must be at least 2"):
        MinMaxRandomDataset(
            1,
            [InputConfig(min_input=(3, 24, 24), max_input=(3, 48, 48), kwarg_name="input")],
            include_min_max_shapes=True,
        )


def test_dynamic_shapes_fails():
    with pytest.raises(ValueError, match="All input configs must have either a kwarg_name or none"):
        MinMaxRandomDataset(
            2,
            [
                InputConfig(min_input=(3, 24, 24), max_input=(3, 48, 48), kwarg_name="input"),
                InputConfig(min_input=(1,), max_input=(1,)),  # missing kwarg_name
            ],
            include_min_max_shapes=False,
        )


def test_llm_padding_collator():
    vocab = {token: index for index, token in enumerate(ByteLevel.alphabet())}
    vocab["<|endoftext|>"] = len(vocab)
    tokenizer = GPT2Tokenizer(vocab=vocab, merges=[])

    # Add padding token (fix for gpt2)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize(examples):
        return tokenizer(
            examples["prompt"],
            truncation=True,
            padding=True,
            max_length=128,  # Add reasonable max length
            return_tensors=None,  # Important: don't return tensors here
        )

    # No merges means one token per byte: these batches exercise padding and truncation.
    dataset = datasets.Dataset.from_dict({"prompt": ["a", "a b", "a b c", "long " * 128] * 25}).map(
        tokenize, remove_columns=["prompt"]
    )

    dl_config = DataLoaderFactory(dataset, collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, padding=True))

    samples = simulate_tuning_loop(dl_config, batch_sizes=[4])

    assert len(samples) == 25

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 2

    assert len(kwargs["input_ids"]) == 4
    assert len(kwargs["attention_mask"]) == 4

    assert kwargs["input_ids"].shape[0] == 4  # Batch size
    assert kwargs["attention_mask"].shape[0] == 4  # Batch size
    assert kwargs["input_ids"].shape == kwargs["attention_mask"].shape  # Same shape for both tensors
    assert kwargs["input_ids"].shape[1] == 128
    assert kwargs["attention_mask"].sum(dim=1).tolist() == [1, 3, 5, 128]
    assert torch.all(kwargs["input_ids"][kwargs["attention_mask"] == 0] == tokenizer.pad_token_id)


def test_custom_dataloader_shuffled_dataset():
    dataset = [{"input": torch.ones(3, 24, 24) * i, "labels": torch.randint(0, 10, (1,))} for i in range(100)]

    class CustomDataloaderFactory(DataLoaderFactory):
        custom_used = False

        def create_dataloader(self, batch_size):
            self.custom_used = True
            return torch.utils.data.DataLoader(self.dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    dataloader = CustomDataloaderFactory(dataset)
    samples = simulate_tuning_loop(dataloader, batch_sizes=[4])

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 2
    assert kwargs["input"].shape == (4, 3, 24, 24)
    assert kwargs["labels"].shape == (4, 1)

    assert dataloader.custom_used


def test_torch_stack_dataset():
    # Create example tensors
    tensors = [
        torch.randn(3, 4, 4),  # Simulating image data
        torch.randn(3, 4, 4),
        torch.randn(3, 4, 4),
        torch.randn(3, 4, 4),
    ]

    # Create dataset and dataloader
    dataset = torch.utils.data.StackDataset(tensors)

    samples = [*samples_generator(dataset, batch_sizes=[1, 2, 4], max_num_batches_per_batch_size=1)]

    assert len(samples) == 3

    bs, args, kwargs = samples[0]
    assert bs == 1
    assert len(args) == 1
    assert len(kwargs) == 0
    assert args[0].shape == (1, 3, 4, 4)

    bs, args, kwargs = samples[1]
    assert bs == 2
    assert len(args) == 1
    assert len(kwargs) == 0
    assert args[0].shape == (2, 3, 4, 4)

    bs, args, kwargs = samples[2]
    assert bs == 4
    assert len(args) == 1
    assert len(kwargs) == 0
    assert args[0].shape == (4, 3, 4, 4)


def test_samples_generator_zero_max_num_batches_yields_no_samples():
    dataset = [torch.randn(3, 4, 4) for _ in range(2)]

    samples = list(samples_generator(dataset, batch_sizes=[1], max_num_batches_per_batch_size=0))

    assert samples == []


def test_dataset_label_tensor():
    dataset = [{"label": i} for i in range(10)]
    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 1

    assert "labels" in kwargs
    assert "label" not in kwargs

    assert kwargs["labels"].shape == (4,)
    assert kwargs["labels"].tolist() == [0, 1, 2, 3]


def test_dataset_label_tensor_with_label_ids_tensor():
    dataset = [{"label_ids": torch.randint(0, 10, (1,))} for _ in range(10)]
    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 1

    assert "labels" in kwargs
    assert "label_ids" not in kwargs


def test_dataset_label_tensor_with_label_ids_ints():
    dataset = [{"label_ids": [i, i, i]} for i in range(10)]
    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 1

    assert "labels" in kwargs
    assert "label_ids" not in kwargs


def test_single_tensor_dataset():
    dataset = torch.randn(3, 24, 24)

    samples = simulate_tuning_loop(dataset, batch_sizes=[4, 8])

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 1
    assert len(kwargs) == 0
    assert args[0].shape == (4, 3, 24, 24)

    bs, args, kwargs = samples[1]
    assert bs == 8
    assert len(args) == 1
    assert len(kwargs) == 0
    assert args[0].shape == (8, 3, 24, 24)


def test_dataloader_sample_as_dict():
    """
    from datasets import load_dataset

    dataset = load_dataset("distil-whisper/librispeech_long", "clean", split="validation")

    print(dataset[0])
    """
    dataset = [
        {
            "audio": {
                "path": "0d38672e0bbdbdc460af55b8bb84a15b2730db2819f2af64f9c777d4d586f2de",
                "array": np.array([0.00238037, 0.0020752, 0.00198364, 0.00024414, 0.00048828, 0.0005188]),
                "sampling_rate": 16000,
            }
        }
    ]

    samples = simulate_tuning_loop(dataset, batch_sizes=[4])

    bs, args, kwargs = samples[0]
    assert bs == 4
    assert len(args) == 0
    assert len(kwargs) == 1

    assert "audio" in kwargs
    assert "path" in kwargs["audio"]
    assert "array" in kwargs["audio"]
    assert "sampling_rate" in kwargs["audio"]

    assert len(kwargs["audio"]["path"]) == 4
    assert len(kwargs["audio"]["array"]) == 4
    assert len(kwargs["audio"]["sampling_rate"]) == 4


def test_ensure_enough_samples_tensor():
    dataset = torch.ones(3, 24, 24)

    dataset = ensure_enough_samples(dataset, 10)

    assert len(dataset) == 10
    assert all(s.shape == (3, 24, 24) for s in dataset)


def test_ensure_enough_samples_iterable():
    dataset = [{"input": torch.ones(3, 24, 24), "labels": torch.randint(0, 10, (1,))}]

    dataset = ensure_enough_samples(dataset, 10)

    assert len(dataset) == 10

    assert all("input" in s for s in dataset)
    assert all("labels" in s for s in dataset)


def test_ensure_enough_samples_torch_dataset():
    dataset = torch.utils.data.TensorDataset(torch.randn(3, 24, 24))

    dataset = ensure_enough_samples(dataset, 10)

    assert len(dataset) == 10


def test_ensure_enough_samples_dataloader_factory():
    dataset = [{"input": torch.ones(3, 24, 24), "labels": torch.randint(0, 10, (1,))}]
    dataloader = DataLoaderFactory(dataset)

    dataset = ensure_enough_samples(dataloader, 10).dataset

    assert len(dataset) == 10

    assert all("input" in s for s in dataset)
    assert all("labels" in s for s in dataset)


def test_ensure_enough_samples_min_max_random_dataset():
    dataset = MinMaxRandomDataset(3, [InputConfig((2,), (4,), kwarg_name="input")])

    samples = ensure_enough_samples(dataset, 10)

    assert isinstance(samples, list)
    assert len(samples) == 10
    assert [sample["input"].shape for sample in samples[:3]] == [(2,), (4,), dataset[2]["input"].shape]
    assert samples[3] is dataset[0]


def test_ensure_enough_samples_keeps_dataloader_factory_dataset():
    dataset = MinMaxRandomDataset(3, [InputConfig((2,), (4,), kwarg_name="input")])
    dataloader = DataLoaderFactory(dataset)

    limited = ensure_enough_samples(dataloader, 10)

    assert isinstance(limited, DataLoaderFactory)
    assert len(limited.dataset) == 10
    assert dataloader.dataset is dataset
    batches = [kwargs["input"].shape for _, _, kwargs in samples_generator(dataloader, [2])]
    assert batches == [(2, 2), (2, 4), (2, *dataset[2]["input"].shape)]


def test_ensure_enough_samples_empty_dataset():
    dataset = []

    dataset = ensure_enough_samples(dataset, 10)

    assert len(dataset) == 0

    assert dataset == []


def test_ensure_enough_samples_empty_torch_dataset():
    dataset = torch.utils.data.TensorDataset(torch.empty(0, 3))

    samples = ensure_enough_samples(dataset, 10)

    assert samples == []


def test_ensure_enough_samples_empty_torch_dataset_in_dataloader_factory():
    dataloader = DataLoaderFactory(torch.utils.data.TensorDataset(torch.empty(0, 3)))

    limited = ensure_enough_samples(dataloader, 10)

    assert isinstance(limited, DataLoaderFactory)
    assert limited.dataset == []


@pytest.mark.parametrize("dataset", [[], torch.utils.data.TensorDataset(torch.empty(0, 3)), DynamicShapeDataset([])])
def test_samples_generator_rejects_empty_dataset(dataset):
    with pytest.raises(ValueError, match="Dataset is empty"):
        list(samples_generator(dataset, [1]))


def test_empty_dataset_error_is_user_input_error():
    with pytest.raises(AITuneUserInputError, match="Dataset is empty"):
        DataLoaderFactory(DynamicShapeDataset([])).create_dataloader(1)


@pytest.mark.parametrize(
    ("label", "expected_dtype"),
    [
        (1, torch.long),
        (1.5, torch.float),
        (torch.tensor(1), torch.long),
        (torch.tensor(True), torch.long),
        (torch.tensor(1.5), torch.float),
    ],
)
def test_map_data_collator_label_dtype(label, expected_dtype):
    batch = _map_data_collator([{"label": label, "x": torch.ones(2)}, {"label": label, "x": torch.ones(2)}])

    assert batch["labels"].dtype == expected_dtype
    assert batch["labels"].shape == (2,)
