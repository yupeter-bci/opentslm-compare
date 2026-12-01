# SPDX-FileCopyrightText: 2025 Stanford University, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
# SPDX-FileCopyrightText: 2025 This source file is part of the OpenTSLM open-source project.
#
# SPDX-License-Identifier: MIT

from datasets import Dataset
from typing import List, Tuple, Literal, Optional
import os
from opentslm.prompt.text_time_series_prompt import TextTimeSeriesPrompt
from opentslm.time_series_datasets.QADataset import QADataset
from opentslm.time_series_datasets.sleep.sleepedf_cot_loader import load_sleepedf_cot_splits
import numpy as np

VALID_SLEEP_STATS_UNITS = ("v", "uv")


class SleepEDFCoTQADataset(QADataset):
    _stats_unit_override: Optional[str] = None
    _cached_stats_unit: Optional[str] = None

    @classmethod
    def set_stats_unit(cls, unit: Literal["v", "uv"]) -> None:
        normalized = str(unit).strip().lower()
        if normalized not in VALID_SLEEP_STATS_UNITS:
            raise ValueError(
                f"Invalid sleep_stats_unit='{unit}'. Expected one of {VALID_SLEEP_STATS_UNITS}."
            )
        cls._stats_unit_override = normalized
        os.environ["OPENTSLM_SLEEP_STATS_UNIT"] = normalized
        if cls._cached_stats_unit != normalized:
            for attr in ("loaded", "_train_dataset", "_validation_dataset", "_test_dataset"):
                if attr in cls.__dict__:
                    delattr(cls, attr)

    @classmethod
    def get_stats_unit(cls) -> str:
        unit = (
            cls._stats_unit_override
            if cls._stats_unit_override is not None
            else os.environ.get("OPENTSLM_SLEEP_STATS_UNIT", "v")
        )
        normalized = str(unit).strip().lower() or "v"
        if normalized not in VALID_SLEEP_STATS_UNITS:
            raise ValueError(
                f"Invalid sleep_stats_unit='{unit}'. Expected one of {VALID_SLEEP_STATS_UNITS}."
            )
        return normalized

    def __init__(
        self,
        split: Literal["train", "test", "validation"],
        EOS_TOKEN: str,
        format_sample_str: bool = False,
        time_series_format_function=None,
        stats_unit: Optional[Literal["v", "uv"]] = None,
    ):
        if stats_unit is not None:
            self.set_stats_unit(stats_unit)
        active_unit = self.get_stats_unit()
        cls = self.__class__
        if getattr(cls, "_cached_stats_unit", None) != active_unit:
            for attr in ("loaded", "_train_dataset", "_validation_dataset", "_test_dataset"):
                if attr in cls.__dict__:
                    delattr(cls, attr)
            cls._cached_stats_unit = active_unit
        super().__init__(split, EOS_TOKEN, format_sample_str, time_series_format_function)

    def _load_splits(self) -> Tuple[Dataset, Dataset, Dataset]:
        return load_sleepedf_cot_splits()

    def _get_answer(self, row) -> str:
        return row["rationale"]

    def _get_pre_prompt(self, _row) -> str:
        text = """
        You are given a 30-second EEG time series segment. Your task is to classify the sleep stage based on analysis of the data.

        Instructions:
        - Analyze the data objectively without presuming a particular label.
        - Reason carefully and methodically about what the signal patterns suggest regarding sleep stage.
        - Write your reasoning as a single, coherent paragraph. Do not use bullet points, lists, or section headers.
        - Only reveal the correct class at the very end.
        - Never state that you are uncertain or unable to classify the data. You must always provide a rationale and a final answer.

        
        """
        return text

    def _get_post_prompt(self, _row) -> str:
        return """Possible sleep stages are:
        Wake, Non-REM stage 1, Non-REM stage 2, Non-REM stage 3, REM sleep, Movement

        - Please now write your rationale. Make sure that your last word is the answer. You MUST end your response with "Answer: """

    def _get_text_time_series_prompt_list(self, row) -> List[TextTimeSeriesPrompt]:
        series = np.array(row["time_series"], dtype=np.float32)
        raw_mean = float(np.mean(series))
        raw_std = float(np.std(series))
        min_std = 1e-6
        norm_std = max(raw_std, min_std)
        series_norm = (series - raw_mean) / norm_std

        stats_unit = self.get_stats_unit()
        if stats_unit == "uv":
            mean_uv = raw_mean * 1e6
            std_uv = raw_std * 1e6
            text_prompt = (
                f"The following is the EEG time series, "
                f"it has mean {mean_uv:.2f} uV and std {std_uv:.2f} uV:"
            )
        else:
            text_prompt = (
                f"The following is the EEG time series, "
                f"it has mean {raw_mean:.4f} and std {norm_std:.4f}:"
            )

        return [TextTimeSeriesPrompt(text_prompt, series_norm.tolist())]

    @staticmethod
    def get_labels() -> List[str]:
        # This could be made dynamic, but for now, use the standard sleep stages
        return ["Wake", "Non-REM stage 1", "Non-REM stage 2", "Non-REM stage 3", "REM sleep", "Movement"]

    def _format_sample(self, row):
        sample = super()._format_sample(row)
        sample["label"] = row["label"]
        sample["original_data"] = row["time_series"]
        return sample

if __name__ == "__main__":
    dataset = SleepEDFCoTQADataset(split="train", EOS_TOKEN="")
    dataset_val = SleepEDFCoTQADataset(split="validation", EOS_TOKEN="")
    dataset_test = SleepEDFCoTQADataset(split="test", EOS_TOKEN="")
    print(f"Dataset sizes: Train: {len(dataset)}, Validation: {len(dataset_val)}, Test: {len(dataset_test)}")
    if len(dataset) > 0:
        sample = dataset[0]
        print("Sample keys:", sample.keys())
        print("Sample answer:", sample["answer"])
        print("Sample time series text:", sample["time_series_text"] if "time_series_text" in sample else "N/A")
        print("Sample pre prompt:", sample["pre_prompt"])
        print("Sample post prompt:", sample["post_prompt"]) 