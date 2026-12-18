import numpy as np
import pandas as pd
import pytest

from cxr.constants import COL_PATIENT, LABELS
from cxr.data.split import (
    add_label_columns,
    assert_no_patient_leakage,
    load_metadata,
    patient_level_split,
)


def test_label_parsing():
    df = pd.DataFrame({"Finding Labels": ["Effusion|Mass", "No Finding", "Hernia"]})
    df = add_label_columns(df)
    assert df.loc[0, ["Effusion", "Mass"]].tolist() == [1, 1]
    assert df.loc[1, LABELS].sum() == 0
    assert df.loc[2, "Hernia"] == 1 and df.loc[2, LABELS].sum() == 1


def test_patient_split_is_disjoint_and_complete(synthetic_data):
    df = load_metadata(synthetic_data["csv"])
    train, val, test = patient_level_split(df, 0.1, 0.2, seed=0)
    sets = [set(d[COL_PATIENT]) for d in (train, val, test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(train) + len(val) + len(test) == len(df)


def test_official_test_list(synthetic_data, tmp_path):
    df = load_metadata(synthetic_data["csv"])
    test_pids = df[COL_PATIENT].unique()[:5]
    imgs = df[df[COL_PATIENT].isin(test_pids)]["Image Index"]
    lst = tmp_path / "test_list.txt"
    lst.write_text("\n".join(imgs))
    _, _, test = patient_level_split(df, 0.1, 0.2, official_test_list=lst)
    assert set(test["Image Index"]) == set(imgs)


def test_leakage_detected():
    a = pd.DataFrame({COL_PATIENT: [1, 2]})
    b = pd.DataFrame({COL_PATIENT: [2, 3]})
    with pytest.raises(AssertionError):
        assert_no_patient_leakage(a, b)


def test_split_is_deterministic(synthetic_data):
    df = load_metadata(synthetic_data["csv"])
    a = patient_level_split(df, seed=7)[2]
    b = patient_level_split(df, seed=7)[2]
    assert np.array_equal(a["Image Index"].values, b["Image Index"].values)
