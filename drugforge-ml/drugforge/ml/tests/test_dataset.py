import pytest

import torch

from drugforge.data.schema.complex import Complex
from drugforge.data.schema.experimental import ExperimentalCompoundData
from drugforge.data.schema.ligand import Ligand
from drugforge.data.testing.test_resources import fetch_test_file
from drugforge.ml.dataset import DockedDataset, GraphDataset, GroupedDockedDataset


@pytest.fixture(scope="session")
def complex_pdb():
    pdb = fetch_test_file("Mpro-P2660_0A_bound.pdb")
    return pdb


@pytest.fixture(scope="session")
def ligand_sdf():
    sdf = fetch_test_file("Mpro-P0008_0A_ERI-UCB-ce40166b-17.sdf")
    return sdf


@pytest.fixture()
def exp_dict():
    # Two different targets, one with range and stderr, one without
    return {"pIC50": 5.2, "pIC50_range": 0, "pIC50_stderr": 0.3, "tox": 10}


def test_complex_to_pose_helper_no_exp(complex_pdb):
    comp = Complex.from_pdb(
        complex_pdb,
        target_kwargs={"target_name": "test1"},
        ligand_kwargs={"compound_name": "test1"},
    )

    pose = DockedDataset._complex_to_pose(
        comp, compound=("test1", "test1"), target_props=None
    )

    # From PDB file
    assert pose.node_features.shape == (4749, 1)
    assert pose.position.shape == (4749, 3)
    assert torch.all(pose.ligand_index == torch.tensor([False] * 4716 + [True] * 33))


def test_complex_to_pose_helper_exp_dict(complex_pdb, exp_dict):
    comp = Complex.from_pdb(
        complex_pdb,
        target_kwargs={"target_name": "test1"},
        ligand_kwargs={"compound_name": "test1"},
    )

    pose = DockedDataset._complex_to_pose(
        comp,
        compound=("test1", "test1"),
        exp_dict=exp_dict,
        target_props=("pIC50", "tox"),
    )

    # From PDB file
    assert pose.node_features.shape == (4749, 1)
    assert pose.position.shape == (4749, 3)
    assert torch.all(pose.ligand_index == torch.tensor([False] * 4716 + [True] * 33))

    assert pose.target.shape == (1, 2)
    assert pose.target_in_range.shape == (1, 2)
    assert pose.target_stderr.shape == (1, 2)

    assert torch.allclose(pose.target, torch.tensor([[5.2, 10]]))
    assert torch.allclose(
        pose.target_in_range, torch.tensor([[0, torch.nan]]), equal_nan=True
    )
    assert torch.allclose(
        pose.target_stderr, torch.tensor([[0.3, torch.nan]]), equal_nan=True
    )


def test_docked_dataset_from_complexes(complex_pdb):
    c1 = Complex.from_pdb(
        complex_pdb,
        target_kwargs={"target_name": "test1"},
        ligand_kwargs={"compound_name": "test1"},
    )
    c2 = Complex.from_pdb(
        complex_pdb,
        target_kwargs={"target_name": "test2"},
        ligand_kwargs={"compound_name": "test2"},
    )

    dd = DockedDataset.from_complexes([c1, c2], target_props=None)

    assert len(dd) == 2

    it = iter(dd)
    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == compound_id == "test1"
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0

    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == compound_id == "test2"
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0


def test_docked_dataset_from_files(complex_pdb):
    dd = DockedDataset.from_files(
        str_fns=[complex_pdb, complex_pdb],
        compounds=[("test1", "test1"), ("test2", "test2")],
        target_props=None,
    )

    assert len(dd) == 2

    it = iter(dd)
    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == compound_id == "test1"
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0

    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == compound_id == "test2"
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0


def test_docked_dataset_random_iter(complex_pdb):
    all_complexes = [
        Complex.from_pdb(
            complex_pdb,
            target_kwargs={"target_name": f"test{i}"},
            ligand_kwargs={"compound_name": f"test{i}"},
        )
        for i in range(10)
    ]

    dd = DockedDataset.from_complexes(
        all_complexes, random_iter=True, target_props=None
    )

    # Iterate through the list twice and make sure they're not the same (should pass
    #  unless we get really really unlucky)
    l1 = [compound for compound, _ in dd]
    l2 = [compound for compound, _ in dd]

    assert l1 != l2


def test_grouped_docked_dataset_from_complexes(complex_pdb):
    c1 = Complex.from_pdb(
        complex_pdb,
        target_kwargs={"target_name": "test1"},
        ligand_kwargs={"compound_name": "test"},
    )
    c2 = Complex.from_pdb(
        complex_pdb,
        target_kwargs={"target_name": "test2"},
        ligand_kwargs={"compound_name": "test"},
    )

    ds = GroupedDockedDataset.from_complexes([c1, c2], target_props=None)

    assert len(ds) == 1

    compound_id, pose_list = next(iter(ds))
    assert compound_id == "test"
    assert len(pose_list["poses"]) == 2

    pose = pose_list["poses"][0]
    assert pose.extra_info["compound"] == ("test1", "test")
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0

    pose = pose_list["poses"][1]
    assert pose.extra_info["compound"] == ("test2", "test")
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0


def test_grouped_docked_dataset_from_files(complex_pdb):
    ds = GroupedDockedDataset.from_files(
        str_fns=[complex_pdb, complex_pdb],
        compounds=[("test1", "test"), ("test2", "test")],
        ignore_h=False,
        target_props=None,
    )

    assert len(ds) == 1

    compound_id, pose_list = next(iter(ds))
    assert compound_id == "test"
    assert len(pose_list["poses"]) == 2

    pose = pose_list["poses"][0]
    assert pose.extra_info["compound"] == ("test1", "test")
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0

    pose = pose_list["poses"][1]
    assert pose.extra_info["compound"] == ("test2", "test")
    assert pose.position.shape[0] == len(pose.node_features) == len(pose.ligand_index)
    assert pose.position.shape[0] > 0


def test_graph_dataset_from_ligands(ligand_sdf, tmp_path):
    lig1 = Ligand.from_sdf(ligand_sdf, compound_name="test1")
    lig2 = Ligand.from_sdf(ligand_sdf, compound_name="test2")

    ds = GraphDataset.from_ligands([lig1, lig2], target_props=None)

    assert len(ds) == 2

    it = iter(ds)
    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == "NA"
    assert compound_id == "test1"
    assert pose.node_features.shape == (31, 150)
    assert pose.edge_index.shape == (2, 99)

    # assert "x" in pose
    # assert "edge_index" in pose

    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == "NA"
    assert compound_id == "test2"
    assert pose.node_features.shape == (31, 150)
    assert pose.edge_index.shape == (2, 99)

    # assert "x" in pose
    # assert "edge_index" in pose


def test_graph_dataset_from_exp_compounds(ligand_sdf, tmp_path):
    lig = Ligand.from_sdf(ligand_sdf, compound_name="test")

    exp_data = {"pIC50": 5.1, "pIC50_range": 0, "pIC50_stderr": 0.3}

    exp1 = ExperimentalCompoundData(
        compound_id="test1", smiles=lig.smiles, experimental_data=exp_data
    )
    exp2 = ExperimentalCompoundData(
        compound_id="test2", smiles=lig.smiles, experimental_data=exp_data
    )

    ds = GraphDataset.from_exp_compounds([exp1, exp2])

    assert len(ds) == 2

    it = iter(ds)
    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == "NA"
    assert compound_id == "test1"
    assert pose.target == torch.tensor(5.1)
    assert pose.target_in_range == torch.tensor(0)
    assert pose.target_stderr == torch.tensor(0.3)
    assert pose.node_features.shape == (31, 150)
    assert pose.edge_index.shape == (2, 99)

    (xtal_id, compound_id), pose = next(it)
    assert xtal_id == "NA"
    assert compound_id == "test2"
    assert pose.target == torch.tensor(5.1)
    assert pose.target_in_range == torch.tensor(0)
    assert pose.target_stderr == torch.tensor(0.3)
    assert pose.node_features.shape == (31, 150)
    assert pose.edge_index.shape == (2, 99)
