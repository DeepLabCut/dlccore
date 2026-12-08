#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/dlccore
#
# Contributors:
# https://github.com/DeepLabCut/dlccore/graphs/contributors
#
# Licensed under GNU Lesser General Public License v3.0
#

"""``"single"`` stays in ``_wide``; ``dlccore.io.labeled_data``'s public names change only by a reviewed edit here."""

import ast
from pathlib import Path

import dlccore
import dlccore.io.labeled_data
from dlccore.io.labeled_data.model import UNIQUE_BODYPARTS_INDIVIDUAL

PACKAGE_ROOT = Path(dlccore.__file__).parent
LABELED_DATA = PACKAGE_ROOT / "io" / "labeled_data"
WIDE = LABELED_DATA / "_wide"
# Defined once, beside the descriptor that refuses it; _wide uses it by name
MODEL = LABELED_DATA / "model.py"


def _modules_spelling(value: str) -> set[Path]:
    return {
        path
        for path in LABELED_DATA.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant) and node.value == value
    }


def test_the_scan_sees_the_sentinel_in_the_model() -> None:
    # Control: a scan that matched nothing would let the test below pass.
    assert MODEL in _modules_spelling(UNIQUE_BODYPARTS_INDIVIDUAL)


def test_the_sentinel_is_spelled_only_in_wide_and_in_the_model() -> None:
    # A public value in an individual field is read as an animal; "single" never is one.
    outside = {path for path in _modules_spelling(UNIQUE_BODYPARTS_INDIVIDUAL) if WIDE not in path.parents}

    assert outside == {MODEL}


def test_the_public_surface_is_pinned() -> None:
    # Adding a name is a reviewed diff here: the per-column identifiers stay in _wide.
    assert set(dlccore.io.labeled_data.__all__) == {
        "LABELED_DATA_LONG_VERSION",
        "BodypartScope",
        "FramePath",
        "KeypointDataFields",
        "KeypointName",
        "LabeledData",
        "LabeledDataArrays",
        "LabeledDataDescriptor",
        "WideHeader",
        "LabeledDataFile",
        "read_labeled_data",
        "write_labeled_data",
    }
