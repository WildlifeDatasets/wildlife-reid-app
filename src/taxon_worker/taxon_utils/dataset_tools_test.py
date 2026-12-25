import logging
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

try:
    from src.taxon_worker.taxon_utils import dataset_tools
except ModuleNotFoundError:
    try:
        from taxon_utils import dataset_tools
    except ModuleNotFoundError:
        from jupyter_notebooks.datasets.sumava import dataset_tools

logger = logging.getLogger(__file__)

CAID_DATASET_BASEDIR = Path(os.getenv("CAID_DATASET_BASEDIR", r"H:\biology\orig\CarnivoreID"))
CAID_DATASET_BASEDIR = Path(
    os.getenv(
        "CAID_DATASET_BASEDIR",
        r"C:\Users\Jirik\my_bc_data\data\biology\orig\CarnivoreID",
    )
)
WRAP_TEST_DATA_DIR = os.getenv("WRAP_TEST_DATA_DIR")
CI = os.getenv("CI", False)


def test_make_hash():
    """Test hash function."""
    assert (
        dataset_tools.make_hash("myfilenameverylongtohide.myextension")
        .replace("\\", "/")
        .startswith("media_data/e86ec")
    )


@pytest.mark.skipif(CI, reason="We do not have the dataset on CI server")
def test_dataset_sumava():
    """Test whole dataset preparation on small dataset."""
    metadata_path = Path("sumava_metadata")
    # sumava_processing = dataset_tools.SumavaDatasetProcessing(
    sumava_processing = dataset_tools.SumavaInitialProcessing(
        CAID_DATASET_BASEDIR / "DATA_SUNAP_tiny_test_subset_smaller",  # file_mask="./**/*.*"
    )

    if sumava_processing.filelist_path.exists():
        sumava_processing.filelist_path.unlink()
    if sumava_processing.cache_file.exists():
        sumava_processing.cache_file.unlink()
    if metadata_path.exists():
        metadata_path.unlink()

    # remove cached data
    assert ~sumava_processing.cache_file.exists()
    assert ~sumava_processing.filelist_path.exists()

    # check the update-check function
    assert sumava_processing.is_update_necessary()

    # do the slow parts
    sumava_processing.make_paths_and_exifs_parallel(mask="./**/*.*")
    assert sumava_processing.cache_file.exists()
    assert sumava_processing.filelist_path.exists()

    sumava_processing.make_metadata_csv(metadata_path)
    assert metadata_path.exists()


def test_species_substitution():
    """Test czech species substitution."""
    species_czech_preprocessing = dataset_tools._species_czech_preprocessing

    assert species_czech_preprocessing[None] == "nevime"

    txt = "jelen"
    replaced_str = species_czech_preprocessing[txt] if txt in species_czech_preprocessing else txt
    assert replaced_str == "jelen evropsky"


@pytest.mark.skipif(CI, reason="We do not have the dataset on CI server")
def test_make_tar_dataset():
    """Prepare dataset from tiny test subset."""
    sumava_dataset_basedir = CAID_DATASET_BASEDIR / "DATA_SUNAP_tiny_test_subset_smaller"
    output_test_dir = CAID_DATASET_BASEDIR / "tests/DATA_SUNAP_tiny_test_subset_output"
    sumava_processing = dataset_tools.SumavaInitialProcessing(sumava_dataset_basedir)
    sumava_processing.make_paths_and_exifs_parallel(mask="**/*.*", make_exifs=True, make_csv=False)
    metadata_path = Path("sumava_metadata.csv")
    if not metadata_path.exists():
        sumava_processing.make_metadata_csv(metadata_path)

    df = pd.read_csv(metadata_path, index_col=0)
    dataset_name = "sumava"
    dataframe_images = df[df["media_type"] == "image"]
    dataset_tools.make_dataset(
        dataframe_images,
        dataset_name,
        dataset_base_dir=sumava_processing.dataset_basedir,
        output_path=output_test_dir,
        hash_filename=True,
        make_tar=True,
        mode="copy",
        # copy_files=True,
    )
    assert (output_test_dir / f"{dataset_name}.csv").exists(), "Output file does not exist"


def test_make_dataset_smaller():
    """Test making dataset smaller by resizing images."""
    dir_path = CAID_DATASET_BASEDIR / "DATA_SUNAP_tiny_test_subset"
    dir_path = CAID_DATASET_BASEDIR / "lynx_ids_small"
    # dir_path = CAID_DATASET_BASEDIR / "DUHA_tiny_test_subset"
    output_dir_path = dir_path.parent / (dir_path.name + "_smaller")
    output_files = dataset_tools.make_all_images_in_directory_smaller(dir_path, output_dir_path)
    assert len(output_files) > 0
    for output_file in output_files:
        assert output_file.exists(), "Output file does not exist"


def test_species_preprocessing():
    """Test transcription table for preprocessing of czech typos."""
    assert dataset_tools._species_czech_preprocessing[None] == "nevime"

    txt = "jelen"
    replaced_str = (
        dataset_tools._species_czech_preprocessing[txt] if txt in dataset_tools._species_czech_preprocessing else txt
    )
    assert replaced_str == "jelen evropsky"


def test_hash():
    """Test filename to hash function."""
    assert (
        dataset_tools.make_hash("myfilenameverylongtohide.myextension")
        .replace("\\", "/")
        .startswith("media_data/e86ec")
    )


def test_analyze_dir_filters_rebuild_scope_before_content_deduplication(tmp_path, monkeypatch):
    """An excluded duplicate cannot displace a still-registered source member."""
    (tmp_path / "deleted.jpg").write_bytes(b"same media content")
    (tmp_path / "registered.jpg").write_bytes(b"same media content")
    metadata = pd.DataFrame(
        {
            "original_path": ["deleted.jpg", "registered.jpg"],
            "datetime": ["2020-03-04", "2020-03-04"],
            "datetime_source": ["EXIF", "EXIF"],
            "read_error": ["", ""],
        }
    )
    monkeypatch.setattr(
        dataset_tools.SumavaInitialProcessing, "make_paths_and_exifs_parallel", lambda *a, **k: metadata
    )
    monkeypatch.setattr(
        dataset_tools,
        "get_species_substitution_latin",
        lambda **kwargs: pd.DataFrame(columns=["czech_label", "Species"]),
    )
    selected, duplicates = dataset_tools.analyze_dataset_directory(
        tmp_path, num_cores=1, sequence_time_limit_s=None, allowed_original_paths=["registered.jpg"]
    )
    assert selected["original_path"].tolist() == ["registered.jpg"]
    assert duplicates.empty


@pytest.mark.parametrize("dataset", ["DATA_SUNAP_tiny_test_subset_smaller", "DUHA_tiny_test_subset_smaller"])
def test_analyze_dir(dataset):
    """Test dataset directory analysis."""
    dir_path = CAID_DATASET_BASEDIR / dataset
    metadata, duplicates = dataset_tools.analyze_dataset_directory(dir_path, num_cores=2)

    metadata.to_csv("test_metadata.csv", encoding="utf-8-sig")
    duplicates.to_csv("test_duplicates.csv", encoding="utf-8-sig")
    assert len(metadata) > 3
    assert len(metadata.locality.unique()) > 1, "There should be some localities."


def test_analyze_dir_unique_names_as_parent_name():
    """Test dataset directory analysis."""
    dir_path = CAID_DATASET_BASEDIR / "lynx_ids_FeCuMa_smaller"
    metadata, duplicates = dataset_tools.analyze_dataset_directory(dir_path, num_cores=2, contains_identities=True)

    metadata.to_csv("test_metadata.csv", encoding="utf-8-sig")
    duplicates.to_csv("test_duplicates.csv", encoding="utf-8-sig")
    assert len(metadata) > 3
    assert len(metadata.unique_name.unique()) > 1, "There should be some unique names."


@pytest.mark.parametrize(
    "dataset",
    [
        "DATA_SUNAP_tiny_test_subset_smaller",
        # "DUHA_tiny_test_subset_smaller"
    ],
)
def test_analyze_dir_sumava_unique_names(dataset):
    """Test dataset directory analysis."""
    dir_path = CAID_DATASET_BASEDIR / dataset
    metadata, duplicates = dataset_tools.analyze_dataset_directory(dir_path, num_cores=2)

    metadata.to_csv("test_metadata.csv", encoding="utf-8-sig")
    duplicates.to_csv("test_duplicates.csv", encoding="utf-8-sig")
    assert len(metadata) > 3
    assert len(metadata.locality.unique()) > 1, "There should be some localities."
    assert metadata.unique_name.isnull().all(), "Identities must not be inferred without contains_identities."
    assert len(duplicates) > 0
    rows_with_duplicate = metadata[metadata.content_hash == duplicates.content_hash[0]]
    assert len(rows_with_duplicate) > 0
    assert rows_with_duplicate.annotated.iat[0] == True  # noqa


def test_data_preprocessing_parallel():
    """Try the whole processing starting from .tar.gz file."""
    tarfile_path = CAID_DATASET_BASEDIR / "test_micro_data.zip"
    media_dir_path = Path("./test_pipeline/media/")
    csv_path = Path("./test_pipeline/metadata.csv")

    # if media_dir_path.exists():
    shutil.rmtree(media_dir_path, ignore_errors=True)
    csv_path.unlink(missing_ok=True)
    assert not media_dir_path.exists()

    metadata, duplicates = dataset_tools.data_preprocessing(tarfile_path, media_dir_path, num_cores=1)
    logger.debug(metadata)
    assert len(list(media_dir_path.glob("**/*"))) > 0, "There should be some files in media dir path"


@pytest.mark.skipif(not WRAP_TEST_DATA_DIR, reason="WRAP_TEST_DATA_DIR is not configured")
def test_data_preprocessing_with_user_directory_locality_mapping(tmp_path):
    """Import a small real-world ZIP and read locality from the inner directory."""
    zip_path = Path(WRAP_TEST_DATA_DIR) / "2021-05-06_Tri_lokality_XYZ.zip"
    if not zip_path.exists():
        pytest.skip(f"Missing test ZIP: {zip_path}")

    metadata, _ = dataset_tools.data_preprocessing(
        zip_path,
        media_dir_path=tmp_path / "media",
        num_cores=1,
        post_update_csv_path=tmp_path / "post_update.csv",
        path_structure_mapping={"locality": 1},
    )

    assert len(metadata) == 11
    assert set(metadata["vanilla_location"]) == {"Xandovice", "Ypovice", "Zářečí"}
    assert set(metadata["location"]) == {"xandovice", "ypovice", "zareci"}


def test_make_dataset_keeps_video_extension_when_converting_images(tmp_path, monkeypatch):
    """Preserve video extensions when image conversion is enabled."""
    metadata = pd.DataFrame(
        [
            {"original_path": "photo.jpg", "media_type": "image"},
            {"original_path": "clip.mp4", "media_type": "video"},
        ]
    )
    monkeypatch.setattr(dataset_tools, "Parallel", lambda **kwargs: lambda jobs: None)

    result = dataset_tools.make_dataset(
        metadata,
        dataset_name=None,
        dataset_base_dir=tmp_path,
        output_path=tmp_path / "output",
        hash_filename=True,
        mode="convert",
        n_jobs=1,
    )

    assert Path(result.loc[0, "image_path"]).suffix == ".webp"
    assert Path(result.loc[1, "image_path"]).suffix == ".mp4"


def test_add_column_with_lynx_id_does_not_infer_identity_without_contains_identities():
    """Keep identity unset when the dataset does not declare identities."""
    df = pd.DataFrame(
        {
            "original_path": ["Brdy/2026-10-01/IMG_0001.jpg", "Brdy/Charles/IMG_0002.jpg"],
            "unique_name": [None, "Charles"],
        }
    )

    result = dataset_tools.add_column_with_lynx_id(df, contain_identities=False)

    assert pd.isnull(result.loc[0, "unique_name"])
    assert result.loc[1, "unique_name"] == "Charles"


def test_add_column_with_lynx_id_uses_parent_dir_with_contains_identities():
    """Read declared identities from each media file's parent directory."""
    df = pd.DataFrame({"original_path": ["Brdy/Charles/IMG_0001.jpg"]})

    result = dataset_tools.add_column_with_lynx_id(df, contain_identities=True)

    assert result.loc[0, "unique_name"] == "Charles"


def test_path_structure_identity_mapping_sets_unique_name():
    """Map the configured path segment to a unique identity name."""
    df = pd.DataFrame(
        {
            "original_path": ["Lynx/Charles/first.jpg"],
            "vanilla_species": [None],
            "vanilla_location": [None],
            "location": [None],
            "unique_name": [None],
            "date": [None],
        }
    )

    mapped = dataset_tools.apply_path_structure_mapping(df, {"identity": 1})

    assert mapped.loc[0, "unique_name"] == "Charles"


def test_path_structure_identity_regex_sets_unique_name():
    """Extract a unique identity name from the configured path regex."""
    df = pd.DataFrame(
        {
            "original_path": ["Lynx/Charles/first.jpg"],
            "vanilla_species": [None],
            "vanilla_location": [None],
            "location": [None],
            "unique_name": [None],
            "date": [None],
        }
    )

    mapped = dataset_tools.apply_path_structure_regex(
        df,
        r"^(?P<taxon>[^/]+)/(?P<identity>[^/]+)/[^/]+$",
    )

    assert mapped.loc[0, "unique_name"] == "Charles"


def test_find_any_spreadsheet_and_save_as_csv_prefers_normalized_csv(tmp_path):
    """Prefer the normalized metadata CSV when several spreadsheets are available."""
    tmp_dir = tmp_path / "input"
    tmp_dir.mkdir()
    pd.DataFrame([{"original path": "ignored.jpg"}]).to_excel(tmp_dir / "metadata.xlsx", index=False)
    pd.DataFrame([{"original_path": "kept.jpg", "unique_name": "Charles"}]).to_csv(
        tmp_dir / "mediafile.post_update.csv",
        index=False,
    )

    output_csv_path = tmp_path / "output" / "mediafile.post_update.csv"
    dataset_tools.find_any_spreadsheet_and_save_as_csv(tmp_dir, output_csv_path)

    saved_df = pd.read_csv(output_csv_path)
    assert "original_path" in saved_df.columns
    assert saved_df["original_path"].iloc[0] == "kept.jpg"


def test_make_zipfile_with_categories_skips_missing_media_files(tmp_path):
    """Build the category archive from media files that still exist."""
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    existing_file = media_dir / "existing.webp"
    existing_file.write_bytes(b"test")

    metadata = pd.DataFrame(
        [
            {
                "image_path": "existing.webp",
                "predicted_category": "lynx",
                "predicted_class_id": 1,
                "absolute_media_path": str(existing_file),
            },
            {
                "image_path": "missing.webp",
                "predicted_category": "lynx",
                "predicted_class_id": 1,
                "absolute_media_path": str(media_dir / "missing.webp"),
            },
        ]
    )

    zip_path = tmp_path / "categorized.zip"
    updated_metadata = dataset_tools.make_zipfile_with_categories(zip_path, media_dir, metadata)

    assert zip_path.exists()
    assert len(updated_metadata) == 1
    assert updated_metadata["image_path"].iloc[0] == "lynx/existing.webp"


def test_make_input_tarfile():
    """Test create input tar file."""
    dir_path = CAID_DATASET_BASEDIR / "test_micro_data"
    output_tarfile = Path("images.zip")
    output_tarfile.unlink(missing_ok=True)
    dataset_tools.make_zipfile(output_tarfile, dir_path)
    # shutil.make_archive(output_tarfile.parent / output_tarfile.stem, "zip", root_dir=dir_path)
    # make_tarfile(output_tarfile, dir_path)
    assert output_tarfile.exists()


def test_import_dir():
    """Test import directory."""
    # dir_path = CAID_DATASET_BASEDIR / "test_micro_data"
    assert False
    # metadata, duplicates = dataset_tools.import_dir(dir_path)
    # assert len(metadata) > 3
    # assert len(metadata.location.unique()) > 1, "There should be some localities."
    # assert len(metadata.unique_name.unique()) > 1, "There should be some unique names."
    # assert len(duplicates) > 0
    # rows_with_duplicate = metadata[metadata.content_hash == duplicates.content_hash[0]]
    # assert len(rows_with_duplicate) > 0
    # assert rows_with_duplicate.annotated.iat[0] == True  # noqa
