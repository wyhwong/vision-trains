from pathlib import Path

from vision_trains.utils.file import check_and_create_dir, load_yml, save_as_yml


def test_check_and_create_dir(tmp_path: Path) -> None:
    """Test check_and_create_dir creates missing directories idempotently."""

    target = tmp_path / "nested" / "test_dir"
    check_and_create_dir(dirpath=str(target))
    assert target.is_dir()
    # Calling again on existing directory is a no-op
    check_and_create_dir(dirpath=str(target))
    assert target.is_dir()


def test_load_yml(tests_dir: Path) -> None:
    """Test load_yml reads YAML fixtures accurately."""

    filepath = tests_dir / "test_data" / "test_load_yml.yml"
    content = load_yml(filepath=str(filepath))
    assert content["as_expected"] is True


def test_save_as_yml(tmp_path: Path) -> None:
    """Test save_as_yml writes and round-trips YAML content in tmp_path."""

    content = {"as_expected": True}
    filepath = tmp_path / "test_save_as_yml.yml"
    save_as_yml(filepath=str(filepath), content=content)
    assert filepath.is_file()
    assert load_yml(filepath=str(filepath)) == content
