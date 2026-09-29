import yaml

from fishsize.dataset import collapse_to_single_class


def test_collapse_to_single_class(tmp_path):
    src = tmp_path / "src"
    for split in ("train", "valid"):
        (src / split / "images").mkdir(parents=True)
        (src / split / "labels").mkdir(parents=True)
        (src / split / "images" / "a.jpg").write_bytes(b"x")
        (src / split / "labels" / "a.txt").write_text("17 0.5 0.5 0.2 0.1\n3 0.1 0.1 0.05 0.05\n")
    (src / "train" / "images" / "empty.jpg").write_bytes(b"x")

    counts = collapse_to_single_class(src, tmp_path / "out", dedupe=False)
    assert counts == {"train_images": 2, "train_boxes": 2, "valid_images": 1, "valid_boxes": 2}
    labels = (tmp_path / "out" / "train" / "labels" / "a.txt").read_text().splitlines()
    assert [line.split()[0] for line in labels] == ["0", "0"]
    assert labels[0].split()[1:] == ["0.5", "0.5", "0.2", "0.1"]
    assert (tmp_path / "out" / "train" / "labels" / "empty.txt").read_text() == ""
    config = yaml.safe_load((tmp_path / "out" / "data.yaml").read_text())
    assert config["names"] == {0: "fish"} and config["val"] == "valid/images"


def test_dedupe_roboflow_copies(tmp_path):
    src = tmp_path / "src"
    (src / "train" / "images").mkdir(parents=True)
    (src / "train" / "labels").mkdir(parents=True)
    for suffix, cls in (("abc", 2), ("xyz", 17)):
        (src / "train" / "images" / ("Fish1_png.rf.%s.jpg" % suffix)).write_bytes(b"x")
        (src / "train" / "labels" / ("Fish1_png.rf.%s.txt" % suffix)).write_text("%d 0.5 0.5 0.2 0.1" % cls)
    counts = collapse_to_single_class(src, tmp_path / "out")
    assert counts["train_images"] == 1 and counts["train_duplicates_skipped"] == 1
