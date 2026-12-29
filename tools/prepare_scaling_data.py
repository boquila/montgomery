"""Prepare the published COCO and Imagenette splits from checksum-pinned archives."""

import hashlib
import itertools
import json
import random
import tarfile
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

from asset_cache import sha256
from prepare_training_benchmark_data import link_or_copy


ARCHIVES = {
    "val2017.zip": ("https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip",
                    "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"),
    "annotations_trainval2017.zip": ("https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
                                     "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"),
    "imagenette2-320.tgz": ("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
                            "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c"),
}

SPLIT_HASHES = {
    "coco-64": "d4812d90f29a95ee83eb28a0bb9bcd6540c80698c0af79f4bc2106142ae0b20f",
    "coco-512": "e0e7226f0a82cff4d97159aa535bb540262792a64f172721e63fa041405710d9",
    "coco-2048": "85fcc094b2dd3205c8c8094a1d5a0fdb5f423653f9530c62a7d26ec45d6f73f5",
    "coco-192-heldout": "5652b3b2692a37806456f17677863bdd1e10eb99ff27994bae954adc201c054e",
    "coco-384-confirmation": "f93a9b8d2c6adc1ad0182262569af4ceb02ef20ca3c17bf3355fd5b0ba0df7f3",
    "imagenette-320": "f857e992496b9119dca27178516073049698a0af88c5b9cbaaba87ebe3a40904",
    "imagenette-9440": "be5e3063069a4f7c6785cd12397c740823a2ac6e232e7c427b2073adfcf793d6",
}


def cache_name(batch_inputs):
    """Keep checkpoint paths stable until the split recipe or pinned inputs change."""
    pins = json.dumps([ARCHIVES, SPLIT_HASHES, batch_inputs], sort_keys=True).encode()
    return "splits-v1-" + hashlib.sha256(pins).hexdigest()[:16]


def trainer_caches(root):
    """Ultralytics derives these files from labels or classification folders."""
    for split in ("train", "val"):
        yield from root.glob(f"coco-*/labels/{split}.cache")
        yield from root.glob(f"photos-*/{split}.cache")


def split_digest(root):
    """Include class directories and any extra inputs a loader might select."""
    ignored = {root / "splits.sha256", *trainer_caches(root)}
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path in ignored:
            continue
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        if path.is_file():
            digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def verify_splits(root):
    splits = {f"coco-{n}": (root / f"coco-{n}/images/train", "*.jpg") for n in (64, 512, 2048)}
    splits["coco-192-heldout"] = root / "coco-192/images/val", "*.jpg"
    splits["coco-384-confirmation"] = root / "coco-384/images/val", "*.jpg"
    for n in (320, 9440):
        splits[f"imagenette-{n}"] = root / f"photos-{n}/train", "*/*.JPEG"
    hashes = {}
    for name, (directory, pattern) in splits.items():
        names = sorted(f.relative_to(directory).as_posix() for f in directory.glob(pattern))
        hashes[name] = hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
        if hashes[name] != SPLIT_HASHES[name]:
            raise ValueError(f"{name} contains different photos than the published workload")
    return {"archives_sha256": {name: digest for name, (_, digest) in ARCHIVES.items()},
            "split_filenames_sha256": hashes,
            "confirmation": {"images": 384, "seed": 20261204, "excluded_splits": ["coco-2048 train", "16 validation", "coco-192 heldout"]}}


def coco_splits(images):
    ordered = sorted(images, key=lambda im: im["id"])
    shuffled = ordered.copy()
    random.Random(42).shuffle(shuffled)
    validation = shuffled[512:528]
    reserved = {im["id"] for im in shuffled[:528]}
    heldout = random.Random(42).sample([im for im in ordered if im["id"] not in reserved], 192)
    exclude = {im["id"] for im in validation + heldout}
    training = [im for im in shuffled if im["id"] not in exclude][:2048]
    if len(training) != 2048 or len({im["id"] for im in training + validation + heldout}) != 2256:
        raise ValueError("COCO training and validation require distinct images")
    used = {im["id"] for im in training + validation + heldout}
    confirmation = random.Random(20261204).sample([im for im in ordered if im["id"] not in used], 384)
    return training, validation, heldout, confirmation


def prepare_coco(root, images_zip, annotations_zip, batch_inputs):
    with zipfile.ZipFile(annotations_zip) as archive:
        coco = json.loads(archive.read("annotations/instances_val2017.json"))
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    classes = {c["id"]: i for i, c in enumerate(categories)}
    by_image = defaultdict(list)
    for obj in coco["annotations"]:
        if not obj["iscrowd"] and isinstance(obj["segmentation"], list) and obj["segmentation"]:
            by_image[obj["image_id"]].append(obj)
    train, val, heldout, confirmation = coco_splits(im for im in coco["images"] if im["id"] in by_image)
    validation_sets = {192: heldout, 384: confirmation}
    with zipfile.ZipFile(images_zip) as archive:
        for size in (2048, 512, 64, 192, 384):
            dataset = root / f"coco-{size}"
            splits = {"val": validation_sets[size]} if size in validation_sets else {"train": train[:size], "val": val}
            for split, photos in splits.items():
                images, labels = (dataset / kind / split for kind in ("images", "labels"))
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for im in photos:
                    name = im["file_name"]
                    label = Path(name).with_suffix(".txt")
                    if size in (64, 512):
                        link_or_copy(root / "coco-2048/images" / split / name, images / name)
                        link_or_copy(root / "coco-2048/labels" / split / label, labels / label)
                        continue
                    (images / name).write_bytes(archive.read("val2017/" + name))
                    lines = []
                    for obj in by_image[im["id"]]:
                        poly = max(obj["segmentation"], key=len)
                        if len(poly) >= 6:
                            coords = (min(1.0, max(0.0, v / (im["height"] if i % 2 else im["width"])))
                                      for i, v in enumerate(poly))
                            lines.append(f"{classes[obj['category_id']]} " + " ".join(f"{v:.8f}" for v in coords))
                    (labels / label).write_text("\n".join(lines) + "\n", encoding="utf-8")
            # Both loaders default to the YAML's parent, even after the staging directory moves.
            spec = dict(train="images/val" if size in validation_sets else "images/train",
                        val="images/val", format="yolo", names=[c["name"] for c in categories])
            (dataset / "data.yaml").write_text(json.dumps(spec), encoding="utf-8")
        dest = root / "batch-images"
        dest.mkdir()
        for photo in batch_inputs:
            name = photo["image_id"]
            source = archive.read(f"val2017/{name}.jpg")
            if hashlib.sha256(source).hexdigest() != photo["source_sha256"]:
                raise ValueError(f"Unexpected batch source image {name}")
            output = dest / f"{name}.png"
            with Image.open(BytesIO(source)) as im:
                im.convert("RGB").save(output)
            if sha256(output) != photo["png_sha256"]:
                raise ValueError(f"Unexpected batch PNG {name}")


def prepare_imagenette(root, archive_path, scratch):
    with tarfile.open(archive_path) as archive:
        pools = defaultdict(lambda: defaultdict(list))
        for member in archive:
            path = Path(member.name)
            if (not member.isfile() or len(path.parts) != 4 or path.parts[0] != "imagenette2-320"
                    or path.suffix.lower() != ".jpeg" or path.name.startswith(".")):
                continue
            _, split, category, name = path.parts
            if split not in ("train", "val"):
                continue
            destination = scratch / split / category / name
            destination.parent.mkdir(exist_ok=True, parents=True)
            destination.write_bytes(archive.extractfile(member).read())
            pools[split][category].append(destination)
    for split in ("train", "val"):
        rng = random.Random(42)
        classes = []
        for category in sorted(pools[split]):
            paths = sorted(pools[split][category], key=lambda path: path.name)
            rng.shuffle(paths)
            classes.append(paths)
        photos = [p for group in itertools.zip_longest(*classes) for p in group if p]
        if len(classes) != 10 or len(photos) != {"train": 9469, "val": 3925}[split]:
            raise ValueError(f"incomplete Imagenette {split} split")
        for size in (320, 9440):
            dest = root / f"photos-{size}"
            for photo in photos[:size if split == "train" else 200]:
                link_or_copy(photo, dest / split / photo.parent.name / photo.name)
            if split == "val":
                dest.with_suffix(".yaml").write_text(
                    f"path: {dest.name}\ntrain: train\nval: val\nformat: classification-folders\n", encoding="utf-8")
