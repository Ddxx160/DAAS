"""Regression checks for training labels; no datasets or CLIP weights required."""

import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset import MPDDDataset, MVTecDataset, VisaDatasetV2, prepare_training_masks
from loss import BinaryDiceLoss, FocalLoss
from model import LinearLayer, PostVCP


def training_dataset(name, root, size=8, aug_rate=1.0):
    """Execute the real dataset configuration without loading the CLIP backbone."""
    module = ast.parse((ROOT / "train.py").read_text(encoding="utf-8-sig"))
    train = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    selected = []
    for node in train.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in ("transform", "class_target_transform")
            for t in node.targets
        ):
            selected.append(node)
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Attribute)
            and node.test.left.attr == "dataset"
        ):
            selected.append(node)
            break
    env = {
        "torch": torch, "transforms": transforms, "InterpolationMode": InterpolationMode,
        "MVTecDataset": MVTecDataset, "MPDDDataset": MPDDDataset,
        "VisaDatasetV2": VisaDatasetV2,
        "args": SimpleNamespace(dataset=name, train_data_path=str(root), aug_rate=aug_rate),
        "image_size": size,
        "preprocess": transforms.Compose([
            transforms.Resize((size, size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ]),
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), "train.py dataset configuration", "exec"), env)
    return env["train_data"], env["gt_defect"]


class TrainingLabelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make_data(self, name, original="good", sparse=False):
        defects = (
            ["good", "scratch", "hole", "crack", "manipulated_front"]
            if name == "mvtec" else ["good", "scratches", "hole", "major_rust"]
        )
        colors = {}
        for i, defect in enumerate(defects):
            folder = self.root / "part" / "test" / defect
            folder.mkdir(parents=True, exist_ok=True)
            colors[defect] = (30 + i * 30, 60 + i * 20, 90 + i * 10)
            Image.new("RGB", (4, 4), colors[defect]).save(folder / "000.png")
            if defect != "good":
                mask_folder = self.root / "part" / "ground_truth" / defect
                mask_folder.mkdir(parents=True, exist_ok=True)
                mask = np.full((4, 4), 255, dtype=np.uint8)
                if sparse:
                    mask[:, :2] = 0
                Image.fromarray(mask).save(mask_folder / "000_mask.png")
        record = {
            "img_path": f"part/test/{original}/000.png",
            "mask_path": f"part/ground_truth/{original}/000_mask.png" if original != "good" else "",
            "cls_name": "part",
            # Real metadata need not use a defect name in this field.
            "specie_name": "object",
            "anomaly": int(original != "good"),
        }
        (self.root / "meta.json").write_text(
            json.dumps({"test": {"part": [record]}}), encoding="utf-8"
        )
        return colors

    @staticmethod
    def mosaic(dataset, defects):
        choices = []
        for defect in defects:
            choices.extend([defect, "000.png"])
        with patch("dataset.random.random", return_value=0.0), patch(
            "dataset.random.choice", side_effect=choices
        ):
            return dataset[0]

    def test_mvtec_mosaic_preserves_types_for_normal_and_defective_source(self):
        defects = ["scratch", "hole", "good", "crack"]
        for original in ["good", "scratch"]:
            with self.subTest(original=original):
                colors = self.make_data("mvtec", original)
                dataset, mapping = training_dataset("mvtec", self.root)
                item = self.mosaic(dataset, defects)
                for i, defect in enumerate(defects):
                    y, x = (i // 2) * 4, (i % 2) * 4
                    self.assertEqual(
                        torch.unique(item["img_mask_type"][y:y+4, x:x+4]).tolist(),
                        [mapping[defect]],
                    )
                    np.testing.assert_allclose(
                        item["img"][:, y, x].numpy(), np.array(colors[defect]) / 255, atol=1e-6
                    )
                self.assertEqual(item["anomaly"], 1)

    def test_mpdd_mosaic_preserves_types_for_normal_and_defective_source(self):
        defects = ["hole", "scratches", "good", "major_rust"]
        for original in ["good", "scratches"]:
            with self.subTest(original=original):
                self.make_data("mpdd", original)
                dataset, mapping = training_dataset("mpdd", self.root)
                item = self.mosaic(dataset, defects)
                for i, defect in enumerate(defects):
                    y, x = (i // 2) * 4, (i % 2) * 4
                    self.assertEqual(
                        torch.unique(item["img_mask_type"][y:y+4, x:x+4]).tolist(),
                        [mapping[defect]],
                    )

    def test_all_normal_mosaic_recomputes_anomaly(self):
        for name, original in [("mvtec", "scratch"), ("mpdd", "scratches")]:
            with self.subTest(dataset=name):
                self.make_data(name, original)
                dataset, _ = training_dataset(name, self.root)
                item = self.mosaic(dataset, ["good"] * 4)
                self.assertEqual(item["anomaly"], 0)
                self.assertEqual(item["img_mask_type"].sum().item(), 0)
                self.assertEqual(item["img_mask_b"].sum().item(), 0)

    def test_single_image_nearest_resize_preserves_class_ids_and_background(self):
        for name, defect in [("mvtec", "scratch"), ("mpdd", "scratches")]:
            with self.subTest(dataset=name):
                self.make_data(name, defect, sparse=True)
                dataset, mapping = training_dataset(name, self.root, size=7, aug_rate=-1)
                item = dataset[0]
                self.assertEqual(item["img_mask_type"].dtype, torch.long)
                self.assertEqual(tuple(item["img_mask_type"].shape), (7, 7))
                self.assertEqual(set(item["img_mask_type"].unique().tolist()), {0, mapping[defect]})
                self.assertTrue(torch.equal(item["img_mask_b"], (item["img_mask_type"] > 0).float()))

    def test_normal_single_image_stays_normal(self):
        self.make_data("mvtec")
        dataset, _ = training_dataset("mvtec", self.root, aug_rate=-1)
        item = dataset[0]
        self.assertEqual(item["anomaly"], 0)
        self.assertEqual(item["img_mask_type"].count_nonzero().item(), 0)

    def test_training_and_evaluation_defect_mappings_match(self):
        evaluation = ast.parse((ROOT / "test_multi_defect.py").read_text(encoding="utf-8-sig"))
        eval_maps = []
        for node in ast.walk(evaluation):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict) and any(
                isinstance(t, ast.Name) and t.id == "gt_defect" for t in node.targets
            ):
                eval_maps.append(ast.literal_eval(node.value))
        for name, key in [("mvtec", "manipulated_front"), ("mpdd", "major_rust")]:
            self.make_data(name)
            _, mapping = training_dataset(name, self.root)
            self.assertEqual(mapping, next(m for m in eval_maps if key in m))

    def test_existing_evaluation_dataset_interface(self):
        for name, dataset_class in [("mvtec", MVTecDataset), ("mpdd", MPDDDataset)]:
            self.make_data(name, "scratch" if name == "mvtec" else "scratches")
            dataset = dataset_class(
                str(self.root), transforms.ToTensor(), transforms.ToTensor(), aug_rate=-1
            )
            item = dataset[0]
            self.assertNotIn("img_mask_type", item)
            self.assertEqual(tuple(item["img_mask"].shape), (1, 4, 4))
            self.assertEqual(set(item["img_mask"].unique().tolist()), {1.0})

    def test_missing_class_transform_fails_explicitly(self):
        self.make_data("mvtec")
        with self.assertRaises(ValueError):
            MVTecDataset(
                str(self.root), None, None, 0.2, class_mapping={"good": 0}
            )

    def test_non_mosaic_preserves_original_image_anomaly_label(self):
        self.make_data("mvtec", "scratch")
        Image.new("L", (4, 4), 0).save(
            self.root / "part" / "ground_truth" / "scratch" / "000_mask.png"
        )
        dataset = MVTecDataset(
            str(self.root), transforms.ToTensor(), transforms.ToTensor(), aug_rate=-1
        )
        self.assertEqual(dataset[0]["anomaly"], 1)

    def test_single_defect_fallback_for_visa_and_real_iad(self):
        for mapping, names in [
            ({"normal": 0, "scratch": 2}, ["normal", "scratch"]),
            ({"good": 0, "pit": 1}, ["good", "pit"]),
        ]:
            masks = torch.ones(2, 1, 3, 3)
            masks[0].zero_()
            masks[1, :, 0, 0] = 0
            labels, binary = prepare_training_masks(
                {"img_mask": masks, "defect_cls": names}, mapping, "cpu"
            )
            self.assertEqual(labels[0].sum().item(), 0)
            self.assertEqual(labels[1, 0, 1, 1].item(), mapping[names[1]])
            self.assertEqual(labels[1, 0, 0, 0].item(), 0)
            self.assertTrue(torch.equal(binary, (labels > 0).float()))

    def backward_check(self, device):
        self.make_data("mvtec")
        dataset, mapping = training_dataset("mvtec", self.root)
        item = self.mosaic(dataset, ["scratch", "hole", "good", "crack"])
        batch = {
            key: torch.stack([item[key], item[key]])
            for key in ("img_mask_type", "img_mask_b")
        }
        labels, binary = prepare_training_masks(batch, mapping, device)
        torch.manual_seed(41)
        encoder = torch.nn.Linear(3, 1024).to(device)
        encoder_before = encoder.weight.detach().clone()
        with torch.no_grad():
            tokens = encoder(torch.randn(2, 5, 3, device=device))
        adapter = LinearLayer(1024, 768, 4, "ViT-L-14-336").to(device)
        post = PostVCP(1024, 768, 8).to(device)
        optimizer = torch.optim.Adam([
            {"params": adapter.parameters(), "lr": 1e-3},
            {"params": post.parameters(), "lr": 5e-6},
        ])
        text = F.normalize(torch.randn(2, 768, 21, device=device), dim=1)
        refined = post(text, F.normalize(tokens[:, 1:], dim=-1))
        fused = 0.6 * text + 0.4 * refined
        features = adapter([tokens.clone() for _ in range(4)])
        loss = 0
        for feature in features:
            logits = (F.normalize(feature, dim=-1) @ fused) / 0.01
            logits = logits.transpose(1, 2).reshape(2, 21, 2, 2)
            probability = F.interpolate(
                logits, size=(8, 8), mode="bilinear", align_corners=True
            ).softmax(dim=1)
            loss = loss + FocalLoss()(probability, labels)
            loss = loss + BinaryDiceLoss()(probability[:, 1:].sum(dim=1), binary)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for module in (adapter, post):
            gradients = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))
            self.assertTrue(any(g.count_nonzero().item() for g in gradients))
        before = adapter.fc[0].weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, adapter.fc[0].weight))
        self.assertIsNone(encoder.weight.grad)
        self.assertTrue(torch.equal(encoder_before, encoder.weight))

    def test_loss_and_backward_cpu(self):
        self.backward_check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_loss_and_backward_cuda(self):
        self.backward_check("cuda")


if __name__ == "__main__":
    unittest.main(verbosity=2)
