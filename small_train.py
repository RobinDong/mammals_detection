"""Train the compact teacher-distilled bird detector with the verified default recipe."""

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT = Path(__file__).resolve().parent
YOLO_PYTHON = Path(os.environ.get("YOLO_PYTHON", "/home/robin/miniconda3/envs/yolo/bin/python"))

if __name__ == "__main__" and YOLO_PYTHON.is_file():
    if Path(sys.prefix).resolve() != YOLO_PYTHON.parent.parent.resolve():
        os.execv(str(YOLO_PYTHON), [str(YOLO_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])

sys.path.insert(0, str(PROJECT / "experiments"))

import torch
from ultralytics import YOLO

import bird_conf50_ab as evaluation
from bird_kd_conf50_finetune import preserves, run_finetuning
from bird_tflite_distill import (
    BACKGROUND_MIN_SCORE, NEGATIVE_KD_GAIN, NEGATIVE_STUDENT_SCORE, NEGATIVE_TEACHER_IOU, NEGATIVE_TOPK,
    TEACHER_SCORE_MIN, TEACHER_SHA256, prepare_online_teacher, train_distilled_bird,
)
from experiments.bird_negative_data import exclude_held_out, prepare_distillation_data
from training_data import DEFAULT_DATA_ROOT, default_reference_python, default_teacher_backend, default_teacher_python


BLEND_FRACTION = 0.5
BIRD_LOGIT_BIAS = 0.08
PRETRAINED_SHA256 = "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"
HARD_TEST_FP_IMAGES = 57
HARD_TEST_FP_BOXES = 61
REVIEWED_TRAINING_LABELS = "experiments/bird_reviewed_training_labels.json"
REVIEWED_TRAINING_EXCLUSIONS = "experiments/bird_reviewed_training_exclusions.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(data_root, teacher_python=None):
    manifests = [data_root / name for name in (
        "finetuning/train.txt",
        "finetuning/val.txt", "distillation/val.txt", "evaluation/validation.txt", "evaluation/test.txt",
    )]
    required = [
        data_root / "bundle.json", data_root / "weights/detector_v2.tflite", default_reference_python(), *manifests,
        *(data_root / "examples" / name for name in evaluation.REFERENCES),
    ]
    if teacher_python is not None:
        distillation = [data_root / "distillation" / name for name in ("train.txt", "val.txt")]
        manifests.extend(distillation)
        required.extend([*distillation, data_root / "weights/yolo26s.pt",
                         teacher_python])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256(data_root / "weights/detector_v2.tflite") != TEACHER_SHA256:
        raise ValueError("The TFLite teacher differs from the verified training recipe")
    # Only files with the same size can be byte-identical to a regression image.
    references = [data_root / "examples" / name for name in evaluation.REFERENCES]
    reference_sizes = {path.stat().st_size for path in references}
    reference_hashes = {sha256(path) for path in references}
    for manifest in manifests:
        for path in evaluation.read_manifest(manifest):
            if not path.is_relative_to(data_root):
                raise ValueError(f"Dataset reference leaves the portable directory: {path}")
            if path.stat().st_size in reference_sizes and sha256(path) in reference_hashes:
                raise ValueError(f"Regression image appears in {manifest}: {path}")
            label = Path(evaluation.img2label_paths([str(path)])[0])
            if not label.resolve(strict=True).is_relative_to(data_root):
                raise ValueError(f"Label reference leaves the portable directory: {label}")


def verify_examples_at_threshold(weights, examples, device):
    """Score only bird boxes that match the known bird in each original."""
    model = YOLO(str(weights))
    scores = {}
    for name, reference in evaluation.REFERENCES.items():
        pred, = model.predict(
            str(examples / name), imgsz=640, rect=True, conf=0.5, batch=1,
            device=torch.device(device), verbose=False, save=False,
        )
        boxes = pred.boxes.cpu()
        overlaps = evaluation.box_iou(boxes.xyxy, torch.tensor([reference])).flatten()
        matches = boxes.conf[(boxes.cls == 0) & (overlaps >= 0.5)]
        scores[name] = float(matches.max()) if len(matches) else None
    return scores


def write_blend(distilled_weights, candidate, output, *, fraction=BLEND_FRACTION, bias=BIRD_LOGIT_BIAS):
    student = YOLO(str(distilled_weights)).model.cpu()
    tuned = YOLO(str(candidate)).model.cpu()
    initial, updated = student.state_dict(), tuned.state_dict()
    if initial.keys() != updated.keys():
        raise ValueError("Incompatible checkpoint architectures")
    student.load_state_dict({
        name: value.lerp(updated[name], fraction) if value.is_floating_point() else value
        for name, value in initial.items()
    })
    head = student.model[-1]
    if student.names != {0: "bird"} or not head.end2end:
        raise ValueError("Expected a single-class YOLO26 end-to-end bird detector")
    with torch.no_grad():
        for branch in (*head.cv3, *head.one2one_cv3):
            branch[-1].bias.add_(bias)
    torch.save({"model": copy.deepcopy(student).half()}, output)


def meets_guard(metrics, baseline):
    return preserves(metrics, baseline) and metrics["map"] >= baseline["map"]


def teacher_margins(student, teacher):
    # All margins are positive exactly when the student wins on every metric.
    proposed = student["detected_birds"] + student["hard_unmatched_boxes"] + student["false_positive_boxes"]
    precision = student["detected_birds"] / max(1, proposed)
    margins = {key: student[key] - teacher[key] for key in ("map", "ap50", "ap75")}
    margins.update(precision=precision - teacher["precision"],
                   recall=student["hard_recall"] - teacher["recall"],
                   fpr=teacher["fpr"] - student["no_bird_image_fpr"])
    return margins


def hard_test_fp_budget(metrics):
    false_images = metrics["false_positive_images"]
    false_boxes = metrics["false_positive_boxes"] + metrics["hard_unmatched_boxes"]
    return {
        "false_positive_images": false_images,
        "false_positive_boxes": false_boxes,
        "max_false_positive_images": HARD_TEST_FP_IMAGES,
        "max_false_positive_boxes": HARD_TEST_FP_BOXES,
        "passed": false_images <= HARD_TEST_FP_IMAGES and false_boxes <= HARD_TEST_FP_BOXES,
    }


def validation_rank(val, hard_margins, full_margins):
    margins = [*hard_margins.values(), *full_margins.values()]
    worst = min(margins)
    return worst >= 0, worst, sum(value >= 0 for value in margins), val["map"]


def validation_budget_rank(val, hard_margins, full_margins):
    within_budget = (
        min(hard_margins["fpr"], full_margins["fpr"]) >= 0
        and hard_test_fp_budget(val)["passed"]
    )
    return within_budget, validation_rank(val, hard_margins, full_margins)


def select_distillation_start(weights_dir, data_root, output_dir, teacher_predictions):
    """Choose a raw distillation checkpoint on the same two splits as calibration."""
    from experiments.bird_export_calibration import score_teacher
    from experiments.bird_score_refit import joint_validation_biases, validation_predictions

    test = evaluation.read_manifest(data_root / "evaluation/test.txt")
    hard = list(dict.fromkeys(evaluation.read_manifest(data_root / "evaluation/validation.txt")))
    full = list(dict.fromkeys(evaluation.read_manifest(data_root / "distillation/val.txt")))
    broad = exclude_held_out(full, test)
    if not hard or not broad or exclude_held_out(hard, test) != hard:
        raise ValueError("Expected nonempty validation splits isolated from the hard test")
    annotations = evaluation.labels_for(dict.fromkeys(broad + hard))
    manifest = evaluation.write_manifest(output_dir / "distillation_validation_selection.txt", annotations)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher_hard, teacher_broad = (
        score_teacher(data_root, paths, default_reference_python(), PROJECT,
                      output_dir / f"teacher_distillation_{name}.log", cache=teacher_predictions)
        for name, paths in (("hard", hard), ("full_selection", broad))
    )
    snapshots = sorted((path for path in weights_dir.glob("epoch*.pt") if path.stem[5:].isdigit()),
                       key=lambda path: int(path.stem[5:]))
    native = weights_dir / "best.pt"
    candidates = []
    for checkpoint in (native, *snapshots):
        predictions = validation_predictions(checkpoint, manifest, annotations, 0, device)
        thresholds = joint_validation_biases(
            predictions, hard, broad,
            min(HARD_TEST_FP_IMAGES, teacher_hard["false_images"]),
            teacher_broad["false_images"], hard_box_limit=HARD_TEST_FP_BOXES,
        )
        rows = []
        for bias, hard_val, broad_val in thresholds:
            hard_margins = teacher_margins(hard_val, teacher_hard)
            broad_margins = teacher_margins(broad_val, teacher_broad)
            within_budget, rank = validation_budget_rank(hard_val, hard_margins, broad_margins)
            rows.append({"weights": str(checkpoint), "bias": bias, "hard_validation": hard_val,
                         "full_validation_selection": broad_val, "hard_teacher_margins": hard_margins,
                         "full_teacher_margins": broad_margins,
                         "within_validation_fp_budget": within_budget, "rank": rank})
        winner = max(rows, key=lambda row: (row["within_validation_fp_budget"], row["rank"]))
        candidates.append(winner)
        print(f"Distillation {checkpoint.name}: hard AP75={winner['hard_validation']['ap75']:.4f}, "
              f"worst teacher margin={winner['rank'][1]:+.4f}", flush=True)
    selected = max(candidates, key=lambda row: (row["within_validation_fp_budget"], row["rank"]))
    checkpoint = Path(selected["weights"])
    (output_dir / "distillation_selection.json").write_text(json.dumps({
        "teacher": {"hard_validation": teacher_hard, "full_validation_selection": teacher_broad},
        "validation_images": {"hard": len(hard), "full_selection": len(broad), "union": len(annotations)},
        "manifest_sha256": sha256(manifest), "candidates": candidates, "selected": selected,
        "selected_sha256": sha256(checkpoint),
    }, indent=2) + "\n")
    return checkpoint


def select_replay_snapshot(snapshots, manifest, annotations, bird_class, teacher, device, output):
    """Select on hard validation AP, then calibrate to the teacher's false-alarm budget."""
    from experiments.bird_score_refit import save_shifted

    candidates = []
    for epoch, checkpoint in snapshots:
        val = evaluation.evaluate(checkpoint, manifest, annotations, device, bird_class=bird_class, with_ap=True)
        candidates.append({"selected_epoch": epoch, "finetuned_weights": str(checkpoint),
                           "variant": "raw", "validation": val})
    winner = max(candidates, key=lambda row: row["validation"]["map"]).copy()
    checkpoint = Path(winner["finetuned_weights"])
    peaks = {}
    negatives = {path for path, rows in annotations.items() if not any(r[0] == bird_class for r in rows)}
    for pred in YOLO(str(checkpoint)).predict(str(manifest), stream=True, batch=8, imgsz=640,
                                              rect=False, conf=0.001, device=device, verbose=False):
        path = Path(pred.path).resolve()
        if path in negatives:
            peaks[path] = float(pred.boxes.conf.max()) if len(pred.boxes) else 0.
    if peaks.keys() != negatives or not negatives:
        raise ValueError("Incomplete negative-image validation coverage")
    scores = sorted(peaks.values(), reverse=True)
    allowed = teacher["false_images"]
    # Ties at the budget boundary go to the conservative side.
    cutoff = 0.001 if allowed == len(scores) else min(1. - 1e-6, max(0.001, scores[allowed] + 1e-6))
    shift = math.log((1. - cutoff) / cutoff)
    save_shifted(checkpoint, shift, output)
    winner.update(validation_threshold=cutoff, additional_logit_bias=shift,
                  calibration_false_image_budget=allowed)
    return winner, candidates


def calibrate(distilled_weights, finetune_run, output, *, data_root, teacher_predictions=None):
    """Lock a candidate by validation and regression examples before the independent comparison."""
    report = json.loads((finetune_run / "comparison.json").read_text())
    if len(report["epochs"]) != 4:
        raise ValueError("Expected four completed fine-tuning epochs")
    if sha256(Path(report["baseline"]["weights"])) != sha256(distilled_weights):
        raise ValueError("Fine-tuning and calibration must start from the same distilled weights")
    accepted_output = output
    output = accepted_output.with_name("calibrated_candidate_conf50.pt")
    if accepted_output.exists() or output.exists():
        raise FileExistsError(f"Use a fresh calibration directory: {output.parent}")
    cpu = torch.device("cpu")
    bird_class = report.get("bird_class_id", 1)
    examples = data_root / "examples"
    validation_file = finetune_run / "conf50_validation.txt"
    test_file = finetune_run / "conf50_test.txt"
    validation = evaluation.labels_for(evaluation.read_manifest(validation_file))
    test_paths = evaluation.read_manifest(test_file)
    full_source = data_root / "distillation/val.txt"
    full_paths = list(dict.fromkeys(evaluation.read_manifest(full_source)))
    selection_paths = exclude_held_out(full_paths, test_paths)
    if not selection_paths:
        raise ValueError("No full validation images remain after hard-test exclusion")
    full_selection_file = evaluation.write_manifest(output.parent / "full_validation_selection.txt", selection_paths)
    full_selection = evaluation.labels_for(selection_paths)

    selection_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    devices = ["cpu", "cuda:0"] if selection_device.type == "cuda" else ["cpu"]

    def evaluate(weights, manifest, annotations, device=cpu):
        return evaluation.evaluate(weights, manifest, annotations, device, bird_class=bird_class, with_ap=True)

    from experiments.bird_export_calibration import score_teacher

    if teacher_predictions is None:
        teacher_predictions = {}

    def reference(split, annotations):
        return score_teacher(data_root, list(annotations), default_reference_python(), PROJECT,
                             output.parent / f"teacher_{split}.log", bird_class=bird_class,
                             cache=teacher_predictions)

    teacher_validation = reference("validation", validation)
    teacher_full_selection = reference("full_validation_selection", full_selection)
    baseline = {"weights": str(distilled_weights), "validation": evaluate(distilled_weights, validation_file, validation)}
    snapshots = [(row["epoch"], finetune_run / f"finetune_epoch_{row['epoch']}.pt") for row in report["epochs"]]
    if not any(path.exists() for _, path in snapshots) and "selected_epoch" in report:
        # A run created before all four snapshots were saved can still be reused.
        snapshots = [(report["selected_epoch"], finetune_run / "candidate_conf50.pt")]
    best_rank, winner = None, None
    candidates = []
    selection_checks = []
    verified = None
    reviewed_run = (finetune_run / "reviewed_positives.json").is_file()
    replay_run = (finetune_run / "animal_replay.json").is_file()
    replay_only = replay_run and not reviewed_run
    if replay_only:
        winner, candidates = select_replay_snapshot(snapshots, validation_file, validation, bird_class,
                                                    teacher_validation, selection_device, output)
        fit_counts = {"method": "validation_negative_image_threshold"}
    else:
        from experiments.bird_corroborated_companion import save_corroborated_checkpoint
        from experiments.bird_score_refit import (
            joint_validation_biases, refit_scores, save_shifted, validation_predictions,
        )

        selection_union = {**full_selection, **validation}
        selection_manifest = evaluation.write_manifest(
            output.parent / "joint_validation_selection.txt", selection_union
        )

        def joint_biases(weights, grid=(), *, cutoff_margins=()):
            predictions = validation_predictions(weights, selection_manifest, selection_union,
                                                 bird_class, selection_device)
            return joint_validation_biases(predictions, validation, full_selection,
                                           min(HARD_TEST_FP_IMAGES, teacher_validation["false_images"]),
                                           teacher_full_selection["false_images"], grid=grid,
                                           hard_box_limit=HARD_TEST_FP_BOXES, cutoff_margins=cutoff_margins)

        def save_candidate(weights, shift, destination, *, corroboration=False):
            if shift and corroboration:
                save_corroborated_checkpoint(weights, destination, bias=shift)
            elif shift:
                save_shifted(weights, shift, destination)
            else:
                shutil.copyfile(weights, destination)

        def score_validation(val, broad):
            margins = teacher_margins(val, teacher_validation)
            broad_margins = teacher_margins(broad, teacher_full_selection)
            within_budget, rank = validation_budget_rank(val, margins, broad_margins)
            return margins, broad_margins, (within_budget, rank)

        with tempfile.TemporaryDirectory(dir=output.parent) as work:
            work = Path(work)
            shortlisted = []
            for epoch, checkpoint in [(0, distilled_weights), *snapshots]:
                variants = [("distilled" if epoch == 0 else "raw", 1.0, 0.0)]
                if epoch:
                    variants.extend([("quarter_update", 0.25, 0.0),
                                     ("half_update", BLEND_FRACTION, BIRD_LOGIT_BIAS)])
                for variant, fraction, bias in variants:
                    weights = checkpoint
                    if fraction < 1.0:
                        weights = work / f"epoch_{epoch}_{variant}.pt"
                        write_blend(distilled_weights, checkpoint, weights, fraction=fraction, bias=bias)
                    for shift, val, broad in joint_biases(weights):
                        margins, broad_margins, rank = score_validation(val, broad)
                        row = {"selected_epoch": epoch, "finetuned_weights": str(checkpoint),
                               "variant": variant, "blend_fraction": fraction, "bird_logit_bias": bias,
                               "snapshot_logit_bias": shift, "validation": val,
                               "validation_guard_pass": rank[1][0], "validation_teacher_margins": margins,
                               "within_validation_fp_budget": rank[0],
                               "full_validation_selection": broad,
                               "full_validation_selection_teacher_margins": broad_margins}
                        candidates.append(row)
                        if rank[0] and rank[1][0]:
                            shortlisted.append((rank, row, weights, shift))
                        print(f"Validation epoch {epoch} {variant} {shift:+.3f}: mAP50-95={val['map']:.4f}, "
                              f"worst student advantage={min(*margins.values(), *broad_margins.values()):+.4f}",
                              flush=True)
                        if best_rank is None or rank > best_rank:
                            best_rank, winner = rank, row
                            save_candidate(weights, shift, work / "selected.pt")

            # Keep the best original fine-tune as an explicit control. The refit
            # learns only from training labels. Select its strength on validation.
            control = work / "control.pt"
            shutil.copyfile(work / "selected.pt", control)
            parent = winner
            refits, fit_counts = refit_scores(
                control, distilled_weights, data_root, work, selection_device,
                set(full_paths) | validation.keys() | set(test_paths), with_ranking=True
            )
            for fraction, checkpoint in [(0.0, control), *refits]:
                for shift, val, broad in joint_biases(checkpoint, grid=(-0.5, 0.5, 1.0, -1.0)):
                    if fraction == 0.0 and shift == 0.0:
                        continue
                    margins, broad_margins, rank = score_validation(val, broad)
                    row = {**parent, "score_refit_method": checkpoint.stem.split("_")[0], "score_refit_fraction": fraction, "additional_logit_bias": shift,
                           "validation": val, "validation_guard_pass": rank[1][0], "validation_teacher_margins": margins,
                           "within_validation_fp_budget": rank[0],
                           "full_validation_selection": broad, "full_validation_selection_teacher_margins": broad_margins}
                    candidates.append(row)
                    if rank[0] and rank[1][0]:
                        shortlisted.append((rank, row, checkpoint, shift))
                    if rank > best_rank:
                        best_rank, winner = rank, row
                        save_candidate(checkpoint, shift, work / "selected.pt")

            corroboration_sources = [(0., control), *(item for item in refits if item[1].stem.startswith("pairwise_"))]
            for fraction, checkpoint in corroboration_sources:
                weights = work / f"corroborated_{checkpoint.stem}.pt"
                save_corroborated_checkpoint(checkpoint, weights)
                for shift, val, broad in joint_biases(weights, cutoff_margins=(.001, .003, .010)):
                    margins, broad_margins, rank = score_validation(val, broad)
                    row = {**parent, "score_refit_method": checkpoint.stem.split("_")[0],
                           "score_refit_fraction": fraction, "additional_logit_bias": shift,
                           "corroboration": True, "validation": val, "validation_guard_pass": rank[1][0],
                           "validation_teacher_margins": margins, "within_validation_fp_budget": rank[0],
                           "full_validation_selection": broad, "full_validation_selection_teacher_margins": broad_margins}
                    candidates.append(row)
                    if rank[0] and rank[1][0]:
                        shortlisted.append((rank, row, weights, shift))
                    if rank > best_rank:
                        best_rank, winner = rank, row
                        save_candidate(weights, shift, work / "selected.pt", corroboration=True)

            # Check the rounded, serialized weights on each deployment device.
            # Neither the hard test nor its overlapping backgrounds can affect this choice.
            for _, row, source, shift in sorted(shortlisted, key=lambda item: item[0], reverse=True):
                preview = work / "preview.pt"
                save_candidate(source, shift, preview, corroboration=row.get("corroboration", False))
                scores = {device: verify_examples_at_threshold(preview, examples, device) for device in devices}
                check = {"candidate_index": candidates.index(row), "examples": scores}
                selection_checks.append(check)
                if any(score is None for result in scores.values() for score in result.values()):
                    continue
                checks = {}
                for device in devices:
                    val = evaluate(preview, validation_file, validation, device=device)
                    broad = evaluate(preview, full_selection_file, full_selection, device=device)
                    margins, broad_margins, rank = score_validation(val, broad)
                    checks[device] = {"hard_fp_budget": hard_test_fp_budget(val), "hard_margins": margins,
                                      "full_margins": broad_margins, "passed": rank[0] and rank[1][0]}
                    if not checks[device]["passed"]:
                        break
                check["validation_by_device"] = checks
                if len(checks) == len(devices) and all(result["passed"] for result in checks.values()):
                    preview.replace(work / "selected.pt")
                    winner, verified = row, scores
                    break
            (work / "selected.pt").replace(output)
    native_preselection_pass = verified is not None
    if reviewed_run and not native_preselection_pass:
        checked_validation = evaluate(output, validation_file, validation)
        checked_full_selection = evaluate(output, full_selection_file, full_selection)
        result = {
            **winner, "score_refit_training": fit_counts, "selection_device": str(selection_device),
            "weights": str(output), "sha256": sha256(output), "baseline": baseline,
            "distilled_weights": str(distilled_weights), "validation": checked_validation,
            "validation_teacher_margins": teacher_margins(checked_validation, teacher_validation),
            "hard_validation_fp_budget": hard_test_fp_budget(checked_validation),
            "full_validation_selection": checked_full_selection,
            "full_validation_selection_teacher_margins": teacher_margins(checked_full_selection, teacher_full_selection),
            "teacher": {"validation": teacher_validation, "full_validation_selection": teacher_full_selection},
            "validation_candidates": candidates, "preselection_checks": selection_checks,
            "native_preselection_pass": False, "independent_evaluated": False, "target_met": False,
        }
        (output.parent / "calibrated_comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return result
    test = evaluation.labels_for(test_paths)
    # The full manifest includes hard-test backgrounds. Open it for scoring only after selection.
    full_file = evaluation.write_manifest(output.parent / "full_validation.txt", full_paths)
    full_validation = evaluation.labels_for(full_paths)
    teacher_full = reference("full_validation", full_validation)
    checked_full = evaluate(output, full_file, full_validation)
    checked_full_margins = teacher_margins(checked_full, teacher_full)
    checked_val = evaluate(output, validation_file, validation)
    checked_margins = teacher_margins(checked_val, teacher_validation)
    baseline["test"] = evaluate(distilled_weights, test_file, test)
    result = {
        **winner, "score_refit_training": fit_counts, "selection_device": str(selection_device),
        "validation": checked_val, "validation_teacher_margins": checked_margins,
        "validation_guard_pass": min(checked_margins.values()) >= 0, "weights": str(output), "sha256": sha256(output),
        "hard_validation_fp_budget": hard_test_fp_budget(checked_val),
        "full_validation": checked_full, "full_validation_teacher_margins": checked_full_margins,
        "full_validation_guard_pass": min(checked_full_margins.values()) >= 0,
        "full_validation_manifest_sha256": sha256(full_source),
        "full_validation_unique_images": len(full_paths),
        "full_validation_selection_images": len(selection_paths),
        "full_validation_selection_teacher": teacher_full_selection,
        "distilled_weights": str(distilled_weights), "baseline": baseline,
        "validation_candidates": candidates,
        "preselection_checks": selection_checks,
        "native_preselection_pass": native_preselection_pass if not replay_only else None,
        "independent_evaluated": True,
        "test": evaluate(output, test_file, test),
        "examples": evaluation.evaluate_examples(output, cpu, examples=examples),
    }
    result["teacher"] = {"full_validation": teacher_full, "validation": teacher_validation,
                         "test": reference("test", test)}
    result["teacher_inference_unique_images"] = len(teacher_predictions)
    result["test_teacher_margins"] = teacher_margins(result["test"], result["teacher"]["test"])
    result["student_minus_teacher_map"] = {
        split: result[split]["map"] - result["teacher"][split]["map"] for split in result["teacher"]
    }
    result["preserves_distilled_baseline"] = {
        split: meets_guard(result[split], baseline[split]) for split in ("validation", "test")
    }
    if verified is None:
        verified = {device: verify_examples_at_threshold(output, examples, device) for device in devices}
    for name, row in result["examples"].items():
        scores = {device: verified[device][name] for device in devices}
        row["matched_confidence_at_0.5_by_device"] = scores
        row["verified_at_conf_0.5"] = all(score is not None for score in scores.values())
    result["test_guard_pass"] = min(result["test_teacher_margins"].values()) >= 0
    result["hard_test_fp_budget"] = hard_test_fp_budget(result["test"])
    result["all_examples_detected"] = all(
        row["verified_at_conf_0.5"] for row in result["examples"].values()
    )
    result["target_met"] = (
        result["full_validation_guard_pass"] and result["validation_guard_pass"]
        and result["test_guard_pass"] and result["hard_test_fp_budget"]["passed"]
        and result["all_examples_detected"]
        and (replay_only or (native_preselection_pass and result["hard_validation_fp_budget"]["passed"]))
    )
    if result["target_met"]:
        output.rename(accepted_output)
        result["weights"] = str(accepted_output)
    report_path = output.parent / "calibrated_comparison.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


def pack_compact_checkpoint(receipt, selection, limit):
    """Pack the selected detection weights for the configured deployment."""
    from pickletools import optimize

    from experiments.bird_anchor_rank_pipeline import digest, save_report
    from experiments.bird_bitplane_single_view import BitPlaneSingleViewBird
    from experiments.bird_precise_recovery import PreciseRecoverySpineBird
    from experiments.bird_single_view_spine import SingleViewRankedSpineBird

    checkpoint = selection["checkpoint"]
    raw = Path(checkpoint["path"])
    if raw.stat().st_size != checkpoint["bytes"] or digest(raw) != checkpoint["sha256"]:
        raise ValueError("The selected checkpoint changed before packing")
    packed = receipt.parent / f"{raw.stem}_packed.pt"
    with tempfile.TemporaryDirectory(dir=receipt.parent) as staging:
        temporary = Path(staging) / packed.name
        package = torch.load(raw, map_location="cpu", weights_only=False)
        model = package["model"]
        single_view = isinstance(model, SingleViewRankedSpineBird)
        mixed = Path(staging) / ("w.pt" if single_view else raw.name)
        if single_view:
            if selection.get("inference_views") != 1:
                raise ValueError("Expected the selected single-view checkpoint")
            if isinstance(model, BitPlaneSingleViewBird):
                kernels, heads, biases = model.use_mixed_precision_storage()
                storage = dict(checkpoint_storage="single_view_bitplane", recovery_policy=model.policy,
                               precision_profile=model.precision_profile, backbone_weights=kernels,
                               grouped_head_weights=heads, backbone_fp16_biases=biases)
            else:
                packed_weights = model.use_exact_backbone_storage()
                storage = dict(checkpoint_storage="single_view", recovery_policy=model.policy,
                               exact_int8_backbone_weights=packed_weights)
        elif isinstance(model, PreciseRecoverySpineBird):
            model.use_precise_storage()
            storage = dict(checkpoint_storage="precise_recovery", recovery_policy=model.policy)
        else:
            bias, decision, primary, lift, votes, first, second, *ordering = model.policy
            model.policy = (bias, min(decision, .728), primary, lift, votes, min(first, .44), min(second, .20), *ordering)
            model.use_uint4_head_storage()
            storage = dict(checkpoint_storage="uint4_heads_int8_backbone", recovery_decision=model.policy[1],
                           recovery_corroboration=model.policy[5:7])
        torch.save(package, mixed)
        with ZipFile(mixed) as source:
            names = source.namelist()
            metadata = next(name for name in names if name.endswith("/data.pkl")) if single_view else None
            # Remove unused pickle memo entries while preserving the protocol and every tensor byte.
            optimized_metadata = optimize(source.read(metadata)) if metadata is not None else None

            def member_contents(name):
                return optimized_metadata if name == metadata else source.read(name)

            with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=9) as output:
                for name in names:
                    output.writestr(name, member_contents(name))
            size = temporary.stat().st_size
            if size > limit:
                raise ValueError(f"Packed PyTorch checkpoint is {size:,} bytes and exceeds the {limit:,}-byte limit")
            with ZipFile(temporary) as output:
                if output.namelist() != names or any(output.read(name) != member_contents(name) for name in names):
                    raise ValueError("Packing changed the contents of the PyTorch checkpoint")
        fingerprint = digest(temporary)
        temporary.replace(packed)

    candidate = dict(path=str(packed), sha256=fingerprint, bytes=size)
    packed_receipt = receipt.with_name("packed_development.json")
    save_report(packed_receipt, dict(selection, checkpoint=candidate, uncompressed_checkpoint=checkpoint, **storage))
    return packed_receipt, candidate


def run_compact_training(paths, directory, invoke, report):
    """Fit the compact teacher-distilled detector and publish it after verification."""
    from experiments.bird_anchor_rank_pipeline import (
        EVALUATION_SPLITS, MAX_BITPLANE_SINGLE_VIEW_MODEL_BYTES, MAX_PRECISE_MODEL_BYTES,
        MAX_SINGLE_VIEW_MODEL_BYTES, MAX_TRAINED_MODEL_BYTES,
        compact_score_seed, digest,
    )

    fit = directory / "spine_score_fit"
    selected = directory / "compact_fit"
    verification = directory / "export_verification"
    precise_policy = paths.get("precise_recovery_policy")
    single_view_policy = paths.get("single_view_policy")
    limit = MAX_TRAINED_MODEL_BYTES
    if single_view_policy is not None:
        bitplane = report["training_mode"] in {"compact_single_view_bitplane", "compact_single_view_bitplane_crop"}
        limit = MAX_BITPLANE_SINGLE_VIEW_MODEL_BYTES if bitplane else MAX_SINGLE_VIEW_MODEL_BYTES
        report["inference_views"] = 1
    elif precise_policy is not None:
        limit = MAX_PRECISE_MODEL_BYTES
    report["weights_limit_bytes"] = limit
    report["stage"] = "compact_training"
    score_receipt = paths.get("compact_score_seed")
    if score_receipt is not None:
        report["compact_score_seed"] = compact_score_seed(score_receipt, directory.parent.parent)
        print("Stage 1/3: load the pinned compact score initialization", flush=True)
    else:
        print("Stage 1/3: distill compact detection and background recovery scores", flush=True)
        invoke("fit_standalone_spine_scores", paths["starting_fit"], paths["training_plan"], paths["annotation_review"], fit)
        score_receipt = fit / "development.json"
    report["stage"] = "compact_selection"
    print("Stage 2/3: train background recovery and check development accuracy", flush=True)
    if single_view_policy is not None:
        crop_args = ("--crop-manifest", paths["crop_manifest"]) if "crop_manifest" in paths else ()
        invoke("experiments.fit_single_view_spine", score_receipt, paths["training_plan"], single_view_policy, selected,
               *crop_args)
    elif precise_policy is not None:
        invoke("experiments.fit_precise_bird_recovery", score_receipt, paths["training_plan"],
               paths["annotation_review"], paths["background_bank"], precise_policy, selected)
    else:
        invoke("fit_spine_shared_views", score_receipt, paths["training_plan"], selected,
               "--gate-annotation-review", paths["annotation_review"], "--background-bank", paths["background_bank"],
               "--corroborate", "--preserve-primary-order")
    receipt = selected / "development.json"
    selection = json.loads(receipt.read_text())
    if selection["checkpoint"] is None:
        report["stage"] = "compact_development_rejected"
        return False
    report["stage"] = "compact_checkpoint_pack"
    report["uncompressed_weights_bytes"] = selection["checkpoint"]["bytes"]
    receipt, candidate = pack_compact_checkpoint(receipt, selection, limit)
    print(f"Packed PyTorch checkpoint: {candidate['bytes']:,} bytes", flush=True)
    report["stage"] = "compact_export_and_original"
    print("Stage 3/3: verify original PyTorch and quantized ONNX splits", flush=True)
    invoke("verify_compact_bird_export", receipt, paths["training_plan"], verification)
    acceptance = verification / "acceptance.json"
    report["acceptance"] = str(acceptance)
    result = json.loads(acceptance.read_text())
    tests = result.get("original", {})
    crop_fixtures = result.get("badcases", {})
    if "crop_manifest" in paths:
        if set(crop_fixtures) != {"cuda:0", "cpu", "onnx_int8"} or any(
                not check["target_met"] for check in crop_fixtures.values()):
            report["stage"] = "compact_crop_fixtures_rejected"
            return False
        crops_report = directory / "badcases_640.json"
        crops_report.write_text(json.dumps(crop_fixtures, indent=2) + "\n")
        report["badcases"] = str(crops_report)
    if (not result["target_met"] or result["stage"] != "accepted" or result["checkpoint"] != candidate
            or result["teacher_sha256"] != TEACHER_SHA256 or result["independent_used_for_selection"]
            or (single_view_policy is not None and result.get("inference_views") != 1)
            or set(tests) != {"cuda:0", "cpu", "onnx_int8"}
            or any(set(splits) != EVALUATION_SPLITS or not all(s["passed"] for s in splits.values()) for splits in tests.values())):
        report["stage"] = "compact_export_rejected"
        return False
    for source, name, field in ((candidate, "calibrated_conf50.pt", "weights"),
                                (result["onnx"], "calibrated_conf50_int8.onnx", "onnx")):
        path = Path(source["path"])
        if path.stat().st_size != source["bytes"] or source["bytes"] > limit:
            raise ValueError(f"The accepted artifact changed or exceeds its byte limit: {name}")
        destination = directory / name
        temporary = directory / ("." + name + ".tmp")
        shutil.copy2(path, temporary)
        if temporary.stat().st_size != source["bytes"] or digest(temporary) != source["sha256"]:
            raise ValueError(f"The accepted artifact changed while copying: {name}")
        temporary.replace(destination)
        report[field] = str(destination)
        report[field + "_sha256"] = source["sha256"]
        report[field + "_bytes"] = source["bytes"]
    report.update(stage="accepted", target_met=True)
    print(f"Model: {report['weights']}\nINT8 ONNX: {report['onnx']}\nEvaluation target met: True", flush=True)
    return True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    anchor_recipe = PROJECT / "experiments/bird_anchor_rank_default.json"
    if argv[:1] == ["--anchor-rank-recipe"]:
        from experiments.bird_anchor_rank_pipeline import main as run_anchor_rank_recipe

        if not run_anchor_rank_recipe(PROJECT, argv[1:], compact_runner=run_compact_training):
            raise SystemExit(2)
        return
    if not argv:
        from experiments.bird_anchor_rank_pipeline import run as run_anchor_rank

        if not run_anchor_rank(PROJECT, anchor_recipe, compact_runner=run_compact_training):
            raise SystemExit(2)
        return
    if argv[:2] == ["cross-image-rank-ab", "--multithreshold-rank-ab"]:
        experiment_dir = str(PROJECT / "outputs/default_teacher_parity")
        sys.path.insert(0, experiment_dir)
        try:
            from fit_round2_multithreshold_rank import main as run_multithreshold_rank
            return run_multithreshold_rank(argv[2:])
        finally:
            sys.path.remove(experiment_dir)
    if argv[:2] == ["cross-image-rank-ab", "--precision-rank-ab"]:
        from experiments.bird_precision_rank_ab import main as run_precision_rank
        return run_precision_rank(argv[2:])
    if argv[:2] == ["cross-image-rank-ab", "--suppress-only"]:
        from experiments.bird_tail_suppression import main as run_tail_suppression
        return run_tail_suppression(argv[2:])
    if argv[:2] in (["cross-image-rank-ab", "--hard-inversions"], ["cross-image-rank-ab", "--background-order-ab"]):
        from experiments.bird_teacher_inversions import main as run_teacher_inversions
        return run_teacher_inversions(argv[2:] if argv[1] == "--hard-inversions" else argv[1:])
    if argv[:1] == ["cross-image-rank-ab"]:
        from experiments.bird_cross_image_rank import main as run_cross_image_rank
        return run_cross_image_rank(argv[1:])
    if argv[:1] == ["quality-rank-ab"]:
        from experiments.bird_quality_rank import main as run_quality_rank
        return run_quality_rank(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, epilog="Score experiments: small_train.py {quality-rank-ab,cross-image-rank-ab} PREVIOUS_CHECKPOINT. Ranking controls: small_train.py cross-image-rank-ab {--hard-inversions,--precision-rank-ab,--multithreshold-rank-ab} --help")
    parser.add_argument("--check", action="store_true", help="Check dependencies without starting training")
    parser.add_argument("--data-root", type=Path, help="Portable training-data directory")
    parser.add_argument("--teacher-backend", choices=("cpu", "gpu", "cuda_hybrid", "cuda_exact"), help="Historical replay runs the full teacher on CUDA by default")
    parser.add_argument("--teacher-numerics", choices=("fp32", "legacy_cpu"),
                        help="Shared CPU/GPU FP32 reference, or historical CPU-compatible quantized behavior")
    parser.add_argument("--teacher-python", type=Path,
                        help="Python interpreter with tflite_runtime and NumPy 1.x")
    start_group = parser.add_mutually_exclusive_group()
    start_group.add_argument("--full-distillation", action="store_true",
                             help="Run the historical 60-epoch TFLite distillation before fine-tuning")
    start_group.add_argument("--distilled-weights", type=Path, help="Continue from a completed distillation checkpoint")
    start_group.add_argument("--resume-distillation", type=Path,
                             help="Continue interrupted distillation from its original small_train output directory")
    parser.add_argument("--negative-kd", action=argparse.BooleanOptionalAction,
                        help="Use teacher-gated hard negatives and labeled non-bird animals (default: on)")
    parser.add_argument("--hard-repeats", type=int, help="Total occurrences of each existing hard bird per distillation epoch (default: 8)")
    parser.add_argument("--finetune-run", type=Path, help="Reuse a completed four-epoch fine-tuning directory")
    parser.add_argument("--hard-negative-replay", action="store_true",
                        help="Mine confused non-bird training animals and include them in full-model fine-tuning")
    parser.add_argument("--reviewed-positives", type=Path, help="Verified hard-positive training manifest; includes hard-negative replay")
    args = parser.parse_args(argv)
    if args.reviewed_positives:
        if args.finetune_run:
            parser.error("--reviewed-positives requires fresh fine-tuning")
        args.reviewed_positives = args.reviewed_positives.resolve(strict=True)
        args.hard_negative_replay = True
    if args.hard_negative_replay and args.finetune_run is not None and not (args.finetune_run / "animal_replay.json").is_file():
        parser.error("The supplied fine-tuning run has no animal replay record")
    if args.finetune_run is not None and (args.finetune_run / "animal_replay.json").is_file():
        args.hard_negative_replay = True
    if args.hard_repeats is not None and args.hard_repeats < 1:
        parser.error("--hard-repeats must be positive")
    hard_repeats = args.hard_repeats or 8
    gt_score_supervision = True
    quality_kd = True
    apply_reviewed_labels = True
    reviewed_exclusions = PROJECT / REVIEWED_TRAINING_EXCLUSIONS
    if args.resume_distillation is not None:
        run = args.resume_distillation.expanduser().resolve(strict=True)
        recipe = json.loads((run / "recipe.json").read_text())
        hard_repeats = recipe.get("hard_repeats_distillation", 1)
        if args.hard_repeats is not None and args.hard_repeats != hard_repeats:
            parser.error("Resume requires the original hard-bird sampling frequency")
        gt_score_supervision = recipe.get("gt_score_supervision", False)
        quality_kd = recipe.get("quality_kd", False)
        sources = recipe.get("source_sha256", {})
        apply_reviewed_labels = REVIEWED_TRAINING_LABELS in sources
        expected_exclusions = sources.get(REVIEWED_TRAINING_EXCLUSIONS)
        reviewed_exclusions = run / reviewed_exclusions.name if expected_exclusions else None
        if reviewed_exclusions is not None and (
                not reviewed_exclusions.is_file() or sha256(reviewed_exclusions) != expected_exclusions):
            raise ValueError("Resume requires the original reviewed artifact exclusions")
        if recipe.get("training_mode") != "full_distillation":
            parser.error("--resume-distillation requires a full small_train distillation run")
        if (run / "finetuning").exists():
            parser.error("This run already reached fine-tuning. Use --distilled-weights to start a fresh fine-tuning run.")
        saved_options = {
            "data_root": Path(recipe["data_root"]),
            "teacher_backend": recipe["teacher_backend"],
            "teacher_numerics": recipe["teacher_numerics"],
            "teacher_python": Path(recipe["teacher_python"]),
            "negative_kd": recipe.get("negative_distillation", {}).get("enabled", False),
        }
        for name, value in saved_options.items():
            supplied = getattr(args, name)
            if isinstance(supplied, Path):
                supplied = supplied.expanduser().absolute()
            if supplied is not None and supplied != value:
                parser.error(f"Resume requires the original --{name.replace('_', '-')} setting")
            setattr(args, name, value)
        args.resume_distillation = run
    if args.data_root is None:
        args.data_root = DEFAULT_DATA_ROOT
    if args.negative_kd is None:
        args.negative_kd = True
    if args.teacher_numerics is None:
        args.teacher_numerics = "fp32" if args.teacher_backend == "gpu" else "legacy_cpu"
    historical = args.teacher_numerics == "legacy_cpu"
    if args.teacher_backend is None:
        args.teacher_backend = "cuda_exact" if historical else default_teacher_backend()
    if args.finetune_run is not None and args.distilled_weights is None:
        parser.error("--finetune-run requires --distilled-weights")
    if args.teacher_backend == "gpu" and historical:
        parser.error("Use --teacher-backend cuda_hybrid for historical GPU distillation")
    if args.teacher_backend in ("cuda_hybrid", "cuda_exact") and not historical:
        parser.error(f"--teacher-backend {args.teacher_backend} uses --teacher-numerics legacy_cpu")
    data_root = args.data_root.expanduser().resolve(strict=True)
    # Keep the virtual-environment executable path, including its Python symlink.
    teacher_python = (args.teacher_python or default_teacher_python(args.teacher_backend)).expanduser().absolute()
    full_distillation = args.distilled_weights is None
    negative_kd = full_distillation and args.negative_kd
    order_file = data_root / "finetuning/historical_order.json"
    check_inputs(data_root, teacher_python if full_distillation else None)
    if full_distillation and historical and sha256(data_root / "weights/yolo26s.pt") != PRETRAINED_SHA256:
        raise ValueError("Pretrained YOLO26s differs from the historical initialization")
    match_teacher = historical and not quality_kd
    print(f"Teacher: {args.teacher_backend}/{args.teacher_numerics}, "
          f"classification KD: {'match teacher' if match_teacher else 'lower bound'}, "
          f"negative KD: {'on' if negative_kd else 'off'}, "
          f"quality-aware KD: {quality_kd}; select on six validation metrics against the teacher", flush=True)
    if args.distilled_weights is not None:
        args.distilled_weights = args.distilled_weights.resolve(strict=True)
        print(f"Starting from distilled checkpoint: {args.distilled_weights}", flush=True)
        if args.check:
            print("Inputs verified for four-epoch fine-tuning, calibration and confidence-0.5 acceptance.")
            return
    if args.check:
        (PROJECT / "outputs").mkdir(exist_ok=True)
        config_dir = Path(tempfile.mkdtemp(prefix="teacher_check_", dir=PROJECT / "outputs"))
        if args.resume_distillation is None:
            prepare_distillation_data(data_root, config_dir, negative_kd=negative_kd, hard_repeats=hard_repeats,
                                      reviewed_exclusions=reviewed_exclusions)
            for summary in ("hard_sampling.json", "negative_sampling.json"):
                if (config_dir / summary).is_file():
                    print((config_dir / summary).read_text().strip(), flush=True)
        with prepare_online_teacher(
                PROJECT, data_root, config_dir, backend=args.teacher_backend,
                python=teacher_python, numerics=args.teacher_numerics):
            pass
        print("Inputs verified. Recipe: YOLO26s, 640, batch 8, online KD 60 epochs, fine-tuning 4 epochs.")
        print("Calibration: compare against the teacher on full and hard validation, then verify on hard test.")
        print(f"Data directory: {data_root}")
        print(f"Teacher backend: {args.teacher_backend}")
        print(f"Teacher numerics: {args.teacher_numerics}; verification directory: {config_dir}")
        return
    os.chdir(PROJECT)
    torch.set_num_threads(4)
    (PROJECT / "outputs").mkdir(exist_ok=True)
    run = args.resume_distillation or Path(tempfile.mkdtemp(prefix="small_train_", dir=PROJECT / "outputs"))
    print(f"Output directory: {run}", flush=True)
    if args.resume_distillation is None:
        reviewed_exclusions = Path(shutil.copyfile(reviewed_exclusions, run / reviewed_exclusions.name))
        recipe = {
            "data_root": str(data_root), "bundle_sha256": sha256(data_root / "bundle.json"),
            "training_mode": "full_distillation" if full_distillation else "explicit_checkpoint",
            "finetuning_order_sha256": sha256(order_file) if order_file.is_file() else None,
            "imgsz": 640, "batch": 8, "seed": 0, "distillation_epochs": 60, "finetuning_epochs": 4,
            "blend_fraction": BLEND_FRACTION, "bird_logit_bias": BIRD_LOGIT_BIAS,
            "quarter_update_fraction": 0.25,
            "gt_score_supervision": full_distillation and gt_score_supervision,
            "mine_finetune_errors": args.finetune_run is None,
            "hard_negative_replay": args.hard_negative_replay,
            "hard_test_max_false_positive_images": HARD_TEST_FP_IMAGES,
            "hard_test_max_false_positive_boxes": HARD_TEST_FP_BOXES,
            "reviewed_positive_manifest_sha256": sha256(args.reviewed_positives) if args.reviewed_positives else None,
            "score_refit": "validation_negative_image_threshold" if args.hard_negative_replay else "logistic_and_pairwise_one2one",
            "hard_repeats_distillation": hard_repeats if full_distillation else None,
            "quality_kd": quality_kd, "selection": "hard_validation_map" if args.hard_negative_replay else "full_and_hard_validation_worst_teacher_margin",
            "source_sha256": {
                name: sha256(PROJECT / name) for name in (
                    "small_train.py", "bird_tflite_distill.py", "bird_dataset.py", "training_data.py",
                    "experiments/build_bird_teacher_cache.py", "experiments/bird_negative_data.py",
                    "experiments/bird_negative_reviewed_exclusions.json",
                    "experiments/bird_reviewed_training_labels.py", REVIEWED_TRAINING_LABELS,
                    "experiments/teacher_numerics.py",
                    "experiments/legacy_cuda/build.py", "experiments/legacy_cuda/legacy.cu",
                    "experiments/legacy_cuda/resident.cuh", "experiments/legacy_cuda/floating.cuh",
                    "experiments/bird_kd_conf50_finetune.py", "experiments/bird_conf50_ab.py",
                    "experiments/bird_export_calibration.py", "experiments/bird_score_refit.py",
                    "experiments/bird_corroborated_companion.py",
                )
            },
        }
        recipe["source_sha256"][REVIEWED_TRAINING_EXCLUSIONS] = sha256(reviewed_exclusions)
        if args.reviewed_positives:
            recipe.update(selection="validation_ap75_under_fp_budget", score_refit="validation_fp_budget")
            recipe["source_sha256"]["experiments/bird_reviewed_positives.py"] = sha256(PROJECT / "experiments/bird_reviewed_positives.py")
        if args.distilled_weights is not None:
            start = args.distilled_weights.resolve(strict=True)
            recipe.update(distillation_epochs=0, distilled_weights=str(start), distilled_sha256=sha256(start))
        else:
            recipe.update({
                "teacher_backend": args.teacher_backend, "teacher_python": str(teacher_python),
                "teacher_numerics": args.teacher_numerics,
                "distillation_sample_order": "manifest_before_shuffle",
                "distillation_checkpoint_selection": "native_best" if args.hard_negative_replay else "full_and_hard_validation_worst_teacher_margin",
                "classification_distillation": "match_teacher_score" if match_teacher else
                    ("teacher_score_times_gt_iou_lower_bound" if quality_kd else "matched_positive_score_lower_bound"),
                "negative_distillation": {
                    "enabled": negative_kd,
                    "student_score_min": NEGATIVE_STUDENT_SCORE,
                    "empty_image_student_score_min": BACKGROUND_MIN_SCORE if quality_kd else NEGATIVE_STUDENT_SCORE,
                    "teacher_score_min": TEACHER_SCORE_MIN,
                    "teacher_match_iou": NEGATIVE_TEACHER_IOU,
                    "max_candidates_per_image_per_head": NEGATIVE_TOPK,
                    "class_loss_gain": NEGATIVE_KD_GAIN,
                },
                "teacher_sha256": TEACHER_SHA256, "student_initial_sha256": sha256(data_root / "weights/yolo26s.pt"),
            })
        (run / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    teacher_predictions = {}
    if full_distillation:
        action = ("resume online distillation from last.pt" if args.resume_distillation else
                  "online distillation for 60 epochs from pretrained yolo26s.pt")
        print(f"Stage 1/3: {action}", flush=True)
        train_distilled_bird(
            PROJECT, epochs=60, batch=8, run_dir=run / "distillation",
            data_root=data_root, teacher_python=teacher_python,
            teacher_backend=args.teacher_backend,
            teacher_numerics=args.teacher_numerics, match_teacher=match_teacher, negative_kd=negative_kd, quality_kd=quality_kd,
            resume=args.resume_distillation is not None, gt_score_supervision=gt_score_supervision, hard_repeats=hard_repeats,
            save_period=-1 if args.hard_negative_replay else 1, reviewed_exclusions=reviewed_exclusions,
        )
        weights_dir = run / "distillation/weights"
        distilled = weights_dir / "best.pt"
        if not args.hard_negative_replay:
            gc.collect()
            torch.cuda.empty_cache()
            distilled = select_distillation_start(weights_dir, data_root, run, teacher_predictions)
    else:
        distilled = args.distilled_weights.resolve(strict=True)
    gc.collect()
    torch.cuda.empty_cache()
    if args.finetune_run is None:
        print("Stage 2/3: four-epoch fine-tuning with frozen BN statistics", flush=True)
        finetune_run = run / "finetuning"
        finetune_run.mkdir()
        run_finetuning(finetune_run, distilled, data_root=data_root, keep_epochs=True, mine_errors=True,
                       animal_replay=args.hard_negative_replay, reviewed_positives=args.reviewed_positives,
                       apply_reviewed_labels=apply_reviewed_labels, reviewed_exclusions=reviewed_exclusions)
    else:
        finetune_run = args.finetune_run.resolve(strict=True)
    gc.collect()
    torch.cuda.empty_cache()
    print("Stage 3/3: validation AP selection, calibration and regression evaluation", flush=True)
    result = calibrate(distilled, finetune_run, run / "calibrated_conf50.pt", data_root=data_root,
                       teacher_predictions=teacher_predictions)
    if not result["target_met"]:
        print(f"Acceptance failed. Candidate: {result['weights']}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    print(f"Model: {result['weights']}", flush=True)
    print(f"Evaluation target met: {result['target_met']}", flush=True)


if __name__ == "__main__":
    main()
