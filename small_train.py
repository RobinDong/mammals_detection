"""Distill YOLO26s for 60 epochs by default, then fine-tune, calibrate and verify detections."""

import argparse
import copy
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path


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
from bird_tflite_distill import TEACHER_SHA256, prepare_online_teacher, train_distilled_bird
from training_data import DEFAULT_DATA_ROOT, default_teacher_backend, default_teacher_python


BLEND_FRACTION = 0.5
BIRD_LOGIT_BIAS = 0.08
REPLAY_EPOCH = 2
PRETRAINED_SHA256 = "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(data_root, teacher_python=None):
    manifests = [data_root / name for name in (
        "finetuning/train.txt",
        "finetuning/val.txt", "evaluation/validation.txt", "evaluation/test.txt",
    )]
    required = [
        data_root / "bundle.json", *manifests,
        *(data_root / "examples" / name for name in evaluation.REFERENCES),
    ]
    if teacher_python is not None:
        distillation = [data_root / "distillation" / name for name in ("train.txt", "val.txt")]
        manifests.extend(distillation)
        required.extend([*distillation, data_root / "weights/yolo26s.pt",
                         data_root / "weights/detector_v2.tflite", teacher_python])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if teacher_python is not None and sha256(data_root / "weights/detector_v2.tflite") != TEACHER_SHA256:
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


def calibrate(distilled_weights, finetune_run, output, *, data_root):
    """Apply the fixed half-update and +0.08 classification-logit recipe."""
    report = json.loads((finetune_run / "comparison.json").read_text())
    if len(report["epochs"]) != 4:
        raise ValueError("Expected four completed fine-tuning epochs")
    original_start = Path(report["baseline"]["weights"])
    if sha256(original_start) != sha256(distilled_weights):
        raise ValueError("Fine-tuning and calibration must start from the same distilled weights")
    candidate = finetune_run / "candidate_conf50.pt"
    student = YOLO(str(distilled_weights)).model.cpu()
    tuned = YOLO(str(candidate)).model.cpu()
    initial, updated = student.state_dict(), tuned.state_dict()
    if initial.keys() != updated.keys():
        raise ValueError("Incompatible checkpoint architectures")
    student.load_state_dict({
        name: value.lerp(updated[name], BLEND_FRACTION) if value.is_floating_point() else value
        for name, value in initial.items()
    })
    head = student.model[-1]
    if student.names != {0: "bird"} or not head.end2end:
        raise ValueError("Expected a single-class YOLO26 end-to-end bird detector")
    with torch.no_grad():
        for branch in (*head.cv3, *head.one2one_cv3):
            branch[-1].bias.add_(BIRD_LOGIT_BIAS)
    accepted_output = output
    output = accepted_output.with_name("calibrated_candidate_conf50.pt")
    if accepted_output.exists() or output.exists():
        raise FileExistsError(f"Use a fresh calibration directory: {output.parent}")
    temporary = output.with_suffix(".tmp")
    torch.save({"model": copy.deepcopy(student).half()}, temporary)
    temporary.replace(output)
    del student, tuned
    gc.collect()

    cpu = torch.device("cpu")
    bird_class = report.get("bird_class_id", 1)
    examples = data_root / "examples"
    validation_file = finetune_run / "conf50_validation.txt"
    test_file = finetune_run / "conf50_test.txt"
    validation = evaluation.labels_for(evaluation.read_manifest(validation_file))
    test = evaluation.labels_for(evaluation.read_manifest(test_file))
    result = {
        "weights": str(output), "sha256": sha256(output),
        "distilled_weights": str(distilled_weights),
        "finetuned_weights": str(candidate),
        "selected_epoch": report["selected_epoch"],
        "blend_fraction": BLEND_FRACTION, "bird_logit_bias": BIRD_LOGIT_BIAS,
        "baseline": report["baseline"],
        "validation": evaluation.evaluate(output, validation_file, validation, cpu, bird_class=bird_class),
        "test": evaluation.evaluate(output, test_file, test, cpu, bird_class=bird_class),
        "examples": evaluation.evaluate_examples(output, cpu, examples=examples),
    }
    devices = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
    verified = {device: verify_examples_at_threshold(output, examples, device) for device in devices}
    for name, row in result["examples"].items():
        scores = {device: verified[device][name] for device in devices}
        row["matched_confidence_at_0.5_by_device"] = scores
        row["verified_at_conf_0.5"] = all(score is not None for score in scores.values())
    result["validation_guard_pass"] = preserves(result["validation"], report["baseline"]["validation"])
    result["test_guard_pass"] = preserves(result["test"], report["baseline"]["test"])
    result["all_examples_detected"] = all(
        row["verified_at_conf_0.5"] for row in result["examples"].values()
    )
    result["target_met"] = (
        result["validation_guard_pass"] and result["test_guard_pass"] and result["all_examples_detected"]
    )
    if result["target_met"]:
        output.rename(accepted_output)
        result["weights"] = str(accepted_output)
    report_path = output.parent / "calibrated_comparison.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check dependencies without starting training")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Portable training-data directory")
    parser.add_argument("--teacher-backend", choices=("cpu", "gpu", "cuda_hybrid", "cuda_exact"), help="Historical replay runs the full teacher on CUDA by default")
    parser.add_argument("--teacher-numerics", choices=("fp32", "legacy_cpu"),
                        help="Shared CPU/GPU FP32 reference, or historical CPU-compatible quantized behavior")
    parser.add_argument("--teacher-python", type=Path,
                        help="Python interpreter with tflite_runtime and NumPy 1.x")
    start_group = parser.add_mutually_exclusive_group()
    start_group.add_argument("--full-distillation", action="store_true",
                             help="Run a new 60-epoch TFLite distillation before fine-tuning (default)")
    start_group.add_argument("--distilled-weights", type=Path, help="Continue from a completed distillation checkpoint")
    parser.add_argument("--finetune-run", type=Path, help="Reuse a completed four-epoch fine-tuning directory")
    args = parser.parse_args(argv)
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
    order_file = data_root / "finetuning/historical_order.json"
    check_inputs(data_root, teacher_python if full_distillation else None)
    if full_distillation and historical and sha256(data_root / "weights/yolo26s.pt") != PRETRAINED_SHA256:
        raise ValueError("Pretrained YOLO26s differs from the historical initialization")
    epoch = REPLAY_EPOCH if historical else None
    print(f"Teacher: {args.teacher_backend}/{args.teacher_numerics}, "
          f"classification KD: {'match teacher' if historical else 'lower bound'}, "
          f"fine-tuning epoch: {epoch or 'validation-selected'}", flush=True)
    if args.distilled_weights is not None:
        args.distilled_weights = args.distilled_weights.resolve(strict=True)
        print(f"Starting from distilled checkpoint: {args.distilled_weights}", flush=True)
        if args.check:
            print("Inputs verified for four-epoch fine-tuning, calibration and confidence-0.5 acceptance.")
            return
    if args.check:
        (PROJECT / "outputs").mkdir(exist_ok=True)
        config_dir = Path(tempfile.mkdtemp(prefix="teacher_check_", dir=PROJECT / "outputs"))
        with prepare_online_teacher(
                PROJECT, data_root, config_dir, backend=args.teacher_backend,
                python=teacher_python, numerics=args.teacher_numerics):
            pass
        print("Inputs verified. Recipe: YOLO26s, 640, batch 8, online KD 60 epochs, fine-tuning 4 epochs.")
        print("Calibration: 50% weight update and +0.08 bird logits; validation/test at confidence 0.5.")
        print(f"Data directory: {data_root}")
        print(f"Teacher backend: {args.teacher_backend}")
        print(f"Teacher numerics: {args.teacher_numerics}; verification directory: {config_dir}")
        return
    os.chdir(PROJECT)
    torch.set_num_threads(4)
    (PROJECT / "outputs").mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="small_train_", dir=PROJECT / "outputs"))
    print(f"Output directory: {run}", flush=True)
    recipe = {
        "data_root": str(data_root), "bundle_sha256": sha256(data_root / "bundle.json"),
        "training_mode": "full_distillation" if full_distillation else "explicit_checkpoint",
        "finetuning_order_sha256": sha256(order_file) if order_file.is_file() else None,
        "imgsz": 640, "batch": 8, "seed": 0, "distillation_epochs": 60, "finetuning_epochs": 4,
        "blend_fraction": BLEND_FRACTION, "bird_logit_bias": BIRD_LOGIT_BIAS,
        "fixed_finetune_epoch": epoch,
        "source_sha256": {
            name: sha256(PROJECT / name) for name in (
                "small_train.py", "bird_tflite_distill.py", "bird_dataset.py", "training_data.py",
                "experiments/build_bird_teacher_cache.py",
                "experiments/teacher_numerics.py",
                "experiments/legacy_cuda/build.py", "experiments/legacy_cuda/legacy.cu",
                "experiments/legacy_cuda/resident.cuh", "experiments/legacy_cuda/floating.cuh",
                "experiments/bird_kd_conf50_finetune.py", "experiments/bird_conf50_ab.py",
            )
        },
    }
    if args.distilled_weights is not None:
        start = args.distilled_weights.resolve(strict=True)
        recipe.update(distillation_epochs=0, distilled_weights=str(start), distilled_sha256=sha256(start))
    else:
        recipe.update({
            "teacher_backend": args.teacher_backend, "teacher_python": str(teacher_python),
            "teacher_numerics": args.teacher_numerics,
            "distillation_sample_order": "manifest_before_shuffle",
            "classification_distillation": "match_teacher_score" if historical else "matched_positive_score_lower_bound",
            "teacher_sha256": TEACHER_SHA256, "student_initial_sha256": sha256(data_root / "weights/yolo26s.pt"),
        })
    (run / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    if full_distillation:
        print("Stage 1/3: online distillation for 60 epochs from pretrained yolo26s.pt", flush=True)
        train_distilled_bird(
            PROJECT, epochs=60, batch=8, run_dir=run / "distillation",
            data_root=data_root, teacher_python=teacher_python,
            teacher_backend=args.teacher_backend,
            teacher_numerics=args.teacher_numerics, match_teacher=historical,
        )
        distilled = run / "distillation/weights/best.pt"
    else:
        distilled = args.distilled_weights.resolve(strict=True)
    gc.collect()
    torch.cuda.empty_cache()
    if args.finetune_run is None:
        print("Stage 2/3: four-epoch fine-tuning with frozen BN statistics", flush=True)
        finetune_run = run / "finetuning"
        finetune_run.mkdir()
        run_finetuning(finetune_run, distilled, data_root=data_root, fixed_epoch=epoch)
    else:
        finetune_run = args.finetune_run.resolve(strict=True)
        if epoch and json.loads((finetune_run / "comparison.json").read_text())["selected_epoch"] != epoch:
            raise ValueError(f"Historical replay requires the checkpoint from fine-tuning epoch {epoch}")
    gc.collect()
    torch.cuda.empty_cache()
    print("Stage 3/3: fixed weight blending, calibration and regression evaluation", flush=True)
    result = calibrate(distilled, finetune_run, run / "calibrated_conf50.pt", data_root=data_root)
    if not result["target_met"]:
        print(f"Acceptance failed. Candidate: {result['weights']}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    print(f"Model: {result['weights']}", flush=True)
    print(f"Evaluation target met: {result['target_met']}", flush=True)


if __name__ == "__main__":
    main()
