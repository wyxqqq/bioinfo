import os
import math
import json
import random
import argparse
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.metrics import roc_auc_score, average_precision_score

from datasets.sequence_dataset import SequenceDataset, sequence_collate_fn
from datasets.structure_dataset import StructureDataset, structure_collate_fn
from models.student import StudentModel
from models.teacher import TeacherModel
from training.losses import MultiTaskLoss, DistillationLoss


def seed_everything(seed=1127):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def setup_device():
    device = torch.device("cuda:9")
    torch.cuda.set_device(device)
    return device


def build_dataloader(data_path, hla_type, batch_size, num_workers, generator, shuffle, mode="student"):
    if mode == "student":
        dataset = SequenceDataset(data_path, hla_type)
        collate_fn = sequence_collate_fn
    elif mode in ("teacher", "distillation"):
        # edge_cutoff: 控制建图时边的最大长度
        # mpnn: 10    egnn: 8
        dataset = StructureDataset(data_path, hla_type, edge_cutoff=8)
        collate_fn = structure_collate_fn
    else:
        raise ValueError(f"Unknown training mode: {mode}")
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "drop_last": False,
        "pin_memory": True,
        "worker_init_fn": seed_worker,
        "generator": generator
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    
    return DataLoader(**loader_kwargs)


def move_batch_to_device(batch, device):
    result = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.to(device, non_blocking=True)
        elif key == "graph":
            result[key] = value.to(device, non_blocking=True)
        else:
            result[key] = value

    return result


def build_scheduler(optimizer, total_steps, warmup_ratio=0.05):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return (current_step + 1) / warmup_steps
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler


def train_one_epoch(model, dataloader, criterion, optimizer, scheduler, scaler, device, amp_dtype, use_amp, max_grad_norm=1):
    model.train()
    binding_loss_sum = 0.0
    affinity_loss_sum = 0.0
    ordinal_loss_sum = 0.0
    total_samples = 0
    total_affinity_samples = 0
    for step, batch in enumerate(dataloader):
        batch = move_batch_to_device(batch, device)
        batch_size = batch["label"].size(0)
        num_affinity = batch["affinity_mask"].sum().item()

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            output = model(batch)
            loss_dict = criterion(output, batch)
            loss = loss_dict["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at training step {step}")
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

        binding_loss_sum += loss_dict["binding_loss"].item() * batch_size
        affinity_loss_sum += loss_dict["affinity_loss"].item() * num_affinity
        ordinal_loss_sum += loss_dict["ordinal_loss"].item() * num_affinity
        total_samples += batch_size
        total_affinity_samples += num_affinity
    avg_binding_loss = binding_loss_sum / max(total_samples, 1)
    avg_affinity_loss = affinity_loss_sum / max(total_affinity_samples, 1)
    avg_ordinal_loss = ordinal_loss_sum / max(total_affinity_samples, 1)
    avg_total_loss = avg_binding_loss + criterion.lambda_affinity * avg_affinity_loss + criterion.lambda_ordinal * avg_ordinal_loss
    return {
        "loss": avg_total_loss,
        "binding_loss": avg_binding_loss,
        "affinity_loss": avg_affinity_loss,
        "ordinal_loss": avg_ordinal_loss
    }


def train_one_epoch_distillation(student, teacher, dataloader, supervised_criterion, distillation_criterion, optimizer, scheduler, scaler, device, amp_dtype, use_amp, max_grad_norm=1):
    student.train()
    teacher.eval()
    binding_loss_sum = 0
    affinity_loss_sum = 0
    ordinal_loss_sum = 0
    kd_binding_sum = 0
    kd_affinity_sum = 0
    kd_feature_sum = 0
    kd_global_sum = 0
    total_samples = 0
    total_affinity_samples = 0

    for step, batch in enumerate(dataloader):
        batch = move_batch_to_device(batch, device)
        batch_size = batch["label"].size(0)
        num_affinity = batch["affinity_mask"].sum().item()
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            with torch.no_grad():
                teacher_output = teacher(batch, return_features=True)
            student_output = student(batch, return_features=True)

            supervised_loss = supervised_criterion(student_output, batch)
            loss_dict = distillation_criterion(student_output, teacher_output, batch, supervised_loss)
            loss = loss_dict["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite distillation loss at step {step}")

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

        binding_loss_sum += loss_dict["binding_loss"].item() * batch_size
        affinity_loss_sum += loss_dict["affinity_loss"].item() * num_affinity
        ordinal_loss_sum += loss_dict["ordinal_loss"].item() * num_affinity
        kd_binding_sum += loss_dict["kd_binding_loss"].item() * batch_size
        kd_affinity_sum += loss_dict["kd_affinity_loss"].item() * num_affinity
        kd_feature_sum += loss_dict["kd_feature_loss"].item() * batch_size
        kd_global_sum += loss_dict["kd_global_loss"].item() * batch_size
        total_samples += batch_size
        total_affinity_samples += num_affinity

    avg_binding = binding_loss_sum / total_samples
    avg_affinity = affinity_loss_sum / total_affinity_samples
    avg_ordinal = ordinal_loss_sum / total_affinity_samples
    avg_kd_binding = kd_binding_sum / total_samples
    avg_kd_affinity = kd_affinity_sum / total_affinity_samples
    avg_kd_feature = kd_feature_sum / total_samples
    avg_kd_global = kd_global_sum / total_samples
    supervised_total = avg_binding + supervised_criterion.lambda_affinity * avg_affinity + supervised_criterion.lambda_ordinal * avg_ordinal
    kd_total = distillation_criterion.lambda_kd_binding * avg_kd_binding + distillation_criterion.lambda_kd_affinity * avg_kd_affinity + distillation_criterion.lambda_kd_feature * avg_kd_feature + distillation_criterion.lambda_kd_global * avg_kd_global

    return {
        "loss": supervised_total + kd_total,
        "supervised_loss": supervised_total,
        "binding_loss": avg_binding,
        "affinity_loss": avg_affinity,
        "ordinal_loss": avg_ordinal,
        "kd_binding_loss": avg_kd_binding,
        "kd_affinity_loss": avg_kd_affinity,
        "kd_feature_loss": avg_kd_feature,
        "kd_global_loss": avg_kd_global,
        "kd_total": kd_total
    }


def calculate_regacc(targets, predictions):
    distance = (targets - predictions).abs()
    scores = torch.stack([(distance <= threshold).float().mean() for threshold in range(1, 5)])
    return scores.mean().item()


def calculate_binary_metrics(labels, probilities, threshold=0.5):
    """结合分类指标。
    Returns:
        balacc, accuracy, tpr, tnr, precision, f1, auprc, confusion_matrix
    """
    labels = labels.long()
    probilities = probilities.float()
    predictions = (probilities >= threshold).long()
    tp = ((labels == 1) & (predictions == 1)).sum().item()
    tn = ((labels == 0) & (predictions == 0)).sum().item()
    fp = ((labels == 0) & (predictions == 1)).sum().item()
    fn = ((labels == 1) & (predictions == 0)).sum().item()
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    precision = tp / (tp + fp)
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    balacc = (tpr + tnr) / 2
    labels_np = labels.numpy()
    probilities_np = probilities.numpy()
    auroc = roc_auc_score(labels_np, probilities_np)
    auprc = average_precision_score(labels_np, probilities_np)
    confusion_matrix = [[tn, fp], [fn, tp]]

    return {
        "balacc": balacc,
        "accuracy": accuracy,
        "tpr": tpr,
        "tnr": tnr,
        "precision": precision,
        "f1": f1,
        "auroc": auroc,
        "auprc": auprc,
        "binding_confusion_matrix": confusion_matrix
    }


def calculate_affinity_metrics(targets, predictions, probabilities, binary_labels):
    targets = targets.long()
    predictions = predictions.long()
    probabilities = probabilities.float()
    binary_labels = binary_labels.long()
    distance = (targets - predictions).abs()
    mae = distance.float().mean().item()
    acc_metrics = {}
    for k in range(1, 5):
        acc_metrics[f"acc@{k}"] = (distance <= k).float().mean().item()
    regacc = calculate_regacc(targets, predictions)
    positive_mask = binary_labels == 1
    negative_mask = binary_labels == 0
    positive_regacc = calculate_regacc(targets[positive_mask], predictions[positive_mask])
    negative_regacc = calculate_regacc(targets[negative_mask], predictions[negative_mask])
    thresholds = torch.arange(15, device=targets.device).unsqueeze(0)
    predicted_cdf = probabilities.cumsum(dim=-1)[:, :-1]
    target_cdf = (targets.unsqueeze(1) <= thresholds).float()
    rps = ((predicted_cdf - target_cdf) ** 2).mean().item()
    confusion_matrix = torch.bincount(targets * 16 + predictions, minlength=16 * 16).reshape(16, 16)

    return {
        "mae": mae,
        **acc_metrics,
        "regacc": regacc,
        "positive_regacc": positive_regacc,
        "negative_regacc": negative_regacc,
        "rps": rps,
        "affinity_confusion_matrix": confusion_matrix.tolist()
    }


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, amp_dtype, use_amp, binding_threshold=0.5, affinity_decision="regacc"):
    model.eval()
    binding_loss_sum = 0.0
    affinity_loss_sum = 0.0
    ordinal_loss_sum = 0.0
    total_samples = 0
    total_affinity_samples = 0
    all_labels = []
    all_binding_probabilities = []
    all_binding_predictions = []
    all_affinity_targets = []
    all_affinity_probabilities = []
    all_affinity_predictions = []
    all_affinity_binary_labels = []

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        batch_size = batch["label"].size(0)
        affinity_mask = batch["affinity_mask"]
        num_affinity = affinity_mask.sum().item()

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            output = model(batch)
            loss_dict = criterion(output, batch)

        binding_loss_sum += loss_dict["binding_loss"].item() * batch_size
        affinity_loss_sum += loss_dict["affinity_loss"].item() * num_affinity
        ordinal_loss_sum += loss_dict["ordinal_loss"].item() * num_affinity
        total_samples += batch_size
        total_affinity_samples += num_affinity

        binding_probs = torch.sigmoid(output["binding_logits"].float())
        binding_predictions = (binding_probs >= binding_threshold).long()
        all_labels.append(batch["label"].long().cpu())
        all_binding_probabilities.append(binding_probs.cpu())
        all_binding_predictions.append(binding_predictions.cpu())

        if affinity_mask.any():
            affinity_predictions = model.affinity_head.predict(output["binding_logits"], output["positive_logits"], output["negative_logits"], affinity_decision)
            affinity_probabilities = model.affinity_head.probabilities(output["binding_logits"], output["positive_logits"], output["negative_logits"],)
            all_affinity_targets.append(batch["affinity_bin"][affinity_mask].cpu())
            all_affinity_probabilities.append(affinity_probabilities[affinity_mask].cpu())
            all_affinity_predictions.append(affinity_predictions[affinity_mask].cpu())
            all_affinity_binary_labels.append(batch["label"][affinity_mask].long().cpu())

    avg_binding_loss = binding_loss_sum / max(total_samples, 1)
    avg_affinity_loss = affinity_loss_sum / max(total_affinity_samples, 1)
    avg_ordinal_loss = ordinal_loss_sum / max(total_affinity_samples, 1)
    avg_total_loss = avg_binding_loss + criterion.lambda_affinity * avg_affinity_loss + criterion.lambda_ordinal * avg_ordinal_loss

    labels = torch.cat(all_labels)
    binding_predictions = torch.cat(all_binding_predictions)
    binding_probabilities = torch.cat(all_binding_probabilities)
    binary_metrics = calculate_binary_metrics(labels, binding_probabilities, binding_threshold)

    affinity_targets = torch.cat(all_affinity_targets)
    affinity_predictions = torch.cat(all_affinity_predictions)
    affinity_probabilities = torch.cat(all_affinity_probabilities)
    affinity_binary_labels = torch.cat(all_affinity_binary_labels)
    affinity_metrics = calculate_affinity_metrics(affinity_targets, affinity_predictions, affinity_probabilities, affinity_binary_labels)

    metrics = {
        "loss": avg_total_loss,
        "binding_loss": avg_binding_loss,
        "affinity_loss": avg_affinity_loss,
        "ordinal_loss": avg_ordinal_loss
    }
    metrics.update(binary_metrics)
    metrics.update(affinity_metrics)

    return metrics


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_score, epochs_no_improve, history,
                    args, device, train_generator, valid_generator):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_score": best_score,
        "epochs_no_improve": epochs_no_improve,
        "history": history,
        "config": vars(args),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device)
        },
        "train_generator_state": train_generator.get_state(),
        "valid_generator_state": valid_generator.get_state()
    }
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, device, train_generator, valid_generator):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    rng_state = checkpoint["rng_state"]
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])
    torch.cuda.set_rng_state(rng_state["cuda"], device=device)
    train_generator.set_state(checkpoint["train_generator_state"])
    valid_generator.set_state(checkpoint["valid_generator_state"])
    start_epoch = checkpoint["epoch"] + 1
    best_score = checkpoint["best_score"]
    epochs_no_improve = checkpoint["epochs_no_improve"]
    history = checkpoint["history"]
    print(f"Checkpoint loaded: {path}")
    print(f"Resume from epoch: {start_epoch}")

    return start_epoch, best_score, epochs_no_improve, history, checkpoint


def save_history(history, save_path):
    with open(save_path, "w",encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)


def main(args):
    seed_everything(args.seed)
    device = setup_device()

    if args.amp_dtype == "auto":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif args.amp_dtype == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"Current GPU does not support BF16.")
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    use_amp = args.amp_dtype != "none"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    print(f"AMP enabled: {use_amp}")
    print(f"AMP dtype: {amp_dtype}")

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    valid_generator = torch.Generator()
    valid_generator.manual_seed(args.seed + 1)
    train_loader = build_dataloader(args.train_csv, args.hla_type, args.batch_size, args.num_workers, train_generator, shuffle=True, mode=args.mode)
    valid_loader = build_dataloader(args.valid_csv, args.hla_type, args.batch_size, args.num_workers, valid_generator, shuffle=False, mode=args.mode)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Valid samples: {len(valid_loader.dataset)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Valid batches: {len(valid_loader)}")

    if args.mode == "student":
        model = StudentModel(
            hla_type=args.hla_type,
            d_model=128,
            n_heads=4,
            d_ffd=256,
            n_encoder_layers=2,
            n_cross_layers=2,
            d_output=128,
            dropout=0.1
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.mode == "teacher":
        model = TeacherModel(
            sequence_pretrained_path=args.sequence_pretrained_path,
            hla_type=args.hla_type,
            d_model=128,
            n_heads=4,
            d_ffd=256,
            d_output=128,
            n_encoder_layers=2,
            n_sequence_cross_layers=2,
            n_graph_layers=4,
            n_structure_cross_layers=1,
            edge_dim=64,
            n_rbf=16,
            edge_type_dim=8,
            cutoff=10,
            dropout=0.1,
            graph_encoder=args.graph_encoder,
            distance_bias=not args.disable_distance_bias
        ).to(device)
        sequence_parameters = [p for p in model.sequence_encoder.parameters() if p.requires_grad]
        other_parameters = [p for name, p in model.named_parameters() if not name.startswith("sequence_encoder.") and p.requires_grad]
        param_groups = []
        param_groups.append({"params": sequence_parameters, "lr": args.sequence_lr})
        param_groups.append({"params": other_parameters, "lr": args.lr})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    elif args.mode == "distillation":
        model = StudentModel(
            hla_type=args.hla_type,
            d_model=128,
            n_heads=4,
            d_ffd=256,
            n_encoder_layers=2,
            n_cross_layers=2,
            d_output=128,
            dropout=0.1
        ).to(device)
        student_checkpoint = torch.load(args.sequence_pretrained_path, map_location="cpu", weights_only=False)
        model.load_state_dict(student_checkpoint["model_state_dict"], strict=True)

        teacher_checkpoint = torch.load(args.teacher_checkpoint_path, map_location="cpu", weights_only=False)
        teacher_config = teacher_checkpoint["config"]
        teacher_graph_encoder = teacher_config["graph_encoder"]
        teacher_distance_bias = not teacher_config["disable_distance_bias"]
        teacher_model = TeacherModel(
            sequence_pretrained_path=args.sequence_pretrained_path,
            hla_type=args.hla_type,
            d_model=128,
            n_heads=4,
            d_ffd=256,
            d_output=128,
            n_encoder_layers=2,
            n_sequence_cross_layers=2,
            n_graph_layers=4,
            n_structure_cross_layers=1,
            edge_dim=64,
            n_rbf=16,
            edge_type_dim=8,
            cutoff=10,
            dropout=0.1,
            graph_encoder=teacher_graph_encoder,
            distance_bias=teacher_distance_bias
        ).to(device)
        teacher_model.load_state_dict(teacher_checkpoint["model_state_dict"], strict=True)
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)
        optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.sequence_lr}, {"params": list(model.binding_head.parameters()) + list(model.affinity_head.parameters()), "lr": args.lr}], weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

        
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params:,}")

    criterion = MultiTaskLoss(args.lambda_affinity, args.lambda_ordinal).to(device)
    distillation_criterion = None
    if args.mode == "distillation":
        distillation_criterion = DistillationLoss(args.temperature, args.lambda_kd_binding, args.lambda_kd_affinity, args.lambda_kd_feature, args.lambda_kd_global).to(device)
    
    total_steps = args.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps=total_steps, warmup_ratio=0.05)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    last_path = os.path.join(args.checkpoint_dir, "last.pt")
    best_path = os.path.join(args.checkpoint_dir, "best.pt")
    history_path = os.path.join(args.checkpoint_dir, "history.json")

    start_epoch = 1
    best_score = -float("inf")
    epochs_no_improve = 0
    history = []

    if args.resume:
        start_epoch, best_score, epochs_no_improve, history, checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, device, train_generator, valid_generator)
        saved_config = checkpoint["config"]
        if saved_config.get("hla_type") != args.hla_type:
            raise ValueError("hla_type differs from the checkpoint.")
        if saved_config.get("batch_size") != args.batch_size:
            raise ValueError("batch_size differs from the checkpoint. Use the original batch_size for exact resume.")
        if saved_config.get("epochs") != args.epochs:
            warnings.warn("Total epochs changed. The resumed cosine schedule may differ.")

    for epoch in range(start_epoch, args.epochs + 1):
        print("\n" + "=" * 65)
        print(f"Epoch [{epoch}/{args.epochs}]")
        print("=" * 65)
        if args.mode == "distillation":
            train_metrics = train_one_epoch_distillation(model, teacher_model, train_loader, criterion, distillation_criterion, optimizer, scheduler, scaler, device, amp_dtype, use_amp, max_grad_norm=1)
        else:
            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scheduler,scaler, device, amp_dtype, use_amp, max_grad_norm=1.0)
        valid_metrics = evaluate(model, valid_loader, criterion,device, amp_dtype, use_amp, args.binding_threshold, args.affinity_decision)
        
        current_lr = optimizer.param_groups[-1]["lr"]
        sequence_lr = optimizer.param_groups[0]["lr"] if len(optimizer.param_groups) > 1 else None
        balacc = valid_metrics["balacc"]
        regacc = valid_metrics["regacc"]
        selection_score = (balacc + regacc) / 2
        print(f"Train Loss: {train_metrics['loss']:.6f}")
        print(f"  Binding Loss: {train_metrics['binding_loss']:.6f}")
        print(f"  Affinity Loss: {train_metrics['affinity_loss']:.6f}")
        print(f"  Ordinal Loss: {train_metrics['ordinal_loss']:.6f}")
        print(f"Valid Loss: {valid_metrics['loss']:.6f}")
        print(f"  Binding Loss: {valid_metrics['binding_loss']:.6f}")
        print(f"  Affinity Loss: {valid_metrics['affinity_loss']:.6f}")
        print(f"  Ordinal Loss: {valid_metrics['ordinal_loss']:.6f}")
        
        if args.mode == "distillation":
            print("\n[Knowledge Distillation Losses]")
            print(f"KD Binding Loss: {train_metrics['kd_binding_loss']:.6f}")
            print(f"KD Affinity Loss: {train_metrics['kd_affinity_loss']:.6f}")
            print(f"KD Peptide Loss: {train_metrics['kd_feature_loss']:.6f}")
            print(f"KD Global Loss: {train_metrics['kd_global_loss']:.6f}")
            print(f"KD Total Loss: {train_metrics['kd_total']:.6f}")
        
        print("\n[Binding Metrics]")
        print(f"BalACC:    {valid_metrics['balacc']:.6f}")
        print(f"Accuracy:  {valid_metrics['accuracy']:.6f}")
        print(f"TPR:       {valid_metrics['tpr']:.6f}")
        print(f"TNR:       {valid_metrics['tnr']:.6f}")
        print(f"Precision: {valid_metrics['precision']:.6f}")
        print(f"F1:        {valid_metrics['f1']:.6f}")
        print(f"AUROC:     {valid_metrics['auroc']:.6f}")
        print(f"AUPRC:     {valid_metrics['auprc']:.6f}")

        print("\n[Affinity Metrics]")
        print(f"regACC:          {valid_metrics['regacc']:.6f}")
        print(f"Positive regACC: {valid_metrics['positive_regacc']:.6f}")
        print(f"Negative regACC: {valid_metrics['negative_regacc']:.6f}")
        print(f"MAE: {valid_metrics['mae']:.6f}")
        for k in range(1, 5):
            print(f"ACC@{k}: {valid_metrics[f'acc@{k}']:.6f}")
        print(f"RPS: {valid_metrics['rps']:.6f}")

        print(f"\nSelection Score: {selection_score:.6f}")
        print(f"Learning Rate (new modules): {current_lr:.8e}")
        if sequence_lr is not None:
            print(f"Learning Rate (sequence): {sequence_lr:.8e}")

        is_best = selection_score > best_score
        if is_best:
            best_score = selection_score
            epochs_no_improve = 0
            print("\nNew best model!")
            print("\nBinding Confusion Matrix:")
            print(np.array(valid_metrics["binding_confusion_matrix"]))
            print("\nAffinity Confusion Matrix:")
            print(np.array(valid_metrics["affinity_confusion_matrix"]))
        else:
            epochs_no_improve += 1
        
        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "valid": valid_metrics,
            "selection_score": selection_score,
            "learning_rate": current_lr,
            "sequence_learning_rate": sequence_lr
        }
        history.append(epoch_record)
        save_checkpoint(last_path, model, optimizer, scheduler, scaler, epoch, best_score, epochs_no_improve,
                        history, args, device, train_generator, valid_generator)
        if is_best:
            save_checkpoint(best_path, model, optimizer, scheduler, scaler, epoch, best_score, epochs_no_improve,
                            history, args, device, train_generator, valid_generator)
        save_history(history, history_path)
        print(f"Latest checkpoint: {last_path}")
        print(f"Best checkpoint: {best_path}")

        if epochs_no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    print("\nTraining finished.")
    print(f"Best validation score: {best_score:.6f}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, default="data/train.csv")
    parser.add_argument("--valid_csv", type=str, default="data/valid.csv")
    parser.add_argument("--hla_type", type=str, default="hla_sequence", choices=["hla34", "hla_sequence"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sequence_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1127)
    parser.add_argument("--lambda_affinity", type=float, default=1.0)
    parser.add_argument("--lambda_ordinal", type=float, default=1.0)
    parser.add_argument("--binding_threshold", type=float, default=0.5)
    parser.add_argument("--affinity_decision", type=str, default="regacc", choices=["argmax", "expectation", "regacc"])
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "none"])
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/pmit")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--mode", type=str, default="student", choices=["student", "teacher", "distillation"])
    parser.add_argument("--sequence_pretrained_path", type=str, default="chekpoints/pmit_seq/best.pt")
    parser.add_argument("--graph_encoder", type=str, default="mpnn", choices=["mpnn", "egnn"])
    parser.add_argument("--disable_distance_bias", action="store_true")
    parser.add_argument("--teacher_checkpoint_path", type=str, default="")
    parser.add_argument("--temperature", type=float, default=2)
    parser.add_argument("--lambda_kd_binding", type=float, default=1.0)
    parser.add_argument("--lambda_kd_affinity", type=float, default=0.5)
    parser.add_argument("--lambda_kd_feature", type=float, default=0.5)
    parser.add_argument("--lambda_kd_global", type=float, default=0.1)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)