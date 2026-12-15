"""Pure-Python sparse L1 probability weighting, ReAnchor calibration, and evaluation metrics.

Zero external dependencies: implements proximal gradient descent (ISTA) with soft-thresholding
for both binary (`noul`) and categorical/ordinal (`choice` / `score`) System One decision heads.
"""

from __future__ import annotations

import math
from typing import Any

from .schema import LinearHead, QuestionSpec

EPS = 1e-6


def _clip_prob(p: float) -> float:
    return min(1.0 - EPS, max(EPS, float(p)))


def _logit(p: float) -> float:
    cp = _clip_prob(p)
    return math.log(cp / (1.0 - cp))


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(max(-60.0, z - m)) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _soft_threshold(val: float, thresh: float) -> float:
    if val > thresh:
        return val - thresh
    if val < -thresh:
        return val + thresh
    return 0.0


def extract_base_probs(spec: QuestionSpec, raw_answer: dict[str, Any] | None) -> list[float]:
    """Extract normalized probability vector from a raw System One answer."""
    labels = spec.labels()
    if not raw_answer:
        if spec.type == "noul":
            return [0.5]
        return [1.0 / len(labels)] * len(labels)

    if spec.type == "noul":
        p_yes = raw_answer.get("noul")
        if p_yes is None:
            probs = raw_answer.get("probabilities") or {}
            p_yes = probs.get("true", probs.get("yes", 0.5))
        return [_clip_prob(float(p_yes))]

    probs_map = raw_answer.get("probabilities") or {}
    if spec.type == "choice":
        vec = [max(EPS, float(probs_map.get(lbl, 0.0))) for lbl in labels]
        if sum(vec) <= len(labels) * EPS * 1.5 and raw_answer.get("choice") in labels:
            chosen = raw_answer["choice"]
            conf = _clip_prob(float(raw_answer.get("confidence", 0.85)))
            rem = (1.0 - conf) / max(1, len(labels) - 1)
            vec = [conf if lbl == chosen else rem for lbl in labels]
        total = sum(vec)
        return [v / total for v in vec]

    # `score`: probabilities keyed by level index "0", "1", ...
    vec = [max(EPS, float(probs_map.get(str(i), 0.0))) for i in range(len(labels))]
    total = sum(vec)
    return [v / total for v in vec]


def extract_side_noul(raw_answers: dict[str, Any], side_name: str) -> float:
    ans = raw_answers.get(side_name) or {}
    val = ans.get("noul")
    if val is None:
        return 0.5
    return _clip_prob(float(val))


def predict_with_head(
    spec: QuestionSpec,
    head: LinearHead | None,
    raw_answers: dict[str, Any],
) -> dict[str, Any]:
    """Produce calibrated prediction + probabilities + confidence + escalation flag."""
    base_vec = extract_base_probs(spec, raw_answers.get(spec.name))

    if spec.type == "noul":
        p_base = base_vec[0]
        if head is None or head.mode == "student":
            p_hat = p_base
            threshold = 0.5
            esc_cut = 0.55
        else:
            b = float(head.intercept) if not isinstance(head.intercept, list) else float(head.intercept[0])
            w0 = float(head.base_scale) if not isinstance(head.base_scale, list) else float(head.base_scale[0])
            z = b + w0 * _logit(p_base)
            if head.mode == "side_questions":
                for s_name, w in head.side_weights.items():
                    wv = float(w) if not isinstance(w, list) else float(w[0])
                    if abs(wv) > 0.0:
                        s_prob = extract_side_noul(raw_answers, s_name)
                        z += wv * (s_prob - 0.5)
            p_hat = _sigmoid(z)
            threshold = head.threshold
            esc_cut = head.escalate_below_confidence

        verdict = bool(p_hat >= threshold)
        # Confidence mapped to [0.5, 1.0] around the calibrated decision threshold
        dist = abs(p_hat - threshold) / max(threshold if not verdict else (1.0 - threshold), EPS)
        confidence = min(1.0, 0.5 + 0.5 * dist)
        return {
            "type": "noul",
            "value": verdict,
            "probability": round(p_hat, 4),
            "confidence": round(confidence, 4),
            "escalate": confidence < esc_cut,
        }

    labels = spec.labels()
    c_len = len(labels)
    if head is None or head.mode == "student":
        probs = base_vec
        esc_cut = 0.55
    else:
        b_vec = list(head.intercept) if isinstance(head.intercept, list) else [0.0] * c_len
        w0_vec = list(head.base_scale) if isinstance(head.base_scale, list) else [1.0] * c_len
        logits = [b_vec[c] + w0_vec[c] * math.log(_clip_prob(base_vec[c])) for c in range(c_len)]
        if head.mode == "side_questions":
            for s_name, w_list in head.side_weights.items():
                if isinstance(w_list, list) and len(w_list) == c_len:
                    s_centered = extract_side_noul(raw_answers, s_name) - 0.5
                    for c in range(c_len):
                        if abs(w_list[c]) > 0.0:
                            logits[c] += w_list[c] * s_centered
        probs = _softmax(logits)
        esc_cut = head.escalate_below_confidence

    best_idx = max(range(c_len), key=lambda idx: probs[idx])
    confidence = probs[best_idx]

    if spec.type == "choice":
        return {
            "type": "choice",
            "value": labels[best_idx],
            "probabilities": {labels[i]: round(probs[i], 4) for i in range(c_len)},
            "confidence": round(confidence, 4),
            "escalate": confidence < esc_cut,
        }

    # `score`
    assert isinstance(spec.criteria, list)
    expected_score = sum(i * probs[i] for i in range(c_len))
    nearest_level = min(c_len - 1, max(0, int(round(expected_score))))
    return {
        "type": "score",
        "value": nearest_level,
        "score": round(expected_score, 4),
        "label": spec.criteria[nearest_level],
        "probabilities": {str(i): round(probs[i], 4) for i in range(c_len)},
        "confidence": round(confidence, 4),
        "escalate": confidence < esc_cut,
    }


def _normalize_gold_target(spec: QuestionSpec, raw_gold: Any) -> Any:
    if spec.type == "noul":
        if isinstance(raw_gold, bool):
            return raw_gold
        if isinstance(raw_gold, (int, float)):
            return bool(raw_gold >= 0.5)
        return str(raw_gold).strip().lower() in {"true", "yes", "1"}
    if spec.type == "choice":
        return str(raw_gold)
    # score: accepts integer index or level label string
    if isinstance(raw_gold, (int, float)):
        return int(round(float(raw_gold)))
    assert isinstance(spec.criteria, list)
    s = str(raw_gold)
    if s in spec.criteria:
        return spec.criteria.index(s)
    return int(s)


def evaluate_target(
    spec: QuestionSpec,
    head: LinearHead | None,
    raw_answers_list: list[dict[str, Any]],
    gold_values: list[Any],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, Brier score, Expected Calibration Error (ECE), and failures."""
    n = len(gold_values)
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "brier": 0.0, "ece": 0.0, "n": 0, "errors": []}

    correct = 0
    brier_sum = 0.0
    bins_conf = [0.0] * n_bins
    bins_acc = [0.0] * n_bins
    bins_cnt = [0] * n_bins
    errors: list[dict[str, Any]] = []

    labels = spec.labels()
    tp = {lbl: 0 for lbl in labels}
    fp = {lbl: 0 for lbl in labels}
    fn = {lbl: 0 for lbl in labels}

    for idx, (raw_ans, raw_gold) in enumerate(zip(raw_answers_list, gold_values)):
        gold = _normalize_gold_target(spec, raw_gold)
        pred = predict_with_head(spec, head, raw_ans)

        if spec.type == "noul":
            p_yes = float(pred["probability"])
            y_num = 1.0 if gold else 0.0
            is_ok = bool(pred["value"]) == bool(gold)
            brier_sum += (p_yes - y_num) ** 2
            conf = p_yes if pred["value"] else (1.0 - p_yes)
            pred_lbl = "true" if pred["value"] else "false"
            gold_lbl = "true" if gold else "false"
        elif spec.type == "choice":
            probs_map = pred["probabilities"]
            is_ok = pred["value"] == gold
            brier_sum += sum(((probs_map.get(lbl, 0.0) - (1.0 if lbl == gold else 0.0)) ** 2) for lbl in labels) / len(
                labels
            )
            conf = float(pred["confidence"])
            pred_lbl = str(pred["value"])
            gold_lbl = str(gold)
        else:
            probs_map = pred["probabilities"]
            is_ok = int(pred["value"]) == int(gold)
            brier_sum += sum(
                ((probs_map.get(str(i), 0.0) - (1.0 if i == int(gold) else 0.0)) ** 2) for i in range(len(labels))
            ) / len(labels)
            conf = float(pred["confidence"])
            pred_lbl = str(pred["value"])
            gold_lbl = str(int(gold))

        if is_ok:
            correct += 1
            if pred_lbl in tp:
                tp[pred_lbl] += 1
        else:
            if pred_lbl in fp:
                fp[pred_lbl] += 1
            if gold_lbl in fn:
                fn[gold_lbl] += 1
            errors.append(
                {
                    "index": idx,
                    "expected": gold,
                    "predicted": pred["value"],
                    "confidence": pred["confidence"],
                    "prediction": pred,
                }
            )

        b_idx = min(n_bins - 1, max(0, int(conf * n_bins)))
        bins_conf[b_idx] += conf
        bins_acc[b_idx] += 1.0 if is_ok else 0.0
        bins_cnt[b_idx] += 1

    f1s: list[float] = []
    for lbl in labels:
        denom = 2 * tp[lbl] + fp[lbl] + fn[lbl]
        if tp[lbl] + fp[lbl] + fn[lbl] > 0:
            f1s.append((2 * tp[lbl] / denom) if denom > 0 else 0.0)

    ece = sum((bins_cnt[b] / n) * abs((bins_acc[b] / bins_cnt[b]) - (bins_conf[b] / bins_cnt[b])) for b in range(n_bins) if bins_cnt[b] > 0)

    return {
        "accuracy": round(correct / n, 4),
        "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "brier": round(brier_sum / n, 4),
        "ece": round(ece, 4),
        "n": n,
        "correct": correct,
        "errors": errors,
    }


def evaluate_predictions(
    targets: list[QuestionSpec],
    heads: dict[str, LinearHead],
    raw_answers_list: list[dict[str, Any]],
    expected_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate all target outputs plus exact all-targets joint pass rate."""
    per_target: dict[str, Any] = {}
    for spec in targets:
        golds = [ex[spec.name] for ex in expected_list]
        per_target[spec.name] = evaluate_target(spec, heads.get(spec.name), raw_answers_list, golds)

    n = len(expected_list)
    joint_ok = 0
    for idx in range(n):
        all_match = True
        for spec in targets:
            gold = _normalize_gold_target(spec, expected_list[idx][spec.name])
            pred = predict_with_head(spec, heads.get(spec.name), raw_answers_list[idx])
            if pred["value"] != gold:
                all_match = False
                break
        if all_match:
            joint_ok += 1

    mean_acc = sum(m["accuracy"] for m in per_target.values()) / max(1, len(per_target))
    mean_f1 = sum(m["macro_f1"] for m in per_target.values()) / max(1, len(per_target))
    mean_brier = sum(m["brier"] for m in per_target.values()) / max(1, len(per_target))
    mean_ece = sum(m["ece"] for m in per_target.values()) / max(1, len(per_target))

    return {
        "joint_accuracy": round(joint_ok / max(1, n), 4),
        "mean_accuracy": round(mean_acc, 4),
        "mean_macro_f1": round(mean_f1, 4),
        "mean_brier": round(mean_brier, 4),
        "mean_ece": round(mean_ece, 4),
        "n": n,
        "targets": per_target,
    }


def _fit_binary_ista(
    base_logits: list[float],
    side_matrix: list[list[float]],
    y: list[float],
    l1_penalty: float,
    l2_base: float = 0.02,
    lr: float = 0.35,
    steps: int = 450,
) -> tuple[float, float, list[float]]:
    """Proximal gradient descent for binary log-odds fusion with L1 shrinkage on side weights."""
    n = len(y)
    k = len(side_matrix[0]) if side_matrix else 0
    b = 0.0
    w0 = 1.0
    w = [0.0] * k

    for step in range(steps):
        step_lr = lr / (1.0 + 0.003 * step)
        gb = 0.0
        gw0 = l2_base * (w0 - 1.0)
        gw = [0.0] * k
        for i in range(n):
            z = b + w0 * base_logits[i] + sum(w[j] * side_matrix[i][j] for j in range(k))
            err = _sigmoid(z) - y[i]
            gb += err
            gw0 += err * base_logits[i]
            row = side_matrix[i]
            for j in range(k):
                gw[j] += err * row[j]
        inv_n = 1.0 / max(1, n)
        b -= step_lr * gb * inv_n
        w0 = max(0.05, w0 - step_lr * gw0 * inv_n)
        thresh = step_lr * l1_penalty
        for j in range(k):
            w[j] = _soft_threshold(w[j] - step_lr * gw[j] * inv_n, thresh)

    return b, w0, w


def _fit_multiclass_ista(
    base_logprobs: list[list[float]],
    side_matrix: list[list[float]],
    y_idx: list[int],
    n_classes: int,
    l1_penalty: float,
    l2_base: float = 0.02,
    lr: float = 0.4,
    steps: int = 450,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Proximal gradient descent for multinomial log-prob fusion with group-L1 shrinkage per side question."""
    n = len(y_idx)
    k = len(side_matrix[0]) if side_matrix else 0
    b = [0.0] * n_classes
    w0 = [1.0] * n_classes
    # w[j][c]
    w = [[0.0] * n_classes for _ in range(k)]

    for step in range(steps):
        step_lr = lr / (1.0 + 0.003 * step)
        gb = [0.0] * n_classes
        gw0 = [l2_base * (w0[c] - 1.0) for c in range(n_classes)]
        gw = [[0.0] * n_classes for _ in range(k)]

        for i in range(n):
            row = side_matrix[i]
            logits = [
                b[c] + w0[c] * base_logprobs[i][c] + sum(w[j][c] * row[j] for j in range(k))
                for c in range(n_classes)
            ]
            probs = _softmax(logits)
            yi = y_idx[i]
            for c in range(n_classes):
                err = probs[c] - (1.0 if c == yi else 0.0)
                gb[c] += err
                gw0[c] += err * base_logprobs[i][c]
                for j in range(k):
                    gw[j][c] += err * row[j]

        inv_n = 1.0 / max(1, n)
        mean_gb = sum(gb) / n_classes
        for c in range(n_classes):
            b[c] -= step_lr * (gb[c] - mean_gb) * inv_n
            w0[c] = max(0.05, w0[c] - step_lr * gw0[c] * inv_n)

        thresh = step_lr * l1_penalty * math.sqrt(n_classes)
        for j in range(k):
            cand = [w[j][c] - step_lr * gw[j][c] * inv_n for c in range(n_classes)]
            # Center across classes for identifiability, then apply group L2/L1 proximal shrinkage
            mean_c = sum(cand) / n_classes
            cand = [v - mean_c for v in cand]
            norm = math.sqrt(sum(v * v for v in cand))
            if norm <= thresh:
                w[j] = [0.0] * n_classes
            else:
                scale = (norm - thresh) / norm
                w[j] = [v * scale for v in cand]

    return b, w0, w


def _tune_binary_threshold(head: LinearHead, spec: QuestionSpec, raw_val: list[dict[str, Any]], gold_val: list[Any]) -> float:
    best_t = 0.5
    best_score = -1.0
    for step in range(20, 81, 2):
        t = step / 100.0
        head.threshold = t
        m = evaluate_target(spec, head, raw_val, gold_val)
        # Primary objective: macro_f1 + accuracy - 0.15 * brier; break ties closest to 0.5
        score = 0.5 * m["accuracy"] + 0.5 * m["macro_f1"] - 0.02 * abs(t - 0.5)
        if score > best_score:
            best_score = score
            best_t = t
    return best_t


def _composite_val_score(metrics: dict[str, Any]) -> float:
    """Validation gate objective combining accuracy, macro-F1, and probability calibration."""
    return 0.55 * metrics["accuracy"] + 0.45 * metrics["macro_f1"] - 0.10 * metrics["brier"]


def fit_head(
    spec: QuestionSpec,
    side_names: list[str],
    train_answers: list[dict[str, Any]],
    train_gold: list[Any],
    val_answers: list[dict[str, Any]],
    val_gold: list[Any],
    l1_grid: tuple[float, ...] = (0.005, 0.015, 0.03, 0.06, 0.12),
) -> LinearHead:
    """Fit `student`, `reanchor`, and L1-regularized `side_questions` heads on train, and select strictly on val.

    Follows the SkillOpt & SideQuestions check rule: ties go to the simpler model (`student` > `reanchor` > `side_questions`),
    and within `side_questions` ties go to the sparser L1 penalty.
    """
    labels = spec.labels()

    # 1. Unmodified student baseline
    student_head = LinearHead(target=spec.name, question_type=spec.type, mode="student", classes=labels)
    best_head = student_head
    best_val = _composite_val_score(evaluate_target(spec, student_head, val_answers, val_gold))

    if spec.type == "noul":
        y_train = [1.0 if _normalize_gold_target(spec, g) else 0.0 for g in train_gold]
        base_train = [_logit(extract_base_probs(spec, ans.get(spec.name))[0]) for ans in train_answers]
        empty_sides = [[] for _ in train_answers]

        # 2. ReAnchor only (Platt scale + threshold fit on base prediction)
        b_re, w0_re, _ = _fit_binary_ista(base_train, empty_sides, y_train, l1_penalty=0.0)
        re_head = LinearHead(
            target=spec.name,
            question_type="noul",
            mode="reanchor",
            classes=labels,
            intercept=round(b_re, 5),
            base_scale=round(w0_re, 5),
        )
        re_head.threshold = _tune_binary_threshold(re_head, spec, val_answers, val_gold)
        re_val = _composite_val_score(evaluate_target(spec, re_head, val_answers, val_gold))
        if re_val > best_val + 1e-4:
            best_val = re_val
            best_head = re_head

        # 3. SideQuestions + L1 feature selection (iterate largest L1 first so ties prefer sparser heads)
        if side_names:
            side_train = [[extract_side_noul(ans, s) - 0.5 for s in side_names] for ans in train_answers]
            for l1 in sorted(l1_grid, reverse=True):
                b_sq, w0_sq, w_sq = _fit_binary_ista(base_train, side_train, y_train, l1_penalty=l1)
                weights_map = {s: round(w_sq[j], 5) for j, s in enumerate(side_names) if abs(w_sq[j]) > 1e-4}
                if not weights_map:
                    continue
                sq_head = LinearHead(
                    target=spec.name,
                    question_type="noul",
                    mode="side_questions",
                    classes=labels,
                    intercept=round(b_sq, 5),
                    base_scale=round(w0_sq, 5),
                    side_weights=weights_map,
                    l1_penalty=l1,
                )
                sq_head.threshold = _tune_binary_threshold(sq_head, spec, val_answers, val_gold)
                sq_val = _composite_val_score(evaluate_target(spec, sq_head, val_answers, val_gold))
                if sq_val > best_val + 1e-4:
                    best_val = sq_val
                    best_head = sq_head

        return best_head

    # Multiclass (`choice` / `score`)
    c_len = len(labels)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y_train_idx = [
        int(_normalize_gold_target(spec, g))
        if spec.type == "score"
        else label_to_idx[str(_normalize_gold_target(spec, g))]
        for g in train_gold
    ]
    base_train_lp = [
        [math.log(_clip_prob(p)) for p in extract_base_probs(spec, ans.get(spec.name))] for ans in train_answers
    ]
    empty_sides = [[] for _ in train_answers]

    # 2. ReAnchor only
    b_re_v, w0_re_v, _ = _fit_multiclass_ista(base_train_lp, empty_sides, y_train_idx, c_len, l1_penalty=0.0)
    re_head = LinearHead(
        target=spec.name,
        question_type=spec.type,
        mode="reanchor",
        classes=labels,
        intercept=[round(v, 5) for v in b_re_v],
        base_scale=[round(v, 5) for v in w0_re_v],
    )
    re_val = _composite_val_score(evaluate_target(spec, re_head, val_answers, val_gold))
    if re_val > best_val + 1e-4:
        best_val = re_val
        best_head = re_head

    # 3. SideQuestions + group-L1 pruning
    if side_names:
        side_train = [[extract_side_noul(ans, s) - 0.5 for s in side_names] for ans in train_answers]
        for l1 in sorted(l1_grid, reverse=True):
            b_sq_v, w0_sq_v, w_sq_m = _fit_multiclass_ista(base_train_lp, side_train, y_train_idx, c_len, l1_penalty=l1)
            weights_map_mc: dict[str, list[float]] = {}
            for j, s in enumerate(side_names):
                if any(abs(v) > 1e-4 for v in w_sq_m[j]):
                    weights_map_mc[s] = [round(v, 5) for v in w_sq_m[j]]
            if not weights_map_mc:
                continue
            sq_head = LinearHead(
                target=spec.name,
                question_type=spec.type,
                mode="side_questions",
                classes=labels,
                intercept=[round(v, 5) for v in b_sq_v],
                base_scale=[round(v, 5) for v in w0_sq_v],
                side_weights=weights_map_mc,
                l1_penalty=l1,
            )
            sq_val = _composite_val_score(evaluate_target(spec, sq_head, val_answers, val_gold))
            if sq_val > best_val + 1e-4:
                best_val = sq_val
                best_head = sq_head

    return best_head
