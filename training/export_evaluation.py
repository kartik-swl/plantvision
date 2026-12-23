"""Create shareable CSV, JSON, PNG, and text reports from test metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.ImageFont:
    for font_path in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def write_confusion_csv(path: Path, class_names: list[str], matrix: list[list[int]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["actual \\ predicted", *class_names])
        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name, *row])


def write_classification_report(path: Path, per_class: dict[str, dict[str, float | int]]) -> None:
    fields = ["class", "precision", "recall", "f1-score", "support"]
    rows = list(per_class.items())
    if not rows:
        raise ValueError("Per-class metrics must include at least one class.")
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for class_name, scores in rows:
            writer.writerow(
                {
                    "class": class_name,
                    "precision": f"{scores['precision']:.6f}",
                    "recall": f"{scores['recall']:.6f}",
                    "f1-score": f"{scores['f1']:.6f}",
                    "support": scores["support"],
                }
            )
        total = sum(int(scores["support"]) for _, scores in rows)
        weighted_denominator = total or 1
        weighted_precision = sum(
            float(scores["precision"]) * int(scores["support"]) for _, scores in rows
        ) / weighted_denominator
        weighted_recall = sum(
            float(scores["recall"]) * int(scores["support"]) for _, scores in rows
        ) / weighted_denominator
        weighted_f1 = sum(float(scores["f1"]) * int(scores["support"]) for _, scores in rows) / weighted_denominator
        writer.writerow(
            {
                "class": "macro avg",
                "precision": f"{sum(float(s['precision']) for _, s in rows) / len(rows):.6f}",
                "recall": f"{sum(float(s['recall']) for _, s in rows) / len(rows):.6f}",
                "f1-score": f"{sum(float(s['f1']) for _, s in rows) / len(rows):.6f}",
                "support": total,
            }
        )
        writer.writerow(
            {
                "class": "weighted avg",
                "precision": f"{weighted_precision:.6f}",
                "recall": f"{weighted_recall:.6f}",
                "f1-score": f"{weighted_f1:.6f}",
                "support": total,
            }
        )


def draw_confusion_matrix(path: Path, class_names: list[str], matrix: list[list[int]]) -> None:
    cell_size = 66
    left, top, right, bottom = 220, 92, 48, 225
    width = left + cell_size * len(class_names) + right
    height = top + cell_size * len(class_names) + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(25)
    label_font = load_font(14)
    value_font = load_font(14)
    small_font = load_font(12)
    draw.text((left, 24), "MLD24 Test Set — Confusion Matrix", fill="#172554", font=title_font)

    for row_index, row in enumerate(matrix):
        row_total = sum(row)
        for col_index, count in enumerate(row):
            fraction = count / row_total if row_total else 0.0
            intensity = int(248 - fraction * 170)
            fill = (intensity - 5, intensity + 2, 255)
            x0 = left + col_index * cell_size
            y0 = top + row_index * cell_size
            draw.rectangle((x0, y0, x0 + cell_size, y0 + cell_size), fill=fill, outline="#CBD5E1", width=1)
            text = f"{count}\n{fraction:.1%}"
            box = draw.multiline_textbbox((0, 0), text, font=value_font, align="center", spacing=2)
            text_width, text_height = box[2] - box[0], box[3] - box[1]
            text_color = "white" if fraction >= 0.55 else "#0F172A"
            draw.multiline_text(
                (x0 + (cell_size - text_width) / 2, y0 + (cell_size - text_height) / 2),
                text,
                fill=text_color,
                font=value_font,
                align="center",
                spacing=2,
            )

    for index, name in enumerate(class_names):
        y_center = top + index * cell_size + cell_size / 2
        draw.text((left - 12, y_center), name.replace("_", " "), fill="#334155", font=label_font, anchor="rm")

        x_center = left + index * cell_size + cell_size / 2
        words = name.replace("_", "\n")
        box = draw.multiline_textbbox((0, 0), words, font=small_font, align="center", spacing=2)
        text_width = box[2] - box[0]
        draw.multiline_text(
            (x_center - text_width / 2, top + cell_size * len(class_names) + 10),
            words,
            fill="#334155",
            font=small_font,
            align="center",
            spacing=2,
        )

    draw.text((left + cell_size * len(class_names) / 2, height - 33), "Predicted label", fill="#334155", font=label_font, anchor="mm")
    vertical_label = Image.new("RGBA", (120, 30), (255, 255, 255, 0))
    vertical_draw = ImageDraw.Draw(vertical_label)
    vertical_draw.text((60, 15), "Actual label", fill="#334155", font=label_font, anchor="mm")
    vertical_label = vertical_label.rotate(90, expand=True)
    image.paste(vertical_label, (12, int(top + cell_size * len(class_names) / 2 - vertical_label.height / 2)), vertical_label)
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("outputs/mld24_test_metrics.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if not args.metrics.is_file():
        parser.error(
            f"metrics file not found: {args.metrics}. Run `python training/train_mango.py` "
            "from the project root to generate it, or pass an existing metrics JSON with --metrics."
        )
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    classes = metrics["class_order"]
    matrix = metrics["confusion_matrix"]
    if not classes:
        raise ValueError("Metrics must include at least one class.")
    if len(matrix) != len(classes) or any(len(row) != len(classes) for row in matrix):
        raise ValueError("Confusion-matrix dimensions do not match the class list.")
    if set(metrics["per_class"]) != set(classes):
        raise ValueError("Per-class metrics do not match the class list.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_confusion_csv(args.output_dir / "confusion_matrix.csv", classes, matrix)
    write_classification_report(args.output_dir / "classification_report.csv", metrics["per_class"])
    draw_confusion_matrix(args.output_dir / "confusion_matrix.png", classes, matrix)
    (args.output_dir / "class_labels.json").write_text(
        json.dumps({name: index for index, name in enumerate(classes)}, indent=2) + "\n", encoding="utf-8"
    )
    split = metrics["split_sizes"]
    summary = [
        "MLD24 MobileNetV3-Small evaluation summary",
        f"Test accuracy: {metrics['accuracy']:.4%}",
        f"Best validation accuracy: {metrics['best_validation_accuracy']:.4%}",
        f"Split sizes: train={split['train']}, validation={split['validation']}, test={split['test']}",
        f"Classes ({len(classes)}): {', '.join(classes)}",
        "Confusion matrix rows are actual labels; columns are predicted labels.",
    ]
    (args.output_dir / "evaluation_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Evaluation files written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()