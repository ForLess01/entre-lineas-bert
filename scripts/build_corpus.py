"""Build a deterministic, scenario-grouped constructed Spanish corpus."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

SEED = 42
PROVENANCE = "constructed_ai_assisted"


def build(scenarios_path: Path, output_dir: Path):
    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    if len(scenarios) != 60:
        raise ValueError("This corpus version requires exactly 60 authored scenarios")
    ids = [s["group_id"] for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("Scenario group ids must be unique")
    shuffled = sorted(ids)
    random.Random(SEED).shuffle(shuffled)
    split_map = {group: ("train" if i < 40 else "validation" if i < 50 else "test")
                 for i, group in enumerate(shuffled)}
    additions = [
        "La actividad se discutirá en el siguiente taller presencial.",
        "Los archivos se enviarán a través del aula virtual.",
        "El trabajo forma parte de la unidad de investigación aplicada.",
        "El equipo dispondrá de un turno para presentar sus decisiones.",
        "La revisión se realizará durante la sesión de laboratorio.",
        "Conserve una copia del material utilizado durante la práctica.",
    ]
    rows = []
    for i, scenario in enumerate(scenarios):
        instruction = scenario["instruction"]
        span = scenario["target_span"]
        if not span or span not in instruction:
            raise ValueError(f"Invalid target span in {scenario['group_id']}")
        note = additions[i % len(additions)]
        variants = [
            ("ambiguous", scenario["ambiguous_context"], instruction,
             scenario["ambiguity_rationale"]),
            ("ambiguous", scenario["ambiguous_context"] + " " + note, instruction,
             scenario["ambiguity_rationale"] + " El detalle logístico no elige entre ambas lecturas."),
            ("incomplete", scenario["incomplete_context"], instruction,
             scenario["incompleteness_rationale"]),
            ("incomplete", scenario["incomplete_context"] + " " + note, instruction,
             scenario["incompleteness_rationale"] + " El detalle logístico no aporta ese dato."),
            ("clear", scenario["clear_context"], instruction,
             "El contexto fija el referente o criterio operativo solicitado; la corrección muestra su lectura explícita."),
            ("clear", "", scenario["correction"],
             "La consigna explicita el referente o criterio operativo que era necesario para esta actividad."),
        ]
        for number, (label, context, text, rationale) in enumerate(variants, 1):
            rows.append({
                "id": f"{scenario['group_id']}-{number:02d}",
                "group_id": scenario["group_id"], "split": split_map[scenario["group_id"]],
                "instruction": text, "context": context, "label": label,
                "category": scenario["category"],
                "target_span": "" if label == "clear" else span,
                "rationale": rationale, "correction": scenario["correction"],
                "provenance": PROVENANCE,
            })
    if len({(r["instruction"], r["context"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate model input pair")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    (output_dir / "corpus.jsonl").write_bytes(raw)
    manifest = {
        "version": "1.1", "seed": SEED, "examples": len(rows), "groups": len(scenarios),
        "provenance": PROVENANCE,
        "annotation": "AI-assisted construction; no independent human validation",
        "label_mapping": {"clear": 0, "ambiguous": 1, "incomplete": 2},
        "label_counts": dict(Counter(r["label"] for r in rows)),
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "group_counts": dict(Counter(split_map.values())),
        "split_label_counts": {split: dict(Counter(r["label"] for r in rows if r["split"] == split))
                               for split in ("train", "validation", "test")},
        "category_counts": dict(Counter(r["category"] for r in rows)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "scenarios_sha256": hashlib.sha256(scenarios_path.read_bytes()).hexdigest(),
        "limitations": [
            "Constructed data, not an authentic university sample.",
            "Labels operationalize contextual referent resolution; ambiguity is not objective ground truth.",
            "All scenario variants stay together, but shared linguistic construction patterns remain.",
            "Logistical perturbations are correlated within each group, not independent observations.",
            "No annotator agreement or external validation has been measured.",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(rows)} examples in {len(scenarios)} groups; SHA256 {manifest['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=Path("data/scenarios.json"),
                        help="Authored scenario JSON file (default: data/scenarios.json)")
    parser.add_argument("--output-dir", type=Path, default=Path("data"),
                        help="Destination for corpus.jsonl and manifest.json (default: data)")
    args = parser.parse_args()
    build(args.scenarios, args.output_dir)


if __name__ == "__main__":
    main()
