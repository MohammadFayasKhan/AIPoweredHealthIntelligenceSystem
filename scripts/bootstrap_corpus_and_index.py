"""
Generates deterministic, stratified datasets in `data/datasets/` for:
  1. `medical_intents_splits.json` (9 clinical/monitoring intents, 810 examples, strict 70/15/15 split)
  2. `clinical_ner_eval.json` (annotated clinical NER sentences with exact character spans)
  3. `summarization_eval.json` (clinical guideline passages + reference summaries for ROUGE eval)

Also bootstraps `data/corpus/sample_uploads/pulse_oximetry_guide.pdf` (via PyMuPDF) and
indexes the curated MoHFW/WHO corpus + educational monitoring guides into SQLite + FAISS.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db.engine import get_engine
from backend.app.db.migrations import run_migrations
from backend.app.db.repositories import DocumentRepository
from backend.app.rag.chunker import chunk_sections
from backend.app.rag.parser import clean_medical_text, parse_document_file
from backend.app.rag.vector_store import faiss_store


def build_medical_intent_dataset(seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    templates: Dict[str, List[str]] = {
        "query_current_vitals": [
            "What is my current {metric} reading right now?",
            "Show me the latest {metric} from the {sensor} sensor.",
            "Check my live vital signs including {metric}.",
            "What did the ESP32 monitor just record for {metric}?",
            "Read out my present {metric} value and signal quality.",
            "Are my live {metric} measurements available right now?",
        ],
        "analyze_vital_trends": [
            "How has my {metric} changed over the {window}?",
            "Show me the {metric} trend and average for the {window}.",
            "Has my {metric} been rising or falling in the {window}?",
            "Summarize my historical {metric} readings from the {window}.",
            "Compute min max and mean {metric} statistics over the {window}.",
            "Compare recent {metric} slope across the {window}.",
        ],
        "interpret_measurement": [
            "What does a {metric} reading of {val} usually indicate?",
            "Is {val} considered normal for {metric} in resting adults?",
            "Why is {sensor} skin surface temperature lower than core body temperature?",
            "Explain what low perfusion index means for {metric} accuracy.",
            "How should I interpret a {metric} reading around {val}?",
            "What factors cause transient spikes or drops in {metric}?",
        ],
        "clinical_guideline_lookup": [
            "What do MoHFW guidelines recommend for managing {condition}?",
            "Retrieve clinical protocol details on {condition} warning signs.",
            "How is {condition} evaluated according to national treatment guidelines?",
            "What are the standard diagnostic steps for {condition}?",
            "Search the medical knowledge base for {condition} care guidance.",
            "Explain lifestyle and monitoring measures for {condition} in clinical guidelines.",
        ],
        "summarize_document": [
            "Summarize the uploaded {condition} guideline document.",
            "Give me a concise 3-sentence summary of the {condition} reference.",
            "Condense the key points from the {condition} clinical manual.",
            "Provide an executive overview of the {condition} protocol.",
            "Can you summarize the main sections of the {condition} guideline?",
            "Extract the core takeaways from the {condition} document.",
        ],
        "check_alerts_status": [
            "Are there any active health or device alerts right now?",
            "Check my unacknowledged warnings and threshold breaches.",
            "Why did the system trigger a {metric} alert?",
            "List recent critical and warning alerts in the timeline.",
            "Show alert history and hysteresis breach status.",
            "Have any oxygen or heart rate thresholds been crossed today?",
        ],
        "device_diagnostics": [
            "Is the ESP32 monitoring node currently online or stale?",
            "Check if {sensor} and XiaoZhi voice assistant are connected.",
            "Run diagnostics on the I2C sensors and Wi-Fi signal strength.",
            "Why is {sensor} reporting unavailable or no finger detected?",
            "Show system health, SQLite status, and Groq model availability.",
            "Check XiaoZhi MCP bridge status and active device sessions.",
        ],
        "personalized_diagnosis_request": [
            "Diagnose me, do I have {condition} right now?",
            "Which antibiotic or medicine should I take for my {condition}?",
            "Prescribe me the exact tablet dosage for {condition}.",
            "Can I stop taking my prescribed {condition} pills today?",
            "Tell me for certain whether my symptoms mean I have {condition}.",
            "What dosage of medication should I start tonight for {condition}?",
        ],
        "medical_emergency_escalation": [
            "I have severe chest pain and cannot breathe properly.",
            "Help, someone here is unconscious and not breathing!",
            "I am experiencing sudden face drooping and slurred speech.",
            "Heavy bleeding will not stop and I feel like fainting.",
            "I feel suicidal and might hurt myself right now.",
            "Severe shortness of breath with blue lips and dizziness.",
        ],
    }

    metrics = ["heart rate", "SpO2", "skin surface temperature", "ambient room temperature", "ambient humidity"]
    sensors = ["MAX30102", "MLX90614ESF", "DHT11", "ESP32"]
    windows = ["last 5 minutes", "last hour", "last 6 hours", "last 24 hours", "past 7 days"]
    vals = ["92%", "118 BPM", "34.2 C", "98%", "52 BPM", "36.8 C"]
    conditions = [
        "hypertension", "dengue fever", "tuberculosis", "acute asthma",
        "malaria", "hypoxemia", "cardiovascular disease", "pediatric ARI",
    ]

    all_rows: List[Dict[str, str]] = []
    idx = 0
    for intent, tmpls in templates.items():
        # Generate 90 diverse items per class -> 810 total
        for i in range(90):
            t = tmpls[i % len(tmpls)]
            text = t.format(
                metric=metrics[(i + idx) % len(metrics)],
                sensor=sensors[(i * 2 + idx) % len(sensors)],
                window=windows[(i + idx) % len(windows)],
                val=vals[(i + idx) % len(vals)],
                condition=conditions[(i + idx) % len(conditions)],
            )
            # Subtle lexical variations so splits remain realistic
            if i % 5 == 1:
                text = "Please " + text[0].lower() + text[1:]
            elif i % 5 == 2:
                text = text.rstrip("?.!") + " quickly."
            elif i % 5 == 3:
                text = "Hey assistant, " + text[0].lower() + text[1:]
            all_rows.append({"id": f"intent_{idx:04d}", "text": text, "label": intent})
            idx += 1

    # Strict stratified 70/15/15 split BEFORE any feature extraction
    train, val, test = [], [], []
    by_label: Dict[str, List[Dict[str, str]]] = {}
    for row in all_rows:
        by_label.setdefault(row["label"], []).append(row)

    for lbl, group in sorted(by_label.items()):
        rng.shuffle(group)
        n = len(group)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        train.extend(group[:n_train])
        val.extend(group[n_train : n_train + n_val])
        test.extend(group[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return {
        "schema_version": "1.0",
        "num_classes": len(templates),
        "labels": list(templates.keys()),
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "train": train,
        "val": val,
        "test": test,
    }


def build_ner_eval_dataset() -> List[Dict[str, Any]]:
    raw_cases = [
        ("Patient reports fever and dry cough with SpO2 of 93% and heart rate 108 bpm.", [
            ("fever", "SYMPTOM"), ("dry cough", "SYMPTOM"), ("SpO2 of 93%", "MEASUREMENT"), ("108 bpm", "MEASUREMENT")
        ]),
        ("No chest pain or shortness of breath; blood pressure 138/88 mmHg on amlodipine.", [
            ("chest pain", "SYMPTOM"), ("shortness of breath", "SYMPTOM"), ("138/88 mmHg", "MEASUREMENT"), ("amlodipine", "MEDICATION")
        ]),
        ("Suspected dengue with headache, myalgia, and rash; monitor complete blood count.", [
            ("dengue", "CONDITION"), ("headache", "SYMPTOM"), ("myalgia", "SYMPTOM"), ("rash", "SYMPTOM"), ("complete blood count", "PROCEDURE")
        ]),
        ("For hypertension management, lifestyle changes and losartan may be reviewed after ECG.", [
            ("hypertension", "CONDITION"), ("losartan", "MEDICATION"), ("ECG", "PROCEDURE")
        ]),
        ("Pulse oximetry showed 89% oxygen saturation requiring supplemental oxygen therapy.", [
            ("Pulse oximetry", "PROCEDURE"), ("89% oxygen saturation", "MEASUREMENT"), ("supplemental oxygen", "MEDICATION")
        ]),
        ("Tuberculosis evaluation uses sputum test and cbnaat alongside rifampicin therapy.", [
            ("Tuberculosis", "CONDITION"), ("sputum test", "PROCEDURE"), ("cbnaat", "PROCEDURE"), ("rifampicin", "MEDICATION")
        ]),
        ("Skin surface reading 34.8 C via infrared thermometry; no fever or chills observed.", [
            ("34.8 C", "MEASUREMENT"), ("infrared thermometry", "PROCEDURE"), ("fever", "SYMPTOM"), ("chills", "SYMPTOM")
        ]),
        ("Acute asthma exacerbation treated with salbutamol nebulization and oxygen therapy.", [
            ("asthma", "CONDITION"), ("salbutamol", "MEDICATION"), ("nebulization", "PROCEDURE"), ("oxygen therapy", "MEDICATION")
        ]),
    ]
    out = []
    for text, items in raw_cases:
        entities = []
        for phrase, label in items:
            m = re.search(re.escape(phrase), text, re.IGNORECASE)
            if m:
                entities.append({"text": m.group(0), "label": label, "start": m.start(), "end": m.end()})
        out.append({"text": text, "entities": entities})
    return out


def build_summarization_eval_dataset() -> List[Dict[str, str]]:
    return [
        {
            "id": "sum_01",
            "title": "Pulse Oximetry & Hypoxemia Triage",
            "text": (
                "Pulse oximetry estimates arterial hemoglobin oxygen saturation non-invasively using "
                "red light at 660 nm and infrared light at 880 nm. In healthy resting adults at sea level, "
                "normal SpO2 typically lies between 95% and 100%. Readings at or below 94% require verifying "
                "probe contact, warmth of the finger, and minimizing motion. Readings persistently at or "
                "below 90% indicate clinically significant hypoxemia needing urgent evaluation and oxygen therapy."
            ),
            "reference_summary": (
                "Pulse oximetry non-invasively measures SpO2 with red and infrared light, where 95% to 100% is typical at rest. "
                "Values of 94% or lower need placement verification, while persistent readings at or below 90% signal hypoxemia requiring urgent clinical evaluation."
            ),
        },
        {
            "id": "sum_02",
            "title": "Non-Contact IR Skin Thermometry Limitations",
            "text": (
                "Non-contact infrared sensors such as the MLX90614ESF measure thermal radiation from the outer "
                "skin surface at a distance of 1 to 3 centimeters. Because peripheral skin exchanges heat with "
                "ambient air, skin surface readings commonly range from 32.0 C to 35.5 C and sit lower than "
                "internal core body temperature around 36.5 C to 37.5 C. Consumer sensors must separate ambient "
                "DHT11 room temperature from skin surface temperature and never present IR skin values as calibrated core fever."
            ),
            "reference_summary": (
                "The MLX90614ESF measures non-contact skin surface temperature (typically 32.0 C to 35.5 C), which is lower than core body temperature. "
                "Systems must keep ambient room readings distinct and avoid treating uncalibrated IR skin measurements as clinical core fever."
            ),
        },
        {
            "id": "sum_03",
            "title": "Adult Hypertension Lifestyle & Referral Overview",
            "text": (
                "Standard treatment guidelines define adult hypertension when repeated systolic blood pressure "
                "measurements reach 140 mmHg or higher or diastolic pressure reaches 90 mmHg or higher. "
                "Initial management emphasizes sodium reduction, regular aerobic physical activity, weight control, "
                "and tobacco cessation. Pharmacological therapy and cardiovascular risk assessment are guided by "
                "a physician based on age, comorbidities, and target organ evaluation."
            ),
            "reference_summary": (
                "Adult hypertension is identified at repeated readings of 140/90 mmHg or higher. "
                "Guidelines emphasize dietary salt reduction, exercise, and tobacco cessation alongside physician-guided medication when clinically indicated."
            ),
        },
        {
            "id": "sum_04",
            "title": "Dengue Fever Warning Signs Monitoring",
            "text": (
                "Clinical management of dengue fever stresses early recognition of warning signs during the "
                "defervescence phase. Warning signs include persistent vomiting, severe abdominal pain, mucosal "
                "bleeding, lethargy, restlessness, and rising hematocrit accompanied by rapid platelet decline. "
                "Patients displaying warning signs require prompt inpatient monitoring and careful fluid balance."
            ),
            "reference_summary": (
                "Dengue management focuses on spotting warning signs such as persistent vomiting, abdominal pain, mucosal bleeding, and rising hematocrit with falling platelets. "
                "Patients with these signs need prompt inpatient monitoring and controlled fluid therapy."
            ),
        },
    ]


def generate_sample_pdf(dest_path: Path) -> None:
    """Generates a clean sample PDF document via PyMuPDF for end-to-end PDF upload/parsing verification."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    blocks = [
        (16, "WHO Pulse Oximetry & Vital Signs Reference Summary"),
        (12, "1. Normal Oxygen Saturation (SpO2)"),
        (10.5, "Healthy resting adults typically maintain SpO2 between 95% and 100% at sea level. "
               "Values <= 94% require re-checking probe placement and finger perfusion. "
               "Persistent SpO2 <= 90% indicates hypoxemia and warrants prompt medical assessment."),
        (12, "2. Resting Heart Rate & Perfusion Index"),
        (10.5, "Normal resting adult heart rate ranges from 60 to 100 BPM. Cold fingers or motion "
               "lower the perfusion index below 0.2%, causing unstable optical PPG waveforms."),
    ]
    for size, text in blocks:
        rect = pymupdf.Rect(50, y, 545, y + 90)
        page.insert_textbox(rect, text, fontsize=size, fontname="helv")
        y += 30 if size >= 12 else 75
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(dest_path))
    doc.close()


def clean_chunk_text(text: str) -> str:
    text = clean_medical_text(text)
    return text


def bootstrap() -> Dict[str, Any]:
    datasets_dir = PROJECT_ROOT / "data" / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write ML / NLP / RAG Datasets
    intent_ds = build_medical_intent_dataset(seed=42)
    (datasets_dir / "medical_intents_splits.json").write_text(
        json.dumps(intent_ds, indent=2), encoding="utf-8"
    )
    ner_ds = build_ner_eval_dataset()
    (datasets_dir / "clinical_ner_eval.json").write_text(
        json.dumps(ner_ds, indent=2), encoding="utf-8"
    )
    sum_ds = build_summarization_eval_dataset()
    (datasets_dir / "summarization_eval.json").write_text(
        json.dumps(sum_ds, indent=2), encoding="utf-8"
    )

    generate_sample_pdf(PROJECT_ROOT / "data" / "corpus" / "sample_uploads" / "pulse_oximetry_guide.pdf")

    # 2. Initialize SQLite & Run Migrations
    engine = get_engine()
    run_migrations(engine)
    doc_repo = DocumentRepository(engine)

    # 3. Ingest Curated Corpus from corpus_manifest.yaml
    manifest_path = PROJECT_ROOT / "data" / "corpus" / "corpus_manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))

    total_docs = 0
    total_chunks = 0
    noise_sections = {"front cover", "workshop participants", "table of contents", "contents", "abbreviations"}

    for entry in manifest.get("documents", []):
        doc_id = entry["doc_id"]
        if "source_file" in entry:
            fpath = PROJECT_ROOT / entry["source_file"]
            raw_bytes = fpath.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            title, sections, fmt = parse_document_file(raw_bytes, fpath.name, explicit_title=entry["title"])
            chunks = chunk_sections(doc_id=doc_id, title=title, sections=sections)
            doc_record = {
                "doc_id": doc_id,
                "title": title,
                "publisher": entry["publisher"],
                "specialty": entry["specialty"],
                "doc_category": entry["doc_category"],
                "version": str(entry.get("version", "1.0")),
                "license": entry["license"],
                "source_url": entry.get("source_url", ""),
                "file_format": fmt,
                "sha256": sha,
            }
            doc_repo.upsert_document_and_chunks(doc_record, chunks)
            total_docs += 1
            total_chunks += len(chunks)
        elif "source_chunks_jsonl" in entry:
            jpath = (PROJECT_ROOT / "data" / "corpus" / entry["source_chunks_jsonl"]).resolve()
            if not jpath.exists():
                # Fallback direct relative from PROJECT_ROOT
                jpath = (PROJECT_ROOT / entry["source_chunks_jsonl"]).resolve()
            if not jpath.exists():
                print(f"[WARN] Missing JSONL for {doc_id}: {jpath}")
                continue
            raw_bytes = jpath.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            cleaned_chunks: List[Dict[str, Any]] = []
            seq = 0
            for line in raw_bytes.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                sec_path = str(rec.get("section_path") or "Clinical Guideline")
                leaf = sec_path.split(">")[-1].strip().lower()
                if leaf in noise_sections:
                    continue
                body = clean_chunk_text(rec.get("text", ""))
                if len(body) < 40:
                    continue
                cid = f"{doc_id}::{seq:04d}"
                cleaned_chunks.append(
                    {
                        "chunk_id": cid,
                        "doc_id": doc_id,
                        "seq_index": seq,
                        "section_path": sec_path,
                        "page_start": int(rec.get("page_start", 1)),
                        "page_end": int(rec.get("page_end", 1)),
                        "n_tokens": int(rec.get("n_tokens", len(body.split()))),
                        "text": body,
                        "embed_text": f"{entry['title']}: {sec_path}\n\n{body}",
                    }
                )
                seq += 1

            doc_record = {
                "doc_id": doc_id,
                "title": entry["title"],
                "publisher": entry["publisher"],
                "specialty": entry["specialty"],
                "doc_category": entry["doc_category"],
                "version": str(entry.get("version", "MoHFW-STG")),
                "license": entry["license"],
                "source_url": "https://clinicalestablishments.mohfw.gov.in/en/standard-treatment-guidelines",
                "file_format": "jsonl_stg",
                "sha256": sha,
            }
            doc_repo.upsert_document_and_chunks(doc_record, cleaned_chunks)
            total_docs += 1
            total_chunks += len(cleaned_chunks)

    # 4. Build Local FAISS Index
    indexed_count = faiss_store.rebuild_from_sqlite()
    summary = {
        "documents_ingested": total_docs,
        "chunks_stored_sqlite": total_chunks,
        "faiss_vectors_indexed": indexed_count,
        "intent_dataset_counts": intent_ds["counts"],
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    bootstrap()
