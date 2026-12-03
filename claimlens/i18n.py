"""UI strings (Indonesian / English) and display names for the model labels."""

STRINGS: dict[str, dict[str, str]] = {
    "id": {
        "tagline": "Triase klaim asuransi & pencarian klausul polis · EN/ID",
        "ui_language": "Bahasa antarmuka",
        "threshold": "Ambang skor curiga",
        "threshold_help": "Klaim ditandai mencurigakan bila skor ≥ ambang. Default = nilai yang "
                          "dituning lewat cross-validation (memaksimalkan macro-F1).",
        "built_by": "Dibuat oleh",
        "tab_analyze": "🔎 Analisis Klaim",
        "tab_clauses": "📚 Cari Klausul Polis",
        "tab_eval": "📊 Evaluasi Model",
        "tab_batch": "🗂️ Analisis Massal (CSV)",
        "tab_about": "ℹ️ Tentang",
        # analyze
        "analyze_title": "Masukkan narasi klaim (Inggris atau Indonesia)",
        "try_samples": "Coba contoh:",
        "samples_id": "🇮🇩 Contoh Bahasa Indonesia",
        "samples_en": "🇬🇧 Contoh Bahasa Inggris",
        "claim_label": "Narasi klaim",
        "claim_placeholder": "Contoh: Motor saya dicuri dari tempat parkir di Medan. Saya tidak punya laporan polisi…",
        "claim_empty": "Tulis narasi klaim di atas atau klik salah satu contoh untuk melihat prediksi.",
        "lang_detected": "Bahasa terdeteksi",
        "lang_id": "Indonesia",
        "lang_en": "Inggris",
        "lang_unknown": "tidak pasti",
        "lang_warn": "Bahasa narasi tidak terdeteksi sebagai Inggris/Indonesia — hasil bisa kurang andal.",
        "pred_category": "Kategori klaim",
        "pred_priority": "Prioritas",
        "pred_suspicious": "Skor kecurigaan",
        "confidence": "keyakinan",
        "flag_yes": "🚩 Ditandai mencurigakan",
        "flag_no": "✅ Di bawah ambang",
        "threshold_is": "ambang",
        "class_probs": "Probabilitas per kelas",
        "triage": "Rekomendasi triase",
        "triage_note": "Aturan sederhana (bukan keluaran model): gabungan prioritas + status kecurigaan.",
        "triage_siu": "🚩 **Verifikasi dulu.** Rujuk ke tim investigasi/anti-fraud sebelum pembayaran diproses.",
        "triage_fast": "⚡ **Fast-track.** Klaim berprioritas tinggi tanpa sinyal fraud — tangani segera.",
        "triage_std": "📄 **Proses standar.** Prioritas sedang tanpa sinyal fraud.",
        "triage_auto": "🟢 **Jalur cepat otomatis.** Prioritas rendah tanpa sinyal fraud.",
        "explain_title": "Kenapa skor kecurigaan segini?",
        "explain_help": "Teks klaim diberi warna: **merah** = kata yang mendorong skor naik, "
                        "**hijau** = kata yang menenangkan (menurunkan skor).",
        "show_calming": "Tampilkan kata penenang (hijau)",
        "trigger_words": "Kata pemicu kecurigaan",
        "calming_words": "Kata penenang",
        "col_word": "Kata",
        "col_contrib": "Kontribusi (log-odds)",
        "no_triggers": "Tidak ada kata yang mendorong skor ke atas secara berarti.",
        "raw_features": "Lihat kontribusi n-gram mentah",
        "raw_features_note": "log-odds = intersep + jumlah kontribusi n-gram (tf-idf × koefisien).",
        "intercept": "Intersep",
        "find_clauses": "📚 Cari klausul polis yang relevan untuk klaim ini",
        "clauses_for_claim": "Klausul pada kategori **{cat}** yang paling relevan dengan narasi ini",
        # clauses
        "clauses_title": "Pertanyakan polis dalam bahasa Anda",
        "clauses_intro": "Ketik pertanyaan (Indonesia/Inggris). Sistem mengembalikan **3 klausul** "
                         "yang paling relevan menurut kemiripan embedding multibahasa.",
        "load_model": "▶ Muat model embedding & mulai mencari",
        "load_model_hint": "Pertama kali, model (±120–450 MB) diunduh sekali; setelah itu langsung siap.",
        "loading_model": "Memuat model embedding multibahasa…",
        "backend_ok": "Model embedding aktif: {name}",
        "backend_fallback": "Mode cadangan (tanpa model embedding): {name}. Hasil tetap relevan untuk "
                            "kata kunci umum, tetapi bukan pencarian semantik penuh.",
        "backend_errors": "Detail kegagalan memuat model",
        "query_label": "Pertanyaan",
        "query_placeholder": "Apakah banjir ditanggung?",
        "try_queries": "Coba pertanyaan:",
        "filter_category": "Batasi ke kategori",
        "all_categories": "Semua kategori",
        "top3": "3 klausul paling relevan",
        "similarity": "Kemiripan",
        "no_query": "Ketik pertanyaan atau klik salah satu contoh.",
        "original_clause": "Teks asli (EN)",
        "translation": "Terjemahan (ID)",
        # eval
        "eval_title": "Evaluasi model",
        "eval_protocol": "Protokol: {p}. {n} baris, {u} narasi unik ({d} duplikat persis). "
                         "Duplikat tidak pernah terpisah antara data latih dan uji, sehingga skor tidak "
                         "membengkak karena kebocoran.",
        "tbl_task": "Tugas",
        "tbl_macro": "Macro-F1 (model ini)",
        "tbl_ref": "Acuan",
        "tbl_delta": "Selisih",
        "tbl_acc": "Akurasi",
        "chart_title": "Macro-F1 dibanding acuan",
        "chart_ours": "Model ini",
        "chart_ref": "Acuan",
        "chart_axis_note": "Catatan: sumbu-y dipotong di 0,80 agar selisih kecil terlihat.",
        "detail_for": "Detail per tugas",
        "conf_matrix": "Confusion matrix (baris = label sebenarnya, % per baris)",
        "per_class": "Metrik per kelas",
        "col_label": "Kelas",
        "col_precision": "Presisi",
        "col_recall": "Recall",
        "col_f1": "F1",
        "col_support": "Jumlah",
        "by_language": "Macro-F1 per bahasa",
        "thr_tuned": "Ambang kecurigaan dipilih otomatis di tiap fold (hanya dari data latih): {thr}. "
                     "Pada ambang 0,5 macro-F1 = {f05}.",
        "data_overview": "Gambaran data",
        "task_category": "Kategori (5 kelas)",
        "task_priority": "Prioritas (Low/Medium/High)",
        "task_suspicious": "Suspicious (0/1)",
        "lbl_normal": "Normal (0)",
        "lbl_suspicious": "Suspicious (1)",
        # batch
        "batch_title": "Analisis massal",
        "batch_intro": "Unggah CSV berisi kolom narasi klaim; hasil prediksi bisa diunduh kembali.",
        "batch_upload": "Unggah file CSV",
        "batch_template": "Unduh templat CSV",
        "batch_pick_col": "Kolom yang berisi narasi klaim",
        "batch_limit": "Hanya {n} baris pertama yang diproses.",
        "batch_done": "{n} klaim diproses.",
        "batch_download": "Unduh hasil (CSV)",
        "batch_flagged": "Ditandai mencurigakan",
        "batch_no_col": "File kosong atau tidak bisa dibaca sebagai CSV.",
        # about
        "about_body": """
### Apa ini?
**ClaimLens** adalah demo end-to-end NLP untuk operasi asuransi: dari narasi klaim bebas (Inggris/Indonesia)
menjadi **kategori**, **prioritas**, dan **sinyal fraud** yang bisa dijelaskan, ditambah **pencarian
semantik klausul polis**.

### Cara kerja
- **Klasifikasi** — TF-IDF (kata 1–2-gram; untuk kategori ditambah karakter 2–5-gram) + regresi logistik.
  Ringan, dilatih ulang dalam ±1 detik saat aplikasi start, dan transparan.
- **Penjelasan fraud** — setiap n-gram menyumbang *tf-idf × koefisien* ke log-odds; kontribusi dibagi rata
  ke kata-kata penyusunnya lalu diwarnai pada teks.
- **Ambang kecurigaan** — dipilih lewat nested cross-validation (hanya dari data latih per fold).
- **Pencarian klausul** — embedding kalimat multibahasa (`paraphrase-multilingual-MiniLM-L12-v2`),
  kemiripan kosinus, top-3. Tiap klausul diindeks dalam teks Inggris asli + terjemahan Indonesia.

### Batasan yang perlu diketahui
- Data latih **sintetis dan berpola template** (2.000 narasi, 628 duplikat persis). Skor tinggi
  mencerminkan keteraturan data, bukan jaminan performa pada klaim dunia nyata.
- Kalimat bebas di luar pola data tetap diproses, tetapi keyakinan model biasanya lebih rendah.
- Penjelasan menunjukkan apa yang **dipelajari model**, bukan bukti sebab-akibat: kata yang kebetulan
  sering muncul bersama sinyal fraud (mis. "hilang") bisa ikut menyala.
- "Suspicious" adalah **sinyal untuk ditinjau manusia**, bukan putusan fraud.
- Klausul polis dan terjemahannya hanya contoh ilustrasi, bukan nasihat hukum/asuransi.
""",
        "about_stack": "Teknologi",
    },
    "en": {
        "tagline": "Insurance claim triage & policy-clause search · EN/ID",
        "ui_language": "Interface language",
        "threshold": "Suspicion threshold",
        "threshold_help": "A claim is flagged when its score ≥ threshold. Default = value tuned by "
                          "cross-validation (maximises macro-F1).",
        "built_by": "Built by",
        "tab_analyze": "🔎 Claim Analysis",
        "tab_clauses": "📚 Policy Clause Search",
        "tab_eval": "📊 Model Evaluation",
        "tab_batch": "🗂️ Batch (CSV)",
        "tab_about": "ℹ️ About",
        "analyze_title": "Enter a claim narrative (English or Indonesian)",
        "try_samples": "Try an example:",
        "samples_id": "🇮🇩 Indonesian examples",
        "samples_en": "🇬🇧 English examples",
        "claim_label": "Claim narrative",
        "claim_placeholder": "e.g. My motorcycle was stolen from a parking lot in Medan. I have no police report…",
        "claim_empty": "Type a claim narrative above or click an example to see the predictions.",
        "lang_detected": "Detected language",
        "lang_id": "Indonesian",
        "lang_en": "English",
        "lang_unknown": "unsure",
        "lang_warn": "The narrative does not look like English/Indonesian — results may be unreliable.",
        "pred_category": "Claim category",
        "pred_priority": "Priority",
        "pred_suspicious": "Suspicion score",
        "confidence": "confidence",
        "flag_yes": "🚩 Flagged as suspicious",
        "flag_no": "✅ Below threshold",
        "threshold_is": "threshold",
        "class_probs": "Probability per class",
        "triage": "Triage recommendation",
        "triage_note": "Simple rule (not a model output): priority + suspicion flag combined.",
        "triage_siu": "🚩 **Verify first.** Refer to the investigation / anti-fraud team before payment.",
        "triage_fast": "⚡ **Fast-track.** High priority with no fraud signal — handle promptly.",
        "triage_std": "📄 **Standard handling.** Medium priority, no fraud signal.",
        "triage_auto": "🟢 **Straight-through.** Low priority, no fraud signal.",
        "explain_title": "Why this suspicion score?",
        "explain_help": "The claim text is coloured: **red** = words pushing the score up, "
                        "**green** = reassuring words (pushing it down).",
        "show_calming": "Show reassuring words (green)",
        "trigger_words": "Trigger words",
        "calming_words": "Reassuring words",
        "col_word": "Word",
        "col_contrib": "Contribution (log-odds)",
        "no_triggers": "No word pushes the score up in a meaningful way.",
        "raw_features": "Show raw n-gram contributions",
        "raw_features_note": "log-odds = intercept + sum of n-gram contributions (tf-idf × coefficient).",
        "intercept": "Intercept",
        "find_clauses": "📚 Find the policy clauses relevant to this claim",
        "clauses_for_claim": "Clauses in category **{cat}** ranked by relevance to this narrative",
        "clauses_title": "Ask the policy in your own language",
        "clauses_intro": "Type a question (Indonesian/English). The app returns the **3 most relevant "
                         "clauses** by multilingual embedding similarity.",
        "load_model": "▶ Load embedding model & start searching",
        "load_model_hint": "The first time, the model (~120–450 MB) is downloaded once; afterwards it is instant.",
        "loading_model": "Loading multilingual embedding model…",
        "backend_ok": "Embedding model active: {name}",
        "backend_fallback": "Fallback mode (no embedding model): {name}. Still useful for common "
                            "keywords, but not full semantic search.",
        "backend_errors": "Why the model could not be loaded",
        "query_label": "Question",
        "query_placeholder": "Is flood damage covered?",
        "try_queries": "Try a question:",
        "filter_category": "Limit to category",
        "all_categories": "All categories",
        "top3": "Top-3 most relevant clauses",
        "similarity": "Similarity",
        "no_query": "Type a question or click an example.",
        "original_clause": "Original text (EN)",
        "translation": "Translation (ID)",
        "eval_title": "Model evaluation",
        "eval_protocol": "Protocol: {p}. {n} rows, {u} unique narratives ({d} exact duplicates). "
                         "Duplicates never straddle train and test, so scores are not inflated by leakage.",
        "tbl_task": "Task",
        "tbl_macro": "Macro-F1 (this model)",
        "tbl_ref": "Reference",
        "tbl_delta": "Difference",
        "tbl_acc": "Accuracy",
        "chart_title": "Macro-F1 vs reference",
        "chart_ours": "This model",
        "chart_ref": "Reference",
        "chart_axis_note": "Note: y-axis is cut at 0.80 so small differences are visible.",
        "detail_for": "Per-task detail",
        "conf_matrix": "Confusion matrix (rows = true label, % per row)",
        "per_class": "Per-class metrics",
        "col_label": "Class",
        "col_precision": "Precision",
        "col_recall": "Recall",
        "col_f1": "F1",
        "col_support": "Support",
        "by_language": "Macro-F1 by language",
        "thr_tuned": "The suspicion threshold is chosen inside each fold (from training data only): {thr}. "
                     "At 0.5 the macro-F1 is {f05}.",
        "data_overview": "Data overview",
        "task_category": "Category (5 classes)",
        "task_priority": "Priority (Low/Medium/High)",
        "task_suspicious": "Suspicious (0/1)",
        "lbl_normal": "Normal (0)",
        "lbl_suspicious": "Suspicious (1)",
        "batch_title": "Batch analysis",
        "batch_intro": "Upload a CSV with a claim-narrative column; download the predictions.",
        "batch_upload": "Upload a CSV file",
        "batch_template": "Download CSV template",
        "batch_pick_col": "Column holding the claim narratives",
        "batch_limit": "Only the first {n} rows are processed.",
        "batch_done": "{n} claims processed.",
        "batch_download": "Download results (CSV)",
        "batch_flagged": "Flagged as suspicious",
        "batch_no_col": "The file is empty or could not be read as CSV.",
        "about_body": """
### What is this?
**ClaimLens** is an end-to-end NLP demo for insurance operations: free-text claim narratives (English or
Indonesian) become a **category**, a **priority** and an **explainable fraud signal**, plus **semantic
search over policy clauses**.

### How it works
- **Classification** — TF-IDF (word 1–2-grams; plus character 2–5-grams for category) + logistic
  regression. Light, retrained in ~1 s at start-up, and transparent.
- **Fraud explanation** — every n-gram contributes *tf-idf × coefficient* to the log-odds; the
  contribution is split across its words and painted onto the text.
- **Suspicion threshold** — chosen by nested cross-validation (training data of each fold only).
- **Clause search** — multilingual sentence embeddings (`paraphrase-multilingual-MiniLM-L12-v2`),
  cosine similarity, top-3. Each clause is indexed as its original English text + an Indonesian rendering.

### Limitations worth knowing
- The training data is **synthetic and template-driven** (2,000 narratives, 628 exact duplicates). High
  scores reflect how regular the data is, not guaranteed performance on real-world claims.
- Free-form wording outside the data's patterns is still processed, but the model is usually less confident.
- The explanation shows what the **model learned**, not causal proof: words that happen to co-occur with
  fraud signals (e.g. "lost") can light up too.
- "Suspicious" is a **signal for human review**, not a fraud verdict.
- The policy clauses and their translations are illustrative only, not legal or insurance advice.
""",
        "about_stack": "Stack",
    },
}

CATEGORY_NAMES = {
    "Health Hospitalization": {"id": "Rawat Inap Kesehatan", "en": "Health Hospitalization"},
    "Motor Accident": {"id": "Kecelakaan Kendaraan", "en": "Motor Accident"},
    "Property Damage": {"id": "Kerusakan Properti", "en": "Property Damage"},
    "Theft": {"id": "Pencurian", "en": "Theft"},
    "Travel Disruption": {"id": "Gangguan Perjalanan", "en": "Travel Disruption"},
}
PRIORITY_NAMES = {
    "Low": {"id": "Rendah", "en": "Low"},
    "Medium": {"id": "Sedang", "en": "Medium"},
    "High": {"id": "Tinggi", "en": "High"},
}


def label_name(kind: str, label: str, lang: str, bilingual: bool = True) -> str:
    """Display name of a category/priority label.

    In the Indonesian UI the English original is appended in brackets, unless ``bilingual`` is False
    (used for narrow metric cards, where the original is shown in a caption instead).
    """
    table = CATEGORY_NAMES if kind == "category" else PRIORITY_NAMES
    names = table.get(label)
    if not names:
        return str(label)
    if lang == "id" and names["id"] != names["en"]:
        return f"{names['id']} ({names['en']})" if bilingual else names["id"]
    return names[lang]
