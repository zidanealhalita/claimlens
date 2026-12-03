"""Ready-made inputs so visitors can try the app with one click."""

# (button label in Indonesian UI, button label in English UI, narrative)
CLAIM_SAMPLES_ID = [
    (
        "Banjir rumah · klaim wajar",
        "House flood · clean claim",
        "Banjir masuk ke rumah saya di Bekasi semalam. Beberapa ruangan dan perabot rusak. "
        "Foto dan laporan polisi sudah saya lampirkan.",
    ),
    (
        "Motor dicuri · mencurigakan",
        "Stolen motorbike · suspicious",
        "Motor saya dicuri dari tempat parkir di Medan. Semua barang berharga hilang dan pintu rusak. "
        "Saya tidak punya laporan polisi dan tidak ada saksi. Polis baru saya beli minggu lalu.",
    ),
    (
        "Operasi ICU · prioritas tinggi",
        "ICU surgery · high priority",
        "Saya dirawat di rumah sakit di Makassar tadi malam. Perlu operasi di ICU dengan pemulihan "
        "panjang. Kwitansi terlampir.",
    ),
    (
        "Bagasi tertunda · ringan",
        "Delayed baggage · minor",
        "Bagasi saya tidak tiba setelah perjalanan ke Denpasar. Tertunda beberapa jam dengan biaya "
        "makan kecil. Polis saya sudah aktif selama tiga tahun.",
    ),
]

CLAIM_SAMPLES_EN = [
    (
        "Shop fire · high + suspicious",
        "Shop fire · high + suspicious",
        "A fire broke out at my shop in Surabaya. The building is uninhabitable and the stock is "
        "destroyed. I want a cash settlement urgently, please process today. The policy was bought "
        "only last week.",
    ),
    (
        "Bumper scratch · clean claim",
        "Bumper scratch · clean claim",
        "I had a collision while driving my car near Bandung. Only a small scratch on the bumper. "
        "I have attached photos and the police report.",
    ),
    (
        "Trip cancelled · high priority",
        "Trip cancelled · high priority",
        "My flight from Jakarta was cancelled at the last minute. The whole trip was cancelled with "
        "high non-refundable bookings.",
    ),
    (
        "Break-in, no report · borderline",
        "Break-in, no report · borderline",
        "Someone broke into my home in Semarang while we were away. A phone was taken and nothing "
        "else. I have no police report and no witnesses.",
    ),
]

QUERY_SAMPLES_ID = [
    "Apakah banjir ditanggung?",
    "Bagasi terlambat berapa jam baru diganti?",
    "Apakah penyakit bawaan ditanggung?",
    "Tidak punya SIM saat kecelakaan, apakah tetap dijamin?",
]

QUERY_SAMPLES_EN = [
    "Is theft covered if I have no police report?",
    "Does the policy pay for a missed connecting flight?",
    "How much cash is covered if it is stolen?",
    "Are illnesses in the first month covered?",
]
