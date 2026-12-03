"""Indonesian renderings of the policy clauses.

The source CSV (``data/proyek2_policy_clauses.csv``) is English only. These
translations are used (a) to show Indonesian readers what a clause says and
(b) as an extra index text for the lexical fallback search. Keys are the English
clause titles exactly as they appear in the CSV.
"""

CLAUSES_ID: dict[str, tuple[str, str]] = {
    "Collision cover": (
        "Perlindungan tabrakan",
        "Menanggung perbaikan atau penggantian kendaraan yang dipertanggungkan akibat tabrakan, "
        "dengan risiko sendiri (deductible) sesuai ikhtisar polis.",
    ),
    "Third-party liability": (
        "Tanggung jawab hukum pihak ketiga",
        "Menanggung tanggung jawab hukum atas cedera badan atau kerusakan harta benda pihak ketiga "
        "yang disebabkan saat menggunakan kendaraan yang dipertanggungkan.",
    ),
    "Exclusion: unlicensed driver": (
        "Pengecualian: pengemudi tanpa SIM",
        "Tidak ada pertanggungan apabila pengemudi tidak memiliki SIM yang berlaku pada saat kecelakaan.",
    ),
    "Fire and lightning": (
        "Kebakaran dan petir",
        "Menanggung kerugian fisik langsung pada bangunan dan isinya yang dipertanggungkan akibat "
        "kebakaran, petir, atau ledakan.",
    ),
    "Flood extension": (
        "Perluasan jaminan banjir",
        "Banjir dan kerusakan akibat air hanya ditanggung jika perluasan banjir tercantum dalam "
        "ikhtisar polis.",
    ),
    "Duty to mitigate": (
        "Kewajiban mencegah kerugian lanjutan",
        "Tertanggung wajib mengambil langkah yang wajar untuk mencegah kerusakan lebih lanjut setelah "
        "kerugian terjadi dan menyimpan kwitansi perbaikan.",
    ),
    "Inpatient benefit": (
        "Manfaat rawat inap",
        "Membayar biaya kamar dan makan, operasi, serta honor dokter spesialis selama rawat inap "
        "hingga batas tahunan.",
    ),
    "Waiting period": (
        "Masa tunggu",
        "Penyakit yang didiagnosis dalam 30 hari sejak tanggal mulai polis tidak ditanggung.",
    ),
    "Pre-existing conditions": (
        "Kondisi yang sudah ada sebelumnya",
        "Kondisi yang sudah ada sebelum polis dimulai dikecualikan kecuali telah dideklarasikan dan "
        "diterima oleh penanggung.",
    ),
    "Trip cancellation": (
        "Pembatalan perjalanan",
        "Mengganti biaya prabayar yang tidak dapat dikembalikan ketika perjalanan dibatalkan karena "
        "alasan yang ditanggung, seperti sakit.",
    ),
    "Baggage delay": (
        "Keterlambatan bagasi",
        "Membayar pembelian kebutuhan penting ketika bagasi terdaftar terlambat lebih dari enam jam.",
    ),
    "Missed connection": (
        "Ketinggalan penerbangan lanjutan",
        "Menanggung biaya akomodasi dan transportasi tambahan ketika penerbangan lanjutan terlewat "
        "akibat keterlambatan maskapai.",
    ),
    "Burglary cover": (
        "Perlindungan pencurian dengan pembobolan",
        "Menanggung pencurian yang didahului masuk secara paksa dan dengan kekerasan ke dalam premis "
        "yang dipertanggungkan, dengan tanda-tanda pembobolan yang terlihat.",
    ),
    "Police report requirement": (
        "Syarat laporan polisi",
        "Laporan polisi harus dibuat dalam 24 jam setelah pencurian diketahui agar klaim dapat "
        "dipertimbangkan.",
    ),
    "Cash and valuables limit": (
        "Batas uang tunai dan barang berharga",
        "Uang tunai dibatasi sub-limit kecil dan perhiasan harus tercantum pada ikhtisar polis agar "
        "ditanggung penuh.",
    ),
}
