"""Pra-pemrosesan teks SMS berbahasa Indonesia.

Langkah: case folding -> penggantian entitas (URL, nomor telepon, kode USSD, angka)
-> penghapusan tanda baca -> normalisasi kata tidak baku (opsional).
Stemming dan penghapusan stopword sengaja tidak dilakukan: SMS sangat pendek dan
kata fungsi (mis. "anda", "kami") justru membedakan pesan promosi/penipuan.
"""
import re

import pandas as pd

from .config import DATA_PATH

# Kamus kecil normalisasi kata tidak baku/singkatan yang sering muncul pada SMS.
SLANG = {
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "dpt": "dapat", "sdh": "sudah", "udh": "sudah", "udah": "sudah", "tdk": "tidak",
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "engga": "tidak", "gk": "tidak",
    "hub": "hubungi", "bs": "bisa", "sy": "saya", "aku": "saya", "aja": "saja",
    "krn": "karena", "karna": "karena", "blm": "belum", "jg": "juga", "sm": "sama",
    "dr": "dari", "kalo": "kalau", "klo": "kalau", "tlg": "tolong", "trs": "terus",
    "org": "orang", "hrs": "harus", "bgt": "banget", "gmn": "bagaimana", "gimana": "bagaimana",
    "plg": "pelanggan", "yth": "yang terhormat", "sd": "sampai",
    "tgl": "tanggal", "nmr": "nomor", "no": "nomor", "pls": "tolong", "mksh": "terima kasih",
    "makasih": "terima kasih", "trims": "terima kasih", "brp": "berapa", "skrg": "sekarang",
    "skrng": "sekarang", "lg": "lagi", "td": "tadi", "dl": "dulu", "bsk": "besok",
    "msh": "masih", "mau": "mau", "pd": "pada", "kmu": "kamu", "km": "kamu", "u": "kamu",
}

RE_URL = re.compile(r"(https?://\S+|www\.\S+|\b\w+\.(?:me|com|id|co|ly|net)(?:/\S*)?)")
RE_PHONE = re.compile(r"(?:\+?62|\b0)8\d{7,12}\b")
RE_USSD = re.compile(r"\*\d+(?:\*\d+)*#")
RE_NUM = re.compile(r"\d+(?:[.,]\d+)*")
RE_NONALPHA = re.compile(r"[^a-z\s]")
RE_SPACE = re.compile(r"\s+")


def clean_text(text: str, normalize: bool = True) -> str:
    t = str(text).lower()
    t = RE_URL.sub(" tokenurl ", t)
    t = RE_PHONE.sub(" tokentelp ", t)
    t = RE_USSD.sub(" tokenussd ", t)
    t = RE_NUM.sub(" tokenangka ", t)
    t = RE_NONALPHA.sub(" ", t)
    tokens = RE_SPACE.sub(" ", t).strip().split()
    if normalize:
        tokens = " ".join(SLANG.get(w, w) for w in tokens).split()
    return " ".join(tokens)


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"Teks": "text"})
    df["text"] = df["text"].astype(str).str.strip()
    n0 = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df.attrs["n_duplicates_removed"] = n0 - len(df)
    return df
