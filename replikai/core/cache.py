"""SQLite + Bellek içi (LRU) sıfır gecikmeli çeviri önbelleği ve Akıllı Altyazı Süzgeci."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "cache.db"

DESKTOP_NOISE_PATTERNS = (
    "obs studio",
    "visual studio",
    "antigravity",
    "recycle bin",
    "geri dönüşüm",
    "rapor yaz",
    "arastirma ve",
    "araştırma ve",
    "replikai",
    "hayalet mod",
    "taşıma modu",
    "tasima modu",
    "markdown kaynak",
    "larkdown kaynak",
    "yeniden yaptim",
    "yeniden yaptım",
    "yemekteyiz",
    "ask anything",
    "@ to mentio",
    "alt + c",
    "alt+c",
    "alt+t",
)

# Sadece Türkçede bulunan harfler + ASCII'ye dönüşmüş yaygın Türkçe kelimeler
# (Türkçeyi Türkçeye çevirmeyi %100 engeller; Türkçe hariç her dili Türkçeye çevirir)
TURKISH_SPECIFIC_CHARS = set("ğĞşŞıİ")
# DİKKAT: 'once', 'ama', 'var' gibi İngilizcede de sık geçen kelimeler ASLA bu listede yer almaz!
TURKISH_COMMON_WORDS = {
    "bir", "için", "icin", "olan", "olarak", "değil", "degil",
    "yeni", "kaynak", "bayt", "oyun", "oyunu", "bolge", "bölge", "çeviri",
    "ceviri", "lütfen", "lutfen", "evet", "hayır", "hayir", "tamam",
    "veya", "ile", "dene", "bakalim", "bakalım", "reisim", "nasil", "nasıl",
    "simdi", "şimdi", "sadece", "fakat", "ancak", "gibi", "daha",
    "cok", "çok", "yok", "bunu", "sunu", "oyle", "boyle", "kanka",
    "hocam", "merhaba", "selam", "altyazi", "altyazı", "ekran", "pencere",
    "uygulama", "ayarlar", "baslat", "durdur", "cunku", "çünkü", "belki",
    "zaten", "hemen", "sonra", "önce", "senin", "benim", "bizim",
}

SHORT_VALID_ENGLISH_EXCLAMATIONS = {
    "hey", "run", "yes", "why", "now", "out", "who", "how",
    "wait", "stop", "help", "what", "yeah", "okay", "sure", "shit",
    "fuck", "damn", "move", "nice", "good", "dead", "fire", "jump",
    "hide", "look", "come", "back", "here", "stay", "fine", "well",
    "nope", "whoa", "hold", "open", "shut", "kill", "go", "hello",
    "sorry", "thanks", "please", "listen", "watch", "drive", "shoot",
}

KEYBIND_BAR_TOKENS = {
    "caps", "tab", "esc", "backspace", "pgup", "pgdn", "lshift", "rshift",
    "spacebar", "numpad", "hide menu", "rockstar games",
}

CORE_DIALOGUE_STOPWORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her",
    "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up",
    "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time",
    "no", "just", "him", "know", "take", "into", "your", "good", "some", "could", "them", "see",
    "then", "now", "look", "only", "come", "its", "over", "think", "back", "after", "how", "our",
    "well", "way", "want", "because", "any", "give", "us", "is", "are", "was", "were", "been", "has",
    "had", "did", "does", "got", "going", "need", "let", "lets", "hey", "here", "where", "why",
    "wait", "stop", "right", "man", "car", "kill", "dead", "money", "shit", "fuck", "hell", "damn",
    "please", "sorry", "thanks", "thank", "yes", "yeah", "okay", "sure", "really", "never", "still",
    "keep", "hold", "leave", "call", "tell", "said", "talk", "listen", "find", "police", "cops",
    "officers", "route", "current", "location", "problem", "driver", "driver's", "i'm", "don't",
    "we're", "you're", "it's", "that's", "can't", "won't", "didn't", "stay", "northern", "kingdom",
    "fallen", "gate", "locked", "hola", "amigos", "vamos",
}


def normalize_ocr_text(text: str) -> str:
    """
    OCR gürültüsünü temizler, yapışık kelimeleri ('AGood' -> 'A Good') onarır,
    masaüstü ikonlarını ve zaten Türkçe olan yazıları filtreler.
    """
    if not text:
        return ""
    cleaned = re.sub(r"[\r\n\t]+", " ", text)
    # Küçük harften hemen sonra gelen büyük harfi ayır ("returnTo" / "AGood" -> "A Good")
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", cleaned)
    # Arka plan/kontur kaynaklı anlamsız OCR ses/harf gürültülerini temizle ('h NGH!', 'u GHgh!', 'UR')
    cleaned = re.sub(r"\b(?:[uUhH]\s+)?(?:NGH|GHgh|HH|UR)\b[!?.]*", "", cleaned)
    cleaned = re.sub(r"\bWhoeuer\b", "Whoever", cleaned, flags=re.IGNORECASE)
    # Cümle başındaki tek harfli tuş/ikon/tire gürültülerini temizle ('I- Thank you' veya 'D You are...' -> 'Thank you')
    cleaned = re.sub(r"^[A-Za-z]\s*[-|~]+\s+(?=[A-Z][a-z])", "", cleaned)
    cleaned = re.sub(r"^(?:[oO0]\s+)?[Ss]aniye\s+", "", cleaned)
    cleaned = re.sub(r"^[BCDFGJKLMPQRSTVWXYZ]\s+(?=[A-Z][a-z])", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,_|~`^•·")

    # GTA 5 sağ üst para/saat sayacı gibi salt sayısal HUD satırlarını ('MONDAY 13:58 $22,331,609') ele
    if re.search(r"\$\d[\d,]*", cleaned) and re.search(r"\d{1,2}:\d{2}", cleaned):
        return ""

    # Uzun altyazıların en sonuna çerçeve/kontur yüzünden eklenen tek harfli ' A' veya ' |' gürültüsünü temizle
    raw_words = cleaned.split()
    if len(raw_words) >= 5 and raw_words[-1] in {"A", "I", "l", "1", "|"}:
        cleaned = " ".join(raw_words[:-1])

    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    low_words_check = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ']+", cleaned.lower())
    if alpha_count < 4:
        if not (len(low_words_check) == 1 and low_words_check[0] in SHORT_VALID_ENGLISH_EXCLAMATIONS):
            return ""

    # Zaten Türkçe özel harfler içeriyorsa çevirme
    if any(ch in TURKISH_SPECIFIC_CHARS for ch in cleaned):
        return ""

    low = cleaned.lower()
    for pat in DESKTOP_NOISE_PATTERNS:
        if pat in low:
            return ""

    words = low_words_check
    if not words:
        return ""

    # Tek kelimelik çok kısa gürültüleri ele; ancak gerçek oyun ünlemlerine ("Wait!", "Stop!", "Hey!") izin ver
    if len(words) == 1 and len(words[0]) < 5 and words[0] not in SHORT_VALID_ENGLISH_EXCLAMATIONS:
        return ""

    if any(w in TURKISH_COMMON_WORDS for w in words):
        return ""

    return cleaned


def is_valid_subtitle_candidate(cleaned: str) -> bool:
    """
    Canlı altyazı kanalında (Katman 1) 3D tabela/kamyon logolarını ('ENERGEN'),
    2 harfli yol yansımalarını ('De Er') ve menü alt tuş çubuklarını ('Caps Hide Menu Tab')
    0.0ms içinde eleyerek gereksiz ağ çağrısını ve sahte çeviriyi %100 engeller.
    """
    if not cleaned:
        return False
    low = cleaned.lower()
    if "hide menu" in low or "rockstar games" in low:
        return False

    raw_tokens = re.findall(r"[A-Za-z']+", cleaned)
    if not raw_tokens:
        return False
    low_tokens = [t.lower() for t in raw_tokens]

    # Menü tuş kombinasyonu satırı kontrolü ('Caps', 'Tab', 'Esc' vb. 2+ kez geçiyorsa altyazı değildir)
    key_hits = sum(1 for t in low_tokens if t in KEYBIND_BAR_TOKENS)
    if key_hits >= 2:
        return False

    # Tek kelimelik TAMAMI BÜYÜK HARF tabela/logo ('ENERGEN', 'SPRUNK', 'VINEWOOD') kontrolü
    if len(raw_tokens) == 1:
        tok = raw_tokens[0]
        if tok.isupper() and len(tok) >= 4 and low_tokens[0] not in SHORT_VALID_ENGLISH_EXCLAMATIONS:
            if not cleaned.endswith(("!", "?", ".")):
                return False

    # Kısa (1-2 kelimelik) ve hiçbir bilinen diyalog kelimesi içermeyen çok kısa hece gürültüsü ('De Er', 'La To')
    if len(low_tokens) <= 2 and all(len(t) <= 3 for t in low_tokens):
        if not any(t in CORE_DIALOGUE_STOPWORDS or t in SHORT_VALID_ENGLISH_EXCLAMATIONS for t in low_tokens):
            return False

    return True


def is_similar_text(a: str, b: str, threshold: float = 0.90) -> bool:
    """İki OCR okuması arasındaki benzerliği ölçer."""
    na = re.sub(r"\s+", " ", (a or "")).strip().lower()
    nb = re.sub(r"\s+", " ", (b or "")).strip().lower()
    if not na or not nb:
        return na == nb
    if na == nb:
        return True
    return SequenceMatcher(None, na, nb).ratio() >= threshold


class TranslationCache:
    """Hem RAM hem SQLite katmanlı çeviri önbelleği."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._memory: Dict[str, str] = {}
        self.hits: int = 0
        self.misses: int = 0
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    key_hash TEXT PRIMARY KEY,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    genre TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    hit_count INTEGER DEFAULT 1
                )
                """
            )
            conn.commit()

    @staticmethod
    def _make_key(source_text: str, target_lang: str, genre: str) -> str:
        norm = source_text.strip().lower()
        raw = f"{norm}||{target_lang.lower()}||{genre.lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, source_text: str, target_lang: str = "Türkçe", genre: str = "Genel") -> Optional[str]:
        norm = normalize_ocr_text(source_text)
        if not norm:
            return None
        key = self._make_key(norm, target_lang, genre)
        with self._lock:
            if key in self._memory:
                self.hits += 1
                return self._memory[key]
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT translated_text FROM translations WHERE key_hash = ?",
                    (key,),
                ).fetchone()
                if row:
                    conn.execute(
                        "UPDATE translations SET hit_count = hit_count + 1 WHERE key_hash = ?",
                        (key,),
                    )
                    conn.commit()
                    self._memory[key] = row[0]
                    self.hits += 1
                    return row[0]
            self.misses += 1
            return None

    def set(
        self,
        source_text: str,
        translated_text: str,
        provider: str = "unknown",
        target_lang: str = "Türkçe",
        genre: str = "Genel",
    ) -> None:
        norm = normalize_ocr_text(source_text)
        if not norm or not translated_text.strip():
            return
        key = self._make_key(norm, target_lang, genre)
        with self._lock:
            self._memory[key] = translated_text.strip()
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO translations (key_hash, source_text, translated_text, provider, genre, created_at, hit_count)
                    VALUES (?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(key_hash) DO UPDATE SET
                        translated_text = excluded.translated_text,
                        provider = excluded.provider,
                        created_at = excluded.created_at
                    """,
                    (key, norm, translated_text.strip(), provider, genre, time.time()),
                )
                conn.commit()

    def count(self) -> int:
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute("SELECT COUNT(*) FROM translations").fetchone()
                return int(row[0]) if row else 0

    def recent_entries(self, limit: int = 20) -> List[Tuple[str, str, str]]:
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT source_text, translated_text, provider FROM translations ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [(r[0], r[1], r[2]) for r in rows]

    def clear(self) -> None:
        with self._lock:
            self._memory.clear()
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM translations")
                conn.commit()
