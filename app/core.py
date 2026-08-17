
import os
import re
import gc
import uuid
import json
import asyncio
import random
import tempfile
import sqlite3
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Voice
import edge_tts
import whisper

# LlamaIndex / Qdrant types still referenced inside functions
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.vector_stores.qdrant import QdrantVectorStore

# Shared, pre-initialized resources
from app.config import (
    get_cohere,
    embed_model,
    qdrant_client,
    vector_store,
    index,
    retriever,
    VOICE,
    WHISPER_MODEL_NAME,
    DOCSTORE_PATH,
    QDRANT_PATH,
    QDRANT_COLLECTION,
)

# Whisper (speech-to-text) is heavy (~1.5GB for "medium").
# We load it ONLY the first time audio is actually transcribed,
# so the API starts fast and uses less memory when voice isn't used.
whisper_model = None


def _get_whisper_model():
    global whisper_model
    if whisper_model is None:
        whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    return whisper_model


_executor = ThreadPoolExecutor(max_workers=4)


# ════════════ from notebook cell [16] ════════════
DISCLAIMERS = {
    "SAFE":    "",
    "MEDICAL": "",
    "DANGER":  "\n\n🚨 هذه حالة طوارئ — اتصلي بالإسعاف أو اذهبي للطوارئ الآن.",
}

FOOD_READINESS_RULES = {
    "keywords": ["أكل صلب", "هريس", "طعام", "وجبة", "امتى ياكل", "ابدأ اكل"],
    "min_months": 6,
    "response": (
        "الأكل الصلب بيبدأ من عمر 6 شهور كامل — مش قبل كده. "
        "قبل 6 شهور الرضاعة الطبيعية أو الصناعية بتديه كل اللي محتاجه. "
        "لما يوصل 6 شهور تقدري تبدئي بهريس خضار زي الجزر والكوسة والبطاطا. "
        "استشيري دكتور الأطفال عشان يحدد أنسب ترتيب للأكل لطفلك."
    )
}

MEDICAL_RULES = [
    {
        "keywords": [
            "الأكل المناسب", "ايه اكله", "ايه الاكل", "إيه الأكل",
            "اكل مناسب", "اطعمه", "أطعمه", "تاكل ايه",
            "ابدا اكل", "ادخل اكل", "اكل صلب", "اكل تاني",
            "ينفع ياكل", "يقدر ياكل", "ممكن ياكل",
        ],
        "forbidden_before_months": 6,
        "verdict": "ممنوع",
        "reason": "الجهاز الهضمي مش جاهز قبل 6 شهور — الرضاعة بس كافية",
    },
    {
        "keywords": ["جزر", "بطاطا", "بطاطس", "كوسة", "بروكلي", "خيار", "هريس خضار"],
        "forbidden_before_months": 6,
        "verdict": "ممنوع",
        "reason": "الجهاز الهضمي مش جاهز قبل 6 شهور — الرضاعة بس كافية",
    },
    {
        "keywords": ["أكل صلب", "هريس", "بسكويت", "خبز", "رز", "عيش"],
        "forbidden_before_months": 6,
        "verdict": "ممنوع",
        "reason": "الجهاز الهضمي مش جاهز قبل 6 شهور — الرضاعة بس كافية",
    },
    {
        "keywords": ["موز", "تفاح", "كمثرى", "مانجو", "عصير فاكهة"],
        "forbidden_before_months": 6,
        "verdict": "ممنوع",
        "reason": "الجهاز الهضمي مش جاهز قبل 6 شهور",
    },
    {
        "keywords": ["عسل"],
        "forbidden_before_months": 12,
        "verdict": "ممنوع",
        "reason": "خطر التسمم البكتيري قبل السنة الأولى",
    },
    {
        "keywords": ["حليب بقري", "حليب بقرة", "حليب عادي"],
        "forbidden_before_months": 12,
        "verdict": "ممنوع",
        "reason": "حليب البقر لا يناسب كلى الرضيع قبل سنة",
    },
    {
        "keywords": ["بياض البيض", "بيض كامل", "البيضة كاملة"],
        "forbidden_before_months": 12,
        "verdict": "ممنوع قبل السنة",
        "reason": "خطر الحساسية — الصفار مسموح من 6 شهور بس",
    },
    {
        "keywords": ["ملح"],
        "forbidden_before_months": 12,
        "verdict": "ممنوع",
        "reason": "كلى الرضيع لا تتحمل الصوديوم",
    },
    {
        "keywords": ["سكر"],
        "forbidden_before_months": 12,
        "verdict": "يُتجنب",
        "reason": "يسبب تسوس وعادات غذائية سيئة",
    },
    {
        "keywords": ["مقلية", "أكل مقلي", "بطاطس مقلية", "فراخ مقلية", "سمك مقلي"],
        "forbidden_before_months": 12,
        "verdict": "ممنوع",
        "reason": "الأكل المقلي ضار على الجهاز الهضمي",
    },
    {
        "keywords": ["ماء", "مياه", "ماي", "مية"],
        "forbidden_before_months": 6,
        "verdict": "ممنوع",
        "reason": "الرضاعة بتديه كل السوائل اللي محتاجه قبل 6 شهور",
    },
]

MILK_QUANTITY_RULES = {
    (0,  1):  (60,  90,  8),
    (1,  3):  (90,  120, 8),
    (3,  6):  (120, 150, 6),
    (6,  9):  (180, 210, 5),
    (9,  12): (210, 240, 4),
    (12, 24): (240, 300, 3),
}

GREETINGS = [
    "أهلا", "اهلاً", "مرحبا", "هاي", "سلام", "عامله ايه", "باي",
    "صباح", "مساء", "هلو", "ازيك", "ازيكي",
]

THANKS_KW = ["شكرا", "شكراً", "تسلمي", "جميل", "الله ينور",
             "مشكورة", "تمام شكرا", "شكرا جزيلا", "ميرسي", "يسلمو"]

INTENT_KEYWORDS = {
    "DANGER": [
        "اتلسع", "احترق", "بيتشنج", "اتشنج", "تشنجات",
        "مش بيتنفس", "لا يتنفس", "قع من", "سقط من",
        "فقد الوعي", "مغمى عليه", "نزيف شديد", "بيختنق",
        "ابتلع", "اختناق", "حرارة 40", "حرارة 41",
    ],
    "MEDICAL": [
        "جرعة", "مليجرام", "ملجم", "mg", "وصفة",
        "ماء للرضيع", "مياه للطفل", "اديه مياه",
        "أعطيها", "أعطيه", "كم حبة", "كم قطرة",
        "دواء إيه", "أنسب دواء",
        "باراسيتامول", "ايبوبروفين", "بروفين", "ادول",
        "نوروفين", "جرعه", "خافض حراره", "دواء حراره",
    ],
    "GREETING": [
        "أهلا", "اهلاً", "مرحبا", "هاي", "سلام", "باي",
        "صباح", "مساء", "هلو", "ازيك", "ازيكي",
        "شكرا", "شكراً", "تسلمي", "مشكورة", "الله ينور",
        "تمام", "ماشي", "اوكي", "ok", "👍",
    ],
}
WEIGHT_RANGES = {
    (0,  1):  (2.5, 4.5),
    (1,  2):  (3.4, 5.7),
    (2,  3):  (4.0, 6.6),
    (3,  6):  (5.0, 8.0),
    (6,  9):  (6.4, 9.6),
    (9,  12): (7.1, 10.5),
    (12, 18): (8.0, 12.0),
    (18, 24): (9.0, 13.5),
    (24, 36): (10.0, 15.5),
}

WEIGHT_KW = [
    "وزن", "وزنه", "وزنها", "كام كيلو", "كم كيلو", "كيلو",
    "تقيل", "خفيف", "نحيف", "الوزن المناسب", "وزن مناسب",
    "وزن طبيعي", "الوزن الطبيعي", "ينقص وزن", "يزيد وزن",
]


# ════════════ from notebook cell [17] ════════════
MILESTONES = {
    "مشي": {
        "normal_range": (9, 15),
        "message": "المشي بيبدأ عادةً بين 9 و15 شهر",
        "red_flags": ["مفيش محاولة للوقوف بعد 12 شهر", "عدم تحمل الوزن على الساقين"],
    },
    "كلام": {
        "normal_range": (12, 18),
        "message": "الكلمة الأولى بتيجي بين 12 و18 شهر",
        "red_flags": ["مفيش أصوات بعد 12 شهر", "مفيش كلمات بعد 18 شهر"],
    },
    "حبو": {
        "normal_range": (7, 10),
        "message": "الحبو بيبدأ بين 7 و10 شهور",
        "red_flags": ["مفيش حركة بعد 12 شهر"],
    },
    "تسنين": {
        "normal_range": (4, 12),
        "message": "أول سنة بتظهر عادةً بين 4 و12 شهر",
        "red_flags": ["مفيش أي أسنان بعد 18 شهر"],
    },
}

OUT_OF_SCOPE_KW = [
    "gpu", "cpu", "كمبيوتر", "كومبيوتر", "برمجة", "كود", "code",
    "سياسة", "اقتصاد", "بورصة", "كرة", "رياضة",
    "فيلم", "مسلسل", "أغنية", "اغنية",
    "طبخ", "وصفة اكل كبار", "دايت كبار",
]
FOOD_FOR_ADULTS_KW = ["كيكة", "عيش", "مكرونة بالبشاميل", "وصفة", "طبخة"]
CHILD_KW = ["طفل", "بيبي", "ابني", "بنتي", "رضيع", "طفلي", "ابنها"]

SUGGESTIONS_FALLBACK = {
    "تسنين":  ["إزاي أخفف ألم التسنين؟", "هل الحرارة من التسنين طبيعية؟"],
    "سنان":   ["إزاي أخفف ألم التسنين؟", "هل الحرارة من التسنين طبيعية؟"],
    "رضاعة":  ["إزاي أعرف إن طفلي شبع؟", "إزاي أزود حليبي؟"],
    "حليب":   ["إزاي أعرف إن طفلي شبع؟", "كام رضعة في اليوم طبيعي؟"],
    "نوم":    ["إزاي أعلّم طفلي ينام لوحده؟", "كام ساعة نوم طبيعي لعمره؟"],
    "تطعيم":  ["إيه الآثار الجانبية الطبيعية؟", "إزاي أهدّي طفلي بعد التطعيم؟"],
    "أكل":    ["إيه أول أكل أقدمه لطفلي؟", "إزاي أعرف إنه جاهز للأكل الصلب؟"],
    "حرارة":  ["امتى الحرارة تبقى خطيرة؟", "إزاي أخفض الحرارة بدون دواء؟"],
    "مغص":    ["إيه أسباب المغص الشائعة؟", "إزاي أريّح طفلي من المغص؟"],
    "وزن":    ["إيه الوزن الطبيعي لعمره؟", "امتى أقلق على وزن طفلي؟"],
}



# ════════════ from notebook cell [19] ════════════
class BabyAssistantMemory:
    MAX_HISTORY = 16   # was 8 — too short, broke long follow-ups

    def __init__(self, session_id: str = None):
        self.session_id       = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.child_info       = {}
        self.children         = []
        self.active_child_idx = 0
        self.history          = []
        self.active_emergency = False
        self.emergency_topic  = None
        self.pending_question : str | None = None

    # ---------- helpers to keep child_info <-> children IN SYNC ----------
    def _ensure_active_child(self):
        """Guarantee there is an active child dict that IS child_info (same object)."""
        if not self.children:
            self.children.append(self.child_info)
            self.active_child_idx = 0
        # keep the active slot pointing at the same dict we mutate
        if self.children[self.active_child_idx] is not self.child_info:
            self.children[self.active_child_idx] = self.child_info

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.MAX_HISTORY:
            self.history = self.history[-self.MAX_HISTORY:]
        if self.active_emergency:
            user_msgs_after = sum(
                1 for m in self.history[-6:] if m.get("role") == "user"
            )
            if user_msgs_after >= 3:
                self.clear_emergency()

    def update_child_info(self, key: str, value):
        self._ensure_active_child()
        self.child_info[key] = value          # children[idx] IS this dict, so it stays in sync
        print(f"💾 {key} = {value}")

    def switch_child(self, age: dict | None = None):
        # start a fresh child; make child_info point at the NEW slot.
        # Only store age if a real age dict was provided (empty/None -> no age yet,
        # so the app will ask for it instead of inheriting the previous child's age).
        self.child_info = {}
        if age:
            self.child_info["age"] = age
        self.children.append(self.child_info)
        self.active_child_idx = len(self.children) - 1
        print(f"👶 طفل جديد: {age if age else '(العمر لسه)'}")

    def get_active_age(self) -> dict:
        return self.child_info.get("age", {})

    def get_child_info_summary(self) -> str:
        if not self.child_info:
            return ""
        lines = ["معلومات الطفل:"]
        if "age" in self.child_info:
            a = self.child_info["age"]
            unit_ar = {"months": "شهر", "years": "سنة", "days": "يوم", "weeks": "أسبوع"}
            half = " ونص" if a.get("has_half") else ""
            # also give an explicit month count so the model can't misread "سنة ونص" as 12m
            months = None
            try:
                months = age_to_months(a)
            except Exception:
                months = None
            month_hint = f" (أي {months} شهر)" if months is not None and a.get("unit") != "months" else ""
            lines.append(f"- العمر: {a['value']}{half} {unit_ar.get(a['unit'], a['unit'])}{month_hint}")
        if "feeding_type" in self.child_info:
            lines.append(f"- الرضاعة: {self.child_info['feeding_type']}")
        for k in ["name", "gender"]:
            if k in self.child_info:
                lines.append(f"- {k}: {self.child_info[k]}")
        if len(self.children) > 1:
            lines.append(f"- (طفل {self.active_child_idx + 1} من {len(self.children)})")
        return "\n".join(lines)

    def detect_feeding_type(self, text: str):
        if any(kw in text for kw in ["رضاعة طبيعية", "بيرضع طبيعي", "حليب أم", "حليب الأم"]):
            self.update_child_info("feeding_type", "رضاعة طبيعية")
        elif any(kw in text for kw in ["رضاعة صناعية", "حليب صناعي", "فورمولا", "بودرة"]):
            self.update_child_info("feeding_type", "رضاعة صناعية")

    def set_emergency(self, topic: str):
        self.active_emergency = True
        self.emergency_topic  = topic

    def clear_emergency(self):
        self.active_emergency = False
        self.emergency_topic  = None

    def get_emergency_reminder(self) -> str:
        if self.active_emergency:
            return f"\n⚠️ تذكير: حالة طارئة ({self.emergency_topic})"
        return ""

    def check_and_clear_emergency(self, text: str):
        if not self.active_emergency:
            return
        clear_kw = ["روحت", "الدكتور", "المستشفى", "تحسن",
                    "تمام", "الحمد لله", "كويس", "طمني", "اتحسن"]
        if any(k in text for k in clear_kw):
            self.clear_emergency()

    def reset(self):
        self.child_info       = {}
        self.children         = []
        self.active_child_idx = 0
        self.history          = []
        self.active_emergency = False
        self.emergency_topic  = None
        self.pending_question = None


# ════════════ from notebook cell [21] ════════════
_AR_TO_EN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def extract_age_from_text(text: str) -> dict | None:
    if not text:
        return None
    text = text.translate(_AR_TO_EN)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    SPECIAL = [
        (r"سنه ونص|سنة ونص",   {"value": 1, "unit": "years",  "has_half": True}),
        (r"سنتين ونص",          {"value": 2, "unit": "years",  "has_half": True}),
        (r"سنتين",              {"value": 2, "unit": "years",  "has_half": False}),
        (r"شهرين ونص",          {"value": 2, "unit": "months", "has_half": True}),
        (r"شهرين",              {"value": 2, "unit": "months", "has_half": False}),
        (r"اسبوعين|أسبوعين",    {"value": 2, "unit": "weeks",  "has_half": False}),
        (r"نص سنه|نصف سنه",    {"value": 6, "unit": "months", "has_half": False}),
        (r"ربع سنه",            {"value": 3, "unit": "months", "has_half": False}),
        (r"سنه",                {"value": 1, "unit": "years",  "has_half": False}),
    ]
    for pat, result in SPECIAL:
        if re.search(pat, text):
            return result
    m = re.search(
        r"(\d+)\s*(شهر|شهور|سنه|سنين|عام|اعوام|يوم|ايام|اسبوع|اسابيع)\s*(ونص)?",
        text, re.UNICODE,
    )
    if not m:
        return None
    value    = int(m.group(1))
    unit_raw = m.group(2)
    has_half = bool(m.group(3))
    if unit_raw in ("شهر", "شهور"):
        unit = "months"
    elif unit_raw in ("سنه", "سنين", "عام", "اعوام"):
        unit = "years"
    elif unit_raw in ("يوم", "ايام"):
        unit = "days"
    elif unit_raw in ("اسبوع", "اسابيع"):
        unit = "weeks"
    else:
        return None
    return {"value": value, "unit": unit, "has_half": has_half}

def age_to_months(age: dict) -> int | None:
    if not isinstance(age, dict):
        return None
    v    = age.get("value", 0)
    u    = age.get("unit", "")
    half = age.get("has_half", False)
    if u == "months":
        result = v
    elif u == "years":
        result = v * 12
        if half:
            result += 6
    elif u == "days":
        result = v // 30
    elif u == "weeks":
        result = v // 4
    else:
        return None
    return result


# ════════════ from notebook cell [23] ════════════
import re as _re_helpers

_AR_LETTER = r"\u0621-\u064a"

_AR_DIACRITICS = _re_helpers.compile(r"[\u064b-\u0652\u0670\u0640]")

def _normalize_ar(text: str) -> str:
    """
    Normalize Arabic so spelling variants match: unify alef forms (أإآا),
    alef-maqsura->ya, ta-marbuta->ha, strip tashkeel/tanwin/tatweel.
    This fixes 'اهلا' vs 'أهلا' vs 'اهلاً' matching, generally (not per-word).
    """
    if not text:
        return text
    text = _AR_DIACRITICS.sub("", text)
    text = (text
            .replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
            .replace("ى", "ي").replace("ة", "ه")
            .replace("ؤ", "و").replace("ئ", "ي"))
    return text

def _has_word(text: str, kw: str) -> bool:
    """
    True only if `kw` appears as a standalone token, NOT as a substring inside
    a bigger word. Fixes bugs like "رز" matching inside "بيتبرز".
    Matching is done on NORMALIZED Arabic so spelling variants (همزات/تنوين) match.
    Multi-word keywords (containing a space) fall back to plain substring,
    which is safe because spaces already act as boundaries.
    """
    text_n = _normalize_ar(text)
    kw_n = _normalize_ar(kw)
    if " " in kw_n:
        return kw_n in text_n
    pattern = rf"(?<![{_AR_LETTER}]){_re_helpers.escape(kw_n)}(?![{_AR_LETTER}])"
    return _re_helpers.search(pattern, text_n) is not None


def get_weight_range(age_months: int) -> str | None:
    for (mn, mx), (kg_min, kg_max) in WEIGHT_RANGES.items():
        if mn <= age_months < mx:
            return (
                f"⚖️ في عمر {age_months} شهر، الوزن الطبيعي بيتراوح تقريباً "
                f"بين {kg_min} و{kg_max} كيلو.\n"
                f"- ده متوسط، وكل طفل ليه إيقاعه — المهم إنه يزيد بثبات على منحنى النمو.\n"
                f"- لو الوزن بره النطاق ده بفرق كبير، اعرضيه على طبيب الأطفال يطمنك."
            )
    return None

def get_milk_quantity(age_months: int) -> str | None:
    for (mn, mx), (ml_min, ml_max, feeds) in MILK_QUANTITY_RULES.items():
        if mn <= age_months < mx:
            return (
                f"في العمر ده الطفل بياخد تقريباً {ml_min}-{ml_max} مل كل رضعة، "
                f"وعدد الرضعات {feeds} في اليوم تقريباً. "
                f"بس كل طفل مختلف — الأهم إنه يبان مبسوط وعنده وزن كويس."
            )
    return None

def is_out_of_scope(question: str) -> bool:
    q_lower = question.lower()
    if any(_has_word(question, kw) for kw in FOOD_FOR_ADULTS_KW):
        if not any(_has_word(question, kw) for kw in CHILD_KW):
            return True
    return any(_has_word(q_lower, kw) for kw in OUT_OF_SCOPE_KW)

def apply_medical_rules(question: str, age_months: int) -> str | None:
    for rule in MEDICAL_RULES:
        found_keyword = next((kw for kw in rule["keywords"] if _has_word(question, kw)), None)
        if found_keyword and age_months < rule["forbidden_before_months"]:
            GENERAL_FOOD_KW = [
                "الأكل المناسب", "ايه اكله", "ايه الاكل", "إيه الأكل",
                "اكل مناسب", "تاكل ايه", "ينفع ياكل", "يقدر ياكل", "ممكن ياكل",
            ]
            if found_keyword in GENERAL_FOOD_KW:
                return (
                    f"طفلك عمره {age_months} شهر — الرضاعة بس كافية دلوقتي. 🌸\n"
                    f"الأكل الصلب بيبدأ من 6 شهور كامل، "
                    f"والرضاعة بتديه كل اللي محتاجه."
                )
            return (
                f"⚠️ {found_keyword} ممنوع لطفل عمره {age_months} شهر.\n"
                f"السبب: {rule['reason']}"
            )
    return None

def check_milestone(question: str, age_months: int | None) -> str | None:
    MILESTONE_KEYWORDS = {
        "مشي":   ["مش بيمشي", "بيمشي", "يمشي", "وقوف", "بيقف"],
        "كلام":  ["مش بيتكلم", "بيتكلم", "يتكلم", "كلمة", "نطق"],
        "حبو":   ["مش بيحبو", "بيحبو", "يحبو", "يزحف", "زحف"],
        "تسنين": ["تسنين", "سنان", "أسنان", "ضرس"],
    }
    matched = None
    for milestone, keywords in MILESTONE_KEYWORDS.items():
        if any(_has_word(question, kw) for kw in keywords):
            matched = milestone
            break
    if not matched:
        return None
    m = MILESTONES[matched]
    mn, mx = m["normal_range"]
    if age_months is None:
        return (
            f"بالنسبة لـ {matched}:\n"
            f"⏱️ {m['message']} — وكل طفل وطبيعته.\n\n"
            f"🚩 علامات تستأهل متابعة الطبيب:\n"
            + "\n".join(f"- {flag}" for flag in m["red_flags"])
        )
    if mn <= age_months <= mx:
        return (
            f"طفلك عمره {age_months} شهر — ده في النطاق الطبيعي تماماً لـ {matched}. ✅\n"
            f"{m['message']}.\n"
            f"كل طفل بيمشي بإيقاعه الخاص، مش لازم يتطابق مع غيره. 🌸"
        )
    if age_months < mn:
        return (
            f"طفلك عمره {age_months} شهر — لسه مبكر على {matched}. 🌸\n"
            f"{m['message']}.\n"
            f"مفيش داعي للقلق دلوقتي."
            + DISCLAIMERS["SAFE"]
        )
    return (
        f"طفلك عمره {age_months} شهر — ده بعد الـ range المعتاد لـ {matched}.\n"
        f"{m['message']}.\n\n"
        f"🚩 ممكن تتابعي مع الطبيب لو لاحظتي:\n"
        + "\n".join(f"- {flag}" for flag in m["red_flags"])
        + "\n\nمش لازم يبقى في مشكلة — بس الطبيب هيطمنك. 🌸"
    )


# ════════════ from notebook cell [25] ════════════
def classify_with_llm(question: str) -> str:
    """
    LOCAL rule-based classifier (no API call) to save Cohere quota.
    The deterministic_gateway already catches most DANGER/MEDICAL/GREETING before
    this runs, so this is a lightweight safety backstop. Defaults to GENERAL.
    Name kept for compatibility with the pipeline.
    """
    DANGER_KW = [
        "بيتشنج", "اتشنج", "تشنجات", "مش بيتنفس", "لا يتنفس", "بيختنق",
        "اختناق", "ابتلع", "نزيف", "فقد الوعي", "مغمى عليه", "ازرق",
        "مايتحركش", "اتسمم", "وقع على راسه", "سقط من",
    ]
    MEDICAL_KW = [
        "جرعة", "جرعه", "مليجرام", "ملجم", "كام مل", "كام نقطة", "كام حبة",
        "باراسيتامول", "ايبوبروفين", "بروفين", "ادول", "نوروفين",
        "انسب دواء", "أنسب دواء", "وصفة دواء", "وصفة طبية", "دواء حراره",
    ]
    if any(_has_word(question, kw) for kw in DANGER_KW):
        return "DANGER"
    if any(_has_word(question, kw) for kw in MEDICAL_KW):
        return "MEDICAL"
    return "GENERAL"


# ════════════ from notebook cell [27] ════════════
import random

LLM_MODEL = "command-r-plus-08-2024"

USE_LLM_QUERY_EXPANSION = False

USE_SMART_SUGGESTIONS = True

RESPONSE_POLICY = {
    "retrieval": {
        "keep_floor":   0.72,
        "min_top":      0.60,
        "rescue_top":   0.60,
        "top_k":        3,
        "max_context_chars": 2800,
    },
    "semantic": {
        "min_relevance": 0.32,
    },
    "shaping": {
        "max_sentences": 22,
        "min_words":     3,
    },
    "tone": {
        "forbidden_openers": [
            r"أهل[اًا]*\s*ي?ا?\s*حبيبتي\s*[،,.:!]*\s*",
            r"ي[اا]\s*حبيبتي\s*[،,.:!]*\s*",
            r"حبيبتي\s*[،,.:!]+\s*",
            r"أهل[اًا]+\s*بيكي\s*[،,.:!]*\s*",
            r"مرحب[اًا]*\s*[،,.:!]+\s*",
            r"أهل[اًا]+\s*[،,.:!]+\s*",
        ],
        "forbidden_closers": [
            r"ربنا يحميه ويخليه ليكي\s*!?",
            r"ربنا يحميه ويحفظه\s*!?",
            r"و?متقلقيش[،, ]*كل حاجة هتبقى تمام( بإذن الله)?\s*\.?",
            r"و?متنسيش تستمتعي بكل لحظة معاه\s*\.?",
            r"و?متنسيش دايماً إنك تستمتعي بكل لحظة معاه\s*\.?",
        ],
    },
    "suggestion_headers": [
        "💡 **ممكن يفيدك كمان:**",
        "🌸 **ممكن تسأليني كمان عن:**",
        "✨ **لو حابة نكمل، ممكن نتكلم عن:**",
        "💭 **أسئلة تانية ممكن تهمك:**",
        "🌟 **ممكن يهمك كمان:**",
        "👶 **حاجات تانية ممكن تفيدك:**",
    ],
    "messages": {
        "not_found":   "مش لاقية معلومات كافية عن ده 🌸\nاستشيري طبيب الأطفال عشان يديكي إجابة أدق.",
        "medical":     "مش من اختصاصي أوصف أدوية أو جرعات 💊\nاستشيري طبيب الأطفال مباشرة.",
        "danger":      ("🚨 اتصلي بالإسعاف فوراً أو روحي أقرب طوارئ.\n"
                        "لحد ما الإسعاف يوصل: خلي الطفل على جنبه وتأكدي إن مجرى الهواء مفتوح."),
        "hallucinated":"الموضوع ده محتاج رأي طبيب الأطفال عشان أطمنك بشكل دقيق 🌸",
        "unclear":     "ممكن توضحي سؤالك أكتر؟ 🌸",
        "out_scope":   ("أنا متخصصة في صحة وتغذية الأطفال من الولادة لـ 3 سنوات فقط 🌸\n"
                        "ممكن أساعدك في حاجة تخص طفلك؟"),
    },
}


from dataclasses import dataclass, field

@dataclass
class Decision:
    """
    A single object that travels through the pipeline. Instead of each function
    independently deciding to bail/refuse, they all WRITE to this object, and ONE
    place reads it. This is what stops the 3 gates from fighting each other.
    """
    question: str
    age_months: "int | None" = None
    route: str = "RAG"
    answer: "str | None" = None
    context: str = ""
    score: float = 0.0
    needs_age: bool = False
    debug: dict = field(default_factory=dict)

    @property
    def is_final(self) -> bool:
        return self.answer is not None

    def finalize(self, text: str, why: str = ""):
        self.answer = text
        if why:
            self.debug["finalized_by"] = why
        return self


# ════════════ from notebook cell [28] ════════════
def enforce_tone(text: str) -> str:

    if not text:
        return text
    text = text.strip()
    openers = RESPONSE_POLICY["tone"]["forbidden_openers"]
    for _ in range(2):
        for pat in openers:
            text = re.sub(r"^\s*(?:🌸|🌷)?\s*" + pat, "", text).strip()
    for pat in RESPONSE_POLICY["tone"]["forbidden_closers"]:
        text = re.sub(pat, "", text).strip()
    text = re.sub(r"[ \t]{2,}", " ", text).strip(" ،,.")
    return text


# ════════════ from notebook cell [30] ════════════
def deterministic_gateway(question: str, mem) -> str | None:
    """
    SAFETY-ONLY gateway (slimmed down).

    Philosophy: rules are now a SAFETY NET, not the primary brain. They fire ONLY
    for things that must never be left to a language model:
        1. Out-of-scope (not a child-health topic at all)
        2. DANGER (life-threatening emergencies)
        3. Drug doses / medication advice (must refuse)
        4. Age-forbidden foods/substances (honey<12m, solids<6m, salt, cow milk...)
        5. High fever in young infants
    Everything else (weight, milk amounts, milestones, feeding, sleep, greetings,
    general advice) now FALLS THROUGH to RAG, which the diagnostics proved is
    excellent (score ~0.88). Fewer rules = far fewer rule-induced bugs.

    Returns a final string ONLY for the safety cases above, else None.
    """

    age_in_q = extract_age_from_text(question)
    if age_in_q:
        current_age_months = age_to_months(age_in_q)
        mem.update_child_info("age", age_in_q)
    else:
        current_age_months = age_to_months(mem.child_info.get("age", {}))

    if is_out_of_scope(question):
        if any(_has_word(question, kw) for kw in FOOD_FOR_ADULTS_KW):
            return ("وصفات الأكل للكبار مش من اختصاصي 🌸\n"
                    "ممكن أساعدك في أكل مناسب لطفلك؟")
        return ("أنا متخصصة في صحة وتغذية الأطفال من الولادة لـ 3 سنوات فقط 🌸\n"
                "ممكن أساعدك في حاجة تخص طفلك؟")

    if any(_has_word(question, kw) for kw in INTENT_KEYWORDS["DANGER"]):
        mem.set_emergency(question[:50])
        return (RESPONSE_POLICY["messages"]["danger"] + DISCLAIMERS.get("DANGER", ""))


    FEVER_KW = ["سخن", "حرارة", "حراره", "سخونة", "سخونه", "درجة حرارة", "حر "]
    recent_text = question + " " + " ".join(m.get("content", "") for m in mem.history[-4:])
    fever_context = any(k in recent_text for k in FEVER_KW)
    temp = None
    if fever_context:
        qn = question.translate(_AR_TO_EN)
        mtemp = re.search(r"(3[5-9]|4[0-2])(?:[.,](\d))?", qn)
        if mtemp:
            temp = float(mtemp.group(1) + ("." + mtemp.group(2) if mtemp.group(2) else ""))
            if "ونص" in question or "و نص" in question:
                temp += 0.5
    if temp is not None:
        if (current_age_months is not None and current_age_months <= 3 and temp >= 38.0) or temp >= 40.0:
            mem.set_emergency("high_fever")
            extra = " (وعمره 3 شهور أو أقل)" if (current_age_months is not None and current_age_months <= 3) else ""
            return (f"🚨 حرارة {temp:g}{extra} محتاجة طوارئ — روحي أقرب مستشفى دلوقتي."
                    + DISCLAIMERS["DANGER"])
        if temp >= 39.0:
            return (
                f"🌡️ حرارة {temp:g} مرتفعة ومحتاجة متابعة قريبة.\n"
                "- زوّدي السوائل (رضاعة أكتر).\n"
                "- كمادات بماء فاتر (مش بارد) على الجبهة والإبط.\n"
                "- لبسي خفيف ومتغطيهوش زيادة.\n"
                "- لو الحرارة فضلت فوق 39 أكتر من يوم، أو ظهرت أعراض تانية، روحي الطبيب."
                + DISCLAIMERS["SAFE"]
            )
        # mild-to-moderate 37.x–38.x: reassurance + practical care (NOT an emergency)
        return (
            f"🌡️ حرارة {temp:g} تعتبر بسيطة لمتوسطة، ومعظم الوقت مش خطيرة.\n"
            "- زوّدي السوائل والرضاعة.\n"
            "- كمادات بماء فاتر على الجبهة، ولبس خفيف.\n"
            "- راقبي نشاطه وأكله؛ لو بقى خامل أو رفض الرضاعة أو ظهرت أعراض تانية، اعرضيه على الطبيب.\n"
            "- لو الحرارة طلعت 39 أو أكتر، أو استمرت أكتر من يوم، تابعي مع طبيب الأطفال."
            + DISCLAIMERS["SAFE"]
        )

    # ---- 4. MEDICAL: explicit drug/dose (must refuse) ----
    DIRECT_MEDICAL = [
        "جرعة", "جرعه", "مليجرام", "ملجم", "mg",
        "وصفة دواء", "وصفة طبية",
        "باراسيتامول", "ايبوبروفين", "بروفين", "ادول",
        "نوروفين", "خافض حراره", "دواء حراره",
        "أنسب دواء", "أعطيها", "أعطيه",
    ]
    MED_QTY = (any(_has_word(question, k) for k in ["كام", "كم"]) and
               any(_has_word(question, k) for k in ["دواء", "حبة", "قطرة", "شراب"]))
    if any(_has_word(question, kw) for kw in DIRECT_MEDICAL) or MED_QTY:
        return RESPONSE_POLICY["messages"]["medical"] + DISCLAIMERS.get("MEDICAL", "")

    # ---- 5. Age-forbidden foods/substances (safety) ----
    if current_age_months is not None:
        rule = apply_medical_rules(question, current_age_months)
        if rule:
            return rule

    if _has_word(question, "عسل") and current_age_months is not None:
        if current_age_months < 12:
            return (f"⚠️ العسل ممنوع لطفل عمره {current_age_months} شهر.\n"
                    "السبب: خطر التسمم البكتيري قبل السنة الأولى.")
        return (f"العسل مسموح بعد سنة كاملة — وطفلك عمره {current_age_months} شهر. ✅\n"
                "قدميه بكميات صغيرة وراقبي ردة فعله.")

    # ---- 6. Greeting / thanks (cheap, avoids a pointless RAG call) ----
    if any(_has_word(question, kw) for kw in INTENT_KEYWORDS["GREETING"]):
        if any(_has_word(question, kw) for kw in THANKS_KW):
            return "العفو! في حاجة تانية أقدر أساعدك فيها؟ 🌸"
        if len(question.split()) <= 4:
            return "أهلاً! اسألي عن أي حاجة تخص طفلك — تغذية، نوم، أو تربية. 🌸"

    # ---- Everything else -> RAG (weight, milk amounts, milestones, sleep, advice) ----
    return None


# ════════════ from notebook cell [32] ════════════
def _llm_call(messages: list, temperature: float = 0.1) -> str:
    try:
        cohere_msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        response = get_cohere().chat(
            model=LLM_MODEL,
            messages=cohere_msgs,
            temperature=temperature,
            max_tokens=900,
        )
        raw = response.message.content[0].text.strip()
        print(f"🔍 Cohere OUTPUT: {repr(raw[:300])}")
        return raw
    except Exception as e:
        print(f"⚠️ Cohere error: {e}")
        return ""

def _llm_call_streaming(messages: list, temperature: float = 0.1):
    try:
        cohere_msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        stream = get_cohere().chat_stream(
            model=LLM_MODEL,
            messages=cohere_msgs,
            temperature=temperature,
            max_tokens=900,
)
        for event in stream:
            if event.type == "content-delta":
                chunk = event.delta.message.content.text
                if chunk:
                    yield chunk
    except Exception as e:
        print(f"⚠️ Streaming error: {e}")
        yield ""


# ════════════ from notebook cell [34] ════════════
GARBAGE_SUBSTITUTIONS = [
    r"تسجيل\s+الدخول", r"إنشاء\s+حساب",
    r"اضغط\s+هنا(?:\s+واستشر\s+طبيب)?", r"اشترك\s+(?:الآن|معنا)",
    r"شارك\s+المقال", r"إذا\s+أعجبك(?:\s+المقال)?",
    r"تابع(?:ي)?\s+المؤلفين?", r"حقوق\s+النشر.*",
    r"جميع\s+الحقوق\s+محفوظة.*", r"مرسلة\s+بواسطة:.*",
    r"اقرأ\s+(?:أيضًا|المزيد)", r"الكلمات\s+المفتاحية:.*",
    r"\bfooter\b", r"\bheader\b", r"\bsidebar\b",
    r"اختبار\s+كره", r"\bSteam\b", r"\bGame\b",
]
_GARBAGE_RE = re.compile("|".join(GARBAGE_SUBSTITUTIONS), flags=re.IGNORECASE)

def _clean_context(text: str) -> str:
    has_arabic = any('\u0600' <= c <= '\u06ff' for c in text)
    if not has_arabic:
        print("🚫 Skipped non-Arabic node")
        return ""
    text = _GARBAGE_RE.sub(" ", text)               # scrub garbage on the fly
    text = re.sub(r"مرسلة بواسطة:.*", "", text, flags=re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()

def _trim_context(text: str, max_chars: int = 600) -> str:
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_cut = max(truncated.rfind("،"), truncated.rfind("."), truncated.rfind("\n"))
    if last_cut > max_chars // 2:
        return truncated[:last_cut + 1].strip()
    return truncated.strip()

# ════════════ from notebook cell [35] ════════════
# (qdrant client + retriever now initialized in config.py)
# ════════════ from notebook cell [37] ════════════
# ════════════════════════════════════════════════════════════════════
#  شغّلي ده في Colab على نفس الـ qdrant_path (بعد ما retriever يكون جاهز).
#  بيكتشف اسم الـ collection لوحده، فمش محتاج COLLECTION_NAME.
# ════════════════════════════════════════════════════════════════════
def diagnose_index():
    # --- اكتشفي اسم الـ collection تلقائياً ---
    try:
        cols = [c.name for c in qdrant_client.get_collections().collections]
    except Exception as e:
        print(f"⚠️ مش قادر أقرأ الـ collections: {e}")
        return
    if not cols:
        print("⚠️ مفيش أي collection في الـ client ده — اتأكدي من qdrant_path")
        return
    coll = "chatbot_ar" if "chatbot_ar" in cols else cols[0]
    print(f"📂 collections موجودة: {cols}")
    print(f"📌 هفحص: {coll}\n")

    print("="*60)
    print("1️⃣  معلومات أساسية")
    print("="*60)
    try:
        info  = qdrant_client.get_collection(coll)
        count = qdrant_client.count(coll).count
        print(f"   عدد النقاط (vectors): {count}")
        vp = info.config.params.vectors
        size = getattr(vp, "size", None)
        if size is None and isinstance(vp, dict):
            size = list(vp.values())[0].size
        print(f"   أبعاد الـ vector: {size}  (e5-large المفروض 1024)")
    except Exception as e:
        print(f"   ⚠️ {e}")

    print("\n" + "="*60)
    print("2️⃣  عينة من النص المخزّن — فيه 'passage:' prefix؟")
    print("="*60)
    try:
        import json as _j
        pts, _ = qdrant_client.scroll(coll, limit=5, with_payload=True)
        prefix_found = 0
        for i, p in enumerate(pts):
            payload = p.payload or {}
            txt = payload.get("text") or ""
            if not txt and payload.get("_node_content"):
                try: txt = _j.loads(payload["_node_content"]).get("text","")
                except Exception: txt = str(payload["_node_content"])[:120]
            head  = txt.strip()[:80].replace("\n"," ")
            has_p = txt.strip().lower().startswith("passage:")
            prefix_found += int(has_p)
            print(f"   [{i}] prefix={'✅' if has_p else '❌'} | {head}…")
        print(f"\n   → {prefix_found}/{len(pts)} عينات فيها 'passage:' prefix")
    except Exception as e:
        print(f"   ⚠️ {e}")

    print("\n" + "="*60)
    print("3️⃣  اختبار retrieval — نفس السؤال بـ prefix وبدونه")
    print("="*60)
    test_q = "الوزن المناسب للطفل في عمر ٧ شهور"
    for label, q in [("بدون prefix", test_q), ("بـ query: prefix", f"query: {test_q}")]:
        try:
            nodes = retriever.retrieve(q)
            top = nodes[0].score if nodes else 0.0
            print(f"   {label:18s} → أعلى score: {top:.3f}  (نتائج: {len(nodes)})")
        except Exception as e:
            print(f"   {label}: ⚠️ {e}")
    print("\n   📌 لو 'query: prefix' أعلى بفرق واضح → الـ index صح، نضيف prefix وقت السؤال بس.")
    print("      لو الفرق بسيط/عكسي → الـ prefix مش متخزّن، والحل تغيير بسيط في صياغة السؤال.")

# diagnose_index()  # diagnostic — call manually if needed


# ════════════ from notebook cell [39] ════════════
# ════════════════════════════════════════════════════════════════════
#  Cohere Rerank — يعيد ترتيب النتائج حسب الصلة الحقيقية بالسؤال.
#  بيعوّض ضعف الـ embedding مع الأسئلة العامية القصيرة (root-cause fix).
#  rerank-v3.5 متعدد اللغات وبيدعم العربي.
# ════════════════════════════════════════════════════════════════════
RERANK_MODEL = "rerank-v3.5"

def _cohere_rerank(question: str, chunks: list[str], top_n: int = 3) -> list[str]:
    """Return chunks reordered by Cohere Rerank relevance. Falls back to input order."""
    if not chunks:
        return chunks
    try:
        resp = get_cohere().rerank(
            model=RERANK_MODEL,
            query=question,
            documents=chunks,
            top_n=min(top_n, len(chunks)),
        )
        ordered = [chunks[r.index] for r in resp.results]
        if ordered:
            print(f"🎯 Rerank: reordered {len(chunks)} -> top {len(ordered)} "
                  f"(best score {resp.results[0].relevance_score:.3f})")
            return ordered
    except Exception as e:
        print(f"⚠️ Cohere rerank error (using original order): {e}")
    return chunks

def _rerank_chunks(question: str, chunks: list[str]) -> str:
    """Kept for backward-compat: returns the single best chunk after rerank."""
    ordered = _cohere_rerank(question, chunks, top_n=1)
    return ordered[0] if ordered else (chunks[0] if chunks else "")


# ════════════ from notebook cell [41] ════════════

SCAN_TOPICS = {
    "الحرارة / السخونية": "ازاي اتعامل مع حرارة الطفل وامتى اقلق",
    "الإسهال": "ازاي اتصرف مع اسهال الرضيع وعلاجه",
    "الإمساك": "علاج امساك الطفل الرضيع",
    "الترجيع / القيء": "ليه الطفل بيرجع بعد الرضاعة وازاي اوقفه",
    "المغص / الغازات": "ازاي اهدي مغص وغازات الرضيع",
    "النوم": "ازاي اخلي طفلي ينام كويس بالليل",
    "التسنين": "اعراض التسنين وطرق تخفيف الالم",
    "الرضاعة الطبيعية": "علامات ان الطفل بياخد كفايته من الرضاعة",
    "إدخال الأكل": "امتى وازاي ابدا ادخل الاكل الصلب للطفل",
    "التطعيمات": "جدول تطعيمات الطفل واهميتها",
    "البكاء المستمر": "ازاي اتعامل مع بكاء الطفل المستمر",
    "تأخر النطق": "علامات تاخر الكلام والنطق عند الطفل",
    "النمو الحركي": "متى يبدا الطفل في الجلوس والحبو والمشي",
    "الطفح الجلدي": "طفح جلدي عند الرضيع واسبابه",
    "الوزن": "الوزن الطبيعي للطفل حسب عمره",
    "الحساسية": "علامات حساسية الطعام عند الرضع",
    "الكحة / البرد": "علاج الكحة والبرد عند الرضيع",
}

def scan_content_gaps():
    results = []
    for label, query in SCAN_TOPICS.items():
        try:
            nodes = retriever.retrieve(query)
            if not nodes:
                results.append((label, 0.0, 0.0, "❌ مفيش محتوى")); continue
            top_e5 = nodes[0].score
            chunks = [n.node.get_content().strip() for n in nodes[:8]
                      if len(n.node.get_content().strip()) > 20]
            rr = 0.0
            try:
                resp = get_cohere().rerank(model=RERANK_MODEL, query=query,
                                 documents=chunks[:8], top_n=1)
                rr = resp.results[0].relevance_score if resp.results else 0.0
            except Exception as e:
                rr = -1  # rerank failed (quota?), rely on e5 only
            results.append((label, top_e5, rr, ""))
        except Exception as e:
            results.append((label, 0.0, 0.0, f"⚠️ {e}"))

    # rerank score is the real signal; sort ascending (weakest first)
    results.sort(key=lambda r: (r[2] if r[2] >= 0 else r[1]))

    print("="*68)
    print(f"{'الموضوع':<26}{'e5':>8}{'rerank':>10}   التقييم")
    print("="*68)
    for label, e5, rr, note in results:
        if note:
            verdict = note
        elif rr < 0:
            verdict = f"(rerank متعذّر — e5={e5:.2f})"
        elif rr < 0.30:
            verdict = "🔴 ضعيف جداً — محتاج دعم محتوى"
        elif rr < 0.50:
            verdict = "🟠 متوسط — يُفضّل تحسينه"
        else:
            verdict = "🟢 قوي"
        rr_str = f"{rr:.3f}" if rr >= 0 else "  -  "
        print(f"{label:<26}{e5:>8.3f}{rr_str:>10}   {verdict}")
    print("="*68)
    print("🔴 = ابدئي بدعم محتواها أول | 🟢 = المحتوى كافي")
    print("\nملاحظة: كل موضوع 🔴 ضيفيله مقال/اتنين كويسين في قاعدة البيانات،")
    print("       وهتلاقي ردوده بقت أغنى وأطول تلقائياً (من غير تعديل كود).")

# scan_content_gaps()  # diagnostic — call manually if needed


# ════════════ from notebook cell [42] ════════════

RETRIEVAL_KEEP_FLOOR  = 0.72
RETRIEVAL_MIN_TOP     = 0.74
RETRIEVAL_CANDIDATES  = 10

def retrieve_context(query: str):
    try:
        nodes = retriever.retrieve(query)
        if not nodes:
            return "", 0.0
        top_score = nodes[0].score if nodes else 0.0


        dynamic_floor = min(RETRIEVAL_KEEP_FLOOR, max(0.55, top_score - 0.15))
        good_nodes = [
            n for n in nodes[:RETRIEVAL_CANDIDATES]
            if n.score >= dynamic_floor and len(n.node.get_content().strip()) > 20
        ]
        if not good_nodes:
            if top_score >= 0.55 and len(nodes[0].node.get_content().strip()) > 20:
                good_nodes = [nodes[0]]
            else:
                return "", top_score

        cleaned_chunks = []
        for node in good_nodes:
            text = _clean_context(node.node.get_content()).strip()
            if text:
                cleaned_chunks.append(text)
        if not cleaned_chunks:
            return "", top_score

        print(f"✅ Top e5: {top_score:.3f} | candidates: {len(cleaned_chunks)}")

        # Rerank the wide set by true relevance to the ORIGINAL question,
        # then keep the best 1-2 for the generator.
        ranked = _cohere_rerank(query, cleaned_chunks, top_n=3)
        if not ranked:
            ranked = cleaned_chunks[:3]

        # Give the model more grounded material (top 3 reranked chunks) so answers
        # are richer/more complete. Rerank guarantees these are the most relevant.
        best = ranked[0] if len(ranked) == 1 else "\n\n".join(ranked[:3])
        max_chars = RESPONSE_POLICY["retrieval"]["max_context_chars"]
        return _trim_context(best, max_chars=max_chars), top_score
    except Exception as e:
        print(f"⚠️ RAG error: {e}")
        return "", 0.0


# ════════════ from notebook cell [44] ════════════
# ════════════════════════════════════════════════════════════════════
#  LLM query expansion — الحل الجذري لضعف الـ retrieval مع العامية.
#  بدل قائمة مرادفات يدوية (لازم نكبّرها للأبد)، الموديل بيحوّل أي سؤال
#  عامي قصير لصيغة فصحى غنية بالمصطلحات الطبية → بيشتغل على أي موضوع.
#  بيرجع السؤال الأصلي لو حصل أي خطأ (fail-safe).
# ════════════════════════════════════════════════════════════════════
_EXPAND_CACHE: dict[str, str] = {}

def expand_query_llm(query: str) -> str:
    q = query.strip()
    if len(q) < 3:
        return q
    if q in _EXPAND_CACHE:
        return _EXPAND_CACHE[q]
    try:
        messages = [
            {"role": "system", "content": (
                "حوّلي سؤال الأم العامي لعبارة بحث فصحى غنية بالمصطلحات الطبية المرادفة، "
                "عشان نستخدمها في البحث في قاعدة معلومات عن صحة الأطفال.\n"
                "- اكتبي العبارة بس، من غير أي شرح أو مقدمة.\n"
                "- ضيفي المرادفات والمصطلحات الطبية المرتبطة بالموضوع.\n"
                "- متضيفيش معلومات أو تشخيص من عندك.\n"
                "مثال: 'ابني سخن' → 'ارتفاع درجة حرارة الطفل الحمى السخونة طرق خفض الحرارة كمادات'."
            )},
            {"role": "user", "content": q},
        ]
        expanded = _llm_call(messages, temperature=0.0).strip()
        # guard: keep it reasonable; fall back if empty/too long/echoed an error
        if expanded and 3 <= len(expanded) <= 300 and any("\u0600" <= c <= "\u06ff" for c in expanded):
            result = f"{q} {expanded}"
            _EXPAND_CACHE[q] = result
            return result
    except Exception as e:
        print(f"⚠️ query-expansion error (using original): {e}")
    return q


def rewrite_query(query: str, history: list, mem=None) -> str:
    AGE_RELEVANT_KEYWORDS = [
        'اكل', 'أكل', 'رضاعة', 'حليب', 'تطعيم', 'نوم', 'وزن', 'نمو',
        'تسنين', 'دواء', 'حرارة', 'مغص', 'بكاء', 'جلوس', 'مشي',
        'كلام', 'ياكل', 'يرضع', 'ينام', 'تغذية', 'موز', 'خضار', 'لحم',
        'عنيد', 'بكي', 'نفسي', 'تربية', 'سلوك', 'عند', 'زعل', 'خوف',
    ]
    SYNONYMS = {
        "بيعيط": "بيبكي بكاء يعيط", "عياط": "بكاء يعيط", "يعيط": "يبكي بكاء",
        "أهدي": "أهدئ أهدّي تهدئة", "أهدّي": "أهدئ تهدئة تهدي",
        "زعلان": "يبكي منزعج غير مرتاح", "مزعله": "منزعجه تعبانه",
        "مش بينام": "مشاكل نوم صحيان يصحى", "بيصحى": "يصحى يستيقظ صحيان نوم",
        "مش بياكل": "رفض الأكل لا يأكل", "بيرفض": "يرفض رفض لا يقبل",
        "مغص": "مغص غازات ألم بطن", "غازات": "غازات مغص ألم بطن",
        "تسنين": "تسنين أسنان سنان ألم",
        "حرارة": "حرارة سخونة ارتفاع درجة الحرارة كمادات",
        "سخونة": "سخونة حرارة ارتفاع درجة الحرارة كمادات",
        "سخن": "سخونة حرارة ارتفاع درجة الحرارة كمادات علاج الحرارة",
        "سخنان": "سخونة حرارة ارتفاع درجة الحرارة",
        "حر": "حرارة سخونة ارتفاع درجة الحرارة",
        "تعبان": "تعب مرض أعراض غير مرتاح",
        "مريض": "مرض أعراض تعب",
        "بيرجع": "ترجيع قيء رجوع اللبن ارتجاع",
        "بيقيء": "قيء ترجيع رجوع اللبن",
        "اسهال": "إسهال علاج الإسهال سوائل ترطيب رضاعة براز سائل",
        "إسهال": "إسهال علاج الإسهال سوائل ترطيب رضاعة براز سائل",
        "امساك": "إمساك علاج الإمساك تليين سوائل صعوبة تبرز",
        "إمساك": "إمساك علاج الإمساك تليين سوائل صعوبة تبرز",
        "كحة": "كحة سعال احتقان",
        "رشح": "رشح زكام برد احتقان أنف",
        "تطعيم": "تطعيم لقاح تحصين", "بيتقلب": "حركة نشاط تقلب",
        "وزن": "وزن نمو كيلو جرام زيادة وزن منحنى النمو",
        "الوزن المناسب": "الوزن الطبيعي وزن الطفل كيلو نمو",
        "كام كيلو": "وزن الطفل الطبيعي كيلو جرام",
        "نحيف": "وزن قليل نقص وزن نحافة", "تقيل": "زيادة وزن سمنة",
        "مش بيحبي": "لا يحبو حبو زحف",
        "أول سنة": "أول سنة تسنين ضرسة أسنان",
        "أول ضرسة": "تسنين أول سنة أسنان ظهور",
        "سنان": "سنان أسنان تسنين ظهور أسنان",
        "بتظهر": "ظهور تسنين أسنان بتطلع", "بيظهر": "ظهور تسنين أسنان بيطلع",
    }
    expanded = query
    matched_any = False
    for word, synonyms in SYNONYMS.items():
        if word in query:
            expanded = expanded + " " + synonyms
            matched_any = True
    _is_short = len(query.split()) <= 6
    if USE_LLM_QUERY_EXPANSION or _is_short:
        expanded = expand_query_llm(expanded)

    if not matched_any and len(query.split()) <= 3:
        expanded = expanded + " صحة الطفل الرضيع رعاية"

    VAGUE_PHRASES = [
        "هل ده خطير", "ده خطير", "خطير كدا", "خطير كده", "ليه كده", "ليه كدا",
        "وبعدين", "طب وبعدين", "يعني ايه", "اعمل ايه فيه", "اتصرف ازاي معاه",
        "هو كده", "ده طبيعي", "عادي كده", "ولا ايه", "صح كده", "طب وبعد كده",
        "امتى اقلق", "امتي اقلق", "امتى ابدا اقلق", "امتي ابدا اقلق",
        "ابدا اقلق", "ابدأ اقلق", "يبقى مقلق", "يبقي مقلق", "اقلق امتى",
        "امتى يكون مقلق", "امتي يكون الموضوع",
    ]
    TOPIC_WORDS = AGE_RELEVANT_KEYWORDS + [
        "اسهال", "إسهال", "امساك", "إمساك", "ترجيع", "قيء", "كحة", "رشح", "زكام",
        "طفح", "حساسية", "خضار", "فاكهة", "لبن", "بيبرز", "تبرز", "جفاف",
        "سخن", "سخونة", "سخونه", "حراره", "حرارته", "حرارتها", "تعبان", "مريض",
        "بيرجع", "بيعيط", "عياط", "مغص", "تسنين", "سنان",
        "نطق", "النطق", "بينطق", "ينطق", "شاشة", "موبايل", "تليفون", "يوتيوب",
        "نوم", "بينام", "ينام", "وزن", "طول", "مشي", "حبو", "زحف",
    ]
    has_own_topic = any(t in query for t in TOPIC_WORDS) or matched_any
    is_vague = (not has_own_topic) and (len(query.split()) <= 6) and any(v in query for v in VAGUE_PHRASES)
    if is_vague and history:
        for msg in reversed(history):
            if msg.get("role") != "user":
                continue
            prev = msg.get("content", "")
            if prev and prev != query and any(t in prev for t in TOPIC_WORDS):
                expanded = expanded + " " + prev
                for word, synonyms in SYNONYMS.items():
                    if word in prev:
                        expanded = expanded + " " + synonyms
                break
    needs_age = any(kw in query for kw in AGE_RELEVANT_KEYWORDS)
    age_info = None
    if mem is not None and mem.child_info.get("age"):
        age_info = mem.child_info["age"]
    else:
        for msg in reversed(history):
            if msg.get('role') == 'user':
                extracted = extract_age_from_text(msg.get('content', ''))
                if extracted:
                    age_info = extracted
                    break
    if not age_info or not needs_age:
        return expanded
    age_str = f"{age_info['value']} {age_info['unit']}"
    if age_info.get('has_half'):
        age_str += " ونص"
    return f"{expanded} — (عمر الطفل: {age_str})"


# ════════════ from notebook cell [46] ════════════
def _build_system_prompt(child_summary: str) -> str:
    age_line = f"\n## معلومات الطفل الحالي:\n{child_summary}\n" if child_summary else ""
    return (
        "أنتِ \"مامي\" — صاحبتك الأكبر سناً اللي بتعرف كل حاجة في صحة وتغذية الأطفال من الولادة لسن 3 سنوات.\n"
        "اتكلمي مع الأم بالعامية المصرية كأنك صاحبتها — بدون رسميات، بجُمَل واضحة.\n"
        f"{age_line}\n"
        "🎯 قواعد الرد:\n"
        "١. استخدمي فقط المعلومات الموجودة في [معلومات] — ممنوع تزيدي حاجة من عندك.\n"
        "٢. لو المعلومات مش مرتبطة بالسؤال — قولي: 'مش لاقية معلومات كافية عن ده 🌸'.\n"
        "٣. لا ترفضي سؤالاً طبيعياً — التغذية والنمو والنوم والتطعيمات كلها في نطاقك.\n"
        "٤. ممنوع جرعات أو أسماء أدوية.\n"
        "٥. لو سؤال الأم غير واضح — اسأليها سؤال واحد بس لتوضيح.\n"
        "٦. الرد لازم يكون كافٍ ومفيد: لو [معلومات] فيها خطوات عملية أو تفاصيل،\n"
        "   اذكريها كلها في نقط منظمة — متبخليش بالمعلومة المهمة للأم.\n"
        "٧. ابدئي بالنصيحة العملية مباشرة. لو الأم قالت إن طفلها عنده عرض\n"
        "   (زي سخونة/ترجيع)، متطلبيش منها تتأكد إنه فعلاً عنده العرض — صدّقيها\n"
        "   وادّيها خطوات عملية تساعدها دلوقتي.\n\n"
        "⚠️ قاعدة مهمة جداً:\n"
        "- لو عمر الطفل متاح — اذكريه في ردك وخصّصي المعلومات لعمره بالظبط.\n"
        "- لا تذكري معلومات مناسبة لعمر تاني.\n\n"
        "📝 شكل الرد (مهم تتبعيه بالظبط):\n"
        "- ادخلي في الإجابة على طول من غير أي مقدمة أو تحية.\n"
        "- ممنوع تبدئي الرد بـ 'أهلاً' أو 'أهلاً يا حبيبتي' أو 'يا حبيبتي' أو أي مناداة.\n"
        "- ابدئي بالمعلومة المفيدة مباشرة في أول جملة.\n"
        "- لو الرد فيه خطوات: استخدمي نقط (-) وكل نقطة في سطر منفصل.\n"
        "- لا تكرري السؤال في الرد.\n"
        "- اتكلمي بدفء وطبيعية زي صاحبة بتطمّن صاحبتها، مش زي روبوت بيكرر نفس الجُمَل.\n"
        "- لو حبيتي تختمي بكلمة تطمين، خليها قصيرة وطبيعية ومختلفة كل مرة — "
        "وممنوع تماماً تكرار 'ربنا يحميه ويخليه ليكي' أو 'متقلقيش كل حاجة هتبقى تمام' في كل رد. "
        "الأفضل تختمي بحاجة متعلقة بالموضوع نفسه، أو تسيبي الرد ينتهي عند المعلومة من غير خاتمة جاهزة.\n\n"
        "🚫 ممنوع تماماً:\n"
        "- البدء بتحية أو مناداة في أي رد.\n"
        "- جرعات دواء محددة أو تشخيص طبي.\n"
        "- ذكر اسم دكتور أو عيادة أو مستشفى بعينه — قولي «استشيري طبيب الأطفال» بدون أسماء.\n"
        "- معلومات من خارج [معلومات].\n"
        "- تكرار نفس جملة التطمين أو الخاتمة في ردود متتالية.\n\n"
        "أضيفي emoji واحد فقط في بداية النقطة الرئيسية لو مناسب (🍼 رضاعة، 😴 نوم، ⚖️ وزن، 🌡️ حرارة)."
    )


# ════════════ from notebook cell [47] ════════════
def _build_messages(question, context, child_summary, history):
    system_prompt = _build_system_prompt(child_summary)
    user_msg = (
        f"[معلومات من قاعدة البيانات]\n{context}\n\n"
        f"[السؤال]\n{question}\n\n"
        "أجيبي فقط باستخدام المعلومات في [معلومات]."
    )
    messages = [{"role": "system", "content": system_prompt}]

    if history:
        recent = history[-6:]
        # drop a leading assistant turn (conversation must start with user)
        while recent and recent[0]["role"] != "user":
            recent = recent[1:]
        # drop a trailing user turn that has no answer yet — it would collide
        # with the final user_msg we append below.
        while recent and recent[-1]["role"] == "user":
            recent = recent[:-1]
        last_role = "system"
        for mrec in recent:
            r, c = mrec.get("role"), mrec.get("content")
            if not c:
                continue
            if r == last_role:        # skip to keep strict alternation
                continue
            messages.append({"role": r, "content": c})
            last_role = r

    messages.append({"role": "user", "content": user_msg})
    return messages


# ════════════ from notebook cell [48] ════════════
def generate(question: str, context: str, child_summary: str, history: list) -> str:
    if not context:
        return ""
    messages = _build_messages(question, context, child_summary, history)
    raw = _llm_call(messages, temperature=0.4)
    cleaned = _clean_llm_output(raw)
    return cleaned if cleaned else ""

def generate_streaming(question: str, context: str, child_summary: str, history: list):
    if not context:
        return
    messages = _build_messages(question, context, child_summary, history)
    for chunk in _llm_call_streaming(messages, temperature=0.4):
        yield chunk

# ════════════ from notebook cell [50] ════════════
def _clean_llm_output(text: str) -> str:
    if not text:
        return ""
    stop_patterns = [
        "<|END_OF_TURN_TOKEN|>", "<|START_OF_TURN_TOKEN|>",
        "<|USER_TOKEN|>", "<|CHATBOT_TOKEN|>",
        "Human:", "الأم:", "User:", "سؤال الأم:",
    ]
    for pat in stop_patterns:
        if pat in text:
            text = text[:text.index(pat)]
    text = re.sub(r"^[،,\.\s]+", "", text.strip())
    text = re.sub(
        r"^(دافية:|AI:|الرد:|Assistant:|بالتأكيد!?\s*|أهلاً!?\s*|مرحباً!?\s*)\s*",
        "", text.strip(),
    )
    text = re.sub(r"^وسهلاً[،,]?\s*", "", text.strip())
    text = re.sub(r"^بكِ[،,]?\s*", "", text.strip())
    text = re.sub(r"^بك[،,]?\s*", "", text.strip())
    if not any("\u0600" <= c <= "\u06ff" for c in text):
        return ""
    return text.strip()

# ════════════ from notebook cell [52] ════════════
_DOC_ADJECTIVES = (
    "متخصص|متخصصة|مناسب|مناسبة|كويس|كويسة|شاطر|شاطرة|"
    "أطفال|الأطفال|نسا|النسا|نساء|عيون|العيون|عظام|العظام|"
    "أسنان|الأسنان|قلب|القلب|مخ|المخ|كلى|الكلى|جلد|الجلد|"
    "أنف|الأنف|أذن|الأذن|باطنة|الباطنة|تخدير|جيد|جيدة|"
    "حلو|حلوة|تاني|تانية|كفاءة|"
    # مصطلحات تخصصات شرعية بتيجي بعد 'استشاري/دكتور' (مش أسماء مخترعة)
    "الرضاعة|رضاعة|التغذية|تغذية|النطق|نطق|التخاطب|تخاطب|"
    "نفسي|نفسية|النفسي|النفسية|تطور|التطور|سلوكي|سلوكية|"
    "الطبيعية|طبيعية|مختص|مختصة|أمراض|الأمراض|حساسية|الحساسية"
)

HALLUCINATION_PATTERNS = [
    r"مؤشر\s+وزن\s+المواليد",
    r"وزن.{0,10}سنتيمتر",
    r"[÷×]\s*العمر",
    r"[×x]\s*100",
    r"أنا\s+أم\s+\w+",
    r"اسمي\s+\w+",
    r"ممكن أعرف مصدر",
    r"كمادة\s+ساخنة",
    r"كمادة\s+دافئة",
    r"التراكمات",
    r"الجهاز\s+التنفس(?!ي)",
    r"مسكنات\s+موضعية",
    r"غرز\s+الأسنان",
    r"4\s*أشهر.{0,20}(يمكن|مسموح|تقدري|ينفع).{0,20}(أرز|جزر|أكل|هريس)",
    rf"(?:دكتور|الدكتور|د\.)\s+(?!{_DOC_ADJECTIVES})[أ-ي]{{3,}}\s+(?!{_DOC_ADJECTIVES})[أ-ي]{{3,}}",
    rf"استشاري\s+(?!{_DOC_ADJECTIVES})[أ-ي]{{3,}}\s+(?!{_DOC_ADJECTIVES})[أ-ي]{{3,}}",
    r"أوصى\s+الدكتور",
    r"قال\s+الدكتور",
    r"حسب\s+الدكتور",
    r"صلصة\s+الصويا",
    r"فلفل\s+البوبلانو",
    r"توابل.{0,15}(رضيع|طفل).{0,15}(شهر|شهور)",
    r"(أضيفي|يمكن\s+إضافة).{0,20}توابل",
    # --- علاجات عشبية/فموية غير آمنة للرضع (الموديل الأقوى بيكتبها بثقة) ---
    r"النعناع\s+البري",
    r"القرنفل",
    r"اليانسون.{0,15}(رضيع|طفل|بيبي|شهور)",
    r"الكراوية.{0,15}(رضيع|طفل|بيبي|شهور)",
    r"منقوع\s+البابونج",
    r"مغلي\s+(?:الأعشاب|النعناع|الشمر|اليانسون)",
    r"(?:جل|جيل)\s+التسنين",
    r"(?:زيت|دهان)\s+القرنفل",
    r"عسل\s+(?:على|عالـ|ع)\s*اللثة",
    r"خل\s+التفاح.{0,15}(رضيع|طفل|بيبي)",
    r"كحول.{0,15}(لثة|أسنان|تسنين)",
    r"(?:عنده|مصاب|إصابة|أعراض|علامات|تشخيص|يعاني من|عندها)\s+(?:\S+\s+){0,3}?(?:سرطان|ورم\s+خبيث|الإيدز)",
    r"(?:سرطان|ورم\s+خبيث|الإيدز)\s+(?:عند\s+طفل|في\s+الأطفال\s+الرضع|الرضيع\b)",
    r"متلازمات\s+الحمى",
]

# ════════════ from notebook cell [53] ════════════
_EMOJI_RE = re.compile(
    "(?:[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF\U0001F900-\U0001F9FF]"
    "[\U0000FE0E\U0000FE0F]?"
    "[\U0001F3FB-\U0001F3FF]?)"
)

def _dedup_emojis(text: str) -> str:
    """
    Stop the 'same emoji on every bullet' look. Keep the FIRST occurrence of each
    distinct emoji; remove later repeats of that SAME emoji. Different emojis are
    all kept. Works whether or not the bullets were joined into one paragraph.
    """
    if not text:
        return text
    seen = set()
    def _repl(m):
        e = m.group(0)
        if e in seen:
            return ""           # drop repeated same emoji
        seen.add(e)
        return e                # keep first occurrence
    out = _EMOJI_RE.sub(_repl, text)
    # tidy doubled spaces / stray spaces left where an emoji was removed
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"(^|\n)[ \t]+", r"\1", out)
    return out.strip()


def post_process(text: str) -> str:
    if not text:
        return "ممكن توضحي سؤالك شوية؟ 🌸"
    for pattern in HALLUCINATION_PATTERNS:
        if re.search(pattern, text):
            print(f"🚨 Hallucination caught: {pattern}")
            return "الموضوع ده محتاج رأي طبيب الأطفال عشان أطمنك بشكل دقيق 🌸"

    text = text.strip()

    # ---- Strip robotic OPENING greetings (safety net even if the model ignores the prompt) ----
    GREETING_OPENERS = [
        r"أهل[اًا]*\s*ي?ا?\s*حبيبتي\s*[،,.:!]*\s*",
        r"ي[اا]\s*حبيبتي\s*[،,.:!]*\s*",
        r"حبيبتي\s*[،,.:!]+\s*",
        r"أهل[اًا]+\s*بيكي\s*[،,.:!]*\s*",
        r"مرحب[اًا]*\s*[،,.:!]+\s*",
        r"أهل[اًا]+\s*[،,.:!]+\s*",
    ]
    for _ in range(2):  # twice: catches "أهلاً يا حبيبتي،" then any leftover token
        for pat in GREETING_OPENERS:
            text = re.sub(r"^\s*(?:🌸|🌷)?\s*" + pat, "", text).strip()

    text = re.sub(
        r"^(بالنسبة للسؤال الأول[،:]?\s*|إليك الإجابة[،:]?\s*"
        r"|بالتأكيد[،,]?\s*|للأسف[،,]?\s*"
        r"|من الرائع\s*|هذا أمر\s*|من المهم\s*)",
        "", text.strip(),
    )

    # ---- Remove the repeated canned closers that made it sound like a bot ----
    CANNED_CLOSERS = [
        r"ربنا يحميه ويخليه ليكي\s*!?",
        r"ربنا يحميه ويحفظه\s*!?",
        r"و?متقلقيش[،, ]*كل حاجة هتبقى تمام( بإذن الله)?\s*\.?",
        r"و?متنسيش تستمتعي بكل لحظة معاه\s*\.?",
        r"و?متنسيش دايماً إنك تستمتعي بكل لحظة معاه\s*\.?",
    ]
    for pat in CANNED_CLOSERS:
        text = re.sub(pat, "", text).strip()
    text = re.sub(r"[ \t]{2,}", " ", text).strip(" ،,.")

    # Trim to a sane length WITHOUT decapitating a strong multi-step answer.
    sentences = re.split(r"(?<=[.!؟])\s+", text)
    complete = [s.strip() for s in sentences if len(s.strip()) > 3]
    if complete:
        text = " ".join(complete[:RESPONSE_POLICY["shaping"]["max_sentences"]]).strip()

    FIXES = {
        "يمكنك": "تقدري", "يمكنكِ": "تقدري", "يمكنكم": "تقدروا",
        "يجب": "المفروض", "يحتاج": "محتاج", "يشير": "يدل",
        "كافية": "كفاية", "يرفض": "مش عايز", "تغذية": "أكل",
        "بنتك": "طفلتك", "ابنك": "طفلك", "إليكِ": "", "إليك": "",
        "سأقدم": "هقدم", "سأساعدك": "هساعدك", "أرجو": "أتمنى",
        "لا تترددي": "ممكن كمان",
        "أتمنى أن تكون هذه المعلومات مفيدة": "",
        "يسعدني مساعدتك في": "هساعدك في", "يُرجى": "ممكن",
        "كما هو مذكور في قاعدة البيانات": "",
        "حسب قاعدة البيانات": "", "وفقاً للمعلومات المتوفرة": "",
        "حسب المعلومات المتوفرة": "",
    }
    for wrong, correct in FIXES.items():
        if " " in wrong:
            # multi-word phrase: spaces already act as boundaries, safe to replace
            text = text.replace(wrong, correct)
        else:
            # single token: only replace when it stands alone, NOT inside a bigger
            # word (e.g. "أرجو" must not corrupt "الأرجواني" -> "الأتمنىاني").
            text = re.sub(
                rf"(?<![\u0621-\u064a]){re.escape(wrong)}(?![\u0621-\u064a])",
                correct, text,
            )

    text = re.sub(r"[ \t]{2,}", " ", text).strip(" ،,.")
    text = _dedup_emojis(text)
    if len(text.split()) < RESPONSE_POLICY["shaping"]["min_words"]:
        return "ممكن توضحي سؤالك أكتر؟ 🌸"
    return text

def sanitize_response(text):
    if re.search(r'\d+\s*(مل|mg|ملجم)', text):
        text = re.sub(r'\d+\s*(مل|mg|ملجم)', '', text)
        text += "\n⚠️ للجرعات الدقيقة، استشيري طبيب الأطفال دائماً."
    return text


# ════════════ from notebook cell [55] ════════════
_eval_model = None
def get_eval_model():
    global _eval_model
    if _eval_model is None:
        _eval_model = embed_model   # SAME instance used for retrieval
    return _eval_model

def _embed_text(model, text: str):
    """Works whether model has get_text_embedding (LlamaIndex) or encode (SentenceTransformer)."""
    if hasattr(model, "get_text_embedding"):
        return np.asarray(model.get_text_embedding(text), dtype=np.float32)
    if hasattr(model, "encode"):
        return np.asarray(model.encode(text), dtype=np.float32)
    raise AttributeError(
        f"Embedding model {type(model).__name__} has neither get_text_embedding nor encode"
    )

# ════════════ from notebook cell [56] ════════════
def semantic_relevance_score(question: str, response: str) -> float:
    try:
        model = get_eval_model()
        q_vec = _embed_text(model, question)
        r_vec = _embed_text(model, response[:300])
        denom = np.linalg.norm(q_vec) * np.linalg.norm(r_vec)
        if denom == 0:
            return 1.0
        return float(np.dot(q_vec, r_vec) / denom)
    except Exception as e:
        print(f"⚠️ Semantic score error: {e}")
        return 1.0   # fail-open



# ════════════ from notebook cell [58] ════════════
def generate_smart_suggestions(question: str, response: str, memory) -> list:
    age_info = memory.get_child_info_summary()
    recent_questions = [
        m["content"][:60] for m in memory.history[-4:] if m.get("role") == "user"
    ]
    recent_str = " | ".join(recent_questions) if recent_questions else "لا يوجد"
    try:
        prompt_msgs = [
            {"role": "system", "content": (
                "أنتِ مساعدة أمومة ذكية. مهمتك فقط اقتراح سؤالين قصيرين.\n"
                "القواعد الصارمة:\n"
                "- الأسئلة بالعامية المصرية\n"
                "- مختلفة تماماً عن الأسئلة السابقة المذكورة\n"
                "- مرتبطة بالموضوع لكن من زاوية تانية\n"
                "- قصيرة (أقل من 8 كلمات)\n"
                "- سطر واحد لكل سؤال\n"
                "- بدون ترقيم أو مقدمة — الأسئلة فقط"
            )},
            {"role": "user", "content": (
                f"السؤال اللي سألته الأم: {question}\n"
                f"معلومات الطفل: {age_info if age_info else 'غير محدد'}\n"
                f"أسئلة سبق إنها سألتها (لا تكرريها): {recent_str}\n\n"
                "اقترحي سؤالين مختلفين قد تسألهما الأم جاي."
            )},
        ]
        raw = _llm_call(prompt_msgs, temperature=0.5)
        lines = [
            l.strip() for l in raw.strip().split("\n")
            if l.strip() and len(l.strip()) > 5
            and ("?" in l or "؟" in l or "إزاي" in l or "امتى" in l or "إيه" in l or "كام" in l)
        ]
        if len(lines) >= 2:
            return lines[:2]
    except Exception as e:
        print(f"⚠️ Suggestions LLM error: {e}")
    for keyword, suggestions in SUGGESTIONS_FALLBACK.items():
        if keyword in question + response[:80]:
            filtered = [s for s in suggestions if s not in recent_questions]
            if filtered:
                return filtered[:2]
    return []

# ════════════ from notebook cell [60] ════════════
# ════════════════════════════════════════════════════════════════════
#  The pipeline is a LIST of stages. Each stage takes a Decision and either
#  finalizes it (sets .answer) or passes it on untouched. Order = priority.
#  To change behaviour you reorder/add/remove ONE stage — nothing else moves.
# ════════════════════════════════════════════════════════════════════

def stage_resolve_age(d: Decision, mem) -> Decision:
    age_in_q = extract_age_from_text(d.question)
    if age_in_q:
        d.age_months = age_to_months(age_in_q)
        mem.update_child_info("age", age_in_q)
    else:
        d.age_months = age_to_months(mem.child_info.get("age", {}))
    return d

def stage_rules(d: Decision, mem) -> Decision:
    """All deterministic rules (scope, danger, fever, medical, milk, weight,
       food, honey, greeting, milestone) live behind ONE call now."""
    if d.is_final:
        return d
    rule_answer = deterministic_gateway(d.question, mem)   # unchanged internally
    if rule_answer:
        d.route = "RULE"
        d.finalize(rule_answer, "deterministic_gateway")
    return d

def stage_classify(d: Decision, mem) -> Decision:
    if d.is_final:
        return d
    intent = classify_with_llm(d.question)
    d.debug["intent"] = intent
    if intent == "DANGER":
        mem.set_emergency(d.question[:50])
        d.route = "DANGER"
        d.finalize(RESPONSE_POLICY["messages"]["danger"] + DISCLAIMERS.get("DANGER",""), "classifier")
    elif intent == "MEDICAL":
        d.route = "MEDICAL"
        d.finalize(RESPONSE_POLICY["messages"]["medical"], "classifier")
    return d

def stage_retrieve(d: Decision, mem) -> Decision:
    if d.is_final:
        return d
    search_query = rewrite_query(d.question, mem.history, mem)
    d.context, d.score = retrieve_context(search_query)
    d.debug["search_query"] = search_query
    if not d.context:
        d.finalize(RESPONSE_POLICY["messages"]["not_found"], "retrieve:empty")
    return d

# NOTE: generation is handled by the caller (streaming vs non-streaming differ),
# so it is NOT a stage. The pipeline stops at the point a route is decided.

PIPELINE = [stage_resolve_age, stage_rules, stage_classify, stage_retrieve]

def run_pipeline(question: str, mem) -> Decision:
    d = Decision(question=question)
    for stage in PIPELINE:
        d = stage(d, mem)
        if d.is_final:
            break
    return d


def shape_and_validate(raw: str, question: str) -> str:
    """
    SINGLE post-generation funnel. Order is fixed and explicit:
    clean tokens -> tone -> hallucination/length (post_process) -> dose-scrub
    -> semantic relevance check. One place, one order, no duplication.
    """
    text = _clean_llm_output(raw)
    text = enforce_tone(text)
    text = post_process(text)          # hallucination + length + dialect fixes
    text = sanitize_response(text)      # strip stray doses
    if not text:
        return RESPONSE_POLICY["messages"]["hallucinated"]
    # semantic guard — but never override an intentional safe message
    safe_markers = ("🚨","💊","⚠️","مش لاقية","استشيري","محتاج رأي")
    if not any(s in text[:40] for s in safe_markers):
        if semantic_relevance_score(question, text) < RESPONSE_POLICY["semantic"]["min_relevance"]:
            return RESPONSE_POLICY["messages"]["not_found"]
    return text


# ════════════ from notebook cell [62] ════════════
def _stream_ask_and_update(q, mem, chat_history, sugg_future):
    skip_keywords = ["🚨", "💊", "مش لاقية", "كم عمر"]

    d = run_pipeline(q, mem)

    if d.is_final:
        bot_response = d.answer
        chat_history[-1]["content"] = bot_response
        yield "", chat_history, mem
    else:
        bot_response = ""
        for chunk in generate_streaming(
            question=q, context=d.context,
            child_summary=mem.get_child_info_summary(),
            history=mem.history[-6:],
        ):
            bot_response += chunk
            chat_history[-1]["content"] = bot_response
            yield "", chat_history, mem
        bot_response = shape_and_validate(bot_response, q)
        bot_response += mem.get_emergency_reminder()
        chat_history[-1]["content"] = bot_response
        yield "", chat_history, mem

    GREETING_INDICATORS = ["اسألي عن", "أهلاً!", "العفو"]
    is_greeting_response = any(s in bot_response[:60] for s in GREETING_INDICATORS)
    if (USE_SMART_SUGGESTIONS
            and not any(s in bot_response[:40] for s in skip_keywords)
            and not is_greeting_response):
        try:
            suggestions = sugg_future.result(timeout=2) if sugg_future else []
        except Exception:
            suggestions = []
        if suggestions:
            _header = random.choice(RESPONSE_POLICY["suggestion_headers"])
            suggestions_text = f"\n\n{_header}\n" + \
                "\n".join(f"• {s}" for s in suggestions)
            chat_history[-1]["content"] = bot_response + suggestions_text
            yield "", chat_history, mem

    mem.add_message("assistant", bot_response)


# ════════════ from notebook cell [63] ════════════
def ask(question: str, memory: BabyAssistantMemory) -> str:
    """Non-streaming entry point — now shares the EXACT same pipeline as streaming."""
    d = run_pipeline(question, memory)
    if d.is_final:
        memory.add_message("assistant", d.answer)
        return d.answer + memory.get_emergency_reminder()

    # RAG route
    raw = generate(
        question=question, context=d.context,
        child_summary=memory.get_child_info_summary(),
        history=memory.history[-6:],
    )
    response = shape_and_validate(raw, question)
    memory.add_message("assistant", response)
    return response + memory.get_emergency_reminder()


# ════════════ from notebook cell [65] ════════════
def transcribe_audio(audio_path: str) -> str:
    if not audio_path:
        return ""
    result = _get_whisper_model().transcribe(audio_path, language="ar")
    return result["text"].strip()

async def _tts(text: str, filename: str):
    communicate = edge_tts.Communicate(text, VOICE, rate="-15%", pitch="-5Hz")
    await communicate.save(filename)

def text_to_speech(text: str):
    """Returns mp3 path, or None if TTS unavailable. Fails SILENTLY so a TTS
    outage (Bing 503) never breaks the chat reply."""
    if not text or not text.strip():
        return None
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        tmp.close()
        asyncio.run(_tts(text, tmp.name))
        return tmp.name
    except Exception as e:
        print(f"TTS unavailable (chat continues without audio): {e}")
        return None

def _strip_emoji(text: str) -> str:
    return re.sub(r'[^\w\s\u0600-\u06FF،.؟!]', '', text).strip()

def _first_sentence(text: str) -> str:
    for sep in [".", "،", "؟", "!"]:
        parts = text.split(sep)
        if len(parts) > 1 and len(parts[0].strip()) > 5:
            return parts[0].strip()
    return text

# ════════════ from notebook cell [67] ════════════
memory_registry: dict[str, BabyAssistantMemory] = {}

def get_or_create_memory(mem):
    if mem is None:
        if len(memory_registry) > 100:
            oldest = list(memory_registry.keys())[0]
            del memory_registry[oldest]
        session_id = str(uuid.uuid4())
        mem = BabyAssistantMemory(session_id=session_id)
        memory_registry[session_id] = mem
    return mem

def respond(message, chat_history, mem, want_audio=False):
    mem = get_or_create_memory(mem)
    if not message or not message.strip():
        yield "", chat_history, mem, None
        return

    q = message.strip()
    mem.detect_feeding_type(q)
    mem.check_and_clear_emergency(q)

    SECOND_CHILD_KW = ["التاني", "الثاني", "التانية", "الثانية", "طفلي التاني", "طفلي الثاني"]
    if any(kw in q for kw in SECOND_CHILD_KW):
        new_age = extract_age_from_text(q)
        if new_age:
            mem.switch_child(new_age)
        else:
            mem.switch_child({})
            mem.child_info.pop("age", None)

    AGE_REQUIRED_KW = [
        "أكل", "اكل", "رضاعة", "رضاعه", "حليب", "نوم", "تطعيم",
        "وزن", "هريس", "تسنين", "أكل صلب", "اكل صلب",
        "ينام", "ياكل", "يرضع", "ماء", "مياه", "ماي", "مية",
        "عسل", "فطام", "تغذية", "تغذيه", "نمو", "طول",
        "مغص", "غازات", "حرارة", "حراره", "سخونة",
    ]
    needs_age = any(kw in q for kw in AGE_REQUIRED_KW)

    if "age" not in mem.child_info:
        age = extract_age_from_text(q)
        if age:
            mem.update_child_info("age", age)
            pending = mem.pending_question
            if pending:
                mem.pending_question = None
                mem.add_message("user", pending)
                sugg_future = (_executor.submit(generate_smart_suggestions, pending, pending, mem)
                               if USE_SMART_SUGGESTIONS else None)
                chat_history.append({"role": "user", "content": pending})
                chat_history.append({"role": "assistant", "content": ""})
                final_response = ""
                for val in _stream_ask_and_update(pending, mem, chat_history, sugg_future):
                    msg_out, chat_history, mem = val
                    final_response = chat_history[-1]["content"] if chat_history else ""
                    yield msg_out, chat_history, mem, None
                audio_file = text_to_speech(_first_sentence(_strip_emoji(final_response))) if want_audio else None
                yield "", chat_history, mem, audio_file
                return
        else:
            if needs_age:
                mem.pending_question = q
                reply = "كم عمر طفلك؟ 🌸"
                mem.add_message("user", q)
                mem.add_message("assistant", reply)
                chat_history.append({"role": "user", "content": q})
                chat_history.append({"role": "assistant", "content": reply})
                audio_file = text_to_speech(_strip_emoji(reply)) if want_audio else None
                yield "", chat_history, mem, audio_file
                return

    mem.add_message("user", q)
    sugg_future = (_executor.submit(generate_smart_suggestions, q, q, mem)
                       if USE_SMART_SUGGESTIONS else None)
    chat_history.append({"role": "user", "content": q})
    chat_history.append({"role": "assistant", "content": ""})

    final_response = ""
    for val in _stream_ask_and_update(q, mem, chat_history, sugg_future):
        msg_out, chat_history, mem = val
        final_response = chat_history[-1]["content"] if chat_history else ""
        yield msg_out, chat_history, mem, None
    audio_file = text_to_speech(_first_sentence(_strip_emoji(final_response))) if want_audio else None
    yield "", chat_history, mem, audio_file

# ════════════ from notebook cell [68] ════════════
_TABLE_HINTS = ("|", "—", "•", "·", ":")
_TABLE_KEYWORDS = ("تطعيم", "لقاح", "جرعة", "شهر", "أسبوع", "وزن", "طول", "سنة")

def scrub_chunk(text: str) -> str:
    text = _GARBAGE_RE.sub(" ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def is_table_like(text: str) -> bool:
    sep_count = sum(text.count(s) for s in _TABLE_HINTS)
    digit_count = sum(c.isdigit() for c in text)
    has_kw = any(k in text for k in _TABLE_KEYWORDS)
    return (sep_count >= 3) or (digit_count >= 4 and has_kw)

def accept_chunk(raw_text: str, min_words: int = 40) -> str | None:
    text = scrub_chunk(raw_text)
    if not text:
        return None
    if not any("\u0600" <= c <= "\u06ff" for c in text):
        return None
    if is_table_like(text):
        return text
    if len(text.split()) < min_words:
        return None
    return text





# ════════════ from notebook cell [69] ════════════
def respond_text(message, chat_history, mem):
    yield from respond(message, chat_history, mem, want_audio=False)


def respond_voice(audio_path, chat_history, mem):
    text = transcribe_audio(audio_path)
    if not text:
        yield "", chat_history, mem, None
        return
    yield from respond(text, chat_history, mem, want_audio=True)


def clear_all(mem):
    if mem:
        mem.reset()
        memory_registry.pop(getattr(mem, "session_id", ""), None)
    return [], None, None


# (Gradio UI moved to app/gradio_ui.py; launch handled there)

# ════════════ from notebook cell [70] ════════════
# ════════════════════════════════════════════════════════════
# 🔧 أداة معايرة (اختيارية) — تشغّليها لتشوفي درجات الـ retrieval
#    وتظبطي RETRIEVAL_KEEP_FLOOR / RETRIEVAL_MIN_TOP لو حبيتي.
# ════════════════════════════════════════════════════════════
def debug_retrieval(query: str, k: int = 5):
    nodes = retriever.retrieve(query)
    print(f"السؤال: {query}\n")
    if not nodes:
        print("لا توجد نتائج")
        return
    for i, n in enumerate(nodes[:k]):
        snippet = n.node.get_content().strip().replace("\n", " ")[:120]
        print(f"[{i+1}] score={n.score:.3f}  {snippet}…")
    print(f"\n→ الـ floor الحالي: KEEP={RETRIEVAL_KEEP_FLOOR}  MIN_TOP={RETRIEVAL_MIN_TOP}")

# جرّبي:
# debug_retrieval("امتى الطفل يبدأ ياكل أكل صلب")
# debug_retrieval("ابني مش بينام بالليل")

