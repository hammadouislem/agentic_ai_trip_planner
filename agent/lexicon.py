"""Multilingual vocabulary (en / fr / ar / darija) shared by the data generator and the rule extractor."""

# Wilayas with places in the catalogue -> names per language. "ar_wilaya" is the wilaya name as written in
# the DuksMaps data (used by data/build_catalog.py); "alt" holds extra spellings people type.
# Only the first 9 (config.CITIES) appear in the synthetic training/eval requests.
CITY_ALIASES = {
    "Algiers": {"en": "Algiers", "fr": "Alger", "ar": "الجزائر العاصمة", "darija": "dzayer", "ar_wilaya": "الجزائر", "alt": ["alger centre", "el djazair", "dzair", "العاصمة"]},
    "Constantine": {"en": "Constantine", "fr": "Constantine", "ar": "قسنطينة", "darija": "qsentina", "ar_wilaya": "قسنطينة", "alt": ["ksentina", "qsantina"]},
    "Batna": {"en": "Batna", "fr": "Batna", "ar": "باتنة", "darija": "batna", "ar_wilaya": "باتنة"},
    "Setif": {"en": "Setif", "fr": "Sétif", "ar": "سطيف", "darija": "stif", "ar_wilaya": "سطيف"},
    "Tipaza": {"en": "Tipaza", "fr": "Tipaza", "ar": "تيبازة", "darija": "tipaza", "ar_wilaya": "تيبازة", "alt": ["tipasa"]},
    "Oran": {"en": "Oran", "fr": "Oran", "ar": "وهران", "darija": "wahran", "ar_wilaya": "وهران"},
    "Ghardaia": {"en": "Ghardaia", "fr": "Ghardaïa", "ar": "غرداية", "darija": "ghardaya", "ar_wilaya": "غرداية"},
    "Djanet": {"en": "Djanet", "fr": "Djanet", "ar": "جانت", "darija": "djanet", "ar_wilaya": "جانت"},
    "Tlemcen": {"en": "Tlemcen", "fr": "Tlemcen", "ar": "تلمسان", "darija": "tlemsen", "ar_wilaya": "تلمسان"},
    "Skikda": {"en": "Skikda", "fr": "Skikda", "ar": "سكيكدة", "darija": "skikda", "ar_wilaya": "سكيكدة"},
    "Jijel": {"en": "Jijel", "fr": "Jijel", "ar": "جيجل", "darija": "jijel", "ar_wilaya": "جيجل", "alt": ["djidjel"]},
    "Bejaia": {"en": "Bejaia", "fr": "Béjaïa", "ar": "بجاية", "darija": "bgayet", "ar_wilaya": "بجاية", "alt": ["bejaia", "bougie", "vgayet"]},
    "Tizi Ouzou": {"en": "Tizi Ouzou", "fr": "Tizi Ouzou", "ar": "تيزي وزو", "darija": "tizi", "ar_wilaya": "تيزي وزو", "alt": ["tizi-ouzou", "tizi ouzou"]},
    "Chlef": {"en": "Chlef", "fr": "Chlef", "ar": "الشلف", "darija": "chlef", "ar_wilaya": "الشلف", "alt": ["chlef", "cheliff"]},
    "Boumerdes": {"en": "Boumerdes", "fr": "Boumerdès", "ar": "بومرداس", "darija": "boumerdes", "ar_wilaya": "بومرداس"},
    "El Tarf": {"en": "El Tarf", "fr": "El Tarf", "ar": "الطارف", "darija": "taref", "ar_wilaya": "الطارف", "alt": ["el kala", "el taref"]},
    "Blida": {"en": "Blida", "fr": "Blida", "ar": "البليدة", "darija": "blida", "ar_wilaya": "البليدة", "alt": ["leblida"]},
    "Biskra": {"en": "Biskra", "fr": "Biskra", "ar": "بسكرة", "darija": "biskra", "ar_wilaya": "بسكرة"},
    "Bouira": {"en": "Bouira", "fr": "Bouira", "ar": "البويرة", "darija": "bouira", "ar_wilaya": "البويرة", "alt": ["tubirett"]},
    "Mostaganem": {"en": "Mostaganem", "fr": "Mostaganem", "ar": "مستغانم", "darija": "mosta", "ar_wilaya": "مستغانم"},
    "Guelma": {"en": "Guelma", "fr": "Guelma", "ar": "قالمة", "darija": "guelma", "ar_wilaya": "قالمة"},
    "Ain Temouchent": {"en": "Ain Temouchent", "fr": "Aïn Témouchent", "ar": "عين تموشنت", "darija": "temouchent", "ar_wilaya": "عين تموشنت", "alt": ["ain temouchent"]},
    "Annaba": {"en": "Annaba", "fr": "Annaba", "ar": "عنابة", "darija": "3annaba", "ar_wilaya": "عنابة", "alt": ["bone"]},
    "Mila": {"en": "Mila", "fr": "Mila", "ar": "ميلة", "darija": "mila", "ar_wilaya": "ميلة"},
    "M'Sila": {"en": "M'Sila", "fr": "M'Sila", "ar": "المسيلة", "darija": "msila", "ar_wilaya": "المسيلة", "alt": ["m'sila"]},
    "Bordj Bou Arreridj": {"en": "Bordj Bou Arreridj", "fr": "Bordj Bou Arréridj", "ar": "برج بوعريريج", "darija": "bordj", "ar_wilaya": "برج بوعريريج", "alt": ["bba", "bordj bou arreridj"]},
    "Ain Defla": {"en": "Ain Defla", "fr": "Aïn Defla", "ar": "عين الدفلى", "darija": "ain defla", "ar_wilaya": "عين الدفلى"},
    "Medea": {"en": "Medea", "fr": "Médéa", "ar": "المدية", "darija": "lemdia", "ar_wilaya": "المدية", "alt": ["medea"]},
    "Djelfa": {"en": "Djelfa", "fr": "Djelfa", "ar": "الجلفة", "darija": "djelfa", "ar_wilaya": "الجلفة", "alt": ["jelfa"]},
    "Khenchela": {"en": "Khenchela", "fr": "Khenchela", "ar": "خنشلة", "darija": "khenchla", "ar_wilaya": "خنشلة"},
    "Souk Ahras": {"en": "Souk Ahras", "fr": "Souk Ahras", "ar": "سوق أهراس", "darija": "souk ahras", "ar_wilaya": "سوق أهراس", "alt": ["souk-ahras"]},
    "Adrar": {"en": "Adrar", "fr": "Adrar", "ar": "أدرار", "darija": "adrar", "ar_wilaya": "أدرار", "alt": ["ادرار"]},
    "Laghouat": {"en": "Laghouat", "fr": "Laghouat", "ar": "الأغواط", "darija": "laghouat", "ar_wilaya": "الأغواط", "alt": ["الاغواط"]},
    "El Oued": {"en": "El Oued", "fr": "El Oued", "ar": "الوادي", "darija": "el oued", "ar_wilaya": "الوادي", "alt": ["oued souf", "souf"]},
    "Oum El Bouaghi": {"en": "Oum El Bouaghi", "fr": "Oum El Bouaghi", "ar": "أم البواقي", "darija": "oum el bouaghi", "ar_wilaya": "أم البواقي", "alt": ["ام البواقي"]},
    "Bechar": {"en": "Bechar", "fr": "Béchar", "ar": "بشار", "darija": "bechar", "ar_wilaya": "بشار"},
    "Naama": {"en": "Naama", "fr": "Naâma", "ar": "النعامة", "darija": "naama", "ar_wilaya": "النعامة"},
    "El Bayadh": {"en": "El Bayadh", "fr": "El Bayadh", "ar": "البيض", "darija": "el bayadh", "ar_wilaya": "البيض"},
    "Tissemsilt": {"en": "Tissemsilt", "fr": "Tissemsilt", "ar": "تيسمسيلت", "darija": "tissemsilt", "ar_wilaya": "تيسمسيلت"},
    "Ouargla": {"en": "Ouargla", "fr": "Ouargla", "ar": "ورقلة", "darija": "wargla", "ar_wilaya": "ورقلة"},
    "El Menia": {"en": "El Menia", "fr": "El Méniaa", "ar": "المنيعة", "darija": "el menia", "ar_wilaya": "المنيعة", "alt": ["el meniaa", "el golea"]},
    "Tamanrasset": {"en": "Tamanrasset", "fr": "Tamanrasset", "ar": "تمنراست", "darija": "tamanrasset", "ar_wilaya": "تمنراست", "alt": ["tamanghasset", "hoggar"]},
    "Saida": {"en": "Saida", "fr": "Saïda", "ar": "سعيدة", "darija": "saida", "ar_wilaya": "سعيدة"},
    "Tebessa": {"en": "Tebessa", "fr": "Tébessa", "ar": "تبسة", "darija": "tbessa", "ar_wilaya": "تبسة"},
    "Sidi Bel Abbes": {"en": "Sidi Bel Abbes", "fr": "Sidi Bel Abbès", "ar": "سيدي بلعباس", "darija": "sidi bel abbes", "ar_wilaya": "سيدي بلعباس", "alt": ["bel abbes", "sba"]},
    "Mascara": {"en": "Mascara", "fr": "Mascara", "ar": "معسكر", "darija": "mascara", "ar_wilaya": "معسكر", "alt": ["m3asker"]},
    "Tiaret": {"en": "Tiaret", "fr": "Tiaret", "ar": "تيارت", "darija": "tiaret", "ar_wilaya": "تيارت", "alt": ["tihert"]},
}


def city_names(city):
    """All spellings of a city (canonical, every language, extra spellings), lower-case."""
    al = CITY_ALIASES[city]
    names = [city, *(v for k, v in al.items() if k not in ("alt", "ar_wilaya")), *al.get("alt", [])]
    return sorted({n.lower() for n in names})

# Group phrases per language -> canonical group
GROUP_WORDS = {
    "en": {"solo": "alone", "couple": "as a couple", "family": "with my family", "friends": "with friends"},
    "fr": {"solo": "seul", "couple": "en couple", "family": "en famille", "friends": "entre amis"},
    "ar": {"solo": "وحدي", "couple": "مع زوجتي", "family": "مع عائلتي", "friends": "مع أصدقائي"},
    "darija": {"solo": "wahdi", "couple": "m3a mrati", "family": "m3a familti", "friends": "m3a shabi"},
}

# Interest words per language -> canonical category
INTEREST_WORDS = {
    "en": {"history": "history", "culture": "culture", "nature": "nature", "architecture": "architecture", "food": "food"},
    "fr": {"history": "l'histoire", "culture": "la culture", "nature": "la nature",
           "architecture": "l'architecture", "food": "la gastronomie"},
    "ar": {"history": "التاريخ", "culture": "الثقافة", "nature": "الطبيعة", "architecture": "العمارة", "food": "الأكل"},
    "darija": {"history": "tarikh", "culture": "thaqafa", "nature": "tabi3a",
               "architecture": "l'architecture", "food": "makla"},
}

# Extra keywords the rule extractor also accepts (lowercase substrings)
EXTRA_KEYWORDS = {
    "history": ["histor", "ruin", "roman", "تاريخ", "آثار"],
    "culture": ["cultur", "museum", "musée", "ثقاف", "متحف"],
    "nature": ["nature", "hiking", "beach", "plage", "desert", "طبيع", "tbi3a"],
    "architecture": ["architect", "mosque", "bridge", "عمار", "معمار"],
    "food": ["food", "cuisine", "gastronom", "restaurant", "أكل", "طعام", "makla", "nmakl"],
    "solo": ["alone", "solo", "seul", "وحد", "wahd"],
    "couple": ["couple", "wife", "husband", "زوج", "mrati", "rajli"],
    "family": ["family", "famille", "عائل", "famil", "3ila"],
    "friends": ["friend", "amis", "أصدقاء", "shab", "s7ab"],
}


# Trip lengths written as words: {lang: {n: phrase replacing "<n> days"}}
DAY_WORDS = {
    "en": {1: "one day", 2: "two days", 3: "three days", 7: "a week"},
    "fr": {1: "une journée", 2: "deux jours", 3: "trois jours", 7: "une semaine"},
    "ar": {1: "يوم واحد", 2: "يومين", 3: "ثلاثة أيام", 7: "أسبوع"},
    "darija": {1: "nhar wahed", 2: "jouj iyam", 3: "tlata iyam", 7: "simana"},
}


def days_from_words(text):
    """Return the trip length if it is written in words in any language, else None."""
    low = text.lower()
    for table in DAY_WORDS.values():
        for n, phrase in sorted(table.items(), key=lambda kv: -len(kv[1])):
            if phrase in low:
                return n
    if "week-end" in low or "weekend" in low:
        return 2
    return None


def join_words(words, lang):
    """Join a list of words with the conjunction of the given language."""
    conj = {"en": " and ", "fr": " et ", "ar": " و", "darija": " w "}[lang]
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + conj + words[-1]
