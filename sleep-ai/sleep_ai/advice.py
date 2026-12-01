"""Localized sleep advice generator with declarative rules (replaces CC=14 monolith)."""

from typing import Callable, Dict, List, Tuple

from sleep_ai.schemas import SleepDataInput

AWAKENINGS_LABELS: Dict[str, Dict[int, str]] = {
    "ru": {0: "норма (0–2)", 1: "нарушен (3+)"},
    "en": {0: "normal (0–2)", 1: "disturbed (3+)"},
    "kz": {0: "қалыпты (0–2)", 1: "бұзылған (3+)"},
}

MSG_PHRASES: Dict[str, Dict[str, str]] = {
    "ru": {
        "q_excellent": "Отличное качество сна! Продолжайте в том же духе.",
        "q_good": "Хорошее качество сна, есть небольшой потенциал для улучшения.",
        "q_low": "Качество сна ниже нормы.",
        "short": "💤 Вы спите {h}ч — увеличьте до 7-8ч.",
        "long": "⏰ {h}ч — немного много, оптимум 7-8ч.",
        "stress": "🧘 Высокий стресс — попробуйте технику 4-7-8 перед сном.",
        "heart": "❤️ Повышенный пульс — исключите кофеин за 6ч до сна.",
        "alcohol": "🍷 Алкоголь снижает REM-фазу на 20-30% — постарайтесь сократить.",
        "caffeine": "☕ Много кофеина — переносите последнюю чашку на до 14:00.",
        "exercise": (
            "🏃 Регулярные тренировки улучшают глубокий сон — "
            "попробуйте 3 раза в неделю."
        ),
    },
    "en": {
        "q_excellent": "Excellent sleep quality! Keep it up.",
        "q_good": "Good sleep quality, with some room for improvement.",
        "q_low": "Sleep quality is below normal.",
        "short": "💤 You sleep {h}h — aim for 7-8h.",
        "long": "⏰ {h}h is a bit much, 7-8h is optimal.",
        "stress": "🧘 High stress — try the 4-7-8 breathing technique before bed.",
        "heart": "❤️ Elevated heart rate — cut caffeine at least 6h before bed.",
        "alcohol": "🍷 Alcohol cuts REM by 20-30% — try to reduce it.",
        "caffeine": "☕ A lot of caffeine — move your last cup to before 2 PM.",
        "exercise": "🏃 Regular workouts improve deep sleep — aim for 3× per week.",
    },
    "kz": {
        "q_excellent": "Ұйқы сапасы тамаша! Осы режимде қалыңыз.",
        "q_good": "Ұйқы сапасы жақсы, бірақ жақсартуға мүмкіндік бар.",
        "q_low": "Ұйқы сапасы қалыптан төмен.",
        "short": "💤 Сіз {h} сағат ұйықтайсыз — 7-8 сағатқа дейін көтеріңіз.",
        "long": "⏰ {h} сағат — біраз көп, оңтайлысы 7-8 сағат.",
        "stress": (
            "🧘 Стресс жоғары — ұйықтар алдында 4-7-8 тыныс алу "
            "әдісін қолданыңыз."
        ),
        "heart": (
            "❤️ Жүрек соғысы жоғары — ұйықтауға 6 сағат қалғанда "
            "кофеинді тоқтатыңыз."
        ),
        "alcohol": "🍷 Алкоголь REM-фазаны 20-30%-ға қысқартады — азайтуға тырысыңыз.",
        "caffeine": "☕ Кофеин көп — соңғы кесені 14:00-ге дейін ішіңіз.",
        "exercise": (
            "🏃 Тұрақты жаттығулар терең ұйқыны жақсартады — "
            "аптасына 3 рет жасап көріңіз."
        ),
    },
}

RuleSpec = Tuple[str, Callable[[SleepDataInput], bool]]

TIP_RULES: List[RuleSpec] = [
    ("short", lambda d: d.sleepDuration < 7),
    ("long", lambda d: d.sleepDuration > 9),
    ("stress", lambda d: d.stressLevel > 6),
    ("heart", lambda d: d.heartRate > 80),
    ("alcohol", lambda d: d.alcoholIntake is not None and d.alcoholIntake > 1),
    ("caffeine", lambda d: d.caffeineIntake is not None and d.caffeineIntake > 200),
    # Bug fix vs v1.0: explicit `is not None` ensures exerciseFrequency == 0.0 triggers advice!
    ("exercise", lambda d: d.exerciseFrequency is not None and d.exerciseFrequency < 2),
]


def get_awakenings_label(language: str, category: int) -> str:
    """Return localized label for awakenings category."""
    labels = AWAKENINGS_LABELS.get(language, AWAKENINGS_LABELS["ru"])
    return labels.get(category, "неизвестно")


def _quality_tier_key(quality: float) -> str:
    if quality >= 80:
        return "q_excellent"
    if quality >= 60:
        return "q_good"
    return "q_low"


def generate_message(quality: float, data: SleepDataInput) -> str:
    """Build localized personalized sleep summary from declarative tip rules."""
    lang = (data.language or "ru").lower()
    phrases = MSG_PHRASES.get(lang, MSG_PHRASES["ru"])
    tips = [phrases[_quality_tier_key(quality)]]
    for key, predicate in TIP_RULES:
        if predicate(data):
            tips.append(phrases[key].format(h=data.sleepDuration))
    return " ".join(tips)
