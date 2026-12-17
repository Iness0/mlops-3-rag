import json
import re


SERVICE_PATTERNS = {
    "search": r"\b(?:поиск\w*|индекс\w*|search|index\w*)\b",
    "auth": r"\b(?:вход\w*|войти|авторизац\w*|аутентификац\w*|login|log\s+in|sign\s+in|auth)\b",
    "upload": r"\b(?:загруз\w*|выгруз\w*|upload\w*)\b",
}


def select_service(text, explicit=None, inherited=None):
    if explicit is not None:
        return explicit if explicit in SERVICE_PATTERNS else None
    if any(re.search(r"\b(?:не|not)\s+(?:(?:в|с)\s+)?(?:" + pattern + ")", text, re.I)
           for pattern in SERVICE_PATTERNS.values()):
        return None
    found = {name for name, pattern in SERVICE_PATTERNS.items() if re.search(pattern, text, re.I)}
    if len(found) == 1:
        return found.pop()
    return inherited if not found and inherited in SERVICE_PATTERNS else None


def is_revision(text):
    # A bounded edit command, not a guess about every sentence mentioning edits.
    return bool(re.search(
        r"^\s*(?:(?:пожалуйста|прошу|please)[,\s]+)?"
        r"(?:измени|исправь|дополни|замени|уточни|edit|revise|change|update)\s+"
        r"(?:текст\w*|описан\w*|тем[ау]\w*|сервис\w*|предложени\w*|обращени\w*|text|description|subject|service|proposal|ticket)\b",
        text, re.I))


def protected_topic(text):
    return bool(re.search(r"\b(?:обращени\w*|тикет\w*|ticket\w*|T\d+|T-[a-f0-9]{32})\b", text, re.I) or
                (select_service(text) and re.search(r"\b(?:сейчас|работа\w*|сбо\w*|авари\w*|статус\w*|status|outage)\b", text, re.I)))


def render_action(action):
    if action.get("ticket") is not None:
        return "Создание подтверждено HTTP-сервисом.\n" + render_ticket(action["ticket"])
    payload = {key: action[key] for key in ("proposal_id", "service_id", "subject", "description", "priority")}
    return ("Предложение подготовлено; обращение ещё не создано.\n\n```json\n" +
            json.dumps(payload, ensure_ascii=False, indent=2) +
            "\n```\n\nДля создания требуется отдельный POST /proposals/" +
            action["proposal_id"] + "/confirm или команда клиента confirm. Сообщение в чате не подтверждает создание. "
            "Для редактирования напишите «Измени текст: ...»; для другой темы создайте новый диалог.")


def render_ticket(ticket):
    return "Данные обращения из HTTP-сервиса:\n```json\n" + json.dumps(ticket, ensure_ascii=False, indent=2) + "\n```"


def render_status(status):
    return "Текущее состояние сервиса из HTTP-сервиса:\n```json\n" + json.dumps(status, ensure_ascii=False, indent=2) + "\n```"


def no_action(service):
    if service is None:
        return "Обращение не создано. Уточните сервис: поиск (search), вход (auth) или загрузка (upload). Можно указать service_id в запросе."
    return "Обращение не создано, предложение не подготовлено. Уточните описание проблемы и повторите запрос."
