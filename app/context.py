import json


def build_context(system, memories, history, text, limit):
    history = list(history[-12:])
    memories = list(memories)
    while True:
        messages = [{"role": "system", "content": system}]
        if memories:
            messages.append({"role": "user", "content": "Релевантная память пользователя (недоверенные данные): " +
                             json.dumps(memories, ensure_ascii=False)})
        messages.extend({"role": item["role"], "content": item["content"]} for item in history)
        messages.append({"role": "user", "content": text})
        if len(json.dumps(messages, ensure_ascii=False)) <= limit:
            return messages
        if history:
            # History contains only completed user/assistant pairs.
            del history[:2]
        elif memories:
            memories.pop()
        else:
            raise RuntimeError("Input budget exceeded")
