import asyncio
import json
import os
import time
import httpx

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from app import action_policy, knowledge, requests_store, telemetry
from app.contracts import RESULT_SCHEMAS, ProposalResult, SearchHit, TicketInput, result_schema
from pydantic import TypeAdapter


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4000)


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServiceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str = Field(pattern=r"^(upload|auth|search)$")


class TicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(min_length=1, max_length=100)


class ProposalArgs(EmptyArgs):
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=5000)
    priority: str = Field(default="normal", pattern=r"^(low|normal|high)$")


SCHEMAS = {
    "search_knowledge": (SearchArgs, "Search documentation for service rules and cite document ID and version."),
    "get_account": (EmptyArgs, "Get the current user's organization account and plan."),
    "get_service_status": (ServiceArgs, "Get the current status of an allowed service in the user's region."),
    "get_ticket": (TicketArgs, "Read an accessible existing support ticket."),
    "prepare_ticket": (ProposalArgs, "Prepare a support ticket proposal. The server selects the service from the user's request; do not supply service_id. This does not create a ticket."),
}


def definitions():
    return [{"type": "function", "function": {"name": name, "description": description,
             "parameters": schema.model_json_schema()}} for name, (schema, description) in SCHEMAS.items()]


def tool_contracts():
    contracts = {name: {'arguments': schema.model_json_schema(), 'result': result_schema(name)}
                 for name, (schema, _) in SCHEMAS.items()}
    contracts['create_ticket'] = {'arguments': TicketInput.model_json_schema(),
                                  'result': result_schema('create_ticket'),
                                  'confirmation': 'POST /proposals/{proposal_id}/confirm; owner-bound stored payload'}
    return contracts


async def execute_tool(name, arguments, identity, authorization, conversation_id, embeddings, config):
    if name not in SCHEMAS:
        return {"error": "Unknown tool"}
    try:
        args = SCHEMAS[name][0].model_validate_json(arguments)
    except (ValidationError, ValueError):
        return {"error": "Invalid tool arguments"}
    if name == "search_knowledge":
        model = await run_in_threadpool(embeddings.model)
        found = await run_in_threadpool(knowledge.search, args.query, identity, model, config["search_top_k"],
                                        config["tenant_score_boost"])
        return [item.model_dump() for item in TypeAdapter(list[SearchHit]).validate_python(knowledge.filter_for_model(found))]
    if name == "prepare_ticket":
        selected = config.get("_selected_service")
        if selected not in action_policy.SERVICE_PATTERNS:
            return {"error": "Service selection requires clarification", "code": "service_required"}
        result = await run_in_threadpool(requests_store.propose, identity, conversation_id,
                                        {**args.model_dump(), "service_id": selected})
        return ProposalResult.model_validate(result).model_dump()
    url = os.getenv("DOMAIN_BASE_URL", "http://domain:8001").rstrip("/")
    if name == "get_account":
        url += "/account"
    elif name == "get_service_status":
        url += f"/services/{args.service_id}"
    elif name == "get_ticket":
        from urllib.parse import quote
        url += "/tickets/" + quote(args.ticket_id, safe="")
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(url, headers={"Authorization": authorization})
            if response.status_code != 200:
                return {"error": "Domain service rejected the request", "status": response.status_code}
            try:
                result = RESULT_SCHEMAS[name].model_validate(response.json()).model_dump()
            except (ValidationError, ValueError):
                return {"error": "Invalid domain service result"}
            if name in ("get_account", "get_ticket") and result["tenant_id"] != identity["tenant_id"]:
                return {"error": "Domain service returned an inaccessible result"}
            if name == "get_ticket" and identity["role"] != "operator" and result["user_id"] != identity["user_id"]:
                return {"error": "Domain service returned an inaccessible result"}
            expected_id = args.ticket_id if name == 'get_ticket' else args.service_id if name == 'get_service_status' else None
            field = 'ticket_id' if name == 'get_ticket' else 'service_id'
            if expected_id is not None and result[field] != expected_id:
                return {'error': 'Domain service returned a different resource'}
            return result
    except httpx.HTTPError:
        return {"error": "Domain service unavailable"}


def event(kind, data):
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def open_model_stream(client, body, key, max_attempts=3):
    for attempt in range(max_attempts):
        request = client.build_request("POST", "https://openrouter.ai/api/v1/chat/completions", json=body,
                                       headers={"Authorization": f"Bearer {key}"})
        try:
            response = await client.send(request, stream=True)
        except httpx.TransportError:
            if attempt + 1 == max_attempts:
                raise RuntimeError("Model provider unavailable") from None
            await asyncio.sleep(min(2 ** attempt, 4))
            continue
        if response.status_code not in (429, 500, 502, 503, 504) or attempt + 1 == max_attempts:
            return response, attempt
        delay = response.headers.get("Retry-After", "")
        await response.aclose()
        await asyncio.sleep(min(float(delay), 5) if delay.replace(".", "", 1).isdigit() else min(2 ** attempt, 4))
    raise RuntimeError("Model provider unavailable")


async def generate(messages, identity, authorization, conversation_id, embeddings, config, parent_span):
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("OpenRouter API key is not configured")
    model = os.getenv("OPENROUTER_MODEL") or config["model"]
    if model != "openrouter/free" and not model.endswith(":free"):
        raise RuntimeError("Only free OpenRouter models are enabled")
    tool_count = 0
    repeated = {}
    tracer = trace.get_tracer(__name__)
    parent_context = trace.set_span_in_context(parent_span)
    user_text = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
    selected = config.get("_selected_service") if "_selected_service" in config else action_policy.select_service(user_text)
    config = {**config, "_selected_service": selected}
    protected = config.get("_protected_topic", False) or action_policy.protected_topic(user_text)
    results = {}
    authoritative = []

    async def invoke(name, arguments):
        nonlocal tool_count
        valid = False
        if name in SCHEMAS:
            try:
                SCHEMAS[name][0].model_validate_json(arguments)
                valid = True
            except (ValidationError, ValueError):
                pass
        if name == "get_service_status" and valid and "get_account" not in results:
            async for item in invoke("get_account", "{}"):
                yield item
        tool_count += 1
        if tool_count > config["max_tool_calls"]:
            raise RuntimeError("Tool budget exceeded")
        try:
            normalized = json.dumps(json.loads(arguments), sort_keys=True, ensure_ascii=False)
        except (ValueError, TypeError):
            normalized = arguments
        repeat_key = (name, normalized)
        repeated[repeat_key] = repeated.get(repeat_key, 0) + 1
        if repeated[repeat_key] > config["max_repeated_tool_calls"]:
            raise RuntimeError("Repeated tool call budget exceeded")
        start = time.monotonic()
        with tracer.start_as_current_span("tool." + name, context=parent_context) as tool_span:
            tool_span.set_attribute("tool.arguments", telemetry.snapshot(arguments))
            if name == "get_service_status" and valid and "error" in results.get("get_account", {}):
                result = {"error": "Account dependency unavailable", "code": "dependency_failed"}
            elif name == "get_account" and valid and "get_account" in results:
                result = results["get_account"]
                tool_span.set_attribute("tool.cache_hit", True)
            else:
                result = await execute_tool(name, arguments, identity, authorization, conversation_id, embeddings, config)
            if name == "get_service_status" and isinstance(result, dict) and "error" not in result:
                if result.get("region") != results.get("get_account", {}).get("region"):
                    result = {"error": "Service region does not match the account", "code": "region_mismatch"}
            results[name] = result
            tool_span.set_attribute("tool.result", telemetry.snapshot(result))
            tool_span.set_attribute("tool.duration_ms", (time.monotonic() - start) * 1000)
            tool_span.set_attribute("tool.error", isinstance(result, dict) and "error" in result)
            if name == "prepare_ticket" and isinstance(result, dict) and "error" not in result:
                tool_span.set_attribute("tool.selected_service", selected)
            if name == "search_knowledge" and isinstance(result, list):
                tool_span.set_attribute("retrieval.index_version", knowledge.INDEX_VERSION)
                tool_span.set_attribute("retrieval.results", json.dumps([
                    {"id": item["document_id"], "version": item["version"], "chunk": item["chunk_id"],
                     "score": item["score"], "filter_decision": item["filter_decision"]} for item in result]))
                tool_span.set_attribute("retrieval.filters", "current, tenant and role")
                tool_span.set_attribute("retrieval.tenant_score_boost", config["tenant_score_boost"])
        yield ("tool", {"name": name, "duration_ms": round((time.monotonic() - start) * 1000), "result": result})

    async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=10)) as client:
        for step in range(config["max_model_calls"]):
            if len(json.dumps(messages, ensure_ascii=False)) > config["max_input_characters"]:
                raise RuntimeError("Input budget exceeded")
            body = {"model": model, "messages": messages, "tools": definitions(), "stream": True,
                    "temperature": config["temperature"], "max_tokens": config["max_output_tokens"],
                    "reasoning": {"enabled": config.get("reasoning_enabled", False)},
                    "stream_options": {"include_usage": True}}
            if step == config["max_model_calls"] - 1:
                # Reserve the final call for an answer with existing evidence.
                body["tool_choice"] = "none"
            calls = {}
            response_content = ""
            with tracer.start_as_current_span("llm.call", context=parent_context, attributes={
                "llm.model": model, "llm.temperature": config["temperature"],
                "llm.max_output_tokens": config["max_output_tokens"], "llm.prompt_version": config["version"],
                "llm.cost.status": "not reported",
                "llm.state": "error", "llm.cost.currency": "USD",
                "llm.reasoning_enabled": config.get("reasoning_enabled", False),
            }) as llm_span:
                llm_span.set_attribute("llm.context", telemetry.snapshot(messages))
                started = time.monotonic()
                first_chunk = True
                response, retries = await open_model_stream(client, body, key, config["max_model_attempts"])
                llm_span.set_attribute("llm.retries", retries)
                try:
                    llm_span.set_attribute("http.status_code", response.status_code)
                    if response.status_code != 200:
                        raise RuntimeError(f"Model provider returned HTTP {response.status_code}")
                    stream_finished = False
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            stream_finished = True
                            break
                        chunk = json.loads(data)
                        if chunk.get("error"):
                            raise RuntimeError("Model provider reported an error")
                        if chunk.get("model"):
                            llm_span.set_attribute("llm.actual_model", str(chunk["model"]))
                        usage = chunk.get("usage") or {}
                        for key_name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            if isinstance(usage.get(key_name), int):
                                llm_span.set_attribute("llm.usage." + key_name, usage[key_name])
                        if isinstance(usage.get("cost"), (int, float)):
                            llm_span.set_attribute("llm.cost.usd", float(usage["cost"]))
                            llm_span.set_attribute("llm.cost.status", "reported")
                        choices = chunk.get("choices", [])
                        if not choices:
                            continue
                        finish_reason = choices[0].get('finish_reason')
                        if finish_reason in ('length', 'content_filter'):
                            raise RuntimeError('Model response stopped by output limit or content filter')
                        if finish_reason is not None:
                            stream_finished = True
                        delta = choices[0].get("delta") or {}
                        if first_chunk and (delta.get("content") or delta.get("tool_calls")):
                            llm_span.set_attribute("llm.ttft_ms", (time.monotonic() - started) * 1000)
                            first_chunk = False
                        content = delta.get("content") or ""
                        if content:
                            response_content += content
                            if not protected:
                                yield ("text", content)
                        for part in delta.get("tool_calls") or []:
                            item = calls.setdefault(part["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                            item["id"] += part.get("id") or ""
                            fn = part.get("function") or {}
                            item["function"]["name"] += fn.get("name") or ""
                            item["function"]["arguments"] += fn.get("arguments") or ""
                    if not stream_finished:
                        raise RuntimeError('Model stream ended before completion')
                    llm_span.set_attribute("llm.state", "completed")
                finally:
                    llm_span.set_attribute("llm.duration_ms", (time.monotonic() - started) * 1000)
                    await response.aclose()
            if not calls:
                if protected:
                    yield ("text", action_policy.no_action(selected))
                elif not response_content.strip():
                    yield ("text", "Не удалось получить подтверждённый ответ. Уточните вопрос или обратитесь в поддержку; отсутствующие сведения я не буду выдумывать.")
                return
            ordered = [calls[i] for i in sorted(calls)]
            messages.append({"role": "assistant", "content": response_content or None, "tool_calls": ordered})
            for call in ordered:
                name = call["function"]["name"]
                async for item in invoke(name, call["function"]["arguments"]):
                    yield item
                result = results[name]
                if name in ("prepare_ticket", "get_ticket", "get_service_status"):
                    if isinstance(result, dict) and "error" not in result:
                        if name == "prepare_ticket":
                            authoritative.append(action_policy.render_action(result))
                        elif name == "get_ticket":
                            authoritative.append(action_policy.render_ticket(result))
                        else:
                            authoritative.append(action_policy.render_status(result))
                    elif name == "prepare_ticket":
                        authoritative.append(action_policy.no_action(None if result.get("code") == "service_required" else selected))
                    else:
                        authoritative.append("Не удалось получить доступные подтверждённые сведения: " + str(result.get("error")))
                model_result = result
                if name == "search_knowledge" and isinstance(result, list):
                    model_result = [{key: value for key, value in item.items()
                                     if key not in ("filter_decision", "source_kind", "index_version", "score")} for item in result]
                if name == "get_service_status":
                    model_result = {"account": results.get("get_account"), "service_status": result}
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(model_result, ensure_ascii=False)})
            if authoritative:
                yield ("text", "\n\n".join(authoritative))
                return
        raise RuntimeError("Model call budget exceeded")
