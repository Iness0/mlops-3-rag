import asyncio
import json
import os
import time

import httpx
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from app import knowledge, requests_store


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


class ProposalArgs(ServiceArgs):
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=5000)
    priority: str = Field(default="normal", pattern=r"^(low|normal|high)$")


SCHEMAS = {
    "search_knowledge": (SearchArgs, "Search documentation for service rules and cite document ID and version."),
    "get_account": (EmptyArgs, "Get the current user's organization account and plan."),
    "get_service_status": (ServiceArgs, "Get the current status of an allowed service in the user's region."),
    "get_ticket": (TicketArgs, "Read an accessible existing support ticket."),
    "prepare_ticket": (ProposalArgs, "Prepare a support ticket proposal. This does not create a ticket."),
}


def definitions():
    return [{"type": "function", "function": {"name": name, "description": description,
             "parameters": schema.model_json_schema()}} for name, (schema, description) in SCHEMAS.items()]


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
        return knowledge.filter_for_model(found)
    if name == "prepare_ticket":
        return await run_in_threadpool(requests_store.propose, identity, conversation_id, args.model_dump())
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
            return response.json()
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
    async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=10)) as client:
        for _ in range(config["max_model_calls"]):
            if len(json.dumps(messages, ensure_ascii=False)) > config["max_input_characters"]:
                raise RuntimeError("Input budget exceeded")
            body = {"model": model, "messages": messages, "tools": definitions(), "stream": True,
                    "temperature": config["temperature"], "max_tokens": config["max_output_tokens"],
                    "stream_options": {"include_usage": True}}
            calls = {}
            response_content = ""
            with tracer.start_as_current_span("llm.call", context=parent_context, attributes={
                "llm.model": model, "llm.temperature": config["temperature"],
                "llm.max_output_tokens": config["max_output_tokens"], "llm.prompt_version": config["version"],
                "llm.cost.status": "not reported",
            }) as llm_span:
                started = time.monotonic()
                first_chunk = True
                response, retries = await open_model_stream(client, body, key, config["max_model_attempts"])
                llm_span.set_attribute("llm.retries", retries)
                try:
                    llm_span.set_attribute("http.status_code", response.status_code)
                    if response.status_code != 200:
                        raise RuntimeError(f"Model provider returned HTTP {response.status_code}")
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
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
                        delta = choices[0].get("delta") or {}
                        if first_chunk and (delta.get("content") or delta.get("tool_calls")):
                            llm_span.set_attribute("llm.ttft_ms", (time.monotonic() - started) * 1000)
                            first_chunk = False
                        content = delta.get("content") or ""
                        if content:
                            response_content += content
                            yield ("text", content)
                        for part in delta.get("tool_calls") or []:
                            item = calls.setdefault(part["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                            item["id"] += part.get("id") or ""
                            fn = part.get("function") or {}
                            item["function"]["name"] += fn.get("name") or ""
                            item["function"]["arguments"] += fn.get("arguments") or ""
                finally:
                    await response.aclose()
            if not calls:
                return
            ordered = [calls[i] for i in sorted(calls)]
            messages.append({"role": "assistant", "content": response_content or None, "tool_calls": ordered})
            for call in ordered:
                tool_count += 1
                if tool_count > config["max_tool_calls"]:
                    raise RuntimeError("Tool budget exceeded")
                name = call["function"]["name"]
                try:
                    normalized = json.dumps(json.loads(call["function"]["arguments"]), sort_keys=True, ensure_ascii=False)
                except (ValueError, TypeError):
                    normalized = call["function"]["arguments"]
                repeat_key = (name, normalized)
                repeated[repeat_key] = repeated.get(repeat_key, 0) + 1
                if repeated[repeat_key] > config["max_repeated_tool_calls"]:
                    raise RuntimeError("Repeated tool call budget exceeded")
                start = time.monotonic()
                with tracer.start_as_current_span("tool." + name, context=parent_context) as tool_span:
                    result = await execute_tool(name, call["function"]["arguments"], identity, authorization,
                                                conversation_id, embeddings, config)
                    if name == "search_knowledge" and isinstance(result, list):
                        tool_span.set_attribute("retrieval.index_version", knowledge.INDEX_VERSION)
                        tool_span.set_attribute("retrieval.results", json.dumps([
                            {"id": item["document_id"], "version": item["version"],
                             "chunk": item["chunk_id"], "score": item["score"],
                             "filter_decision": item["filter_decision"]} for item in result]))
                        tool_span.set_attribute("retrieval.filters", "current, tenant and role")
                        tool_span.set_attribute("retrieval.tenant_score_boost", config["tenant_score_boost"])
                yield ("tool", {"name": name, "duration_ms": round((time.monotonic() - start) * 1000), "result": result})
                model_result = result
                if name == "search_knowledge" and isinstance(result, list):
                    model_result = [{key: value for key, value in item.items()
                                     if key not in ("filter_decision", "source_kind", "index_version", "score")} for item in result]
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(model_result, ensure_ascii=False)})
        raise RuntimeError("Model call budget exceeded")
