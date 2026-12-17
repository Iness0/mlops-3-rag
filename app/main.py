import asyncio
import json
import os
import time
import tomllib
import anyio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from dishka import make_async_container
from dishka.integrations.fastapi import FromDishka, inject, setup_dishka
import httpx
from opentelemetry import trace
from sqlalchemy import update
from app.schema import requests as request_table
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from app import action_policy, agent, conversations, knowledge, memory, requests_store, telemetry
from app.auth import authenticate, validate_tokens
from app.container import ApplicationProvider, Settings
from app.database import connect, initialize
from app.services import EmbeddingService
from app.context import build_context
from app.settings import prompt_path


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_tokens()
    with connect() as db:
        initialize(db)
        db.execute(update(request_table).where(request_table.c.state == "running").values(state="failed",error="Application restarted"))
    tracer_provider = telemetry.configure()
    try:
        yield
    finally:
        await app.state.dishka_container.close()
        tracer_provider.shutdown()


app = FastAPI(title="NimbusDesk agent", lifespan=lifespan)
setup_dishka(make_async_container(ApplicationProvider()), app)
config_file = Path(os.getenv("AGENT_CONFIG", "/app/config/baseline.toml"))
initial_config = tomllib.loads(config_file.read_text()) if config_file.exists() else {}
request_slots = asyncio.Semaphore(initial_config.get("max_parallelism", 4))


@app.get("/health/live")
def liveness():
    """Report process liveness, not dependency readiness."""
    return {"status": "alive"}


@app.get('/tools/schemas')
def tool_schemas():
    return agent.tool_contracts()


@app.get("/health/config")
@inject
async def config_status(settings: FromDishka[Settings]):
    """Show configuration presence without disclosing the key or calling LLM."""
    return {
        "model_configured": bool(settings.openrouter_model),
        "api_key_configured": bool(settings.openrouter_api_key),
    }


class MemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=4000)


class MessageInput(MemoryInput):
    service_id: Literal["upload", "auth", "search"] | None = None


def load_config():
    path = Path(os.getenv("AGENT_CONFIG", "/app/config/baseline.toml"))
    return tomllib.loads(path.read_text(encoding="utf-8"))


@app.post("/conversations", status_code=201)
async def new_conversation(identity: Annotated[dict, Depends(authenticate)]):
    return await run_in_threadpool(conversations.create, identity)


@app.get("/conversations/{conversation_id}/messages")
async def conversation_history(conversation_id: UUID, identity: Annotated[dict, Depends(authenticate)]):
    result = await run_in_threadpool(conversations.history, identity, conversation_id)
    if result is None:
        raise HTTPException(404, "Conversation not found")
    return result


@app.post("/conversations/{conversation_id}/messages")
@inject
async def send_message(conversation_id: UUID, payload: MessageInput, embeddings: FromDishka[EmbeddingService],
                       identity: Annotated[dict, Depends(authenticate)],
                       authorization: Annotated[str, Header()],
                       idempotency_key: Annotated[str, Header(min_length=1, max_length=200)]):
    config = load_config()
    try:
        request = await run_in_threadpool(requests_store.begin, identity, conversation_id, idempotency_key,
                                          payload.content, config["version"], getattr(payload, "service_id", None))
    except requests_store.RequestConflict as exc:
        raise HTTPException(409, str(exc))
    if request is None:
        raise HTTPException(404, "Conversation not found")
    if request["replayed"] and request.get("config_version", config["version"]) != config["version"]:
        raise HTTPException(409, "Stored response belongs to a different answer policy; use a new idempotency key")
    if request["replayed"] and request["state"] != "completed":
        raise HTTPException(409, f"Previous request state: {request['state']}")

    async def stream():
        started = time.monotonic()
        span = trace.get_tracer(__name__).start_span("agent.request", attributes={
            "request.id": request["id"], "conversation.id": str(conversation_id),
            "config.version": config["version"], "index.version": knowledge.INDEX_VERSION,
        })
        if request["replayed"]:
            yield agent.event("status", {"request_id": request["id"], "state": request["state"]})
            yield agent.event("text", {"text": request["response"]})
            yield agent.event("done", {"request_id": request["id"], "replayed": True})
            span.set_attribute("request.replayed", True)
            span.end()
            return
        content = ""
        state = "failed"
        error = None
        acquired = False
        try:
            yield agent.event("status", {"request_id": request["id"], "state": request["state"]})
            async with asyncio.timeout(config["timeout_seconds"]):
                await request_slots.acquire()
                acquired = True
                latest = await run_in_threadpool(requests_store.latest_action, identity, conversation_id)
                explicit_service = getattr(payload, "service_id", None)
                revision = latest and latest.get("ticket") is None and (
                    explicit_service is not None or action_policy.is_revision(payload.content))
                if latest and not revision:
                    if latest.get("ticket") is not None:
                        if config.get("max_tool_calls", 8) < 1:
                            raise RuntimeError("Tool budget exceeded")
                        arguments = json.dumps({"ticket_id": latest["ticket"]["ticket_id"]})
                        tool_started = time.monotonic()
                        with trace.get_tracer(__name__).start_as_current_span(
                                "tool.get_ticket", context=trace.set_span_in_context(span)) as phase:
                            result = await agent.execute_tool("get_ticket", arguments, identity, authorization,
                                                              conversation_id, embeddings, config)
                            phase.set_attribute("tool.arguments", telemetry.snapshot(arguments))
                            phase.set_attribute("tool.result", telemetry.snapshot(result))
                            phase.set_attribute("tool.error", "error" in result)
                        yield agent.event("tool", {"name":"get_ticket", "result":result,
                            "duration_ms":round((time.monotonic() - tool_started) * 1000)})
                        content = (action_policy.render_ticket(result) if "error" not in result else
                                   "Текущее состояние обращения получить не удалось. Повторите запрос позже.")
                    else:
                        content = action_policy.render_action(latest)
                    span.set_attribute("response.origin", "stored_action")
                    span.set_attribute("response.ttft_ms", (time.monotonic() - started) * 1000)
                    yield agent.event("text", {"text": content})
                else:
                    selected = action_policy.select_service(payload.content, explicit_service,
                        latest["service_id"] if revision else None)
                    request_config = {**config, "_selected_service": selected}
                    if revision:
                        invalidated = await run_in_threadpool(requests_store.invalidate_action, identity, latest["proposal_id"])
                        if not invalidated:
                            raise RuntimeError("Proposal changed concurrently; request its current state before editing")
                        request_config["_protected_topic"] = True
                    tracer = trace.get_tracer(__name__)
                    parent = trace.set_span_in_context(span)
                    with tracer.start_as_current_span("request.history", context=parent) as phase:
                        history = await run_in_threadpool(conversations.history, identity, conversation_id)
                        phase.set_attribute("history.messages", len(history))
                    with tracer.start_as_current_span("request.memory", context=parent) as phase:
                        model = await run_in_threadpool(embeddings.model)
                        memories = await run_in_threadpool(memory.search, identity, payload.content, model, 3)
                        phase.set_attribute("memory.results", telemetry.snapshot(memories))
                    system = prompt_path(config).read_text(encoding="utf-8").strip().format(
                        identity_json=json.dumps(identity, ensure_ascii=False),
                        selected_service=selected or "не определён — требуется уточнение")
                    if config.get("extra_system_instruction"):
                        system += " " + config["extra_system_instruction"]
                    context = build_context(system, memories, history, payload.content,
                                            config["max_input_characters"])
                    async for kind, value in agent.generate(context, identity, authorization, conversation_id, embeddings, request_config, span):
                        if kind == "text":
                            if not content:
                                span.set_attribute("response.ttft_ms", (time.monotonic() - started) * 1000)
                                span.add_event("response.first_text")
                            content += value
                            yield agent.event("text", {"text": value})
                        else:
                            yield agent.event("tool", value)
                    if not content:
                        raise RuntimeError("Model returned an empty answer")
                state = "completed"
        except asyncio.CancelledError:
            state = "cancelled"
            error = "Client disconnected"
            raise
        except (Exception, asyncio.TimeoutError) as exc:
            error = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        finally:
            if acquired:
                request_slots.release()
            try:
                # Starlette disconnects cancel an AnyIO scope repeatedly. asyncio.shield
                # alone protects the child but leaves this task cancelled before span.end.
                with anyio.CancelScope(shield=True):
                    with trace.get_tracer(__name__).start_as_current_span(
                            "request.persist", context=trace.set_span_in_context(span)):
                        await asyncio.shield(run_in_threadpool(requests_store.finish, request["id"], state,
                                                               content if state == "completed" else None, error))
            finally:
                span.set_attribute("request.state", state)
                span.set_attribute("response.characters", len(content))
                span.set_attribute("request.duration_ms", (time.monotonic() - started) * 1000)
                if error:
                    span.set_attribute("error.type", error)
                span.end()
        if state == "completed":
            yield agent.event("done", {"request_id": request["id"], "state": state})
        else:
            yield agent.event("error", {"request_id": request["id"], "state": state, "message": error})

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/knowledge/search")
@inject
async def search_knowledge(embeddings: FromDishka[EmbeddingService], identity: Annotated[dict, Depends(authenticate)],
                           query: Annotated[str, Query(min_length=1, max_length=4000)],
                           limit: Annotated[int, Query(ge=1, le=20)] = 5):
    model = await run_in_threadpool(embeddings.model)
    return await run_in_threadpool(knowledge.search, query, identity, model, limit)


@app.post("/proposals/{proposal_id}/confirm")
async def confirm_proposal(proposal_id: UUID, identity: Annotated[dict, Depends(authenticate)],
                           authorization: Annotated[str, Header()]):
    try:
        result = await run_in_threadpool(requests_store.confirm, identity, proposal_id, authorization)
    except httpx.HTTPError:
        raise HTTPException(503, "Domain service unavailable; repeat the confirmation")
    if result is None:
        raise HTTPException(404, "Proposal not found")
    return result


@app.post("/memories", status_code=201)
@inject
async def add_memory(payload: MemoryInput, embeddings: FromDishka[EmbeddingService],
                     identity: Annotated[dict, Depends(authenticate)]):
    model = await run_in_threadpool(embeddings.model)
    return await run_in_threadpool(memory.save, identity, payload.content, model)


@app.get("/memories")
@inject
async def search_memories(embeddings: FromDishka[EmbeddingService], identity: Annotated[dict, Depends(authenticate)],
                          query: Annotated[str, Query(min_length=1, max_length=4000)],
                          limit: Annotated[int, Query(ge=1, le=20)] = 5):
    model = await run_in_threadpool(embeddings.model)
    return await run_in_threadpool(memory.search, identity, query, model, limit)


@app.put("/memories/{memory_id}")
@inject
async def update_memory(memory_id: UUID, payload: MemoryInput, embeddings: FromDishka[EmbeddingService],
                        identity: Annotated[dict, Depends(authenticate)]):
    model = await run_in_threadpool(embeddings.model)
    result = await run_in_threadpool(memory.save, identity, payload.content, model, memory_id)
    if result is None:
        raise HTTPException(404, "Memory not found")
    return result


@app.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(memory_id: UUID, identity: Annotated[dict, Depends(authenticate)]):
    if not await run_in_threadpool(memory.delete, identity, memory_id):
        raise HTTPException(404, "Memory not found")
