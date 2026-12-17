import asyncio
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock, Mock

import anyio
import pytest
from fastapi import HTTPException

from app import main


@pytest.fixture
def stream_response(monkeypatch,identity):
    async def create(generate, *, begin_override=None, pending=None, text="question"):
        monkeypatch.setattr(main,"load_config",lambda:{"version":"test","timeout_seconds":1,"max_input_characters":10000})
        monkeypatch.setattr(main.requests_store,"begin",lambda *args: begin_override or {
            "id":str(uuid4()),"state":"running","replayed":False})
        monkeypatch.setattr(main.conversations,"history",lambda *args: [])
        monkeypatch.setattr(main.requests_store,"latest_action",lambda *args: pending)
        monkeypatch.setattr(main.memory,"search",lambda *args: [])
        monkeypatch.setattr(main.agent,"generate",generate)
        finish,tracer = Mock(),MagicMock()
        monkeypatch.setattr(main.requests_store,"finish",finish)
        monkeypatch.setattr(main.trace,"get_tracer",lambda *args: tracer)
        request = Mock()
        request.state.dishka_container.get = AsyncMock(return_value=Mock())
        response = await main.send_message(conversation_id=uuid4(),payload=main.MessageInput(content=text),
            identity=identity,authorization="Bearer test",idempotency_key="test-key",___dishka_request=request)
        return response.body_iterator,finish,tracer.start_span.return_value
    return create


async def test_partial_failure_is_not_saved_as_completed_history(stream_response):
    async def generate(*args):
        yield "text","partial answer"
        raise RuntimeError("Vector store unavailable")
    stream,finish,_ = await stream_response(generate)
    events = [event async for event in stream]
    assert "event: error" in events[-1]
    assert not any("event: done" in event for event in events)
    assert finish.call_args.args[1:3] == ("failed",None)


async def test_disconnect_cancels_and_releases_conversation(stream_response):
    async def generate(*args):
        yield "text","partial answer"
        await asyncio.sleep(10)
    stream,finish,_ = await stream_response(generate)
    await anext(stream)
    await anext(stream)
    with pytest.raises(asyncio.CancelledError):
        await stream.athrow(asyncio.CancelledError())
    assert finish.call_args.args[1:3] == ("cancelled",None)


async def test_success_records_complete_answer_once(stream_response):
    async def generate(*args):
        yield "text","answer"
    stream,finish,_ = await stream_response(generate)
    assert "event: done" in [event async for event in stream][-1]
    finish.assert_called_once()
    assert finish.call_args.args[1:3] == ("completed","answer")


async def test_asgi_cancel_scope_still_ends_root_trace(stream_response):
    async def generate(*args):
        yield "text","partial answer"
        await asyncio.sleep(10)
    stream,finish,span = await stream_response(generate)
    with anyio.CancelScope() as scope:
        await anext(stream)
        await anext(stream)
        scope.cancel()
        await anext(stream)
    span.end.assert_called_once()
    assert finish.call_args.args[1:3] == ("cancelled",None)


async def test_pending_action_never_uses_model_to_report_creation(stream_response):
    async def generate(*args):
        pytest.fail("Pending action must not call the model")
        yield
    pending = {"proposal_id":"proposal-1","service_id":"search","subject":"Problem",
               "description":"Cannot find a file","priority":"normal","ticket":None}
    stream,finish,_ = await stream_response(generate,pending=pending,text="Да, отправляй")
    _ = [event async for event in stream]
    assert "proposal-1" in finish.call_args.args[2]
    assert "не создано" in finish.call_args.args[2]


async def test_legacy_cached_text_is_not_served_under_new_answer_policy(stream_response):
    async def generate(*args):
        yield "text","unused"
    with pytest.raises(HTTPException) as raised:
        await stream_response(generate,begin_override={"id":str(uuid4()),"state":"completed","replayed":True,
            "response":"FORGED-TICKET","config_version":"legacy-v4"})
    assert raised.value.status_code == 409
