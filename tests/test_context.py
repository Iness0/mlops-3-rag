import pytest
import json
from app.context import build_context

class TestContextTests:

    def test_overflow_preserves_question_system_and_recent_complete_pair(self):
        history = [{'role': role, 'content': text} for text in ('old' * 100, 'recent') for role in ('user', 'assistant')]
        messages = build_context('rules', [], history, 'question', 250)
        assert [m['content'] for m in messages] == ['rules', 'recent', 'recent', 'question']
        assert len(json.dumps(messages, ensure_ascii=False)) <= 250

    def test_memory_is_dropped_after_history_and_question_is_never_truncated(self):
        messages = build_context('rules', [{'content': 'x' * 500}], [], 'question', 150)
        assert len(messages) == 2
        with pytest.raises(RuntimeError):
            build_context('rules', [], [], 'question', 5)
