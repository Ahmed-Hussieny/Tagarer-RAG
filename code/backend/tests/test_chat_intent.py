from app.api.chat import ChatIn, choose_chat_top_k
from app.core.rag import _contextual_search_query


def test_default_chat_retrieves_more_than_five_chunks():
    assert choose_chat_top_k("ما أبرز النقاط؟") == 8


def test_detailed_requests_retrieve_more_evidence():
    assert choose_chat_top_k("اشرح التقرير بالتفصيل") == 14
    assert choose_chat_top_k("compare the two approaches") == 14


def test_explicit_top_k_is_preserved():
    payload = ChatIn(message="اشرح بالتفصيل", top_k=6)
    assert choose_chat_top_k(payload.message, payload.top_k) == 6


def test_short_followup_includes_the_previous_topic_in_retrieval():
    history = [
        {"role": "user", "content": "لخص التقرير السنوي للطيران المدني لعام 2013"},
        {"role": "assistant", "content": "يتناول التقرير نشاط المطارات وحركة المسافرين."},
    ]
    query = _contextual_search_query("اشرح أكتر", history)
    assert "التقرير السنوي للطيران المدني لعام 2013" in query
    assert "اشرح أكتر" in query


def test_standalone_question_does_not_inherit_previous_topic():
    history = [{"role": "user", "content": "التقرير السنوي"}]
    assert _contextual_search_query("ما عدد المطارات؟", history) == "ما عدد المطارات؟"
