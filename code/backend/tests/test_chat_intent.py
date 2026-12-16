from app.api.chat import ChatIn, choose_chat_top_k


def test_default_chat_retrieves_more_than_five_chunks():
    assert choose_chat_top_k("ما أبرز النقاط؟") == 8


def test_detailed_requests_retrieve_more_evidence():
    assert choose_chat_top_k("اشرح التقرير بالتفصيل") == 14
    assert choose_chat_top_k("compare the two approaches") == 14


def test_explicit_top_k_is_preserved():
    payload = ChatIn(message="اشرح بالتفصيل", top_k=6)
    assert choose_chat_top_k(payload.message, payload.top_k) == 6
