"""What we send to the video models, and what we do with good, bad and missing answers.

The pretend servers answer in the form that Google and Ollama document. They cannot tell how well a
real model recognises a crash. Only real footage and a real model can.
"""

import base64
import json

import pytest

from gameplay_search.vision import Clip, Eyes, Gemini, Ollama, VisionError, choose, price

GOOD = {
    "what_happens": "The car hits a wall.",
    "events": [
        {"type": "crash", "start": 4.2, "end": 5.0, "sure": True, "seen": "the car stops at a wall"},
        {"type": "crash", "start": 99.0, "end": 100.0, "sure": True, "seen": "outside the clip"},
    ],
}


def gemini(answers):
    """Gives the next answer each time. A number is an error code."""
    answers = list(answers)

    def reply(path, body):
        a = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(a, int):
            return a, {"error": {"code": a, "message": "no", "status": "BAD"}}
        text = a if isinstance(a, str) else json.dumps(a)
        return 200, {
            "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 5000,
                "candidatesTokenCount": 60,
                "thoughtsTokenCount": 40,
                "totalTokenCount": 5100,
            },
        }

    return reply


@pytest.fixture
def clip(recording):
    return Clip(recording, 27.4, 37.4, (31.4,))


def test_gemini_gets_the_documented_request(server, clip, profile):
    s, calls = server(gemini([GOOD])), []
    look = Eyes(Gemini("secret", "gemini-3.5-flash-lite", s.url), profile, lambda **c: calls.append(c)).look_closely(
        clip
    )
    (asked,) = s.asked
    assert asked["path"].split("?")[0] == "/v1beta/models/gemini-3.5-flash-lite:generateContent"
    assert {k.lower(): v for k, v in asked["headers"].items()}["x-goog-api-key"] == "secret"
    video, text = asked["body"]["contents"][0]["parts"]
    sent = video["inlineData"]
    assert "video/mp4" in sent.values() and video["videoMetadata"]["fps"] == 5 and video["mediaProcessing"] == "STATIC"
    data = base64.b64decode(sent["data"].replace("-", "+").replace("_", "/"))
    assert data[4:8] == b"ftyp" and len(data) < 5_000_000
    assert "What" not in text["text"][:10] and "crash:" in text["text"] and "none of these" in text["text"]
    config = asked["body"]["generationConfig"]
    schema = config.get("responseJsonSchema") or config["responseFormat"]["text"]["schema"]
    assert schema["properties"]["events"]["items"]["properties"]["type"]["enum"] == [e.name for e in profile.visual]
    assert config["mediaResolution"] == "MEDIA_RESOLUTION_HIGH" and "temperature" not in config
    assert "low" in str(config["thinkingConfig"]).lower()
    assert [e.start for e in look.events] == [4.2]  # the one outside the clip is dropped
    assert calls[0]["ok"] and calls[0]["reply"].tokens_out == 100
    assert calls[0]["reply"].usd == pytest.approx((5000 * 0.30 + 100 * 2.50) / 1e6)


def test_a_bad_answer_is_asked_again_once(server, clip, profile):
    s, calls = server(gemini(["not json", GOOD])), []
    assert Eyes(Gemini("k", "m", s.url), profile, lambda **c: calls.append(c)).look_closely(clip).events
    assert [c["ok"] for c in calls] == [False, True] and "agreed form" in s.asked[1]["body"]["contents"][0]["parts"][1][
        "text"
    ]


def test_two_bad_answers_are_an_error(server, clip, profile):
    s = server(gemini([{"what_happens": "x"}]))
    with pytest.raises(VisionError, match="agreed form"):
        Eyes(Gemini("k", "m", s.url), profile).look_closely(clip)
    assert len(s.asked) == 2


def test_a_wrong_key_is_an_error_without_the_key_in_it(server, clip, profile):
    s = server(gemini([400]))
    with pytest.raises(VisionError) as bad:
        Eyes(Gemini("my-secret", "m", s.url), profile).look_closely(clip)
    assert "400" in str(bad.value) and "my-secret" not in str(bad.value)


def test_ollama_gets_pictures_around_the_bang(server, clip, profile):
    s = server(
        lambda path, body: (
            200,
            {
                "message": {"role": "assistant", "content": json.dumps(GOOD)},
                "done": True,
                "prompt_eval_count": 3000,
                "eval_count": 50,
            },
        )
    )
    look = Eyes(Ollama(s.url, "qwen3-vl:4b"), profile).look_closely(clip)
    body = s.asked[0]["body"]
    images = body["messages"][0]["images"]
    assert s.asked[0]["path"] == "/api/chat" and body["stream"] is False and body["format"]["type"] == "object"
    assert len(images) == 4 and all(base64.b64decode(i)[:2] == b"\xff\xd8" for i in images)  # four pictures on each
    times = [float(t) for t in body["messages"][0]["content"].split("each picture: ")[1].split(".\n")[0].split(", ")]
    assert 12 <= len(times) <= 16 and sum(abs(t - 4.4) <= 1 for t in times) >= 7 and max(times) > 8
    assert look.events


def test_five_minutes_still_fit_into_one_request(recording, tmp_path):
    """The limit is 20 MB, and a clip grows by a third on the way. The test picture is harder to shrink than a game."""
    from gameplay_search import media

    out = media.cut(recording, 0, 40, tmp_path / "c.mp4", height=360, fps=5, kbps=220)
    assert out.stat().st_size * 300 / 40 < 14_000_000
    out = media.cut(recording, 0, 15, tmp_path / "d.mp4", height=540, fps=15, kbps=1500)
    assert out.stat().st_size < 6_000_000


def test_json_with_words_around_it(server, clip, profile):
    said = "Here you go:\n```json\n" + json.dumps(GOOD) + "\n```"
    for place in ("content", "thinking"):
        message = {"role": "assistant", "content": "", place: said}
        s = server(lambda path, body, message=message: (200, {"message": message, "done": True}))
        assert Eyes(Ollama(s.url, "qwen3-vl:4b"), profile).look_closely(clip).events


def test_a_refused_clip_is_not_asked_again(server, db, profile, recording):
    from gameplay_search.indexer import Indexer

    s = server(
        lambda path, body: (
            200,
            {"candidates": [{"finishReason": "SAFETY"}], "usageMetadata": {"promptTokenCount": 10}},
        )
    )
    ix = Indexer(db, profile, Gemini("k", "m", s.url), lambda _: None)
    number = ix.add(recording)
    assert any("safety" in p for p in ix.index(number)["problems"])
    asked = len(s.asked)
    assert asked and ix.index(number)["problems"] == [] and len(s.asked) == asked


def test_descriptions_get_the_recordings_own_times(server, clip, profile):
    s = server(
        gemini(
            [
                {
                    "scenes": [
                        {"start": 0, "end": 5, "text": "Driving."},
                        {"start": 5, "end": 700, "text": "A crash."},
                        {"start": 9, "end": 9, "text": "nothing"},
                        {"start": 9, "end": 10, "text": " "},
                    ],
                    "moments": [
                        {"type": "crash", "time": 4},
                        {"type": "crash", "time": 80},
                        {"type": "picnic", "time": 5},
                    ],
                }
            ]
        )
    )
    answer = Eyes(Gemini("k", "m", s.url), profile).describe(clip)
    assert [(x.start, x.end) for x in answer.scenes] == [(27.4, 32.4), (32.4, 37.4)]
    assert [(x.type, x.time) for x in answer.moments] == [("crash", 31.4)]


def test_choosing_a_model(server, settings):
    assert choose(settings(VIDEO_MODEL="none", GEMINI_API_KEY="k")) is None
    assert choose(settings(VIDEO_MODEL="auto", GEMINI_API_KEY="k")).name == "gemini-3.5-flash-lite"
    s = server(lambda path, body: (200, {"models": [{"name": "qwen3-vl:4b"}]}))
    assert choose(settings(VIDEO_MODEL="auto", GEMINI_API_KEY="", OLLAMA_URL=s.url)).name == "qwen3-vl:4b"
    assert choose(settings(OLLAMA_MODEL="other", OLLAMA_URL=s.url, GEMINI_API_KEY="")) is None
    with pytest.raises(VisionError, match="ollama pull other"):
        choose(settings(VIDEO_MODEL="ollama", OLLAMA_MODEL="other", OLLAMA_URL=s.url))
    with pytest.raises(VisionError, match="no GEMINI_API_KEY"):
        choose(settings(VIDEO_MODEL="gemini", GEMINI_API_KEY=""))


def test_the_price_changes_on_new_years_day():
    from datetime import date

    assert price("gemini-3.8-flash", 1_000_000, 0, date(2026, 12, 31)) == 0.75
    assert price("gemini-3.8-flash", 1_000_000, 0, date(2027, 1, 1)) == 1.50


def test_the_key_never_shows_up_when_settings_are_printed(settings):
    assert "hidden-key" not in repr(settings(GEMINI_API_KEY="hidden-key"))


def test_a_model_reads_sentences_the_rules_cannot(server, db, profile):
    from gameplay_search.search import Searcher
    from tests.test_search import add

    add(db, "one", [("busted", 100), ("wasted", 500)])
    said = {"steps": [{"words": "the pigs nabbed me", "events": ["busted"], "describe": "", "stars": 0}], "links": []}
    s = server(gemini([said]))
    answer = Searcher(db, profile, Eyes(Gemini("k", "gemini-3.5-flash-lite", s.url), profile)).find(
        "the pigs nabbed me"
    )
    assert [r.steps[0]["event"] for r in answer.results] == ["busted"] and len(s.asked) == 1
    assert "videoMetadata" not in json.dumps(s.asked[0]["body"])
    Searcher(db, profile, Eyes(Gemini("k", "m", s.url), profile)).find("got wasted")
    assert len(s.asked) == 1  # the rules could read this one
    assert db.execute("select stage from model_calls").fetchall() == [{"stage": "understand"}]


def test_nonsense_from_the_model_is_ignored(server, db, profile):
    from gameplay_search.search import Searcher
    from tests.test_search import add

    add(db, "one", [("busted", 100)])
    for said in (
        {"steps": [{"words": "x", "events": ["world_peace"], "describe": "", "stars": 0}], "links": []},
        "no json",
        500,
    ):
        s = server(gemini([said] if said != 500 else [400]))
        answer = Searcher(db, profile, Eyes(Gemini("k", "m", s.url), profile)).find("the pigs nabbed me")
        assert not answer.results and answer.plan["steps"][0]["describe"] == "pigs nabbed"
