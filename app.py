"""PSL Agent: Pakistan Sign Language -> text -> speech (Streamlit UI).

Run:  .venv\\Scripts\\streamlit run app.py
"""

from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st

from psl_agent import config, status
from psl_agent.diagnostics import DEBUG_DIR, framing_tip, save_segment
from psl_agent.landmarks import FrameLandmarker, draw_landmarks
from psl_agent.pipeline import recognise_video
from psl_agent.practice import judge
from psl_agent.recognizer import Prediction, Recognizer
from psl_agent.reference import load_reference_videos
from psl_agent.segmenter import StreamSegmenter
from psl_agent.sentence import LANGUAGES, build_sentence, word_of
from psl_agent.tts import synthesize

st.set_page_config(page_title="PSL Agent", page_icon="🤟", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');
.block-container {padding-top: 1.6rem;}
.psl-hero {padding: 1rem 1.3rem; border-radius: .9rem; margin-bottom: .8rem; color: #fff;
           background: linear-gradient(120deg, #0f5132 0%, #1f8a4c 60%, #34a76a 100%);}
.psl-hero h1 {color: #fff; font-size: 1.9rem; margin: 0; padding: 0;}
.psl-hero p {margin: .25rem 0 0 0; opacity: .9;}
.psl-chip {display: inline-block; padding: .15rem .6rem; margin: .5rem .35rem 0 0; border-radius: 1rem;
           background: rgba(255,255,255,.18); font-size: .85rem;}
.urdu {direction: rtl; text-align: right; font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', serif;
       line-height: 2.2;}
.psl-latest {font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: .2rem 0 .1rem 0;}
.psl-latest.rejected {color: #9a9a9a; font-size: 1.6rem; font-weight: 500;}
.psl-sentence {font-size: 1.5rem; padding: .7rem 1rem; border-radius: .6rem;
               background: rgba(46, 160, 67, .12); border: 1px solid rgba(46, 160, 67, .35);}
.psl-empty {font-size: 1.1rem; color: #9a9a9a; padding: .7rem 1rem; border-radius: .6rem;
            border: 1px dashed rgba(150, 150, 150, .5);}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# State & resources
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner="Loading sign model...")
def load_recognizer(mtime: float) -> Recognizer:  # mtime: reload when the model file changes
    return Recognizer()


if not config.CHECKPOINT.exists():
    st.error("No trained model found at `models/psl_transformer.pt`. "
             "Run `python scripts/build_dataset.py` and `python scripts/train.py --mode final` first.")
    st.stop()

@st.cache_data(ttl=600, show_spinner=False)
def reference_videos():
    return load_reference_videos()


_model_mtime = config.CHECKPOINT.stat().st_mtime
rec = load_recognizer(_model_mtime)
ss = st.session_state
if ss.get("model_mtime") not in (None, _model_mtime):
    st.toast(f"🆕 Newly trained model loaded: {len(rec.classes):,} dictionary entries.", icon="✅")
ss["model_mtime"] = _model_mtime
ss.setdefault("preds", [])        # List[Prediction] for the current transcript
ss.setdefault("audio", None)      # (spoken text, mp3 bytes)
ss.setdefault("autoplay", False)


def clear_all() -> None:
    ss.preds, ss.audio = [], None


def undo_last() -> None:
    if ss.preds:
        ss.preds.pop()
        ss.audio = None


def delete_at(i: int) -> None:
    if 0 <= i < len(ss.preds):
        ss.preds.pop(i)
        ss.audio = None


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("🤟 PSL Agent")
    n = len(ss.preds)
    st.button(f"🗑️ Clear all messages ({n})", on_click=clear_all, disabled=n == 0, width="stretch",
              type="primary", key="clear_sidebar")

    st.subheader("Output")
    lang_label = st.radio("Language", list(LANGUAGES), horizontal=True)
    lang = LANGUAGES[lang_label]
    gender = st.radio("Voice", ["female", "male"], horizontal=True)
    auto_speak = st.toggle("Speak automatically", value=False)
    collapse = st.toggle("Merge repeated signs", value=True, help="Signers often repeat a sign; say it once.")

    st.subheader("Vocabulary")
    cats = st.multiselect(
        "Limit to categories",
        rec.categories,
        help="Fewer possible words = higher accuracy. Leave empty for the whole vocabulary.",
    )
    n_vocab = rec.set_vocabulary(cats)
    st.caption(f"Active vocabulary: **{n_vocab}** dictionary entries")

    with st.expander("Recognition settings"):
        default_t = float(rec.thresholds["prob"])
        threshold = st.slider("Minimum confidence", 0.05, 0.95, default_t, 0.05,
                              help=f"Calibrated default: {default_t:.0%}.")
        default_c = float(rec.thresholds["cosine"])
        cos_threshold = st.slider("Minimum similarity to a known sign", 0.0, 0.9, default_c, 0.05,
                                  help=f"Calibrated default: {default_c:.2f}. Main unknown-sign filter: lower it "
                                       "if your signs are often 'not recognised', raise it to reject more.")
        save_debug = st.toggle("Save diagnostics", value=False,
                               help=f"Stores landmark numbers + predictions (no images/video) in {DEBUG_DIR}, "
                                    "so recognition problems can be analysed.")

    cal = rec.calibration
    if cal:
        with st.expander("Model accuracy (measured)"):
            st.write(
                f"- Top-1: **{cal['top1_accuracy_no_rejection']:.0%}**, top-5: "
                f"**{cal['top5_accuracy_no_rejection']:.0%}**\n"
                f"- Unknown signs wrongly accepted: **{cal['unknown_false_accept_rate']:.0%}**\n\n"
                "Measured on held-out repetitions of the *same* dictionary signer. "
                "Accuracy for new signers will be lower."
            )

# --------------------------------------------------------------------------- #
# Results panel
# --------------------------------------------------------------------------- #


def word_text(p: Prediction) -> str:
    return (word_of(p, lang) or p.best.english) if p.best else ""


def text_class() -> str:
    return " urdu" if lang == "urdu" else ""


@st.dialog("How to sign it", width="large")
def show_reference(english: str, roman: str = "", urdu: str = "") -> None:
    st.markdown(f"### {english}")
    if roman or urdu:
        st.markdown(f"{roman} · <span class='urdu'>{urdu}</span>", unsafe_allow_html=True)
    vids = reference_videos().get(english.strip().lower(), [])
    if not vids:
        st.info("No dictionary video for this word is downloaded yet.")
        return
    tabs = st.tabs([f"Variant {i + 1}" for i in range(len(vids))]) if len(vids) > 1 else [st.container()]
    for t, v in zip(tabs, vids):
        t.video(str(v), loop=True, autoplay=True, muted=True)
    st.caption("Video: PSL dictionary (psl.org.pk), for learning only. The signer shows each sign twice.")


def render_latest(container, preds) -> None:
    with container.container():
        if not preds:
            st.markdown("<div class='psl-empty'>Waiting for your first sign...</div>", unsafe_allow_html=True)
            return
        p = preds[-1]
        if p.accepted:
            st.markdown(f"<div class='psl-latest{text_class()}'>{word_text(p)}</div>", unsafe_allow_html=True)
            st.progress(min(1.0, p.best.probability), text=f"confidence {p.best.probability:.0%} · "
                                                           f"similarity {p.cosine:.2f}")
        else:
            st.markdown("<div class='psl-latest rejected'>❓ not recognised</div>", unsafe_allow_html=True)
            guess = f" Closest guess: *{word_text(p)}* (not used)." if p.best else ""
            st.caption(p.reason + "." + guess)


def render_sentence(container, preds) -> None:
    sentence = build_sentence(preds, lang, collapse)
    with container.container():
        if sentence:
            st.markdown(f"<div class='psl-sentence{text_class()}'>{sentence}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='psl-empty'>Translation appears here.</div>", unsafe_allow_html=True)


def render_history(preds, key: str, interactive: bool = True) -> None:
    if not preds:
        return
    st.markdown(f"**Messages ({len(preds)})**")
    for i in range(len(preds) - 1, -1, -1):  # newest first
        p = preds[i]
        c1, c2, c3, c4 = st.columns([5, 4, 1, 1], vertical_alignment="center")
        if p.accepted:
            c1.markdown(f"✅ **{word_text(p)}** · {p.best.probability:.0%}")
        else:
            c1.markdown(f"❓ <span style='color:#9a9a9a'>not recognised</span>", unsafe_allow_html=True)
        if p.alternatives:
            c2.caption(" · ".join(f"{word_of(Prediction(True, '', a), lang) or a.english} {a.probability:.0%}"
                                  for a in p.alternatives))
        if interactive:
            if p.best and c3.button("▶", key=f"ref_{key}_{i}", help="Watch how this word is signed"):
                show_reference(p.best.english, p.best.roman, p.best.urdu)
            c4.button("✖", key=f"del_{key}_{i}", on_click=delete_at, args=(i,), help="Remove this message")


def speech_texts(preds):
    sentence = build_sentence(preds, lang, collapse)
    spoken = sentence if lang != "roman" else build_sentence(preds, "urdu", collapse)
    return sentence, spoken, ("english" if lang == "english" else "urdu")


def controls(preds, key: str) -> None:
    sentence, spoken, speech_lang = speech_texts(preds)
    if auto_speak and sentence and (ss.audio is None or ss.audio[0] != spoken):
        ss.audio = (spoken, synthesize(spoken, speech_lang, gender))
        ss.autoplay = True
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("🔊 Speak", disabled=not sentence, width="stretch", key=f"speak_{key}"):
        ss.audio = (spoken, synthesize(spoken, speech_lang, gender))
        ss.autoplay = True
    if c2.button("🔁 Replay", disabled=ss.audio is None, width="stretch", key=f"replay_{key}"):
        ss.autoplay = True
    c3.button("↩️ Undo last", on_click=undo_last, disabled=not preds, width="stretch", key=f"undo_{key}")
    c4.button("🗑️ Clear", on_click=clear_all, disabled=not preds, width="stretch", key=f"clear_{key}")
    if ss.audio and ss.audio[1]:
        st.audio(ss.audio[1], format="audio/mp3", autoplay=ss.autoplay)  # play / pause / seek
        ss.autoplay = False
        if lang == "roman":
            st.caption("Roman Urdu is spoken with the Urdu voice.")
    if sentence:
        with st.expander("📋 Copy or save the transcript"):
            st.code(sentence, language=None, wrap_lines=True)  # has a built-in copy button
            lines = [sentence, ""] + [
                f"{i + 1}. {word_text(p) if p.accepted else '(not recognised)'}"
                + (f"  [{p.best.probability:.0%}]" if p.accepted else "")
                for i, p in enumerate(preds)
            ]
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Text (.txt)", "\n".join(lines).encode("utf-8"), "psl_transcript.txt",
                               "text/plain", width="stretch", key=f"dl_txt_{key}")
            if ss.audio and ss.audio[1]:
                d2.download_button("⬇️ Audio (.mp3)", ss.audio[1], "psl_speech.mp3", "audio/mpeg",
                                   width="stretch", key=f"dl_mp3_{key}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

_cal = rec.calibration or {}
_chips = [f"{len({c['english'].strip().lower() for c in rec.classes}):,} signs",
          f"{len(rec.categories)} categories", "English · Roman Urdu · اردو"]
if "top1_accuracy_no_rejection" in _cal:
    _chips.append(f"{_cal['top1_accuracy_no_rejection']:.0%} test accuracy (dictionary signer)")
st.markdown(
    "<div class='psl-hero'><h1>🤟 Pakistan Sign Language → text & speech</h1>"
    "<p>Sign in front of your camera or upload a video. Signs it isn't sure about are never guessed.</p>"
    + "".join(f"<span class='psl-chip'>{c}</span>" for c in _chips) + "</div>",
    unsafe_allow_html=True,
)

tab_live, tab_practice, tab_upload, tab_vocab, tab_status = st.tabs(
    ["📷 Live camera", "🎯 Practice", "🎞️ Upload video", "📚 Vocabulary & help", "📈 Model & data"])

CAMERA_HELP = (
    "**How to sign for the camera**\n\n"
    "1. Sit back: **head, shoulders, chest and hands** must be in view (like the dictionary videos).\n"
    "2. Start with your hands **down**.\n"
    "3. Raise your hands, make **one** sign, then **lower your hands** again.\n"
    "4. Use the sidebar to limit the vocabulary to the categories you are practising."
)


def _only_this_camera(key: str) -> None:
    """Only one camera loop can run at a time: switching one on switches the other off."""
    if ss.get(key):
        for other in ("run_cam", "run_practice"):
            if other != key:
                ss[other] = False


def camera_loop(run_key: str, cam_index: int, frame_box, status_box, tip_box, on_prediction) -> None:
    """Read the webcam until the toggle `run_key` is switched off; call on_prediction(p) per sign."""
    cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        status_box.error(f"Could not open camera {cam_index}. Is another app using it?")
        return
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    seg = StreamSegmenter(aspect=w / h)
    t0 = time.perf_counter()
    fps_s, last, frame_i, n_signs = 0.0, t0, 0, 0
    try:
        with FrameLandmarker() as lm:
            while ss.get(run_key):
                ok, frame = cap.read()
                if not ok:
                    status_box.error("Camera frame not received.")
                    break
                now = time.perf_counter()
                raw, result = lm.process(frame, int((now - t0) * 1000))
                done = seg.update(raw, now - t0)
                if done is not None:
                    pts, mask, s, e = done
                    p = rec.predict(pts, mask, prob_threshold=threshold, cos_threshold=cos_threshold)
                    p.start_s, p.end_s = s, e
                    n_signs += 1
                    if save_debug:
                        save_segment(pts, mask, p, w / h)
                    on_prediction(p)
                fps_s = 0.9 * fps_s + 0.1 / max(1e-3, now - last)
                last = now
                frame_i += 1
                view = cv2.flip(draw_landmarks(frame, result), 1)  # mirror for display only
                frame_box.image(view, channels="BGR", width="stretch")
                status_box.markdown(
                    f"{'🔴 **signing...**' if seg.active else '⚪ waiting for a sign'} · {fps_s:.0f} fps · "
                    f"{n_signs} sign(s) this session"
                )
                if frame_i % 5 == 0:
                    tip = framing_tip(result, int(w), int(h))
                    if tip:
                        tip_box.warning(tip)
                    else:
                        tip_box.success("👍 Good position")
    finally:
        cap.release()


with tab_live:
    left, right = st.columns([3, 2], gap="large")
    with left:
        c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
        cam_index = c1.number_input("Camera", 0, 5, 0, key="cam_live")
        run = c2.toggle("▶️ Start camera", key="run_cam", on_change=_only_this_camera, args=("run_cam",))
        frame_box = st.empty()
        status_box = st.empty()
        tip_box = st.empty()
        if not run:
            frame_box.info(CAMERA_HELP)
    with right:
        st.markdown("##### Latest sign")
        latest_box = st.empty()
        render_latest(latest_box, ss.preds)
        st.markdown("##### Translation")
        sentence_box = st.empty()
        render_sentence(sentence_box, ss.preds)
        controls(ss.preds, "live")
        history_box = st.container()
        with history_box:
            render_history(ss.preds, "live", interactive=not run)


# --------------------------------------------------------------------------- #
# Practice: the app picks a word, you sign it, it tells you if it matched
# --------------------------------------------------------------------------- #

ss.setdefault("practice_target", None)   # class dict from rec.classes
ss.setdefault("practice_log", [])        # list of dicts, one per attempt


def practice_pool():
    """Words in the active vocabulary that have a dictionary video to learn from (one entry per English label)."""
    refs = reference_videos()
    seen, pool = set(), []
    for c in rec.classes:
        k = c["english"].strip().lower()
        if k in seen or (cats and c["category"] not in cats) or k not in refs:
            continue
        seen.add(k)
        pool.append(c)
    return pool


def next_word() -> None:
    pool = practice_pool()
    if pool:
        cur = ss.practice_target["english"] if ss.practice_target else None
        choices = [c for c in pool if c["english"] != cur] or pool
        ss.practice_target = random.choice(choices)


def practice_target_text(c: dict) -> str:
    return {"english": c["english"], "roman": c["roman"], "urdu": c["urdu"]}.get(lang) or c["english"]


def clear_practice_log() -> None:
    ss.practice_log = []


with tab_practice:
    pool = practice_pool()
    if not pool:
        st.warning("No practice words available for the selected categories.")
    else:
        if ss.practice_target is None or ss.practice_target not in pool:
            next_word()
        target = ss.practice_target
        log = ss.practice_log
        n_ok = sum(r["verdict"] == "correct" for r in log)
        n_close = sum(r["verdict"] == "close" for r in log)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Attempts", len(log))
        m2.metric("Correct", n_ok)
        m3.metric("Close", n_close)
        m4.metric("Your accuracy", f"{n_ok / len(log):.0%}" if log else "–")

        pl, pr = st.columns([2, 3], gap="large")
        with pl:
            st.markdown("##### Sign this word")
            st.markdown(f"<div class='psl-latest{text_class()}'>{practice_target_text(target)}</div>",
                        unsafe_allow_html=True)
            st.caption(f"{target['english']} · {target['roman']} · {target['category']}")
            b1, b2 = st.columns(2)
            b1.button("🎲 Next word", on_click=next_word, width="stretch", key="practice_next")
            show_vid = b2.toggle("Show video", value=True, key="practice_show_vid")
            if show_vid:
                vids = reference_videos().get(target["english"].strip().lower(), [])
                if vids:
                    st.video(str(vids[0]), loop=True, autoplay=True, muted=True)
                    st.caption("Learn it from the video, then switch it off and sign from memory.")
        with pr:
            c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
            p_cam = c1.number_input("Camera", 0, 5, 0, key="cam_practice")
            p_run = c2.toggle("▶️ Start camera", key="run_practice",
                              on_change=_only_this_camera, args=("run_practice",))
            p_result = st.empty()
            p_frame = st.empty()
            p_status = st.empty()
            p_tip = st.empty()
            if log:
                last = log[-1]
                getattr(p_result, {"correct": "success", "close": "warning"}.get(last["verdict"], "error"))(
                    f"**{last['target']}**: {last['message']}")
            if not p_run:
                p_frame.info(CAMERA_HELP)

        if log:
            with st.expander(f"Practice history ({len(log)})", expanded=False):
                import pandas as pd

                hist = pd.DataFrame(log)[["target", "verdict", "recognised_as", "confidence"]]
                st.dataframe(hist.iloc[::-1], width="stretch", hide_index=True)
                h1, h2 = st.columns(2)
                h1.download_button("⬇️ Save results (.csv)", hist.to_csv(index=False).encode("utf-8"),
                                   "psl_practice_results.csv", "text/csv", width="stretch")
                h2.button("🗑️ Clear history", on_click=clear_practice_log, width="stretch", key="practice_clear")
                st.caption("Send me this file: it shows exactly which signs the model gets wrong for you.")

with tab_upload:
    up = st.file_uploader("Video of PSL signing", type=["mp4", "mov", "avi", "webm", "mkv"])
    if up is not None:
        c1, c2 = st.columns([3, 2], gap="large")
        c1.video(up)
        if c2.button("Recognise signs", type="primary", width="stretch"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tmp:
                tmp.write(up.getvalue())
            bar = c2.progress(0.0, text="Analysing video...")
            try:
                preds = recognise_video(tmp.name, rec, prob_threshold=threshold, cos_threshold=cos_threshold,
                                        progress=lambda f: bar.progress(f, text=f"Analysing video... {f:.0%}"))
                ss.preds, ss.audio = preds, None
                bar.empty()
                if not preds:
                    c2.warning("No signing detected: no hands were seen in the signing space.")
            except Exception as exc:  # noqa: BLE001
                c2.error(f"Could not process video: {exc}")
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    st.markdown("##### Translation")
    render_sentence(st.empty(), ss.preds)
    controls(ss.preds, "upload")
    render_history(ss.preds, "upload")

with tab_vocab:
    st.markdown(
        """
**Data source:** the [PSL dictionary (psl.org.pk)](https://psl.org.pk) videos, downloaded with
[Mustafahubs/psl-sign-language-dataset](https://github.com/Mustafahubs/psl-sign-language-dataset).
The pipeline code is MIT-licensed; **the videos and translations belong to the PSL dictionary**, so
this app is for research and education only.

**What it can do:** recognise *isolated* dictionary signs and alphabet letters, one at a time,
from the vocabulary below.

**What it cannot do (yet):**
- **Continuous signing.** Lower your hands between signs, otherwise signs merge into one segment.
- **Real PSL grammar.** The translation lists the signed words in order and adds nothing that wasn't signed.
- **Signer independence.** The dictionary has one signer per word, so accuracy for other people is lower.
- **Words outside the vocabulary.** These are shown as "not recognised", never guessed.
"""
    )
    import pandas as pd

    df = pd.DataFrame(rec.classes)[["english", "roman", "urdu", "category"]]
    q = st.text_input("Search the vocabulary", placeholder="e.g. water, pani, colors")
    if q:
        ql = q.lower()
        df = df[df.apply(lambda r: any(ql in str(v).lower() for v in r.values), axis=1)]
    st.caption(f"{len(df)} entries")
    lc, rc = st.columns([3, 2], gap="large")
    with lc:
        st.markdown("Click a row to see how it is signed.")
        sel = st.dataframe(df, width="stretch", hide_index=True, on_select="rerun",
                           selection_mode="single-row", key="vocab_table", height=460)
    with rc:
        st.markdown("##### 🎬 How to sign it")
        rows = sel.selection.rows if sel and sel.selection else []
        if not rows:
            st.info("Select a word in the table (search above to find it quickly).")
        else:
            r = df.iloc[rows[0]]
            st.markdown(f"**{r['english']}** · {r['roman']} · <span class='urdu'>{r['urdu']}</span>",
                        unsafe_allow_html=True)
            vids = reference_videos().get(str(r["english"]).strip().lower(), [])
            if vids:
                st.video(str(vids[0]), loop=True, autoplay=True, muted=True)
                if len(vids) > 1:
                    st.caption(f"{len(vids)} variants; open ▶ from a message to see all of them.")
                st.caption("Video: PSL dictionary (psl.org.pk). The signer shows each sign twice.")
            else:
                st.warning("No dictionary video for this word is downloaded.")

# --------------------------------------------------------------------------- #
# Model & data: download / feature extraction / training progress
# --------------------------------------------------------------------------- #

_camera_on = bool(ss.get("run_cam") or ss.get("run_practice"))


@st.fragment(run_every=None if _camera_on else 15)  # live refresh, paused while a camera loop runs
def status_panel() -> None:
    import pandas as pd

    counts = status.pipeline_counts()
    tr = status.training_status()
    cal = status.calibration() or {}

    st.markdown("##### Data pipeline")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Videos downloaded", f"{counts['videos']:,}", help="Dictionary videos on disk (psl.org.pk)")
    m2.metric("Words downloaded", f"{counts['words']:,}")
    m3.metric("Videos with landmarks", f"{counts['features']:,}",
              delta=f"{counts['features'] - counts['videos']:,} to go" if counts["features"] < counts["videos"]
              else "all done", delta_color="off")
    m4.metric("Words in the app model", f"{len(rec.classes):,}",
              help="The app keeps using this model until a new training run finishes.")
    if counts["videos"]:
        st.progress(min(1.0, counts["features"] / counts["videos"]),
                    text=f"Landmark extraction: {counts['features'] / counts['videos']:.0%}")
    st.caption(f"Training set last built {status.ago(counts['dataset_built'])}: "
               f"{counts['dataset_classes']:,} words, {counts['dataset_segments']:,} sign repetitions.")

    st.markdown("##### Training")
    if not tr:
        st.info("No training run recorded yet.")
    else:
        mode = {"calib": "Step 1 of 2: evaluation & calibration", "final": "Step 2 of 2: final app model"}.get(
            tr.get("mode"), tr.get("mode", ""))
        ep, n_ep = tr.get("epoch", 0), max(1, tr.get("epochs", 1))
        hist = tr.get("history", [])
        if tr.get("state") == "done":
            st.success(f"Last run finished {status.ago(tr.get('finished'))} ({mode}, "
                       f"{tr.get('classes', 0):,} words, {n_ep} epochs).")
        elif tr.get("stale"):
            st.warning(f"{mode}: stopped at epoch {ep}/{n_ep} (no update {status.ago(tr.get('updated'))}).")
        else:
            elapsed = time.time() - tr.get("started", time.time())
            eta = elapsed / ep * (n_ep - ep) if ep else None
            label = "calibrating thresholds..." if tr.get("state") == "calibrating" else (
                f"epoch {ep}/{n_ep}" + (f" · about {eta / 60:.0f} min left" if eta else ""))
            st.progress(ep / n_ep, text=f"🏋️ {mode}: {label}")
        vals = [h for h in hist if "val_top1" in h]
        t1, t2, t3 = st.columns(3)
        t1.metric("Words being trained", f"{tr.get('classes', 0):,}")
        t2.metric("Training loss", f"{hist[-1]['loss']:.3f}" if hist else "–")
        t3.metric("Validation top-1", f"{vals[-1]['val_top1']:.1%}" if vals else "–",
                  help="Held-out repetition of each word, same signer.")

    if cal:
        st.markdown("##### Measured accuracy (latest evaluation)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top-1", f"{cal['top1_accuracy_no_rejection']:.1%}")
        c2.metric("Top-5", f"{cal['top5_accuracy_no_rejection']:.1%}")
        c3.metric("Accuracy when accepted", f"{cal['accuracy_of_accepted']:.1%}")
        c4.metric("Unknown signs accepted", f"{cal['unknown_false_accept_rate']:.1%}",
                  help="Words the model never saw that it wrongly accepted. Target: 10% or less.")
        by_cat = cal.get("top1_by_category") or {}
        if by_cat:
            df_cat = pd.DataFrame(sorted(by_cat.items(), key=lambda kv: kv[1]), columns=["category", "top-1"])
            st.dataframe(df_cat, hide_index=True, width="stretch", height=min(420, 36 + 35 * len(df_cat)),
                         column_config={"top-1": st.column_config.ProgressColumn(
                             "top-1 accuracy", format="percent", min_value=0.0, max_value=1.0)})
            st.caption("Weakest categories first. Same-signer numbers: expect lower accuracy for other people.")


with tab_status:
    status_panel()

# --------------------------------------------------------------------------- #
# Camera loops run last, so every tab above is already drawn while they run.
# --------------------------------------------------------------------------- #

if ss.get("run_cam"):
    def _on_live(p: Prediction) -> None:
        ss.preds.append(p)
        render_latest(latest_box, ss.preds)
        render_sentence(sentence_box, ss.preds)

    camera_loop("run_cam", cam_index, frame_box, status_box, tip_box, _on_live)

elif ss.get("run_practice") and ss.get("practice_target"):
    def _on_practice(p: Prediction) -> None:
        tgt = ss.practice_target
        verdict, message = judge(p, tgt, lang)
        ss.practice_log.append({
            "target": tgt["english"], "verdict": verdict, "message": message,
            "recognised_as": p.best.english if p.best else "", "accepted": p.accepted,
            "confidence": round(p.best.probability, 3) if p.best else 0.0,
        })
        getattr(p_result, {"correct": "success", "close": "warning"}.get(verdict, "error"))(
            f"**{tgt['english']}**: {message}")

    camera_loop("run_practice", p_cam, p_frame, p_status, p_tip, _on_practice)
