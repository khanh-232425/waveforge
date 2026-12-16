"""Single-screen WaveForge editor. All audio and feature processing uses the v1 engine."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
from scipy.io import wavfile

from waveforge.audio import AudioBuffer, decode
from waveforge.config import (
    RIR,
    Fade,
    Features,
    Noise,
    Output,
    Parameter,
    PipelineConfig,
    Preprocess,
    SpecAugment,
    Speed,
    Stage,
    Stretch,
)
from waveforge.pipeline import PipelineResult, execute
from waveforge.simple_player import media_url, player_html

ROOT = Path.cwd() / ".cache" / "waveforge-simple"
SIMPLE_MAX_SAMPLES = 32_000_000
RENDER_REVISION = 2
PREP = ("trim", "channels", "rate", "normalize")
WAVE = ("speed", "stretch", "noise", "rir", "fade")
TITLES = {
    "trim": "Trim Audio",
    "channels": "Choose Channels",
    "rate": "Sample Rate",
    "normalize": "Balance Volume",
    "speed": "Change Speed",
    "stretch": "Stretch Time",
    "noise": "Add White Noise",
    "rir": "Room Reverb",
    "fade": "Fade Down & Up",
    "specaugment": "Mask the Spectrogram",
}
EXPLAIN = {
    "trim": "Keep just the part you want to hear.",
    "channels": "Keep both channels, blend them, or listen to one side.",
    "rate": "Convert the audio to a different sample rate.",
    "normalize": "Adjust the whole recording to a useful volume.",
    "speed": "Play faster or slower; the pitch changes too.",
    "stretch": "Change the length while keeping the pitch close to the original.",
    "noise": "Mix in a little steady background hiss.",
    "rir": "Add the echo of a simulated room, or use your own impulse file.",
    "fade": "Dip the volume and bring it back at several moments.",
    "specaugment": "Hide time and frequency strips in a spectrogram; the WAV stays the same.",
}
NOTICE = {
    "trim": "Notice where the After timeline ends.",
    "channels": "Notice how the channel mix changes; the image may look similar.",
    "rate": "The frequency range stays honest; the change can look subtle.",
    "normalize": "Notice how the colors shift as the overall level changes.",
    "speed": "Notice that the After timeline is shorter or longer; pitch changes.",
    "stretch": "Notice the different duration with a similar pitch pattern.",
    "noise": "Notice faint energy spread across the frequency range.",
    "rir": "Notice the echoes trailing after sounds.",
    "fade": "Notice the brief darker dips in time.",
    "specaugment": "The peach outlines mark masked time strips and frequency bands. WAV audio is unchanged.",
}
PRESETS = {
    "channels": ("Keep Both", "Mix to Mono", "Left Only", "Right Only"),
    "rate": ("Keep Original", "16 kHz", "44.1 kHz"),
    "normalize": ("Keep Level", "Even Out Peaks", "More Presence"),
    "speed": ("Slightly Slower", "Much Slower", "Slightly Faster", "Much Faster"),
    "stretch": ("Slightly Slower", "Much Slower", "Slightly Faster", "Much Faster"),
    "noise": ("Light Hiss", "Noticeable Hiss"),
    "rir": ("Small Room", "Large Room", "My Room File"),
    "fade": ("A Few Dips", "Many Dips"),
    "specaugment": ("Light", "Medium", "Strong"),
}
DEFAULT = {
    "trim": "Selected Part",
    "channels": "Keep Both",
    "rate": "Keep Original",
    "normalize": "Even Out Peaks",
    "speed": "Slightly Slower",
    "stretch": "Slightly Slower",
    "noise": "Light Hiss",
    "rir": "Small Room",
    "fade": "Many Dips",
    "specaugment": "Medium",
}


@dataclass(frozen=True)
class Step:
    kind: str
    preset: str
    start: float = 0.0
    end: float | None = None
    impulse_path: str = ""


def available(steps: list[Step]) -> list[str]:
    kinds = [step.kind for step in steps]
    if "specaugment" in kinds:
        return []
    if any(kind in WAVE for kind in kinds):
        return [kind for kind in (*WAVE, "specaugment") if kind not in kinds]
    latest = max((PREP.index(kind) for kind in kinds if kind in PREP), default=-1)
    return [kind for kind in PREP[latest + 1 :] if kind not in kinds] + [
        kind for kind in (*WAVE, "specaugment") if kind not in kinds
    ]


def room_impulse(preset: str, sample_rate: int) -> str:
    """Create a deterministic synthetic room impulse, then use the v1 RIR stage."""
    if preset not in ("Small Room", "Large Room"):
        raise ValueError("Choose a room preset or upload an impulse file")
    seconds = 0.18 if preset == "Small Room" else 0.55
    length = max(8, round(sample_rate * seconds))
    impulse = np.zeros(length, dtype=np.float32)
    impulse[0] = 1
    taps = (
        ((0.016, 0.35), (0.037, 0.23), (0.074, 0.12))
        if preset == "Small Room"
        else ((0.043, 0.5), (0.097, 0.36), (0.19, 0.22), (0.33, 0.1))
    )
    for delay, gain in taps:
        impulse[min(length - 1, round(delay * sample_rate))] += gain
    path = ROOT / "rooms" / f"{preset.replace(' ', '-').lower()}-{sample_rate}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        wavfile.write(path, sample_rate, impulse)
    return str(path)


def configuration(steps: list[Step], source_rate: int) -> PipelineConfig:
    by_kind = {step.kind: step for step in steps}
    trim = by_kind.get("trim")
    channel = by_kind.get("channels")
    rate = by_kind.get("rate")
    normalize = by_kind.get("normalize")
    channel_choice = channel.preset if channel else "Keep Both"
    rate_choice = rate.preset if rate else "Keep Original"
    norm_choice = normalize.preset if normalize else "Keep Level"
    prep = Preprocess(
        trim_start=trim.start if trim else 0,
        trim_end=trim.end if trim else None,
        channels="mono"
        if channel_choice == "Mix to Mono"
        else "select"
        if channel_choice in ("Left Only", "Right Only")
        else "preserve",
        channel_index=1 if channel_choice == "Right Only" else 0,
        sample_rate={"16 kHz": 16000, "44.1 kHz": 44100}.get(rate_choice),
        normalization="peak"
        if norm_choice == "Even Out Peaks"
        else "rms"
        if norm_choice == "More Presence"
        else "none",
        target=0.2 if norm_choice == "More Presence" else 0.9,
    )
    stages: list[Stage] = []
    for step in steps:
        choice = step.preset
        if step.kind == "speed":
            stages.append(
                Speed(
                    enabled=True,
                    rate=Parameter(
                        value={
                            "Slightly Slower": 0.9,
                            "Much Slower": 0.7,
                            "Slightly Faster": 1.1,
                            "Much Faster": 1.3,
                        }[choice]
                    ),
                )
            )
        elif step.kind == "stretch":
            stages.append(
                Stretch(
                    enabled=True,
                    rate=Parameter(
                        value={
                            "Slightly Slower": 0.9,
                            "Much Slower": 0.7,
                            "Slightly Faster": 1.1,
                            "Much Faster": 1.3,
                        }[choice]
                    ),
                )
            )
        elif step.kind == "noise":
            stages.append(
                Noise(enabled=True, level=Parameter(value=30 if choice == "Light Hiss" else 15))
            )
        elif step.kind == "rir":
            path = (
                step.impulse_path
                if choice == "My Room File"
                else room_impulse(choice, prep.sample_rate or source_rate)
            )
            stages.append(
                RIR(
                    enabled=True,
                    path=path,
                    wet=Parameter(value=0.45 if choice == "Small Room" else 0.7),
                )
            )
        elif step.kind == "fade":
            stages.append(
                Fade(
                    enabled=True,
                    segments=8 if choice == "A Few Dips" else 16,
                    ratio=Parameter(value=0.01 if choice == "A Few Dips" else 0.02),
                )
            )
        elif step.kind == "specaugment":
            count, width = {"Light": (1, 5), "Medium": (2, 10), "Strong": (3, 20)}[choice]
            stages.append(
                SpecAugment(
                    enabled=True,
                    time_masks=count,
                    frequency_masks=count,
                    time_width=width,
                    frequency_width=min(width, 16),
                    fill="minimum",
                )
            )
    stages.insert(len(stages) - int("specaugment" in by_kind), Features(hop=512))
    return PipelineConfig(
        name="WaveForge Simple v2",
        preprocessing=prep,
        stages=tuple(stages),
        output=Output(representation="features"),
        max_samples=SIMPLE_MAX_SAMPLES,
        max_feature_elements=40_000_000,
    )


def wav_bytes(audio: AudioBuffer) -> bytes:
    buffer = io.BytesIO()
    wavfile.write(buffer, audio.sample_rate, audio.samples.T)
    return buffer.getvalue()


def remember_upload(data: bytes, name: str, folder: str) -> Path:
    digest = hashlib.sha256(data).hexdigest()
    path = ROOT / folder / f"{digest}{Path(name).suffix.lower() or '.wav'}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)
    return path


def render(
    audio: AudioBuffer, source_id: str, config: PipelineConfig
) -> tuple[PipelineResult, bytes]:
    result = execute(
        audio, config, source_id, retain="specaugment" in [s.kind for s in config.stages]
    )
    return result, wav_bytes(result.waveform)


def example_figure(
    source: AudioBuffer, source_id: str, prefix: list[Step], kind: str
) -> tuple[go.Figure, str]:
    """Real before/after core outputs from one bounded clip and one fixed preset."""
    clip = AudioBuffer(
        source.samples[:, : min(source.samples.shape[-1], source.sample_rate * 12)].copy(),
        source.sample_rate,
    )
    before = execute(clip, configuration(prefix, clip.sample_rate), source_id)
    sample = Step(
        kind,
        DEFAULT[kind],
        end=min(5.0, clip.samples.shape[-1] / clip.sample_rate) if kind == "trim" else None,
    )
    after = execute(clip, configuration([*prefix, sample], clip.sample_rate), source_id)
    common_max = min(before.waveform.sample_rate, after.waveform.sample_rate) / 2
    settings = Features(hop=512, fmax=common_max, n_mels=64)
    # Use the same feature settings for both images, including changes to sample rate.
    from waveforge.features import extract

    original_features = extract(before.waveform, settings, 15_000_000)
    if kind == "specaugment":
        # This stage affects features only. Use the actual masked result from execute.
        original_features = before.features
        altered_features = after.features
    else:
        altered_features = extract(after.waveform, settings, 15_000_000)
    a, b = original_features, altered_features
    lo = float(min(a.values.min(), b.values.min()))
    hi = float(max(a.values.max(), b.values.max()))
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Before", "After"),
        shared_yaxes=True,
        horizontal_spacing=0.06,
    )
    for col, feature in ((1, a), (2, b)):
        fig.add_trace(
            go.Heatmap(
                z=feature.values[0],
                x=feature.times,
                y=feature.frequencies,
                coloraxis="coloraxis",
                hovertemplate="%{x:.2f} s · %{y:.0f} Hz<br>%{z:.1f} dB<extra></extra>",
            ),
            row=1,
            col=col,
        )
    if kind == "specaugment":
        actual = next(p["actual"] for p in after.metadata["stages"] if p["stage"] == "specaugment")
        for mask in actual["masks"]:
            if not mask["width"]:
                continue
            if mask["axis"] == 2:
                x0 = b.times[mask["start"]]
                x1 = b.times[min(mask["start"] + mask["width"] - 1, len(b.times) - 1)]
                fig.add_shape(
                    type="rect",
                    xref="x2",
                    yref="y2",
                    x0=x0,
                    x1=x1,
                    y0=b.frequencies[0],
                    y1=b.frequencies[-1],
                    line=dict(color="#E86E55", width=2),
                    fillcolor="rgba(0,0,0,0)",
                )
            else:
                y0 = b.frequencies[mask["start"]]
                y1 = b.frequencies[min(mask["start"] + mask["width"] - 1, len(b.frequencies) - 1)]
                fig.add_shape(
                    type="rect",
                    xref="x2",
                    yref="y2",
                    x0=b.times[0],
                    x1=b.times[-1],
                    y0=y0,
                    y1=y1,
                    line=dict(color="#E86E55", width=2),
                    fillcolor="rgba(0,0,0,0)",
                )
    fig.update_layout(
        height=265,
        margin=dict(l=8, r=8, t=35, b=30),
        paper_bgcolor="#FFFDF8",
        plot_bgcolor="#FFFDF8",
        font=dict(color="#14223D", size=10),
        coloraxis=dict(
            colorscale="Viridis", cmin=lo, cmax=hi, colorbar=dict(title="dB", thickness=8, len=0.75)
        ),
        showlegend=False,
    )
    fig.update_xaxes(title_text="Time (s)", title_font_size=10)
    fig.update_yaxes(title_text="Frequency (Hz)", title_font_size=10, row=1, col=1)
    return fig, NOTICE[kind]


def _styles() -> None:
    st.markdown(
        """<style>
    .stApp {background:#FFF8ED;color:#14223D}
    [data-testid="stHeader"]{background:transparent}
    .block-container{max-width:1040px;padding-top:2.3rem;padding-bottom:3rem}
    h1,h2,h3,p,label{color:#14223D} h1{font-size:3.1rem;letter-spacing:-.055em;font-weight:900}
    h2{letter-spacing:-.035em} [data-testid="stCaptionContainer"]{color:#4F607D}
    [data-testid="stVerticalBlockBorderWrapper"]{border-radius:24px;border-color:#DCE3F4;background:#FFFDF8}
    [data-testid="stButton"] button,[data-testid="stDownloadButton"] button{
      border-radius:14px;font-weight:750;transition:background-color 150ms,box-shadow 150ms,transform 150ms}
    [data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover{
      box-shadow:0 5px 14px #14223D21;transform:translateY(-1px)}
    [data-testid="stButton"] button:active,[data-testid="stDownloadButton"] button:active{transform:translateY(0) scale(.98)}
    button:focus-visible,input:focus-visible,label:focus-visible{outline:3px solid #3157D5!important;outline-offset:3px}
    [data-testid="stButton"] button[kind="primary"],[data-testid="stDownloadButton"] button[kind="primary"]{
      background:#3157D5;color:white;border-color:#3157D5}
    [data-testid="stButton"] button[kind="primary"] p,[data-testid="stDownloadButton"] button[kind="primary"] p{color:white}
    [data-testid="stRadio"] label:has(input:checked){background:#DCE5FF;border-color:#3157D5;color:#14223D}
    [data-testid="stRadio"] label{border:1px solid #C7D2E8;border-radius:13px;padding:7px 11px;margin:3px}
    @media(prefers-reduced-motion:reduce){button{transition:none!important;transform:none!important}}
    </style>""",
        unsafe_allow_html=True,
    )


def _accept_upload(upload: object) -> str | None:
    try:
        data = upload.getvalue()  # type: ignore[attr-defined]
        name = upload.name  # type: ignore[attr-defined]
        path = remember_upload(data, name, "sources")
        audio, _ = decode(path, max_samples=SIMPLE_MAX_SAMPLES)
        st.session_state.simple_audio = audio
        st.session_state.simple_source = hashlib.sha256(data).hexdigest()
        st.session_state.simple_name = name
        st.session_state.simple_original_wav = wav_bytes(audio)
        st.session_state.simple_steps = []
        st.session_state.simple_applied_key = None
        st.session_state.simple_applied_wav = None
        st.session_state.simple_preview_key = None
        st.session_state.simple_panel_kind = None
        st.session_state.simple_changing = False
        return None
    except Exception as error:
        detail = str(error)
        if "Decoded audio exceeds sample resource limit" in detail:
            detail = "Decoded audio exceeds 32 million samples across all channels. Choose a shorter file."
        return f"Could not open this file: {detail}"


def _candidate(steps: list[Step], draft: Step, edit_index: int | None) -> list[Step]:
    updated = steps.copy()
    if edit_index is None:
        updated.append(draft)
    else:
        updated[edit_index] = draft
    return updated


def _clear_preview() -> None:
    st.session_state.simple_preview_key = None
    st.session_state.simple_preview_wav = None


def _render_current(
    audio: AudioBuffer, source_id: str, steps: list[Step]
) -> tuple[bytes | None, str | None]:
    try:
        config = configuration(steps, audio.sample_rate)
        key = (RENDER_REVISION, source_id, config.identity())
        if st.session_state.get("simple_applied_key") != key:
            st.session_state.simple_applied_wav = None
            with st.spinner("Processing your audio…"):
                _, output = render(audio, source_id, config)
            st.session_state.simple_applied_wav = output
            st.session_state.simple_applied_key = key
        return st.session_state.simple_applied_wav, None
    except Exception as error:
        st.session_state.simple_applied_wav = None
        st.session_state.simple_applied_key = None
        return None, str(error)


def _panel(audio: AudioBuffer, source_id: str, steps: list[Step]) -> None:
    kind = st.session_state.get("simple_panel_kind")
    index = st.session_state.get("simple_panel_index")
    if kind is None:
        st.markdown("### Choose an effect")
        options = available(steps)
        if not options:
            st.info(
                "All available effects are already in your chain. Edit or remove a chip to change it."
            )
        for i in range(0, len(options), 2):
            columns = st.columns(2)
            for column, option in zip(columns, options[i : i + 2], strict=False):
                if column.button(
                    "✦  " + TITLES[option], key=f"pick-{option}", use_container_width=True
                ):
                    st.session_state.simple_panel_kind = option
                    st.session_state.simple_panel_index = None
                    st.session_state.simple_draft = Step(option, DEFAULT[option])
                    st.session_state.simple_preview_key = None
                    st.rerun()
        if st.button("Cancel", key="cancel-picker"):
            st.session_state.simple_panel = False
            st.rerun()
        return
    draft: Step = st.session_state.simple_draft
    st.markdown(f"### ✦ {TITLES[kind]}")
    st.write(EXPLAIN[kind])
    if kind == "trim":
        duration = audio.samples.shape[-1] / audio.sample_rate
        maximum = round(duration, 2)
        if maximum < 0.1:
            st.warning("This clip is too short for the trim handles.")
        else:
            initial_end = draft.end if draft.end is not None else maximum
            start, end = st.slider(
                "Keep this part",
                0.0,
                maximum,
                (min(draft.start, maximum), min(initial_end, maximum)),
                0.1,
                key="draft-trim",
                on_change=_clear_preview,
            )
            draft = replace(draft, start=start, end=None if end >= maximum else end)
    else:
        presets = PRESETS[kind]
        choice = st.radio(
            "Choose a feel",
            presets,
            index=presets.index(draft.preset),
            horizontal=True,
            key=f"draft-{kind}",
            on_change=_clear_preview,
        )
        draft = replace(draft, preset=choice)
    if kind == "rir" and draft.preset == "My Room File":
        upload = st.file_uploader(
            "Room impulse file (WAV or FLAC)",
            type=["wav", "flac"],
            key="draft-room",
            on_change=_clear_preview,
        )
        if upload is not None:
            draft = replace(
                draft, impulse_path=str(remember_upload(upload.getvalue(), upload.name, "impulses"))
            )
        if not draft.impulse_path:
            st.info("Add a room impulse file to preview or apply this choice.")
    st.session_state.simple_draft = draft
    st.caption("EXAMPLE · Up to the first 12 seconds of your audio · " + DEFAULT[kind])
    prefix = steps[:index] if index is not None else steps
    example_key = (RENDER_REVISION, source_id, tuple(prefix), kind)
    try:
        if st.session_state.get("simple_example_key") != example_key:
            st.session_state.simple_example = example_figure(audio, source_id, prefix, kind)
            st.session_state.simple_example_key = example_key
        figure, note = st.session_state.simple_example
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
        st.caption(note)
    except Exception as error:
        st.info(f"Example unavailable for this clip: {error}")
    candidate_steps = _candidate(steps, draft, index)
    try:
        candidate_config = configuration(candidate_steps, audio.sample_rate)
        candidate_key = (RENDER_REVISION, source_id, candidate_config.identity())
        invalid = kind == "rir" and draft.preset == "My Room File" and not draft.impulse_path
    except Exception as error:
        candidate_key = None
        invalid = True
        st.error(f"Check this choice: {error}")
    if st.session_state.get("simple_preview_key") != candidate_key:
        st.session_state.simple_preview_key = None
        st.session_state.simple_preview_wav = None
    left, middle, right = st.columns(3)
    if left.button(
        "Visual Preview Above" if kind == "specaugment" else "▶ Preview",
        disabled=invalid or kind == "specaugment",
        use_container_width=True,
    ):
        try:
            with st.spinner("Making your preview…"):
                _, output = render(audio, source_id, candidate_config)
            st.session_state.simple_preview_key = candidate_key
            st.session_state.simple_preview_wav = output
            st.rerun()
        except Exception as error:
            st.error(f"Preview failed: {error}")
    if middle.button("Apply Effect", type="primary", disabled=invalid, use_container_width=True):
        try:
            if st.session_state.get("simple_preview_key") == candidate_key:
                output = st.session_state.simple_preview_wav
            else:
                with st.spinner("Applying your effect…"):
                    _, output = render(audio, source_id, candidate_config)
            st.session_state.simple_steps = candidate_steps
            st.session_state.simple_applied_key = (
                RENDER_REVISION,
                source_id,
                candidate_config.identity(),
            )
            st.session_state.simple_applied_wav = output
            st.session_state.simple_preview_key = None
            st.session_state.simple_preview_wav = None
            st.session_state.simple_panel = False
            st.session_state.simple_panel_kind = None
            st.rerun()
        except Exception as error:
            st.error(f"Could not apply this effect: {error}")
    if right.button("Cancel", use_container_width=True, key="cancel-settings"):
        st.session_state.simple_preview_key = None
        st.session_state.simple_preview_wav = None
        st.session_state.simple_panel = False
        st.session_state.simple_panel_kind = None
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="WaveForge Simple", page_icon="〰️", layout="wide")
    _styles()
    st.markdown("# 〰 WaveForge <span style='color:#3157D5'>Simple</span>", unsafe_allow_html=True)
    st.caption("Make your audio feel different in a few clicks.")
    if "simple_audio" not in st.session_state:
        st.markdown("### Open Audio")
        st.write("Drop a file here or choose one to start playing.")
        upload = st.file_uploader("Choose audio", type=["wav", "mp3", "flac", "m4a", "mp4"])
        if upload is not None:
            error = _accept_upload(upload)
            if error:
                st.error(error)
            else:
                st.rerun()
        return
    audio: AudioBuffer = st.session_state.simple_audio
    source_id: str = st.session_state.simple_source
    name: str = st.session_state.simple_name
    steps: list[Step] = st.session_state.simple_steps
    header, change = st.columns([5, 1])
    header.markdown(f"**🎵 {name}** · {audio.samples.shape[-1] / audio.sample_rate:.1f} sec")
    if change.button("Change File", use_container_width=True):
        st.session_state.simple_changing = True
        st.session_state.simple_change_nonce = st.session_state.get("simple_change_nonce", 0) + 1
    if st.session_state.get("simple_changing"):
        replacement = st.file_uploader(
            "Choose another audio file",
            type=["wav", "mp3", "flac", "m4a", "mp4"],
            key=f"change-file-{st.session_state.get('simple_change_nonce', 0)}",
        )
        if replacement is not None:
            error = _accept_upload(replacement)
            if error:
                st.error(error)
            else:
                st.rerun()
        if st.button("Keep Current File"):
            st.session_state.simple_changing = False
            st.rerun()
    st.markdown("## Listen & compare")
    player_slot = st.empty()
    player_slot.empty()
    applied_wav, error = _render_current(audio, source_id, steps)
    previewing = bool(
        st.session_state.get("simple_panel") and st.session_state.get("simple_preview_key")
    )
    edited_wav = st.session_state.simple_preview_wav if previewing else applied_wav
    if error:
        st.error(f"Edited audio is unavailable: {error}")
    if previewing:
        st.info(
            "Previewing a choice. Apply it to keep it, or Cancel to return to your edited audio."
        )
    original_url = media_url(st.session_state.simple_original_wav, "1.0")
    edited_url = media_url(edited_wav, "1.1") if edited_wav is not None else None
    with player_slot.container():
        markup = player_html(original_url, edited_url, name)
        if hasattr(st, "iframe"):
            st.iframe(markup, height=190, alt="Audio comparison player")
        else:
            components.html(markup, height=190, scrolling=False)
    st.markdown("## Your effects")
    if steps:
        for i in range(0, len(steps), 2):
            columns = st.columns(2)
            for j, column in enumerate(columns):
                index = i + j
                if index >= len(steps):
                    break
                step = steps[index]
                with column:
                    label = f"{index + 1} · {TITLES[step.kind]} · {step.preset}"
                    edit, remove = st.columns([5, 1])
                    if edit.button(
                        label,
                        key=f"edit-{index}",
                        help="Edit this effect",
                        use_container_width=True,
                    ):
                        st.session_state.simple_panel = True
                        st.session_state.simple_panel_kind = step.kind
                        st.session_state.simple_panel_index = index
                        st.session_state.simple_draft = step
                        st.session_state.simple_preview_key = None
                        st.rerun()
                    if remove.button(
                        "×", key=f"remove-{index}", help=f"Remove {TITLES[step.kind]}"
                    ):
                        st.session_state.simple_steps = steps[:index] + steps[index + 1 :]
                        st.session_state.simple_applied_key = None
                        st.session_state.simple_applied_wav = None
                        st.session_state.simple_preview_key = None
                        st.session_state.simple_panel = False
                        st.rerun()
    else:
        st.caption("Your audio is ready. Add an effect to make the first change.")
    if not st.session_state.get("simple_panel"):
        if st.button(
            "＋ Add Effect", type="primary", disabled=not available(steps), use_container_width=True
        ):
            st.session_state.simple_panel = True
            st.session_state.simple_panel_kind = None
            st.session_state.simple_panel_index = None
            st.rerun()
    else:
        with st.container(border=True):
            _panel(audio, source_id, steps)
    st.divider()
    st.markdown("### Ready to keep it?")
    st.caption("Save a new WAV with exactly the audio you hear under Edited.")
    if applied_wav is None or previewing:
        st.button("⬇ Save WAV", disabled=True, use_container_width=True)
    else:
        st.download_button(
            "⬇ Save WAV",
            data=applied_wav,
            file_name=f"{Path(name).stem}-waveforge.wav",
            mime="audio/wav",
            type="primary",
            use_container_width=True,
        )
