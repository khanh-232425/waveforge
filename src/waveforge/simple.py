"""Single-screen WaveForge Simple v2; numerical work stays in the v1 engine."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import soundfile as sf
import streamlit as st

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
from waveforge.visualization import feature_figure

ROOT = Path.cwd() / ".cache" / "waveforge-simple"
# Small compressed uploads can expand to millions of channel samples. This bound
# covers about six minutes of stereo 44.1 kHz audio without changing v1 defaults.
SIMPLE_MAX_SAMPLES = 32_000_000
LABELS = {
    "trim": "Cắt đoạn",
    "channels": "Xử lý kênh",
    "rate": "Tần số lấy mẫu",
    "normalize": "Chuẩn hóa âm lượng",
    "speed": "Đổi tốc độ (đổi cao độ)",
    "stretch": "Kéo thời gian (giữ cao độ)",
    "noise": "Thêm tiếng ồn trắng",
    "rir": "Thêm vang phòng",
    "fade": "Âm lượng lên xuống",
    "specaugment": "Che vùng phổ (SpecAugment)",
}
PREP = ("trim", "channels", "rate", "normalize")
WAVE = ("speed", "stretch", "noise", "rir", "fade")
DEFAULT = {
    "trim": "Giữ toàn bộ",
    "channels": "Giữ nguyên",
    "rate": "Giữ nguyên",
    "normalize": "Không đổi",
    "speed": "Nhanh hơn",
    "stretch": "Chậm hơn",
    "noise": "Nhẹ",
    "rir": "Vang vừa",
    "fade": "Nghiên cứu",
    "specaugment": "Vừa",
}
CHOICES = {
    "trim": ("Giữ toàn bộ", "5 giây đầu", "10 giây đầu"),
    "channels": ("Giữ nguyên", "Gộp mono", "Kênh trái", "Kênh phải"),
    "rate": ("Giữ nguyên", "16 kHz", "44.1 kHz"),
    "normalize": ("Không đổi", "Đỉnh 90%", "RMS 20%"),
    "speed": ("Chậm hơn", "Nhanh hơn"),
    "stretch": ("Chậm hơn", "Nhanh hơn"),
    "noise": ("Nhẹ", "Rõ"),
    "rir": ("Vang nhẹ", "Vang vừa"),
    "fade": ("Nghiên cứu", "Ít đoạn"),
    "specaugment": ("Nhẹ", "Vừa", "Mạnh"),
}


def available(steps: list[str]) -> list[str]:
    """Only append operations that can execute in their visible order."""
    if "specaugment" in steps:
        return []
    if any(kind in WAVE for kind in steps):
        return [kind for kind in (*WAVE, "specaugment") if kind not in steps]
    latest = max((PREP.index(k) for k in steps if k in PREP), default=-1)
    return [kind for kind in PREP[latest + 1 :] if kind not in steps] + [
        kind for kind in (*WAVE, "specaugment") if kind not in steps
    ]


def configuration(steps: list[str], choices: dict[str, str], rir_path: str = "") -> PipelineConfig:
    """Map simple presets to the validated v1 contract, preserving visible stage order."""
    trim = choices.get("trim", DEFAULT["trim"])
    channel = choices.get("channels", DEFAULT["channels"])
    rate = choices.get("rate", DEFAULT["rate"])
    norm = choices.get("normalize", DEFAULT["normalize"])
    prep = Preprocess(
        trim_end={"5 giây đầu": 5.0, "10 giây đầu": 10.0}.get(trim),
        channels="mono"
        if channel == "Gộp mono"
        else "select"
        if channel.startswith("Kênh")
        else "preserve",
        channel_index=1 if channel == "Kênh phải" else 0,
        sample_rate={"16 kHz": 16000, "44.1 kHz": 44100}.get(rate),
        normalization="peak" if norm == "Đỉnh 90%" else "rms" if norm == "RMS 20%" else "none",
        target=0.2 if norm == "RMS 20%" else 0.9,
    )
    stages: list[Stage] = []
    for kind in steps:
        value = choices.get(kind, DEFAULT[kind])
        if kind == "speed":
            stages.append(
                Speed(enabled=True, rate=Parameter(value=0.85 if value == "Chậm hơn" else 1.15))
            )
        elif kind == "stretch":
            stages.append(
                Stretch(enabled=True, rate=Parameter(value=0.85 if value == "Chậm hơn" else 1.15))
            )
        elif kind == "noise":
            stages.append(Noise(enabled=True, level=Parameter(value=30 if value == "Nhẹ" else 15)))
        elif kind == "rir":
            stages.append(
                RIR(
                    enabled=True,
                    path=rir_path,
                    wet=Parameter(value=0.35 if value == "Vang nhẹ" else 0.7),
                )
            )
        elif kind == "fade":
            stages.append(Fade(enabled=True, segments=16 if value == "Nghiên cứu" else 8))
        elif kind == "specaugment":
            count, width = {"Nhẹ": (1, 5), "Vừa": (2, 10), "Mạnh": (3, 20)}[value]
            stages.append(
                SpecAugment(
                    enabled=True,
                    time_masks=count,
                    frequency_masks=count,
                    time_width=width,
                    frequency_width=min(width, 16),
                )
            )
    # The UI needs features only for SpecAugment. A 512-sample hop bounds the
    # otherwise unnecessary STFT allocation for long single-file WAV renders.
    stages.insert(len(stages) - int("specaugment" in steps), Features(hop=512))
    return PipelineConfig(
        name="WaveForge Simple v2",
        preprocessing=prep,
        stages=tuple(stages),
        output=Output(representation="features"),
        max_samples=SIMPLE_MAX_SAMPLES,
        max_feature_elements=40_000_000,
    )


def wav_bytes(audio: AudioBuffer) -> bytes:
    """Return actual float32 WAV samples, including values outside [-1, 1]."""
    buffer = io.BytesIO()
    sf.write(buffer, audio.samples.T, audio.sample_rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def remember_upload(data: bytes, name: str, folder: str) -> Path:
    digest = hashlib.sha256(data).hexdigest()
    suffix = Path(name).suffix.lower() or ".wav"
    path = ROOT / folder / f"{digest}{suffix}"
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


def main() -> None:
    st.set_page_config(page_title="WaveForge Simple v2", page_icon="〰️", layout="centered")
    st.markdown(
        """<style>.block-container{max-width:820px;padding-top:2rem}
    h1{letter-spacing:-.04em} [data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px}
    button[kind="primary"]{border-radius:999px}</style>""",
        unsafe_allow_html=True,
    )
    st.title("〰 WaveForge Simple")
    st.caption("Mở file → thêm bước → nghe thử → lưu WAV")
    upload = st.file_uploader("Mở file âm thanh", type=["wav", "mp3", "flac", "m4a", "mp4"])
    if upload is None:
        st.info("Chọn một file để bắt đầu.")
        return
    data = upload.getvalue()
    source_id = hashlib.sha256(data).hexdigest()
    if st.session_state.get("simple_source") != source_id:
        st.session_state.simple_source = source_id
        st.session_state.simple_steps = []
        st.session_state.simple_adding = False
    try:
        source = remember_upload(data, upload.name, "sources")
        original, metadata = decode(source, max_samples=SIMPLE_MAX_SAMPLES)
    except Exception as error:
        detail = str(error)
        if "Decoded audio exceeds sample resource limit" in detail:
            detail = (
                "Âm thanh sau giải mã vượt 32 triệu mẫu tính tổng các kênh; hãy dùng đoạn ngắn hơn."
            )
        st.error(f"Không mở được file: {detail}")
        return
    st.caption(
        "Giới hạn: 128 MB khi tải lên; tối đa 32 triệu mẫu sau giải mã (tính tổng các kênh)."
    )
    st.caption(
        f"{upload.name} · {metadata['duration']:.2f} giây · {original.sample_rate:,} Hz · {original.samples.shape[0]} kênh"
    )
    steps: list[str] = st.session_state.simple_steps
    st.subheader("Các bước")
    if not steps:
        st.write("Chưa có bước nào. Bản đang chỉnh giống bản gốc.")
    choices: dict[str, str] = {}
    rir_path = ""
    for index, kind in enumerate(steps):
        with st.container(border=True):
            left, right = st.columns([5, 1])
            left.markdown(f"**{index + 1}. {LABELS[kind]}**")
            if right.button("Bỏ", key=f"remove-{kind}"):
                steps.remove(kind)
                st.rerun()
            choices[kind] = st.radio(
                "Mức",
                CHOICES[kind],
                index=CHOICES[kind].index(DEFAULT[kind]),
                horizontal=True,
                key=f"choice-{kind}",
                label_visibility="collapsed",
            )
            if kind == "rir":
                impulse = st.file_uploader(
                    "Mở file tiếng vang (WAV/FLAC)", type=["wav", "flac"], key="rir-file"
                )
                if impulse is not None:
                    rir_path = str(remember_upload(impulse.getvalue(), impulse.name, "impulses"))
                else:
                    st.info("Bước này cần một file đáp ứng xung phòng.")
    if st.button("＋ Thêm bước", disabled=not available(steps)):
        st.session_state.simple_adding = not st.session_state.simple_adding
    if st.session_state.simple_adding:
        st.caption("Chọn kỹ thuật tiếp theo")
        for kind in available(steps):
            if st.button(LABELS[kind], key=f"add-{kind}"):
                steps.append(kind)
                st.session_state.simple_adding = False
                st.rerun()
    st.subheader("Nghe so sánh")
    left, right = st.columns(2)
    with left:
        st.markdown("**Gốc**")
        st.audio(wav_bytes(original), format="audio/wav")
    # Never expose a result from an earlier configuration while processing or on failure.
    with right:
        st.markdown("**Đang chỉnh**")
        playback_slot = st.empty()
        save_slot = st.empty()
        playback_slot.empty()
        save_slot.empty()
        try:
            config = configuration(steps, choices, rir_path)
            with st.spinner("Đang tạo bản nghe thử…"):
                result, output = render(original, source_id, config)
        except Exception as error:
            st.error(f"Chưa tạo được bản đang chỉnh: {error}")
            return
        playback_slot.audio(output, format="audio/wav")
        save_slot.download_button(
            "Lưu file WAV",
            data=output,
            file_name=f"{Path(upload.name).stem}-waveforge.wav",
            mime="audio/wav",
            type="primary",
            width="stretch",
        )
    if "specaugment" in steps:
        before = result.intermediates["features"]
        after = result.features.values
        bounds = (float(min(before.min(), after.min())), float(max(before.max(), after.max())))
        st.caption("SpecAugment chỉ thay đổi phổ. Âm thanh bên trên là kết quả trước bước che phổ.")
        a, b = st.columns(2)
        a.plotly_chart(
            feature_figure(before, result.features.metadata, "Phổ trước", limits=bounds),
            width="stretch",
        )
        b.plotly_chart(
            feature_figure(after, result.features.metadata, "Phổ sau", limits=bounds),
            width="stretch",
        )
