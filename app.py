"""Streamlit interactive web demo for ClearVision (clearvision-team05)."""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from pathlib import Path

import streamlit as st
from PIL import Image
from team05 import (
    adjust_gamma,
    analyze_image,
    apply_clahe,
    dehaze_dark_channel,
    denoise_bilateral,
    recommend_pipeline,
)

from src.detector import detect_objects

SAMPLES_DIR = Path("samples")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _load_input_image() -> tuple[Image.Image | None, str]:
    st.sidebar.header("1. 이미지 선택")
    samples = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS) if SAMPLES_DIR.exists() else []
    mode = st.sidebar.radio("입력 방식", ["이미지 업로드"] + (["샘플 이미지 선택"] if samples else []), label_visibility="collapsed")
    if mode == "샘플 이미지 선택":
        selected = st.sidebar.selectbox("샘플 파일", samples, format_func=lambda p: p.name)
        with Image.open(selected) as im:
            return im.convert("RGB"), f"sample_{selected.name}"
    uploaded = st.sidebar.file_uploader("야간·안개 이미지 업로드", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        return None, ""
    raw = uploaded.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB"), f"upload_{hashlib.md5(raw).hexdigest()[:8]}"


def _format_labels(objects: list[dict]) -> str:
    labels = [obj["label"] for obj in objects]
    return ", ".join(f"{k} {v}개" for k, v in Counter(labels).most_common()) if labels else "탐지된 객체 없음"


def main() -> None:
    st.set_page_config(page_title="ClearVision Demo", layout="wide")
    st.title("ClearVision (`clearvision-team05`) 객체 탐지 비교 데모")

    original, img_id = _load_input_image()
    if original is None:
        st.info("왼쪽 사이드바에서 야간·안개 이미지를 업로드하거나 샘플을 선택해 주세요.")
        return

    metrics = analyze_image(original)
    recs = recommend_pipeline(original)
    rec_map = {r["func"]: r["params"] for r in recs}

    st.subheader("이미지 상태 진단 (`analyze_image`)")
    cols = st.columns(4)
    cols[0].metric("평균 밝기", f"{metrics['brightness']:.1f} / 255")
    cols[1].metric("휘도 대비", f"{metrics['contrast']:.1f}")
    cols[2].metric("추정 노이즈", f"{metrics['noise']:.2f}")
    cols[3].metric("안개 지수", f"{metrics['haze']:.2f}")
    if recs:
        st.success("자동 추천: " + " / ".join(f"**{r['func']}** ({r['reason']})" for r in recs))
    else:
        st.info("자동 추천: 추가 보정이 필요 없는 양호한 이미지입니다.")

    st.sidebar.header("2. 전처리 파라미터 (추천값 기본 세팅)")
    use_gamma = st.sidebar.checkbox("감마 보정 (adjust_gamma)", "adjust_gamma" in rec_map, key=f"ug_{img_id}")
    gamma = st.sidebar.slider("gamma", 0.20, 2.00, float(rec_map.get("adjust_gamma", {}).get("gamma", 0.50)), 0.05, key=f"g_{img_id}", disabled=not use_gamma)

    use_clahe = st.sidebar.checkbox("국소 대비 (apply_clahe)", "apply_clahe" in rec_map, key=f"uc_{img_id}")
    clip_limit = st.sidebar.slider("clip_limit", 0.5, 6.0, float(rec_map.get("apply_clahe", {}).get("clip_limit", 2.0)), 0.1, key=f"c_{img_id}", disabled=not use_clahe)

    use_denoise = st.sidebar.checkbox("노이즈 제거 (denoise_bilateral)", "denoise_bilateral" in rec_map, key=f"ud_{img_id}")
    d_val = st.sidebar.slider("d (필터 직경)", 3, 15, int(rec_map.get("denoise_bilateral", {}).get("d", 9)), 2, key=f"d_{img_id}", disabled=not use_denoise)
    sigma_val = float(rec_map.get("denoise_bilateral", {}).get("sigma_color", 75.0))

    use_dehaze = st.sidebar.checkbox("안개 제거 (dehaze_dark_channel)", "dehaze_dark_channel" in rec_map, key=f"uh_{img_id}")
    omega = st.sidebar.slider("omega", 0.10, 1.00, float(rec_map.get("dehaze_dark_channel", {}).get("omega", 0.85)), 0.05, key=f"o_{img_id}", disabled=not use_dehaze)

    score_th = st.sidebar.slider("탐지 신뢰도 임계값", 0.10, 0.95, 0.50, 0.05)

    processed = original.copy()
    if use_gamma:
        processed = adjust_gamma(processed, gamma=gamma)
    if use_clahe:
        processed = apply_clahe(processed, clip_limit=clip_limit)
    if use_denoise:
        processed = denoise_bilateral(processed, d=d_val, sigma_color=sigma_val, sigma_space=sigma_val)
    if use_dehaze:
        processed = dehaze_dark_channel(processed, omega=omega)

    with st.spinner("객체 탐지 실행 중..."):
        before = detect_objects(original, score_threshold=score_th)
        after = detect_objects(processed, score_threshold=score_th)

    st.subheader("객체 탐지 비교 (Before vs After)")
    s1, s2 = st.columns(2)
    s1.metric("탐지 객체 수", f"{after['count']}개", delta=f"{after['count'] - before['count']:+d}개 (Before: {before['count']}개)")
    s2.metric("평균 신뢰도", f"{after['mean_score']:.2%}", delta=f"{after['mean_score'] - before['mean_score']:+.2%} (Before: {before['mean_score']:.2%})")

    left, right = st.columns(2)
    left.markdown("### Before (원본)")
    left.image(before["image"], use_container_width=True)
    left.caption("탐지 내역: " + _format_labels(before["objects"]))
    right.markdown("### After (ClearVision 전처리)")
    right.image(after["image"], use_container_width=True)
    right.caption("탐지 내역: " + _format_labels(after["objects"]))

    buf = io.BytesIO()
    processed.save(buf, format="PNG")
    st.download_button("전처리 결과 이미지 다운로드 (PNG)", buf.getvalue(), "clearvision_after.png", "image/png")


if __name__ == "__main__":
    main()