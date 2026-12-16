from __future__ import annotations
import os, tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from trackvision.processing import preprocess, quality_stats
from trackvision.segmentation import otsu_segmentation, kmeans_segmentation, watershed_segmentation, yolo_person_segmentation
from trackvision.metrics import binary_metrics
from trackvision.tracking import process_video

st.set_page_config(page_title="TRACKVISION", page_icon="🎯", layout="wide")
st.title("🎯 TRACKVISION")
st.caption("Image enhancement · pedestrian segmentation · multi-object tracking · motion analytics")
st.info("Research prototype. Track IDs are temporary video identities, not real-world identity recognition. Speed is not calibrated physical speed.")

page = st.sidebar.radio("Workspace", ["Video tracking", "Segmentation comparison", "Image processing lab", "Research notes"])


def load_bgr(upload):
    data = np.frombuffer(upload.getvalue(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None: raise ValueError("Could not decode this image.")
    return image

if page == "Video tracking":
    st.subheader("Uploaded-video pedestrian tracking")
    video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
    c1, c2, c3 = st.columns(3)
    with c1: tracker_label = st.selectbox("Tracking algorithm", ["ByteTrack", "BoT-SORT"])
    with c2: confidence = st.slider("Detection confidence", 0.10, 0.80, 0.25, 0.05)
    with c3: max_frames = st.number_input("Maximum frames", min_value=30, max_value=5000, value=600, step=30)
    steps = st.multiselect("Image-processing steps before detection", ["Median denoising", "CLAHE", "Unsharp masking", "FFT Gaussian low-pass"], default=["Median denoising", "CLAHE", "Unsharp masking"])
    st.caption("Default order: median denoising → CLAHE → unsharp masking. These are independently switchable for ablation experiments.")
    if video and st.button("Start TRACKVISION", type="primary"):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, video.name)
            with open(input_path, "wb") as f: f.write(video.getbuffer())
            output_path = os.path.join(temp_dir, "trackvision_output.mp4")
            csv_path = os.path.join(temp_dir, "trajectories.csv")
            progress = st.progress(0.0, text="Loading model and processing video...")
            try:
                summary = process_video(input_path, output_path, csv_path,
                    tracker="bytetrack.yaml" if tracker_label == "ByteTrack" else "botsort.yaml",
                    conf=float(confidence), max_frames=int(max_frames), preprocessing_steps=steps,
                    progress_callback=lambda value: progress.progress(value, text=f"Processing: {value*100:.0f}%"))
                progress.progress(1.0, text="Processing completed")
                st.success("Video processed.")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Frames", summary["frames_processed"])
                m2.metric("Processing FPS", f"{summary['fps_processing']:.1f}")
                m3.metric("Track IDs seen", summary["tracked_ids_seen"])
                m4.metric("Person detections", summary["detections"])
                with open(output_path, "rb") as f: video_bytes = f.read()
                csv_bytes = open(csv_path, "rb").read() if os.path.exists(csv_path) else b""
                st.video(video_bytes)
                st.download_button("Download annotated video", video_bytes, "trackvision_annotated.mp4", "video/mp4")
                if csv_bytes:
                    st.download_button("Download trajectories CSV", csv_bytes, "trackvision_trajectories.csv", "text/csv")
                st.json({k: v for k, v in summary.items() if not k.startswith("output_")})
            except Exception as exc:
                st.error(f"Processing failed: {exc}")
                st.exception(exc)

elif page == "Segmentation comparison":
    st.subheader("Two classical methods vs deep pedestrian segmentation")
    st.write("Classical baselines: Otsu global thresholding and marker-controlled watershed (with K-means as an additional colour-clustering baseline). Deep method: pretrained YOLO11n-seg person masks.")
    img_file = st.file_uploader("Upload an RGB image", type=["png", "jpg", "jpeg"], key="seg_image")
    gt_file = st.file_uploader("Optional ground-truth binary mask (white = pedestrian)", type=["png", "jpg", "jpeg"], key="seg_mask")
    seed = st.number_input("K-means random seed", min_value=0, max_value=99999, value=42)
    selected = st.multiselect("Methods to compare", ["Otsu", "Watershed", "K-means", "YOLO11n-seg (person)"], default=["Otsu", "Watershed", "YOLO11n-seg (person)"])
    steps = st.multiselect("Preprocessing before segmentation", ["Median denoising", "CLAHE", "Unsharp masking"], default=["Median denoising", "CLAHE"])
    if img_file and st.button("Run segmentation comparison", type="primary"):
        image = load_bgr(img_file)
        processed = preprocess(image, steps)
        gt = None
        if gt_file:
            gt = cv2.imdecode(np.frombuffer(gt_file.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = (gt > 0).astype(np.uint8) * 255
        predictions = {}
        functions = {"Otsu": otsu_segmentation, "Watershed": watershed_segmentation,
                     "K-means": lambda x: kmeans_segmentation(x, seed=int(seed)),
                     "YOLO11n-seg (person)": yolo_person_segmentation}
        for name in selected:
            try: predictions[name] = functions[name](processed)
            except Exception as exc: st.warning(f"{name} could not run: {exc}")
        display_items = [("Original", cv2.cvtColor(image, cv2.COLOR_BGR2RGB))] + list(predictions.items())
        for start in range(0, len(display_items), 3):
            cols = st.columns(min(3, len(display_items) - start))
            for col, (name, visual) in zip(cols, display_items[start:start + 3]):
                col.image(visual, caption=name, clamp=True, use_container_width=True)
        if gt is not None:
            results = [{"Method": name, **binary_metrics(mask, gt)} for name, mask in predictions.items()]
            st.subheader("Evaluation against uploaded ground truth")
            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
            st.caption("Dice / IoU: higher is better. Hausdorff distance: lower is better. Hausdorff is measured in image pixels.")
        else:
            st.warning("No ground-truth mask uploaded: the visual masks are shown, but no Dice, IoU or Hausdorff scores are calculated.")

elif page == "Image processing lab":
    st.subheader("Image enhancement and preprocessing ablation")
    img_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"], key="proc_image")
    if img_file:
        image = load_bgr(img_file)
        ops = {
            "Median denoising": ["Median denoising"],
            "CLAHE": ["CLAHE"],
            "Unsharp masking": ["Unsharp masking"],
            "Full pipeline": ["Median denoising", "CLAHE", "Unsharp masking"],
            "FFT Gaussian low-pass": ["FFT Gaussian low-pass"],
        }
        choice = st.selectbox("Technique", list(ops))
        processed = preprocess(image, ops[choice])
        a, b = st.columns(2)
        a.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        b.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), caption=choice, use_container_width=True)
        stats = pd.DataFrame([{"Image": "Original", **quality_stats(image)}, {"Image": choice, **quality_stats(processed)}])
        st.dataframe(stats, hide_index=True, use_container_width=True)
        st.caption("These are descriptive image statistics, not segmentation accuracy. A higher sharpness or contrast value is not automatically better.")

else:
    st.subheader("Research protocol and limitations")
    st.markdown("""
**Research question:** How do classical image-enhancement operations affect pedestrian segmentation quality and multi-object tracking performance under changing illumination and partial occlusion?

**Pipeline:** input frame → median denoising / CLAHE / unsharp masking → YOLO11n-seg person detection and masks → ByteTrack or BoT-SORT identity association → trajectories and counts.

**Segmentation comparison:** Otsu thresholding and marker-controlled watershed are classical baselines; YOLO11n-seg is the pretrained deep baseline. K-means is included as an additional classical method. Report Dice, IoU and symmetric Hausdorff distance only when ground-truth masks are available.

**Tracking evaluation:** compare ByteTrack and BoT-SORT on the same video, detector weights, resolution and confidence threshold. Processing FPS and track counts are application diagnostics, not substitutes for IDF1 / HOTA / MOTA. For benchmark-quality tracking scores, use a labelled MOT dataset and TrackEval.

**Reproducibility:** the Penn-Fudan preparation script produces a fixed 70/15/15 split manifest (seed 42). The benchmark evaluates three K-means seeds (11, 22, 33) and records the exact per-image metrics. Commit the manifest, code, requirements and results to GitHub.

**Limitations:** pretrained model inference is not fine-tuning; the heuristic classical masks may fail on cluttered scenes; Penn-Fudan is small and does not represent all crowd/occlusion conditions; speed is in pixels/frame unless calibrated; tracker IDs are local to one video.
""")
    st.write("Assignment alignment: three preprocessing techniques are implemented; two classical and one deep segmentation method are provided; evaluation supports Dice, IoU and Hausdorff; code includes fixed splits and three K-means seeds.")
