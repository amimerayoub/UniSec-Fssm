import sys, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import cv2, numpy as np
import face_module

n = face_module.load_known_faces()
print(f"Loaded {n} encodings", flush=True)
print(f"MATCH_THRESHOLD: {face_module.MATCH_THRESHOLD}", flush=True)

cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()
if not ret:
    print("No frame"); sys.exit(1)

enhanced = face_module.preprocess_frame(frame)
boxes = face_module.detect_faces_opencv(enhanced, min_face_size=50)
print(f"Faces: {len(boxes)}", flush=True)

if boxes:
    b = boxes[0]
    h, w = frame.shape[:2]
    pad = int(max(b["bottom"]-b["top"], b["right"]-b["left"]) * 0.15)
    crop = frame[max(0,b["top"]-pad):min(h,b["bottom"]+pad),
                 max(0,b["left"]-pad):min(w,b["right"]+pad)]
    crop160 = cv2.resize(crop, (160, 160))
    emb = face_module._get_embedding_from_array(crop160)
    if emb is not None:
        dists = [face_module._cosine_distance(emb, k) for k in face_module._embeddings]
        sorted_idx = np.argsort(dists)
        print("Top 5 matches:", flush=True)
        for i in sorted_idx[:5]:
            print(f"  {face_module._names[i]:25s} dist={dists[i]:.4f}", flush=True)
        best = dists[sorted_idx[0]]
        print(f"Best dist={best:.4f}  threshold={face_module.MATCH_THRESHOLD}", flush=True)
        print(f"Conf at 0.35: {max(0, 1.0 - best/0.35):.3f}", flush=True)
        print(f"Conf at 0.50: {max(0, 1.0 - best/0.50):.3f}", flush=True)
        print(f"Conf at 0.60: {max(0, 1.0 - best/0.60):.3f}", flush=True)
    else:
        print("Embedding returned None!", flush=True)
