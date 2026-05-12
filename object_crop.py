"""
detect_and_crop.py
Nhận diện vật thể từ video và lưu ảnh crop cho từng vật thể phát hiện được.

Cách dùng:
  python detect_and_crop.py --video input.mp4 [options]

Options:
  --video     Đường dẫn đến file video (bắt buộc)
  --output    Thư mục lưu ảnh crop (mặc định: crops/)
  --conf      Ngưỡng tin cậy 0-1 (mặc định: 0.4)
  --every_n   Xử lý mỗi N frame (mặc định: 10)
  --classes   Tên lớp cần lọc, cách nhau bởi dấu phẩy (VD: person,car)
              Bỏ trống = giữ tất cả lớp
  --model     YOLO model (mặc định: yolov8n.pt, nhỏ nhất và nhanh nhất)
              Có thể dùng: yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
  --preview   Hiện preview realtime (thêm --preview)
  --annotated Lưu frame đã vẽ bounding box (thêm --annotated)

Ví dụ:
  python detect_and_crop.py --video myvideo.mp4
  python detect_and_crop.py --video myvideo.mp4 --classes person,car --conf 0.5
  python detect_and_crop.py --video myvideo.mp4 --every_n 5 --preview
"""

import argparse
import os
import sys
import time
from pathlib import Path
from collections import defaultdict

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Nhận diện vật thể và crop từ video bằng YOLOv8"
    )
    parser.add_argument("--video", required=True, help="Đường dẫn file video")
    parser.add_argument("--output", default="crops", help="Thư mục lưu ảnh crop")
    parser.add_argument("--conf", type=float, default=0.4, help="Ngưỡng confidence (0-1)")
    parser.add_argument("--every_n", type=int, default=10, help="Xử lý mỗi N frame")
    parser.add_argument("--classes", type=str, default="", help="Lọc lớp (vd: person,car)")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model")
    parser.add_argument("--preview", action="store_true", help="Hiện preview")
    parser.add_argument("--annotated", action="store_true", help="Lưu frame có bounding box")
    parser.add_argument("--padding", type=int, default=10, help="Padding (px) xung quanh crop")
    return parser.parse_args()


def setup_output_dirs(base_dir: str, annotated: bool):
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    annotated_dir = os.path.join(base_dir, "annotated_frames") if annotated else None
    if annotated_dir:
        Path(annotated_dir).mkdir(parents=True, exist_ok=True)
    return annotated_dir


def main():
    args = parse_args()

    # Kiểm tra file video
    if not os.path.isfile(args.video):
        print(f"[LỖI] Không tìm thấy video: {args.video}")
        sys.exit(1)

    # Tải model
    print(f"[*] Đang tải model {args.model} ...")
    model = YOLO(args.model)
    class_names = model.names  # dict {id: name}

    # Lọc lớp nếu có
    filter_classes = None
    if args.classes.strip():
        filter_classes = [c.strip().lower() for c in args.classes.split(",")]
        print(f"[*] Lọc lớp: {filter_classes}")

    # Mở video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[LỖI] Không mở được video: {args.video}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[*] Video: {width}x{height} @ {fps:.1f}fps — {total_frames} frames")

    # Chuẩn bị thư mục
    annotated_dir = setup_output_dirs(args.output, args.annotated)

    # Thống kê
    stats = defaultdict(int)
    crop_count = 0
    frame_idx = 0
    processed_frames = 0
    start_time = time.time()

    print(f"[*] Bắt đầu xử lý, lưu crop vào: {args.output}/")
    print(f"    Confidence >= {args.conf} | Mỗi {args.every_n} frame xử lý 1 lần\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # Chỉ xử lý mỗi N frame
            if frame_idx % args.every_n != 0:
                continue

            processed_frames += 1

            # Nhận diện vật thể
            results = model(frame, conf=args.conf, verbose=False)[0]
            boxes = results.boxes

            annotated_frame = frame.copy() if args.annotated else None

            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = class_names[cls_id]
                confidence = float(box.conf[0])

                # Lọc theo lớp nếu có
                if filter_classes and cls_name.lower() not in filter_classes:
                    continue

                # Lấy tọa độ bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # Thêm padding
                pad = args.padding
                x1p = max(0, x1 - pad)
                y1p = max(0, y1 - pad)
                x2p = min(width, x2 + pad)
                y2p = min(height, y2 + pad)

                # Crop ảnh
                crop = frame[y1p:y2p, x1p:x2p]
                if crop.size == 0:
                    continue

                # Tạo tên file: {class}_{frame}_{index}_{conf}.jpg
                crop_count += 1
                stats[cls_name] += 1
                filename = f"{cls_name}_f{frame_idx:06d}_{stats[cls_name]:04d}_{confidence:.2f}.jpg"
                # Lưu vào thư mục con theo lớp
                class_dir = os.path.join(args.output, cls_name)
                Path(class_dir).mkdir(exist_ok=True)
                save_path = os.path.join(class_dir, filename)
                cv2.imwrite(save_path, crop)

                # Vẽ lên annotated frame
                if args.annotated or args.preview:
                    color = (0, 200, 100)
                    cv2.rectangle(frame if args.preview else annotated_frame,
                                  (x1, y1), (x2, y2), color, 2)
                    label = f"{cls_name} {confidence:.0%}"
                    cv2.putText(frame if args.preview else annotated_frame,
                                label, (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Lưu annotated frame
            if args.annotated and annotated_frame is not None:
                ann_path = os.path.join(annotated_dir, f"frame_{frame_idx:06d}.jpg")
                cv2.imwrite(ann_path, annotated_frame)

            # Preview
            if args.preview:
                cv2.putText(frame, f"Frame {frame_idx}/{total_frames} | Crops: {crop_count}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.imshow("Object Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\n[!] Dừng theo yêu cầu (nhấn Q)")
                    break

            # Tiến độ
            progress = frame_idx / total_frames * 100 if total_frames > 0 else 0
            elapsed = time.time() - start_time
            print(f"\r    Tiến độ: {progress:.1f}% | Frame {frame_idx}/{total_frames} "
                  f"| Crops: {crop_count} | {elapsed:.0f}s", end="", flush=True)

    finally:
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()

    # Tổng kết
    elapsed = time.time() - start_time
    print(f"\n\n{'='*55}")
    print(f"  HOÀN TẤT!")
    print(f"{'='*55}")
    print(f"  Đã xử lý : {processed_frames} frames (/{total_frames} tổng)")
    print(f"  Thời gian : {elapsed:.1f}s ({elapsed/processed_frames:.2f}s/frame)")
    print(f"  Tổng crop : {crop_count} ảnh")
    print(f"  Thư mục   : {os.path.abspath(args.output)}/")
    print(f"\n  Chi tiết theo lớp:")
    for cls, count in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"    - {cls:<20} {count:>5} ảnh")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()