# Import necessary libraries
import cv2
import numpy as np
import argparse
import os


def detect_objects(frame):
    annotated = frame.copy()

    img = cv2.resize(annotated,(500,500))

    gray_img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    gray_img = cv2.GaussianBlur(gray_img,(3,3),1)
    # kernel = np.array([
#     [ 1, -2,  1],
#     [-2,  5, -2],
#     [ 1, -2,  1]
#         ])
    
# #     kernel = np.array([
# #     [-1, -1, -1],
# #     [-1,  9, -1],
# #     [-1, -1, -1]
# # ])

    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharpened_image = cv2.filter2D(gray_img,-1,kernel)

    sedges = cv2.Canny(sharpened_image,100,200,apertureSize=3)

    kernel = np.ones((3, 3), np.uint8)
    dsedges = cv2.dilate(sedges, kernel, iterations=1)
    

    contours , hierarchy = cv2.findContours(dsedges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    detections = []

    
    for cnt in contours:
        randomnumber = np.random.randint(5,20)
        area = cv2.contourArea(cnt)

        if area <150:
            continue
        else:
            approx = cv2.approxPolyDP(cnt, 0.09 * cv2.arcLength(cnt, False), True)
            if len(approx) >= 3:

                x, y, w, h = cv2.boundingRect(approx)


                if w < 20 or h < 20:
                    continue

                cx = x + w // 2
                cy = y + h // 2

                detections.append({
                    "bbox": (x, y, w, h),
                    "center": (cx, cy),
                    "dimensions_px": (w, h),
                    "area": area
                })


                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(img, (cx, cy), 3, (0, 0, 255), -1)

                label = f"W:{w}px H:{h}px Center:({cx},{cy})"
                # cv2.putText(img, label, (x-10, y - 10),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.2, (0, 0, 255), 1)
                cv2.putText(img, label, (x + randomnumber, y - randomnumber),
                cv2.FONT_HERSHEY_SIMPLEX, 0.2, (255, 0, 0), 1)


    return img, detections           
# --------------------------------------------------------------------------------------------------

def process_image(image_path, output_path):
    """
    Reads an image, detects objects, saves output, and displays result.
    """

    # Read image
    frame = cv2.imread(image_path)

    # If image could not be read, stop
    if frame is None:
        print("❌ Could not read image:", image_path)
        return

    # Run object detection
    annotated, detections = detect_objects(frame)

    # Print detection results in terminal
    print(f"✅ Detected {len(detections)} objects")
    for i, d in enumerate(detections):
        print(f"Object {i+1}: {d}")

    # Create output folder if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save output image
    cv2.imwrite(output_path, annotated)
    print("✅ Output saved to:", output_path)

    # Display output image in a window
    cv2.imshow("Detected Objects", annotated)
    cv2.waitKey(0)  # wait until user presses any key
    cv2.destroyAllWindows()


def process_video(video_path, output_path=None):
    """
    Reads a video, runs detection on each frame, shows result,
    and optionally saves output video.
    """

    # Open video file
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Could not open video:", video_path)
        return

    writer = None  # used for saving output video

    while True:
        # Read one frame from video
        ret, frame = cap.read()

        # If no frame is returned, video ended
        if not ret:
            break

        # Detect objects in current frame
        annotated, detections = detect_objects(frame)

        # Initialize video writer if output path is given
        if output_path and writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            h, w = annotated.shape[:2]

            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        # Save annotated frame into output video
        if writer:
            writer.write(annotated)

        # Show video frame
        cv2.imshow("Detected Objects (Video)", annotated)

        # Press 'q' to quit early
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release resources
    cap.release()
    if writer:
        writer.release()

    cv2.destroyAllWindows()

    if output_path:
        print("✅ Output video saved to:", output_path)


if __name__ == "__main__":
    """
    This block runs only when you execute this script directly.

    It allows you to run:
    - Image detection using --image
    - Video detection using --video
    """

    # Create argument parser
    parser = argparse.ArgumentParser()

    # Add arguments for image and video input
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--video", type=str, help="Path to input video")

    # Output path (default is output.jpg)
    parser.add_argument(
        "--out",
        type=str,
        default="part1_cv/sample_outputs/output.jpg",
        help="Output file path (image or video)"
    )

    # Parse user arguments
    args = parser.parse_args()

    # If user gives image path
    if args.image:
        process_image(args.image, args.out)

    # If user gives video path
    elif args.video:
        process_video(args.video, args.out)

    # If user gives nothing
    else:
        print("❌ Please provide --image or --video")
        print("Example:")
        print("python part1_cv/detect_objects.py --image part1_cv/sample_inputs/test.jpg")
