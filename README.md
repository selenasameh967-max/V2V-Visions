# V2X Vision --- Video-Based Road Risk Analysis

A computer-vision component for a cooperative V2X research project. The
application analyzes traffic videos, detects and tracks road users,
estimates their motion relative to a calibrated road region, and
generates structured messages that can support downstream risk
assessment and knowledge sharing.

> **Current scope:** This repository contains the vision/video-analysis
> component. It processes recorded video through a Streamlit interface
> or the Python pipeline. It does not, by itself, implement the complete
> vehicle-to-server MQTT communication system.

## Demo

**Demo / deployed app:** 

 a public demo is deployed,  its URL here:
`[Open the V2X Vision Demo](https://v2v-visions-j5b2ycneaqmyxpaikkkjtu.streamlit.app/)`

## Features

-   **Object detection:** Uses a custom YOLO model configured through
    `config.py`.
-   **Multi-object tracking:** Uses Ultralytics tracking with a
    configurable tracker (for example, ByteTrack).
-   **Road-zone calibration:** Selects four road-region corners in the
    video:
    -   Top-left
    -   Top-right
    -   Bottom-right
    -   Bottom-left
-   **Metric road mapping:** Uses the calibrated road region and its
    real-world width and length to map image positions to road-plane
    coordinates.
-   **Speed estimation:** Estimates object speed from tracked positions
    over time.
-   **Distance estimation:** Supports the configured distance-estimation
    method, including homography-based road-plane geometry and
    pinhole-camera parameters.
-   **Localization:** Classifies an object's lateral position relative
    to the camera axis as left, center, or right.
-   **Time-to-Collision (TTC):** Estimates TTC for objects that meet the
    configured approach and risk-assessment conditions.
-   **Per-video profiles:** Stores calibration limits using a content
    fingerprint, so a renamed copy with identical sampled content can
    reuse its saved profile.
-   **Structured output:** Saves annotated video and JSON Lines
    (`.jsonl`) messages, and prepares report rows for the interface.

## Project Structure

The main files used by the application are:

``` text
v2x_vision/
├── app.py                  # Streamlit application
├── config.py               # Central project configuration
├── main.py                 # Standalone video-processing entry point, if included
├── modules/
│   ├── __init__.py
│   ├── pipeline.py         # Main video-processing loop
│   ├── profiles.py         # Calibration profile storage and validation
│   ├── report.py           # Report-row generation
│   ├── messages.py         # JSON message creation and writing
│   ├── distance.py         # Distance estimation
│   ├── drawing.py          # Annotation and labels
│   ├── geometry.py         # Road-plane geometry and coordinate mapping
│   ├── speed.py            # Speed estimation
│   ├── state.py            # Per-object state and statistics
│   ├── ttc.py               # Time-to-Collision calculation
│   └── zone.py              # Road-zone selection
├── weights/
│   └── best.pt             # Example location for the trained model
├── outputs/                # Generated videos and message files
└── README.md
```

The exact contents may vary depending on the files currently present in
your local project.

## Dataset

The custom YOLO model used by this project was trained using the Roboflow dataset project:

- **Dataset/project name:** `My First Project.v2-2nd-version.yolov11`
- **Source:** Roboflow 
- **Classes:**  `pedestrians`
-n addition to publicly available data, a portion of the dataset was personally collected and annotated for this project.

Data Collection: Images were captured manually using a camera to represent real-world scenarios and the target objects.

Annotation: Images were manually labeled and annotated using Roboflow.

Target Classes: Animal, Vehicle_Robot, and pedestrians.

Purpose: To improve the model's ability to recognize project-specific objects, especially the custom robot vehicle, under different viewing conditions.

The collected images were combined with the other dataset samples to build a custom object-detection dataset for YOLO training and evaluation.

- **Model weights:** The trained weights are supplied separately (for example, `best.pt`). Update `MODEL_PATH` in `config.py` to point to the weights file on your machine.

The dataset is not bundled with this repository. Download/export the dataset from its Roboflow project page if you need to reproduce training. Add the public Roboflow project URL here if the dataset is shared publicly.

**Important:** The video used for running the application is an input for inference and is not necessarily the same as the training/validation dataset.

## Requirements

-   Windows, Linux, or macOS
-   Python 3.10+ (use a Python version supported by the installed
    PyTorch and Ultralytics releases)
-   OpenCV
-   Ultralytics
-   Streamlit
-   NumPy

Install the main packages in your active virtual environment:

``` bash
pip install streamlit ultralytics opencv-python numpy
```

If the project has a `requirements.txt`, prefer installing from it:

``` bash
pip install -r requirements.txt
```

## Setup

1.  Clone or copy the project into a local folder.
2.  Open a terminal in the project directory.
3.  Activate your Python environment.
4.  Place your trained YOLO weights in the project and update
    `MODEL_PATH` in `config.py`.
5.  Check the video and output paths in `config.py`.
6.  Make sure the configured tracker YAML file exists at the expected
    path, or use a tracker configuration supported by your Ultralytics
    installation.

Example PowerShell commands:

``` powershell
cd "D:\AI & ML Diploma\v2x_vision"

# Activate your environment if it is not already active
conda activate onlinepython

# Install dependencies
pip install streamlit ultralytics opencv-python numpy
```

## Run the Streamlit Application

From the project directory, run:

``` powershell
python -m streamlit run app.py
```

Streamlit will print a local URL, usually:

``` text
http://localhost:8501
```

Open that address in your browser.

## Run the Video Pipeline Directly

If the standalone entry point is configured, run:

``` bash
python main.py
```

The exact input video, model, output path, and analysis parameters are
read from `config.py`.

## Typical Workflow

1.  **Load a video** in the Streamlit application.
2.  **Calibrate the road region** by selecting its four corners in the
    correct order.
3.  **Enter real-world dimensions** for the calibrated road region:
    -   Road width in meters
    -   Road length in meters
4.  **Set camera parameters** used by the distance-estimation method.
5.  **Save the limits.** The application stores the profile for reuse.
6.  **Configure analysis parameters** such as model path, confidence
    threshold, image size, tracker, and display settings.
7.  **Run analysis.** The pipeline detects and tracks objects, estimates
    motion-related values, annotates the frames, and reports progress.
8.  **Review the results** and generated output files.

## Configuration

Project-wide defaults are defined in `config.py`. Important settings
include:

  Setting                         Purpose
  ------------------------------- ----------------------------------------------------
  `VIDEO_PATH`                    Default input video
  `OUTPUT_PATH`                   Default annotated-video output
  `MODEL_PATH`                    YOLO model weights
  `TRACKER`                       Tracker YAML configuration
  `IMGSZ`                         YOLO inference image size
  `CONF`                          Detection confidence threshold
  `IOU`                           Detection IoU threshold
  `CLASSES`                       Model class IDs to process
  `ROAD_WIDTH_M`                  Calibrated road-region width in meters
  `ROAD_LENGTH_M`                 Calibrated road-region length in meters
  `DISTANCE_METHOD`               Distance-estimation method
  `CAMERA_HEIGHT_M`               Camera height above the ground
  `WINDOW_SEC`                    Time window used for speed estimation
  `MIN_SAMPLES`                   Minimum motion samples before reporting speed
  `MAX_SPEED_KMH`                 Upper speed limit used to reject tracking glitches
  `CENTER_TOLERANCE_M`            Threshold for center/left/right localization
  `MESSAGE_EVERY_N_FRAMES`        Frequency of JSON message generation
  `TTC_HIGH_S` / `TTC_MEDIUM_S`   TTC risk thresholds

Use consistent units: road dimensions and geometric distances are in
**meters**, time is in **seconds**, and reported speed is expected in
**km/h** unless the relevant module specifies otherwise.

### Calibration Notes

-   Select the four road corners in the documented order: **TL → TR → BR
    → BL**.
-   Measure the real-world width and length of the same region
    represented by those corners.
-   Keep the camera fixed after calibration. Moving or tilting the
    camera can invalidate the mapping.
-   Homography-based measurements are only reliable within the
    calibrated road plane and under suitable camera geometry.
-   Speed accuracy depends on video frame rate, tracking stability,
    correct calibration, and the quality of the selected ground-contact
    point.

## Outputs

Depending on the selected settings, the application can generate:

-   **Annotated video:** Input frames with the road zone, object boxes,
    labels, and calculated information.
-   **JSONL messages:** One JSON object per message line, containing a
    timestamp, video time, frame number, and detected-object
    information.
-   **Saved profiles:** JSON files containing calibration points and
    road/camera dimensions for each recognized video.
-   **Analysis report:** Rows prepared from the speed estimator and
    object statistics.

The message writer can be configured to: - Print messages to the
terminal. - Save messages to a selected `.jsonl` file. - Disable file
saving by passing an empty file path.

## Troubleshooting

### `streamlit` is not recognized

Run Streamlit through the active Python interpreter:

``` powershell
python -m streamlit run app.py
```

### `ModuleNotFoundError`

Confirm that the intended environment is active, then install the
missing package in that environment:

``` powershell
python -m pip install <package-name>
```

### Model file not found

Check `MODEL_PATH` in `config.py` and confirm that the `.pt` file exists
at that exact location.

### Tracker configuration not found

Check `TRACKER` in `config.py`. Ensure the YAML file exists at the
configured path, or select a tracker configuration available in your
Ultralytics installation.

### Calibration or speed values look incorrect

Recheck the four corner points, measured road dimensions, camera
position/height, frame rate, and whether the camera remained fixed.
Incorrect calibration can produce unrealistic speed and distance values.

### Import errors between modules

Import components from their defining modules (for example,
`from modules.report import build_rows`) rather than relying on
package-level imports that may introduce circular imports. Keep
`modules/__init__.py` free of unnecessary imports if the application
uses direct module imports.

## Limitations

-   Speed and distance are estimates, not direct sensor measurements.
-   Calibration is scene- and camera-specific.
-   Occlusion, missed detections, ID switches, perspective distortion,
    and low video quality can reduce accuracy.
-   TTC is meaningful only when object motion and distance estimates are
    sufficiently reliable.
-   The vision component should be validated under the intended
    operating conditions before being used in any safety-critical
    system.

## Future Integration

The vision output can be connected to the wider V2X architecture. For
example, structured object and risk information can be forwarded to a
communication layer, where MQTT topics and a server can distribute
alerts to other vehicles or infrastructure. That communication
integration is outside the scope of this vision README unless the
corresponding modules are added to this repository.

## Authors

Developed as part of an AI-driven cooperative V2X graduation project.

------------------------------------------------------------------------

**Note:** Update this README whenever the actual file structure,
dependencies, model classes, or output format changes. In particular,
add a pinned `requirements.txt` and example screenshots/results before
publishing the repository.
