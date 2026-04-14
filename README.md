# Face Recognition Attendance System

A Python-based face recognition attendance system using OpenCV's LBPH (Local Binary Patterns Histograms) face recognizer. This system captures faces from a webcam, recognizes known individuals, and logs attendance to CSV files.

## Features

- **Real-time Face Recognition**: Uses OpenCV's LBPH face recognizer for accurate identification
- **GUI Interface**: User-friendly Tkinter GUI with start/stop controls
- **CSV Logging**: Automatically logs attendance with timestamps
- **Adjustable Recognition**: Threshold slider for fine-tuning recognition sensitivity
- **Hot Reload**: Add new faces without restarting the application
- **Debounced Logging**: Prevents false positives by requiring multiple confirmations
- **Multiple Image Support**: Train with multiple images per person for better accuracy

## Requirements

- Python 3.8+ (tested on Python 3.11+)
- Webcam/Camera
- Windows/Linux/macOS

## Installation

1. **Clone or download this project**
   ```bash
   git clone <repository-url>
   cd miniproject
   ```

2. **Install required packages**
   ```bash
   pip install opencv-contrib-python numpy pillow
   ```

   **Note**: If you encounter issues with `opencv-contrib-python`, try:
   ```bash
   pip install opencv-python numpy pillow
   ```

## Project Structure

```
miniproject/
├── faces/                    # Directory containing face images
│   ├── person1.jpg          # Individual face images
│   ├── person2.jpg
│   └── PersonName/          # Or organize in folders
│       ├── img1.jpg
│       └── img2.jpg
├── main_lbph.py            # Command-line version
├── main_gui.py             # GUI version (recommended)
├── 20-10-25.csv            # Generated attendance CSV
└── README.md               # This file
```

## Usage

### GUI Version (Recommended)

1. **Prepare face images**
   - Place face images in the `faces/` directory
   - Use clear, frontal face photos with good lighting
   - Name files as `PersonName.jpg` or organize in folders like `faces/PersonName/img.jpg`
   - Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`

2. **Run the GUI application**
   ```bash
   python main_gui.py
   ```

3. **Using the GUI**
   - **Start**: Click to begin camera capture and attendance logging
   - **Stop**: Click to stop camera and close CSV file
   - **Reload Faces**: Click after adding/renaming face images
   - **Threshold Slider**: Adjust recognition sensitivity (lower = stricter)
   - **Present List**: Shows confirmed attendees

### Command Line Version

```bash
python main_lbph.py
```

**Controls:**
- `q` or `ESC`: Quit
- `r`: Reload faces
- `+/-`: Adjust threshold
- `Ctrl+C`: Force quit

## Adding People

### Method 1: Individual Files
```
faces/
├── John_Doe.jpg
├── Jane_Smith.jpg
└── Alice_Johnson.jpg
```

### Method 2: Organized Folders (Recommended)
```
faces/
├── John_Doe/
│   ├── photo1.jpg
│   └── photo2.jpg
├── Jane_Smith/
│   └── profile.jpg
└── Alice_Johnson/
    ├── img1.jpg
    └── img2.jpg
```

## CSV Output

The system generates CSV files named `DD-MM-YY.csv` with the following format:

```csv
Name,Time
John Doe,14-30-25
Jane Smith,14-31-10
Alice Johnson,14-32-45
```

## Tips for Better Recognition

1. **Image Quality**
   - Use high-resolution images (at least 200x200 pixels)
   - Ensure good lighting and clear visibility
   - Use frontal face photos
   - Minimize background clutter

2. **Multiple Images**
   - Add 2-5 varied images per person
   - Include slight angle variations
   - Different lighting conditions

3. **Recognition Settings**
   - Start with default threshold (85)
   - Lower threshold = stricter recognition
   - Higher threshold = more permissive
   - Adjust based on your environment

4. **Environment**
   - Ensure good lighting during attendance
   - Position camera at eye level
   - Stand 2-3 feet from camera
   - Look directly at the camera

## Troubleshooting

### Camera Issues
- **"Cannot open camera"**: Check if another application is using the camera
- **No video feed**: Try different camera indices (0, 1, 2) in the code

### Recognition Issues
- **Poor recognition**: Add more training images, improve lighting
- **False positives**: Lower the threshold, add more diverse training images
- **Not detecting faces**: Ensure faces are clearly visible and well-lit

### Installation Issues
- **OpenCV errors**: Try `pip install opencv-python` instead of `opencv-contrib-python`
- **Import errors**: Ensure all packages are installed correctly

## Technical Details

- **Face Detection**: Haar Cascade Classifier
- **Face Recognition**: LBPH (Local Binary Patterns Histograms)
- **Image Processing**: CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **Debouncing**: Requires 5 consecutive recognitions before logging
- **Threading**: GUI uses separate thread for video processing

## File Descriptions

- `main_lbph.py`: Command-line version with keyboard controls
- `main_gui.py`: GUI version with buttons and sliders
- `faces/`: Directory containing training face images
- `*.csv`: Generated attendance logs

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this project.

## License

This project is open source and available under the MIT License.

## Author

Created by HMC (Face Recognition Attendance System)

---

**Note**: This system is designed for educational and small-scale attendance tracking. For production use, consider additional security measures and database integration.

