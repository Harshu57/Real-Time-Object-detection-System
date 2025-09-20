# 🚀 VS Code Setup Guide for Object Detection System

## 📋 **Prerequisites**

1. **Install VS Code**: Download from [code.visualstudio.com](https://code.visualstudio.com/)
2. **Python**: Make sure Python 3.8+ is installed
3. **Git**: For version control (optional but recommended)

## 🔧 **Step-by-Step Setup**

### **Step 1: Open Project in VS Code**

```bash
# In your project directory
code .
```

### **Step 2: Install VS Code Extensions**

Open VS Code and install these extensions:

1. **Python** (ms-python.python) - Essential for Python development
2. **Python Indent** (kevinrose.vscode-python-indent) - Better indentation
3. **Python Docstring Generator** (njpwerner.autodocstring) - Auto-generate docstrings
4. **GitLens** (eamodio.gitlens) - Enhanced Git integration
5. **Auto Rename Tag** (formulahendry.auto-rename-tag) - For HTML/XML files
6. **Bracket Pair Colorizer** (CoenraadS.bracket-pair-colorizer-2) - Better code readability

### **Step 3: Configure Python Interpreter**

1. **Open Command Palette**: `Ctrl+Shift+P`
2. **Type**: "Python: Select Interpreter"
3. **Choose**: Your Python environment
4. **Verify**: Check the bottom-left corner shows your Python version

### **Step 4: Install Dependencies**

Open VS Code's integrated terminal (` Ctrl+``  `) and run:

```bash
pip install -r requirements.txt
```

### **Step 5: Verify Installation**

Run a quick test to ensure everything works:

```bash
python webcam_demo.py --help
```

## 🎮 **Running the Programs**

### **Method 1: Using VS Code Debugger (Recommended)**

1. **Open Debug Panel**: `Ctrl+Shift+D`
2. **Select Configuration**: Choose from the dropdown
   - "Webcam Demo" - Standard webcam detection
   - "High FPS Webcam" - Threaded high-performance detection
   - "Main App - Webcam" - Full application with webcam
   - "Main App - Image" - Process single image
3. **Click Play Button** or press `F5`

### **Method 2: Using Integrated Terminal**

Open terminal (` Ctrl+``  `) and run:

```bash
# Webcam detection with FPS optimization
python webcam_demo.py --target-fps 60 --frame-skip 2

# High-FPS threaded detection
python high_fps_webcam.py --target-fps 60

# Main application with webcam
python app.py --webcam --target-fps 30

# Process single image
python app.py --input data/demo_test_image.jpg --output outputs/detected_image.jpg --show
```

### **Method 3: Using Run and Debug**

1. **Open any Python file** (e.g., `webcam_demo.py`)
2. **Press F5** or click the "Run and Debug" button
3. **Select appropriate configuration**

## 🔍 **Debugging Features**

### **Breakpoints**

- **Set Breakpoint**: Click on line number or press `F9`
- **Conditional Breakpoint**: Right-click on breakpoint → "Edit Breakpoint"
- **Logpoint**: Right-click on breakpoint → "Add Logpoint"

### **Debug Console**

- **Open**: `Ctrl+Shift+Y`
- **Evaluate expressions** while debugging
- **Inspect variables** and objects

### **Watch Variables**

- **Add to Watch**: Right-click variable → "Add to Watch"
- **Monitor specific variables** during debugging

## 📁 **Project Structure in VS Code**

```
📁 Object Detection System/
├── 📁 .vscode/                    # VS Code configuration
│   ├── launch.json               # Debug configurations
│   └── settings.json             # VS Code settings
├── 📁 src/                       # Source code
│   ├── config.py                 # Configuration settings
│   ├── detector.py               # Main detector class
│   └── utils.py                  # Utility functions
├── 📁 data/                      # Input data
├── 📁 models/                    # Model files
├── 📁 outputs/                   # Output files
├── app.py                        # Main application
├── webcam_demo.py               # Webcam demo script
├── high_fps_webcam.py          # High-FPS webcam script
└── requirements.txt             # Python dependencies
```

## ⚡ **Performance Tips**

### **For Better FPS:**

1. **Use High-FPS script**: `python high_fps_webcam.py`
2. **Adjust frame skip**: `--frame-skip 2` or `--frame-skip 3`
3. **Lower resolution**: Modify in `src/config.py`
4. **Reduce confidence threshold**: `--confidence 0.3`

### **For Development:**

1. **Enable linting**: Already configured in settings
2. **Use auto-formatting**: `Shift+Alt+F`
3. **Quick fixes**: `Ctrl+.` for suggestions
4. **Go to definition**: `F12` or `Ctrl+Click`

## 🐛 **Troubleshooting**

### **Common Issues:**

1. **"Module not found" error**

   ```bash
   pip install -r requirements.txt
   ```

2. **Webcam not working**

   - Check webcam permissions
   - Try different webcam index: `--webcam-index 1`

3. **Low FPS**

   - Use `high_fps_webcam.py`
   - Increase frame skip: `--frame-skip 3`
   - Lower resolution in `src/config.py`

4. **Python interpreter issues**
   - `Ctrl+Shift+P` → "Python: Select Interpreter"
   - Choose correct Python version

### **Debug Commands:**

```bash
# Check Python version
python --version

# Check installed packages
pip list

# Test webcam access
python -c "import cv2; cap = cv2.VideoCapture(0); print('Webcam accessible:', cap.isOpened())"

# Check GPU availability (if using CUDA)
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

## 🎯 **Quick Start Commands**

```bash
# 1. Open VS Code
code .

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run webcam detection
python webcam_demo.py

# 4. Run high-FPS version
python high_fps_webcam.py

# 5. Process image
python app.py --input data/demo_test_image.jpg --output outputs/detected_image.jpg --show
```

## 📚 **Additional Resources**

- **VS Code Python Documentation**: [code.visualstudio.com/docs/languages/python](https://code.visualstudio.com/docs/languages/python)
- **Debugging Guide**: [code.visualstudio.com/docs/editor/debugging](https://code.visualstudio.com/docs/editor/debugging)
- **Git Integration**: [code.visualstudio.com/docs/editor/versioncontrol](https://code.visualstudio.com/docs/editor/versioncontrol)

---

**Happy Coding! 🚀**
