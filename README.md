# 🚦 Traffic Sign Recognition AI

A beautiful, modern web application for real-time traffic sign recognition using deep learning. Built with Flask, TensorFlow/Keras, and a stunning glassmorphism UI design.

![Traffic Sign Recognition](https://img.shields.io/badge/AI-Traffic%20Sign%20Recognition-blue)
![Python](https://img.shields.io/badge/Python-3.8+-green)
![Flask](https://img.shields.io/badge/Flask-2.0+-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Features

- 🖼️ **Image Upload**: Drag & drop or click to upload traffic sign images
- 🤖 **AI Recognition**: Pre-trained CNN model with 95.2% accuracy
- 📊 **Top 3 Predictions**: Get multiple predictions with confidence scores
- 🎨 **Beautiful UI**: Modern glassmorphism design with backdrop blur effects
- 📱 **Responsive Design**: Works perfectly on desktop, tablet, and mobile
- 🖼️ **Background Integration**: Custom background image support
- 📈 **Real-time Results**: Instant prediction with loading animations
- 🔗 **Social Links**: Professional footer with contact information

## 🚀 Live Demo

Visit the application: [http://localhost:5000](http://localhost:5000)

## 🛠️ Technology Stack

- **Backend**: Flask (Python web framework)
- **AI Model**: TensorFlow/Keras CNN (ResNet architecture)
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **Styling**: Custom CSS with glassmorphism effects
- **Image Processing**: PIL (Pillow), OpenCV
- **Data**: GTSRB (German Traffic Sign Recognition Benchmark)

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Modern web browser

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Muneebhere21/traffic-sign-classifier.git
   cd traffic-sign-classifier
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:5000`

## 📁 Project Structure

```
traffic-sign-classifier/
├── app.py                 # Flask web application
├── templates/
│   └── index.html        # Frontend interface
├── Trained_Model_V3.h5   # Pre-trained AI model
├── background.jpg         # Background image
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
└── Test/                 # Test dataset
    ├── Test.csv          # Dataset metadata
    └── *.png             # Test images
```

## 🎯 Model Information

- **Architecture**: Convolutional Neural Network (CNN)
- **Training Data**: GTSRB dataset (43 traffic sign classes)
- **Accuracy**: 95.2% on test dataset
- **Input Size**: 30x30 pixels (RGB)
- **Classes**: 43 different traffic sign types

## 🖼️ Supported Traffic Signs

The model recognizes 43 different traffic signs including:
- Speed limits (20km/h to 120km/h)
- Stop signs, yield signs, no entry
- Directional signs (turn left, turn right, ahead only)
- Warning signs (dangerous curves, slippery road, etc.)
- Priority and regulatory signs

## 🎨 UI Features

- **Glassmorphism Design**: Modern semi-transparent elements with backdrop blur
- **Smooth Animations**: Hover effects and transitions
- **Responsive Layout**: Adapts to all screen sizes
- **Custom Background**: Beautiful background image integration
- **Professional Footer**: Social media links and contact information

## 🔧 Customization

### Change Background Image
Replace `background.jpg` with your own image file.

### Modify Model
Update the model filename in `app.py`:
```python
model = load_model("your_model_name.h5")
```

### Update Social Links
Edit the footer links in `templates/index.html`:
```html
<a href="https://linkedin.com/in/your-profile">LinkedIn</a>
<a href="https://github.com/your-username">GitHub</a>
<a href="mailto:your.email@example.com">Email</a>
```

## 📊 Performance

- **Prediction Time**: ~0.3 seconds average
- **Model Size**: 3.7 MB
- **Memory Usage**: Low memory footprint
- **Scalability**: Handles multiple concurrent users

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Muneeb Ur Rehman**
- LinkedIn: [Muneeb Ur Rehman](https://www.linkedin.com/in/muneeb-ur-rehman-414b49287)
- GitHub: [@Muneebhere21](https://github.com/Muneebhere21)
- Email: munbusiness96@gmail.com

## 🙏 Acknowledgments

- GTSRB dataset for training data
- TensorFlow/Keras community
- Flask web framework
- Open source contributors

## 📞 Support

If you have any questions or need help:
- Create an issue on GitHub
- Contact me via email: munbusiness96@gmail.com
- Connect on LinkedIn: [Muneeb Ur Rehman](https://www.linkedin.com/in/muneeb-ur-rehman-414b49287)

---

⭐ **Star this repository if you find it helpful!**