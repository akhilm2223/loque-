# 🎨 Loque - AI-Powered Fashion Detection & Outfit Generator

<div align="center">

![Loque Banner](https://img.shields.io/badge/Loque-Fashion%20AI-blueviolet?style=for-the-badge)
[![Python](https://img.shields.io/badge/Python-3.12+-blue?style=flat-square&logo=python)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-19.1+-61DAFB?style=flat-square&logo=react)](https://reactjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

**AI-powered clothing detection, analysis, and personalized outfit recommendations based on weather and style preferences.**

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [API](#-api-documentation) • [Tech Stack](#-tech-stack)

</div>

---

## 🌟 Features

### 🔍 **Advanced Clothing Detection**
- **29 Clothing Categories** - Accurate classification of t-shirts, dresses, jeans, hoodies, blazers, and more
- **Color Analysis** - Primary & secondary color detection with brightness levels
- **Pattern Recognition** - Identifies solid, textured, striped, geometric, and complex patterns
- **AI-Powered Classification** - Uses OpenAI CLIP for state-of-the-art accuracy
- **Computer Vision** - Edge detection, texture analysis, and K-means color clustering

### 👗 **Smart Outfit Generation**
- **6 Personalized Outfits** - Generated based on your uploaded clothing item
- **Weather-Aware Recommendations** - Adapts suggestions to current weather conditions
- **Real Product Matching** - Matches recommendations to actual products from dataset
- **Multi-View Generation** - Creates 7-angle views using Google Vertex AI Imagen

### 🌤️ **Weather Integration**
- **Automatic Location Detection** - Uses IP geolocation
- **Real-Time Weather Data** - Temperature, conditions, and forecasts
- **Smart Suggestions** - Outfit recommendations based on weather category

### 📱 **Modern Web Interface**
- **Drag & Drop Upload** - Easy image upload interface
- **Real-Time Processing** - Live detection and outfit generation
- **Responsive Design** - Works on desktop, tablet, and mobile
- **Visual Results** - Annotated images and detailed analysis

---

## 🎯 Demo

### Detection Results
Upload a clothing image and get:
- ✅ **Category**: T-shirt, dress, jeans, hoodie, etc.
- ✅ **Colors**: Primary and secondary colors with brightness
- ✅ **Pattern**: Solid, striped, geometric, textured
- ✅ **Style Details**: Fabric type, season, gender, occasion
- ✅ **6 Outfit Recommendations**: Complete looks with real products

### Example Output
```json
{
  "category": "hoodie",
  "color": "white",
  "pattern": "solid",
  "brightness": "very bright",
  "fabric": "cotton blend",
  "style": "casual",
  "season": "fall/winter"
}
```

---

## 🚀 Installation

### Prerequisites
- **Python 3.12+**
- **Node.js 18+** (for frontend)
- **2GB RAM minimum**
- **Internet connection** (for model downloads)

### 1. Clone Repository
```bash
git clone https://github.com/akhilm2223/loque-.git
cd loque-
```

### 2. Backend Setup

#### Install Python Dependencies
```bash
# Install backend requirements
pip install -r backend/requirements.txt
```

#### Configure Environment Variables
```bash
# Copy example environment file
copy .env.example .env

# Edit .env and add your API keys (optional)
# DEEPSEEK_API_KEY=your_key_here
# BING_KEY=your_bing_key
# GEMINI_API_KEY=your_gemini_key
# WEATHER_API_KEY=your_weather_key
```

**Note**: API keys are optional. The system works without them but with reduced features:
- **Without DeepSeek**: Basic detection works, no AI-enhanced descriptions
- **Without Bing**: No product search integration
- **Without Gemini**: No multi-view generation
- **Without Weather API**: Uses IP-based location fallback

### 3. Frontend Setup

```bash
cd frontend
npm install
cd ..
```

### 4. Download Models (Automatic)
Models will download automatically on first run:
- YOLOv8 (object detection)
- OpenAI CLIP (classification)

---

## 💻 Usage

### Quick Start (Windows)

#### Option 1: Use Batch Files
```bash
# Start both backend and frontend
START_LOQUE.bat
```

Or start them separately:
```bash
# Terminal 1: Start backend
start_backend.bat

# Terminal 2: Start frontend
start_frontend.bat
```

#### Option 2: Manual Start

**Backend:**
```bash
cd backend
python api.py
```
Backend runs at: `http://localhost:8000`

**Frontend:**
```bash
cd frontend
npm run dev
```
Frontend runs at: `http://localhost:5173`

### Using the Application

1. **Open Browser**: Navigate to `http://localhost:5173`
2. **Upload Image**: Drag & drop or click to upload a clothing image
3. **View Results**: See detection results and outfit recommendations
4. **Generate Multi-View** (optional): Click to generate 7-angle views

---

## 📋 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "detector_loaded": true,
  "orchestrator_loaded": true,
  "timestamp": "2025-11-25T10:30:00"
}
```

#### 2. Detect Clothing
```http
POST /api/detect
Content-Type: multipart/form-data

file: <image_file>
```

**Response:**
```json
{
  "success": true,
  "image_id": "upload_20251125_103000",
  "detection": {
    "bbox": [100, 50, 400, 600],
    "num_detections": 1
  },
  "attributes": {
    "category": "hoodie",
    "color": "white",
    "secondary_color": null,
    "pattern": "solid",
    "brightness": "very bright",
    "fabric": "cotton blend",
    "style": "casual",
    "season": "fall/winter"
  },
  "weather": {
    "location": {"city": "New York", "country": "US"},
    "current": {"temp_c": 15, "description": "Partly cloudy"},
    "category": "cool",
    "suggestions": ["Layer with jacket", "Long sleeves recommended"]
  },
  "outfits": [
    {
      "outfit_id": 1,
      "items": [
        {
          "category": "hoodie",
          "color": "white",
          "product_id": "12345",
          "image_url": "/dataset/images/12345"
        }
      ]
    }
  ],
  "detected_image_base64": "...",
  "annotated_image_base64": "..."
}
```

#### 3. Generate Multi-View
```http
POST /api/generate_multiview
Content-Type: application/json

{
  "image_id": "upload_20251125_103000",
  "clothing_type": "hoodie",
  "description": "white solid hoodie",
  "gemini_api_key": "YOUR_API_KEY"
}
```

**Response:**
```json
{
  "status": "success",
  "output_dir": "backend/temp/multiview/upload_20251125_103000",
  "views": ["front_left_45", "left", "back_left_45", "back", "back_right_45", "right", "front_right_45"],
  "failed": [],
  "total": 7,
  "successful_count": 7
}
```

#### 4. Get Dataset Image
```http
GET /dataset/images/{image_id}
```

#### 5. Get Multi-View Image
```http
GET /multiview/{image_id}/{view_name}
```

### Interactive API Docs
Visit `http://localhost:8000/docs` for interactive Swagger documentation.

---

## 🛠️ Tech Stack

### Backend
- **FastAPI** - Modern Python web framework
- **YOLOv8** - Object detection (Ultralytics)
- **OpenAI CLIP** - AI classification
- **OpenCV** - Image processing
- **scikit-learn** - K-means clustering
- **Transformers** - Hugging Face models
- **Google Vertex AI** - Multi-view generation (Imagen 3)

### Frontend
- **React 19** - UI framework
- **Vite** - Build tool
- **Modern CSS** - Responsive design

### APIs (Optional)
- **DeepSeek API** - Enhanced descriptions
- **Bing Visual Search** - Product matching
- **Weather API** - Real-time weather data
- **Google Gemini** - Multi-view generation

---

## 📁 Project Structure

```
loque/
├── backend/
│   ├── api.py                      # FastAPI server
│   ├── fashion_detector.py         # Core detection logic
│   ├── outfit_orchestrator.py      # Outfit generation
│   ├── product_matcher.py          # Product matching
│   ├── weather_service.py          # Weather integration
│   ├── generate_cloth_views.py     # Multi-view generation
│   ├── requirements.txt            # Python dependencies
│   ├── temp/                       # Temporary uploads
│   └── cache/                      # Model cache
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # Main React component
│   │   └── ...
│   ├── package.json                # Node dependencies
│   └── vite.config.js              # Vite configuration
├── fashion-dataset/
│   ├── TSHIRTS_MEN/                # T-shirt images
│   ├── jeans/                      # Jeans images
│   ├── hoodies/                    # Hoodie images
│   ├── shorts/                     # Shorts images
│   ├── jackets_men/                # Jacket images
│   └── styles.csv                  # Product metadata
├── .env.example                    # Environment template
├── .gitignore                      # Git ignore rules
├── README.md                       # This file
├── start_backend.bat               # Backend launcher
├── start_frontend.bat              # Frontend launcher
└── START_LOQUE.bat                 # Full app launcher
```

---

## 🎨 Supported Categories

| Type | Categories |
|------|-----------|
| **Tops** | t-shirt, shirt, blouse, tank top, crop top, sweater, hoodie, sweatshirt, cardigan |
| **Outerwear** | jacket, coat, blazer, vest |
| **Dresses** | dress, skirt |
| **Bottoms** | jeans, pants, trousers, shorts, leggings |
| **Special** | suit, jumpsuit, romper, swimwear, activewear, pajamas, robe |

---

## 🎨 Color & Pattern Detection

### Colors (13 Detected)
- **Basic**: white, black, gray
- **Primary**: red, blue, yellow
- **Secondary**: green, orange, purple, cyan, pink
- **Earth**: brown
- **Multi-colored** items

### Patterns
- **Solid** - Uniform color
- **Subtle Texture** - Light variation
- **Textured** - Visible fabric weave
- **Striped/Geometric** - Linear patterns
- **Patterned** - Complex designs

### Brightness Levels
- Very dark
- Dark
- Medium
- Bright
- Very bright

---

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the root directory:

```env
# Optional: DeepSeek API for enhanced descriptions
DEEPSEEK_API_KEY=your_deepseek_api_key_here

# Optional: Bing Visual Search for product matching
BING_KEY=your_bing_api_key_here

# Optional: Google Gemini for multi-view generation
GEMINI_API_KEY=your_gemini_api_key_here

# Optional: Weather API (auto-detected if not set)
WEATHER_API_KEY=your_weather_api_key_here
```

### Getting API Keys

1. **DeepSeek**: https://platform.deepseek.com/
2. **Bing Visual Search**: https://azure.microsoft.com/en-us/services/cognitive-services/bing-visual-search-api/
3. **Google Gemini**: https://ai.google.dev/
4. **Weather API**: https://www.weatherapi.com/

---

## 🐛 Troubleshooting

### Common Issues

#### 1. CLIP Download Warning
```
UserWarning: torch.load with weights_only=False
```
**Solution**: This is safe to ignore. CLIP uses secure safetensors format. To silence:
```bash
pip install torch>=2.6.0
```

#### 2. DeepSeek "Insufficient Balance"
**Solution**: 
- Basic detection works without it
- Add credits at https://platform.deepseek.com/
- Or remove `DEEPSEEK_API_KEY` from `.env`

#### 3. No Objects Detected
**Solutions**:
- Ensure clothing is clearly visible
- Use better lighting
- Check image isn't too small (<100px)
- Avoid heavily cropped items

#### 4. Port Already in Use
**Backend (8000)**:
```bash
# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

**Frontend (5173)**:
```bash
# Windows
netstat -ano | findstr :5173
taskkill /PID <PID> /F
```

#### 5. Module Not Found
```bash
# Reinstall dependencies
pip install -r backend/requirements.txt
cd frontend && npm install
```

---

## 📊 Performance

| Metric | Performance |
|--------|-------------|
| **Category Detection** | ~85-90% accuracy |
| **Color Detection** | ~90-95% accuracy |
| **Pattern Detection** | ~75-85% accuracy |
| **Processing Time** | 2-5 seconds per image |
| **Outfit Generation** | <1 second |

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project uses open-source models and libraries:
- **YOLOv8**: AGPL-3.0
- **CLIP**: MIT
- **Transformers**: Apache 2.0
- **FastAPI**: MIT
- **React**: MIT

---

## 🙏 Acknowledgments

- **Ultralytics** - YOLOv8 object detection
- **OpenAI** - CLIP model
- **Hugging Face** - Transformers library
- **Google** - Vertex AI Imagen
- **FastAPI** - Modern Python web framework

---

## 📞 Contact & Support

- **GitHub Issues**: [Report bugs or request features](https://github.com/akhilm2223/loque-/issues)
- **Email**: [Your email here]
- **Documentation**: See `/docs` folder for detailed guides

---

## 🗺️ Roadmap

- [ ] Add more clothing categories
- [ ] Implement user accounts and saved outfits
- [ ] Mobile app (iOS/Android)
- [ ] Social sharing features
- [ ] Virtual try-on with AR
- [ ] Style recommendations based on body type
- [ ] Integration with e-commerce platforms

---

<div align="center">

**Built with ❤️ for fashion enthusiasts and AI lovers**

⭐ Star this repo if you find it useful!

</div>
