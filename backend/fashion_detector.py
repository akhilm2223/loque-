#!/usr/bin/env python3
"""
Fashion Detector with DeepSeek-V2 AI
Complete AI pipeline for clothing detection, analysis, and product matching.

Pipeline: YOLOv8 → DeepSeek-V2 → FashionCLIP → Bing Visual Search
"""

import os
import json
import base64
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional
import sys

import cv2
import numpy as np
import torch
from PIL import Image
import requests
from dotenv import load_dotenv
from openai import OpenAI
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import random

# Import outfit orchestrator
try:
    from outfit_orchestrator import OutfitOrchestrator
    OUTFIT_ENGINE_AVAILABLE = True
except ImportError:
    OUTFIT_ENGINE_AVAILABLE = False
    print("⚠️  Outfit orchestrator not available")

# Load environment variables
load_dotenv()

# Configuration
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY')
BING_API_KEY = os.getenv('BING_KEY')
CONFIDENCE_THRESHOLD = 0.15  # Lowered from 0.3 to detect more items

# Outfit Generation Constants
NEUTRAL_COLORS = ['black', 'white', 'grey', 'navy', 'cream', 'beige', 'olive', 'khaki']
WARM_COLORS = ['brown', 'tan', 'cream', 'olive', 'orange', 'yellow']
COOL_COLORS = ['navy', 'grey', 'blue', 'purple', 'pink']

# Outfit Templates by Category
OUTFIT_TEMPLATES = {
    'tshirt': [
        {'label': 'casual', 'slots': ['bottom', 'shoes', 'accessory']},
        {'label': 'casual', 'slots': ['bottom', 'layer', 'shoes']},
        {'label': 'smart_casual', 'slots': ['bottom', 'layer', 'shoes', 'accessory']},
        {'label': 'outdoor', 'slots': ['bottom', 'outer', 'shoes', 'accessory']},
        {'label': 'basic', 'slots': ['bottom', 'shoes']},
        {'label': 'basic', 'slots': ['bottom', 'layer', 'shoes']}
    ],
    'shirt': [
        {'label': 'smart_casual', 'slots': ['bottom', 'shoes', 'accessory']},
        {'label': 'business_casual', 'slots': ['bottom', 'layer', 'shoes']},
        {'label': 'casual', 'slots': ['bottom', 'shoes']},
        {'label': 'outdoor', 'slots': ['bottom', 'outer', 'shoes']},
        {'label': 'basic', 'slots': ['bottom', 'shoes']},
        {'label': 'smart_casual', 'slots': ['bottom', 'layer', 'shoes']}
    ],
    'hoodie': [
        {'label': 'casual', 'slots': ['bottom', 'shoes']},
        {'label': 'casual', 'slots': ['bottom', 'shoes', 'accessory']},
        {'label': 'smart_casual', 'slots': ['bottom', 'layer', 'shoes']},
        {'label': 'outdoor', 'slots': ['bottom', 'outer', 'shoes', 'accessory']},
        {'label': 'basic', 'slots': ['bottom', 'shoes']},
        {'label': 'athleisure', 'slots': ['bottom', 'shoes', 'accessory']}
    ],
    'sweater': [
        {'label': 'smart_casual', 'slots': ['bottom', 'shoes']},
        {'label': 'casual', 'slots': ['bottom', 'shoes', 'accessory']},
        {'label': 'business_casual', 'slots': ['bottom', 'shoes']},
        {'label': 'outdoor', 'slots': ['bottom', 'outer', 'shoes']},
        {'label': 'basic', 'slots': ['bottom', 'shoes']},
        {'label': 'smart_casual', 'slots': ['bottom', 'layer', 'shoes']}
    ],
    'dress': [
        {'label': 'casual', 'slots': ['shoes', 'accessory']},
        {'label': 'smart_casual', 'slots': ['layer', 'shoes', 'accessory']},
        {'label': 'evening', 'slots': ['shoes', 'accessory', 'accessory']},
        {'label': 'outdoor', 'slots': ['outer', 'shoes']},
        {'label': 'basic', 'slots': ['shoes']},
        {'label': 'date', 'slots': ['layer', 'shoes', 'accessory']}
    ],
    'jeans': [
        {'label': 'casual', 'slots': ['top', 'shoes']},
        {'label': 'casual', 'slots': ['top', 'layer', 'shoes']},
        {'label': 'smart_casual', 'slots': ['top', 'layer', 'shoes', 'accessory']},
        {'label': 'outdoor', 'slots': ['top', 'outer', 'shoes']},
        {'label': 'basic', 'slots': ['top', 'shoes']},
        {'label': 'street', 'slots': ['top', 'layer', 'shoes', 'accessory']}
    ],
    'pants': [
        {'label': 'smart_casual', 'slots': ['top', 'shoes']},
        {'label': 'business_casual', 'slots': ['top', 'layer', 'shoes']},
        {'label': 'casual', 'slots': ['top', 'layer', 'shoes']},
        {'label': 'outdoor', 'slots': ['top', 'outer', 'shoes']},
        {'label': 'basic', 'slots': ['top', 'shoes']},
        {'label': 'smart_casual', 'slots': ['top', 'layer', 'shoes', 'accessory']}
    ]
}


class FashionDetector:
    """Main fashion detection and analysis system."""
    
    def __init__(self):
        """Initialize models and API clients."""
        print("🎨 Initializing Fashion Detector...")
        
        # Load YOLOv8
        print("  → Loading YOLOv8...")
        self.yolo_model = YOLO('yolov8n.pt')
        print("    ✓ YOLOv8 ready")
        
        # Initialize DeepSeek client
        self.deepseek_client = None
        if DEEPSEEK_API_KEY:
            self.deepseek_client = OpenAI(
                api_key=DEEPSEEK_API_KEY,
                base_url="https://api.deepseek.com"
            )
            print("    ✓ DeepSeek client ready")
        else:
            print("    ⚠️  DeepSeek API key not found in .env")
            print("       Set DEEPSEEK_API_KEY to enable AI analysis")
        
        # Load CLIP for clothing classification
        print("  → Loading CLIP classifier...")
        try:
            from transformers import CLIPProcessor, CLIPModel
            # Force use of safetensors to bypass torch version issue
            self.clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32",
                use_safetensors=True
            )
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            print("    ✓ CLIP classifier ready")
        except Exception as e:
            print(f"    ⚠️  CLIP loading issue: {str(e)[:100]}")
            print(f"    → Trying alternative loading method...")
            try:
                # Try loading without safetensors specification
                import os
                os.environ['TRANSFORMERS_OFFLINE'] = '0'
                from transformers import CLIPProcessor, CLIPModel
                self.clip_model = CLIPModel.from_pretrained(
                    "openai/clip-vit-base-patch32",
                    trust_remote_code=False
                )
                self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                print("    ✓ CLIP classifier ready (alternative method)")
            except Exception as e2:
                print(f"    ✗ CLIP unavailable: {str(e2)[:80]}")
                print(f"    → Using fallback detection")
                self.clip_model = None
                self.clip_processor = None
        
        # Load FashionCLIP (optional enhancement)
        self.fashion_clip = None
        try:
            from fashion_clip.fashion_clip import FashionCLIP
            self.fashion_clip = FashionCLIP('fashion-clip')
            print("    ✓ FashionCLIP ready")
        except Exception as e:
            print(f"    ⚠️  FashionCLIP unavailable: {e}")
        
        # Define clothing categories
        self.clothing_categories = [
            "t-shirt", "shirt", "blouse", "tank top", "crop top",
            "sweater", "hoodie", "sweatshirt", "cardigan", "jacket",
            "coat", "blazer", "vest", "dress", "skirt",
            "jeans", "pants", "trousers", "shorts", "leggings",
            "suit", "jumpsuit", "romper", "underwear", "swimwear",
            "activewear", "athletic wear", "pajamas", "robe"
        ]
        
        print("\n✅ Fashion Detector initialized!\n")
    
    @staticmethod
    def image_to_base64(image: np.ndarray) -> str:
        """Convert OpenCV image to base64 string."""
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        buffer = BytesIO()
        pil_image.save(buffer, format='JPEG', quality=90)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def detect_clothing(self, image: np.ndarray) -> Dict:
        """Detect clothing items using YOLOv8."""
        results = self.yolo_model(image, conf=CONFIDENCE_THRESHOLD, verbose=False)
        
        if not results or len(results[0].boxes) == 0:
            return {
                'success': False,
                'message': 'No objects detected',
                'crop': None
            }
        
        # Get largest detection by area
        boxes = results[0].boxes
        areas = [
            (box.xyxy[0], (box.xyxy[0][2] - box.xyxy[0][0]) * (box.xyxy[0][3] - box.xyxy[0][1]))
            for box in boxes
        ]
        largest_box, _ = max(areas, key=lambda x: x[1])
        
        x1, y1, x2, y2 = map(int, largest_box)
        crop = image[y1:y2, x1:x2]
        
        # Create annotated image
        annotated = image.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(annotated, 'Detected Item', (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        return {
            'success': True,
            'bbox': [x1, y1, x2, y2],
            'crop': crop,
            'annotated': annotated,
            'num_detections': len(boxes)
        }
    
    def classify_clothing_with_clip(self, image: np.ndarray) -> tuple:
        """Classify clothing category using CLIP model.
        Returns: (category, confidence, top_predictions)
        """
        if self.clip_model is None or self.clip_processor is None:
            # Fallback to basic detection
            h, w = image.shape[:2]
            aspect_ratio = w / h if h > 0 else 1.0
            
            if aspect_ratio > 1.5:
                return "pants", 0.5, []
            elif aspect_ratio < 0.7:
                return "dress", 0.5, []
            else:
                return "shirt", 0.5, []
        
        try:
            # Convert to PIL Image
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            # Prepare text prompts for all categories
            text_prompts = [f"a photo of a {cat}" for cat in self.clothing_categories]
            
            # Process inputs
            inputs = self.clip_processor(
                text=text_prompts,
                images=pil_image,
                return_tensors="pt",
                padding=True
            )
            
            # Get predictions
            outputs = self.clip_model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)[0]
            
            # Get top 5 predictions
            top_probs, top_indices = torch.topk(probs, k=min(5, len(probs)))
            
            top_predictions = [
                {
                    'category': self.clothing_categories[idx.item()],
                    'confidence': prob.item()
                }
                for prob, idx in zip(top_probs, top_indices)
            ]
            
            # Display top predictions
            print(f"    → Top 5 predictions:")
            for i, pred in enumerate(top_predictions, 1):
                print(f"       {i}. {pred['category']:<20} {pred['confidence']:.1%}")
            
            # Get best prediction
            best_category = top_predictions[0]['category']
            best_confidence = top_predictions[0]['confidence']
            
            # If confidence is low, try broader categories
            if best_confidence < 0.15:
                print(f"    → Low confidence, trying broader categories...")
                broad_categories = ["top", "bottom", "dress", "outerwear", "accessory"]
                text_prompts = [f"a photo of clothing: {cat}" for cat in broad_categories]
                
                inputs = self.clip_processor(
                    text=text_prompts,
                    images=pil_image,
                    return_tensors="pt",
                    padding=True
                )
                
                outputs = self.clip_model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)[0]
                
                top_prob, top_idx = probs.max(0)
                best_category = broad_categories[top_idx.item()]
                best_confidence = top_prob.item()
                print(f"    → Broad category: {best_category} ({best_confidence:.1%})")
            
            return best_category, best_confidence, top_predictions
        
        except Exception as e:
            print(f"    ⚠️  CLIP classification failed: {e}")
            import traceback
            traceback.print_exc()
            # Fallback
            h, w = image.shape[:2]
            aspect_ratio = w / h if h > 0 else 1.0
            if aspect_ratio > 1.5:
                return "pants", 0.3, []
            elif aspect_ratio < 0.7:
                return "dress", 0.3, []
            else:
                return "shirt", 0.3, []
    
    def analyze_basic_cv(self, image: np.ndarray) -> Dict:
        """Analyze clothing using computer vision and CLIP."""
        try:
            # 1. CLASSIFY CATEGORY WITH CLIP
            print("    → Classifying category with AI...")
            category, confidence, top_predictions = self.classify_clothing_with_clip(image)
            
            print(f"    ✓ Selected: {category} (confidence: {confidence:.1%})")
            
            # 2. ANALYZE COLOR
            print("    → Analyzing color...")
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Get dominant colors using KMeans
            pixels = rgb_image.reshape(-1, 3)
            from sklearn.cluster import KMeans
            
            # Use 5 clusters to get multiple dominant colors
            kmeans = KMeans(n_clusters=min(5, len(pixels)), random_state=42, n_init=10)
            kmeans.fit(pixels)
            
            # Get cluster sizes
            labels = kmeans.labels_
            label_counts = np.bincount(labels)
            
            # Sort by frequency
            sorted_indices = np.argsort(label_counts)[::-1]
            
            # Get primary and secondary colors
            primary_rgb = kmeans.cluster_centers_[sorted_indices[0]].astype(int)
            primary_color = self._rgb_to_color_name(primary_rgb)
            
            secondary_color = None
            if len(sorted_indices) > 1:
                secondary_rgb = kmeans.cluster_centers_[sorted_indices[1]].astype(int)
                secondary_color = self._rgb_to_color_name(secondary_rgb)
                
                # Only include if significantly different
                if secondary_color == primary_color or label_counts[sorted_indices[1]] < len(pixels) * 0.1:
                    secondary_color = None
            
            # 3. ANALYZE PATTERN
            print("    → Detecting pattern...")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Calculate texture variance
            std_dev = np.std(gray)
            
            # Edge detection for patterns
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.count_nonzero(edges) / edges.size
            
            # Pattern classification
            if edge_density > 0.15 and std_dev > 50:
                pattern = "patterned"
                pattern_detail = "complex pattern with distinct shapes"
            elif edge_density > 0.08 and std_dev > 35:
                pattern = "striped or geometric"
                pattern_detail = "linear or geometric pattern"
            elif std_dev > 45:
                pattern = "textured"
                pattern_detail = "visible texture or weave"
            elif std_dev > 25:
                pattern = "subtle texture"
                pattern_detail = "light texture"
            else:
                pattern = "solid"
                pattern_detail = "solid color, no pattern"
            
            # 4. ADDITIONAL FEATURES
            print("    → Analyzing features...")
            
            # Brightness
            brightness = np.mean(gray)
            if brightness > 200:
                brightness_level = "very bright"
            elif brightness > 150:
                brightness_level = "bright"
            elif brightness > 100:
                brightness_level = "medium"
            elif brightness > 50:
                brightness_level = "dark"
            else:
                brightness_level = "very dark"
            
            # 5. FABRIC DETECTION
            print("    → Detecting fabric...")
            fabric = self._detect_fabric(image, category, pattern, std_dev, edge_density)
            
            # Build description
            color_desc = primary_color
            if secondary_color:
                color_desc = f"{primary_color} and {secondary_color}"
            
            description = f"A {color_desc} {pattern} {category}"
            
            return {
                'success': True,
                'category': category,
                'confidence': confidence,
                'alternative_categories': [p['category'] for p in top_predictions[1:]] if len(top_predictions) > 1 else [],
                'all_predictions': top_predictions,
                'color': primary_color,
                'secondary_color': secondary_color,
                'pattern': pattern,
                'pattern_detail': pattern_detail,
                'brightness': brightness_level,
                'fabric': fabric,
                'style': 'casual',
                'gender': 'unisex',
                'season': 'all-season',
                'description': description
            }
        
        except Exception as e:
            print(f"  ✗ CV Analysis Error: {e}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e)
            }
    
    @staticmethod
    def _detect_fabric(image: np.ndarray, category: str, pattern: str, std_dev: float, edge_density: float) -> str:
        """Detect fabric type based on texture analysis and category."""
        # Convert to grayscale for texture analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Calculate texture features
        # Variance and edge density help determine fabric type
        
        # Category-based fabric inference
        fabric_by_category = {
            'jeans': 'denim',
            'jacket': 'leather or denim',
            'blazer': 'wool or polyester',
            'suit': 'wool',
            'dress_shirt': 'cotton',
            'polo': 'cotton',
            'athletic_wear': 'polyester or spandex',
            'activewear': 'polyester or spandex',
            'hoodie': 'cotton or fleece',
            'sweatshirt': 'cotton or fleece',
            'sweater': 'knit or wool',
            'cardigan': 'knit or wool',
            'coat': 'wool or down',
            'dress': 'silk or cotton',
            'skirt': 'cotton or polyester',
            'shorts': 'cotton or polyester',
            'leggings': 'spandex or lycra'
        }
        
        # Try category-based detection first
        if category.lower() in fabric_by_category:
            return fabric_by_category[category.lower()]
        
        # Texture-based detection (fallback)
        # High variance and texture = denim/canvas/thick fabrics
        if std_dev > 60 and edge_density > 0.12:
            if 'jacket' in category.lower() or 'coat' in category.lower():
                return 'leather or thick fabric'
            return 'denim or canvas'
        
        # Medium-high texture = knit/wool
        elif std_dev > 40:
            if pattern in ['textured', 'subtle texture']:
                return 'knit or cotton'
            return 'cotton or polyester'
        
        # Smooth texture = silk/satin/polyester
        elif std_dev < 25:
            if 'dress' in category.lower():
                return 'silk or satin'
            return 'polyester or cotton'
        
        # Default
        return 'cotton or blend'
    
    @staticmethod
    def _rgb_to_color_name(rgb):
        """Convert RGB to human-readable color name."""
        r, g, b = rgb
        
        # Basic color mapping
        if r > 200 and g > 200 and b > 200:
            return "white"
        elif r < 50 and g < 50 and b < 50:
            return "black"
        elif r > 150 and g < 100 and b < 100:
            return "red"
        elif r < 100 and g > 150 and b < 100:
            return "green"
        elif r < 100 and g < 100 and b > 150:
            return "blue"
        elif r > 150 and g > 150 and b < 100:
            return "yellow"
        elif r > 150 and g < 100 and b > 150:
            return "purple"
        elif r < 100 and g > 150 and b > 150:
            return "cyan"
        elif r > 150 and g > 100 and b < 100:
            return "orange"
        elif r > 100 and g > 50 and b > 100:
            return "pink"
        elif 80 < r < 120 and 80 < g < 120 and 80 < b < 120:
            return "gray"
        elif r > 100 and g > 80 and b < 80:
            return "brown"
        else:
            return "multicolor"
    
    def analyze_with_deepseek(self, image: np.ndarray, detected_attrs: Dict) -> Dict:
        """Enhance analysis with DeepSeek text-based reasoning."""
        if not self.deepseek_client:
            return detected_attrs
        
        try:
            # Use DeepSeek for text-based enhancement
            prompt = f"""Based on these detected attributes of a clothing item:
- Category: {detected_attrs.get('category', 'unknown')}
- Color: {detected_attrs.get('color', 'unknown')}
- Pattern: {detected_attrs.get('pattern', 'unknown')}

Provide a brief fashion description and suggest:
1. Likely fabric type
2. Fashion style
3. Target gender
4. Suitable season

Respond in JSON format:
{{
  "fabric": "material type",
  "style": "fashion style",
  "gender": "target gender",
  "season": "suitable season",
  "description": "one sentence description"
}}"""
            
            response = self.deepseek_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract JSON
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0]
            elif '```' in content:
                content = content.split('```')[1].split('```')[0]
            
            enhancement = json.loads(content)
            
            # Merge with detected attributes
            detected_attrs.update(enhancement)
            return detected_attrs
        
        except Exception as e:
            print(f"  ⚠️  DeepSeek enhancement failed: {e}")
            return detected_attrs
    
    def generate_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Generate FashionCLIP embedding."""
        if self.fashion_clip is None:
            return None
        
        try:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            embedding = self.fashion_clip.encode_images([pil_image], batch_size=1)[0]
            return embedding
        except Exception as e:
            print(f"  ⚠️  Embedding generation failed: {e}")
            return None
    
    def search_bing_visual(self, image: np.ndarray, text_query: str = "", max_results: int = 5) -> List[Dict]:
        """Search for similar products using Bing Visual Search API."""
        if not BING_API_KEY:
            return []
        
        try:
            endpoint = "https://api.bing.microsoft.com/v7.0/images/visualsearch"
            
            # Convert image to bytes
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            buffer = BytesIO()
            pil_image.save(buffer, format='JPEG', quality=90)
            image_bytes = buffer.getvalue()
            
            headers = {'Ocp-Apim-Subscription-Key': BING_API_KEY}
            files = {'image': ('image.jpg', image_bytes, 'image/jpeg')}
            params = {'q': text_query} if text_query else {}
            
            response = requests.post(endpoint, headers=headers, files=files, 
                                   params=params, timeout=10)
            
            if response.status_code != 200:
                print(f"  ⚠️  Bing API error: {response.status_code}")
                return []
            
            data = response.json()
            results = []
            
            for tag in data.get('tags', []):
                for action in tag.get('actions', []):
                    if action.get('actionType') in ['VisualSearch', 'ProductVisualSearch']:
                        for item in action.get('data', {}).get('value', [])[:max_results]:
                            results.append({
                                'name': item.get('name', 'Unknown Product'),
                                'url': item.get('hostPageUrl', ''),
                                'image_url': item.get('thumbnailUrl', ''),
                                'source': 'bing'
                            })
            
            return results[:max_results]
        
        except Exception as e:
            print(f"  ⚠️  Bing search failed: {e}")
            return []
    
    def process_image(self, image_path: str, output_dir: str = './output') -> Dict:
        """
        Complete pipeline: detect → analyze → embed → search.
        
        Args:
            image_path: Path to input image
            output_dir: Directory to save outputs
        
        Returns:
            Dictionary with complete analysis results
        """
        print(f"🎯 Processing: {image_path}\n")
        print("=" * 60)
        
        # Load image
        print("[1/4] Loading image...")
        image = cv2.imread(image_path)
        if image is None:
            return {'success': False, 'message': f'Could not load image: {image_path}'}
        print(f"  ✓ Loaded: {image.shape[1]}x{image.shape[0]} pixels")
        
        # Detect with YOLO
        print("\n[2/4] Detecting clothing with YOLOv8...")
        detection = self.detect_clothing(image)
        
        if not detection['success']:
            print(f"  ✗ {detection['message']}")
            return detection
        
        print(f"  ✓ Detected {detection['num_detections']} object(s)")
        print(f"  ✓ Bounding box: {detection['bbox']}")
        
        crop = detection['crop']
        
        # Save outputs
        os.makedirs(output_dir, exist_ok=True)
        
        crop_path = os.path.join(output_dir, 'detected_item.jpg')
        cv2.imwrite(crop_path, crop)
        print(f"  ✓ Saved crop: {crop_path}")
        
        annotated_path = os.path.join(output_dir, 'annotated.jpg')
        cv2.imwrite(annotated_path, detection['annotated'])
        print(f"  ✓ Saved annotated: {annotated_path}")
        
        # Analyze with Computer Vision
        print("\n[3/4] Analyzing clothing attributes...")
        print("  → Step 1: Computer Vision analysis...")
        attributes = self.analyze_basic_cv(crop)
        
        if attributes.get('success'):
            print(f"  ✓ Detection Complete:")
            print(f"    • Category:       {attributes.get('category', 'N/A')} ({attributes.get('confidence', 0):.1%})")
            
            # Show alternatives if available
            if attributes.get('alternative_categories'):
                alts = ', '.join(attributes['alternative_categories'][:2])
                print(f"    • Alternatives:   {alts}")
            
            print(f"    • Primary Color:  {attributes.get('color', 'N/A')}")
            
            if attributes.get('secondary_color'):
                print(f"    • Secondary Color: {attributes.get('secondary_color')}")
            
            print(f"    • Pattern:        {attributes.get('pattern', 'N/A')}")
            print(f"    • Brightness:     {attributes.get('brightness', 'N/A')}")
            
            # Enhance with DeepSeek if available
            if self.deepseek_client:
                print("\n  → Step 2: AI enhancement with DeepSeek...")
                attributes = self.analyze_with_deepseek(crop, attributes)
                print(f"  ✓ Enhanced Analysis:")
                print(f"    • Fabric:         {attributes.get('fabric', 'N/A')}")
                print(f"    • Style:          {attributes.get('style', 'N/A')}")
                print(f"    • Gender:         {attributes.get('gender', 'N/A')}")
                print(f"    • Season:         {attributes.get('season', 'N/A')}")
        else:
            print(f"  ✗ Analysis failed: {attributes.get('error', 'Unknown error')}")
            attributes = {
                'category': 'unknown',
                'color': 'unknown',
                'description': 'Analysis unavailable'
            }
        
        # Generate embedding
        print("\n[4/4] Generating embedding & searching...")
        embedding = self.generate_embedding(crop)
        
        if embedding is not None:
            print(f"  ✓ Embedding generated: shape {embedding.shape}")
        else:
            print("  ⚠️  Embedding unavailable")
        
        # Search Bing
        bing_matches = []
        if BING_API_KEY:
            search_query = f"{attributes.get('color', '')} {attributes.get('category', '')}".strip()
            print(f"  → Searching Bing for: '{search_query}'")
            bing_matches = self.search_bing_visual(crop, text_query=search_query)
            print(f"  ✓ Found {len(bing_matches)} web matches")
        else:
            print("  ⚠️  Bing API key not configured (optional)")
        
        # Compile results
        results = {
            'success': True,
            'image_path': image_path,
            'detection': {
                'bbox': detection['bbox'],
                'num_detections': detection['num_detections']
            },
            'attributes': attributes,
            'embedding': embedding.tolist() if embedding is not None else None,
            'bing_matches': bing_matches,
            'outputs': {
                'crop': crop_path,
                'annotated': annotated_path
            }
        }
        
        # Save JSON
        json_path = os.path.join(output_dir, 'analysis.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Detection results saved to: {json_path}")
        
        # Generate outfit recommendations
        if OUTFIT_ENGINE_AVAILABLE:
            print("\n🎨 GENERATING OUTFIT RECOMMENDATIONS...")
            print("=" * 60)
            orchestrator = OutfitOrchestrator()
            
            outfits = orchestrator.generate_outfits(
                anchor=attributes,
                user={'body_shape': 'rectangle'},  # Can be customized
                context={'occasion': 'casual', 'dress_code': 'casual', 'weather': {'temp_c': 20}}
            )
            
            # Save outfits
            outfits_path = os.path.join(output_dir, 'outfit_recommendations.json')
            with open(outfits_path, 'w') as f:
                json.dump(outfits, f, indent=2)
            
            print(f"\n✨ {len(outfits['looks'])} Complete Outfits Generated!")
            print(f"💾 Saved to: {outfits_path}")
            
            # Display outfit summary
            print(f"\n📋 OUTFIT STYLES:")
            for look in outfits['looks']:
                print(f"   • {look['label'].replace('_', ' ').title()}: {len(look['pieces'])} pieces (Score: {look['score']:.2f})")
            
            results['outfits'] = outfits
        
        print("=" * 60)
        print("✅ Processing complete!\n")
        
        return results


def select_image_file() -> Optional[str]:
    """Open a file dialog to select an image."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        
        root = tk.Tk()
        root.withdraw()  # Hide the main window
        root.attributes('-topmost', True)  # Bring dialog to front
        
        file_path = filedialog.askopenfilename(
            title="Select an image file",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        root.destroy()
        return file_path if file_path else None
    
    except ImportError:
        print("⚠️  tkinter not available, cannot open file dialog")
        return None
    except Exception as e:
        print(f"⚠️  File dialog error: {e}")
        return None


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("🎨 FASHION DETECTOR WITH DEEPSEEK-V2 AI")
    print("=" * 60)
    print()
    
    # Check for API key
    if not DEEPSEEK_API_KEY:
        print("⚠️  WARNING: DEEPSEEK_API_KEY not found in .env")
        print("   AI analysis will be unavailable.")
        print("   Add your key to .env file to enable full features.\n")
    
    # Get image path: command line → file dialog → manual input
    image_path = None
    
    if len(sys.argv) > 1:
        # Option 1: Command line argument
        image_path = sys.argv[1]
        print(f"📂 Using image from command line: {image_path}")
    else:
        # Option 2: File dialog
        print("📂 SELECT IMAGE FROM YOUR DEVICE")
        print("   - A file picker will open")
        print("   - Choose any image (JPG, PNG, etc.)")
        print("   - Or press Cancel to enter path manually\n")
        
        input("Press ENTER to open file picker...")
        image_path = select_image_file()
        
        if not image_path:
            # Option 3: Manual input fallback
            print("\n📝 No file selected. Enter image path manually:")
            print("   (You can drag & drop the file here, or type the path)")
            image_path = input("\nImage path: ").strip().strip('"').strip("'")
    
    if not image_path:
        print("\n❌ Error: No image selected")
        return
    
    if not os.path.exists(image_path):
        print(f"\n❌ Error: Image not found: {image_path}")
        return
    
    # Initialize detector
    detector = FashionDetector()
    
    # Process image
    results = detector.process_image(image_path)
    
    # Display summary
    if results.get('success'):
        print("\n📊 DETAILED ANALYSIS SUMMARY")
        print("=" * 60)
        attrs = results.get('attributes', {})
        
        print(f"\n🏷️  CLASSIFICATION:")
        print(f"   Category:         {attrs.get('category', 'N/A')}")
        
        print(f"\n🎨 COLOR ANALYSIS:")
        print(f"   Primary:          {attrs.get('color', 'N/A')}")
        if attrs.get('secondary_color'):
            print(f"   Secondary:        {attrs.get('secondary_color')}")
        print(f"   Brightness:       {attrs.get('brightness', 'N/A')}")
        
        print(f"\n👗 STYLE & DETAILS:")
        print(f"   Pattern:          {attrs.get('pattern', 'N/A')}")
        if attrs.get('pattern_detail'):
            print(f"   Pattern Detail:   {attrs.get('pattern_detail')}")
        print(f"   Fabric:           {attrs.get('fabric', 'N/A')}")
        print(f"   Style:            {attrs.get('style', 'N/A')}")
        
        print(f"\n📝 DESCRIPTION:")
        print(f"   {attrs.get('description', 'N/A')}")
        
        if results.get('bing_matches'):
            print(f"\n🌐 Web Matches: {len(results['bing_matches'])}")
            for i, match in enumerate(results['bing_matches'][:3], 1):
                print(f"  {i}. {match['name']}")
                print(f"     {match['url'][:60]}...")
        
        print("\n💾 Output files saved in: ./output/")
        print("  • detected_item.jpg  (cropped garment)")
        print("  • annotated.jpg      (detection visualization)")
        print("  • analysis.json      (complete results)")
        print("=" * 60)
    else:
        print(f"\n❌ Processing failed: {results.get('message', 'Unknown error')}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏸️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

